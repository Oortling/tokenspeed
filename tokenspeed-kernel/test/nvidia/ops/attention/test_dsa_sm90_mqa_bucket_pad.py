# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Unit tests for SM90 DeepGEMM paged MQA logits metadata JIT bucket padding."""

from __future__ import annotations

import unittest

import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo


def _make_platform(
    vendor: str, major: int, minor: int, sm_count: int = 78
) -> PlatformInfo:
    return PlatformInfo(
        vendor=vendor,
        arch_version=ArchVersion(major, minor),
        device_name=f"Test-{vendor}-{major}.{minor}",
        device_count=1,
        total_memory=141 * 1024**3,
        memory_bandwidth=4800.0,
        sm_count=sm_count,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=232448,
    )


def _ref_sm90_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: int,
    *,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact mirror of deep_gemm sched::sm90_paged_mqa_logits_metadata (non-varlen)."""
    assert indices is None
    assert context_lens.ndim == 2
    assert block_kv == 64
    split_kv = 256
    batch_size, next_n = context_lens.shape
    aligned_batch_size = ((batch_size + 31) // 32) * 32
    assert aligned_batch_size * 4 <= 232448, "SM90 smem_capacity exceeded"

    lens = context_lens[:, next_n - 1].tolist()
    # Mirror sm90_fp8_mqa_logits.hpp: dynamic SMEM holds exactly aligned_batch_size
    # ints (initialized to 0 beyond batch_size by the prefix scan setup).
    prefix_sum: list[int] = [0] * aligned_batch_size
    running = 0
    for q_idx in range(batch_size):
        running += (lens[q_idx] + split_kv - 1) // split_kv
        prefix_sum[q_idx] = running

    next_n_atom = 2 if next_n >= 2 else 1
    num_next_n_atoms = (next_n + next_n_atom - 1) // next_n_atom
    total = running * num_next_n_atoms
    q = total // num_sms
    r = total % num_sms
    pivot = num_sms - r

    meta = torch.empty((num_sms + 1, 2), dtype=torch.int32, device=context_lens.device)
    for sm_idx in range(num_sms):
        seg_starts = sm_idx * q + (sm_idx - pivot if sm_idx > pivot else 0)
        lo, hi = 0, batch_size
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix_sum[mid] * num_next_n_atoms <= seg_starts:
                lo = mid + 1
            else:
                hi = mid
        q_idx = lo
        offset_in_q = (
            seg_starts
            if q_idx == 0
            else seg_starts - prefix_sum[q_idx - 1] * num_next_n_atoms
        )
        # Faithful to sm90_paged_mqa_logits.cuh:113 — unconditional read of
        # prefix_sum[q_idx] without a q_idx < batch_size guard (raises IndexError
        # when q_idx == aligned_batch_size, mirroring the CUDA SMEM OOB fault).
        num_segs_q = (
            prefix_sum[0] if q_idx == 0 else prefix_sum[q_idx] - prefix_sum[q_idx - 1]
        )
        atom_idx = offset_in_q // num_segs_q if num_segs_q > 0 else 0
        kv_split_idx = offset_in_q % num_segs_q if num_segs_q > 0 else 0
        q_atom_idx = q_idx * num_next_n_atoms + atom_idx
        meta[sm_idx, 0] = q_atom_idx
        meta[sm_idx, 1] = kv_split_idx

    meta[num_sms, 0] = batch_size * num_next_n_atoms
    meta[num_sms, 1] = 0
    return meta


def _simulate_sm90_scheduler_tasks(
    context_lens: torch.Tensor, schedule_meta: torch.Tensor, block_kv: int = 64
) -> list[tuple[int, int, int]]:
    """Exact mirror of SM90PagedMQALogitsScheduler task iteration (bounds-checked)."""
    batch_size, next_n = context_lens.shape
    num_sms = schedule_meta.shape[0] - 1
    num_blocks_per_split = 256 // block_kv
    next_n_atom = 2 if next_n >= 2 else 1
    num_next_n_atoms = (next_n + next_n_atom - 1) // next_n_atom
    lens = context_lens[:, next_n - 1].tolist()

    tasks: list[tuple[int, int, int]] = []
    for sm_idx in range(num_sms):
        cur_q = int(schedule_meta[sm_idx, 0].item())
        cur_kv = int(schedule_meta[sm_idx, 1].item()) * num_blocks_per_split
        end_q = int(schedule_meta[sm_idx + 1, 0].item())
        end_kv = int(schedule_meta[sm_idx + 1, 1].item()) * num_blocks_per_split
        if cur_q == end_q and cur_kv == end_kv:
            continue

        def _refresh(q_atom_idx: int) -> int:
            q_idx = q_atom_idx // num_next_n_atoms
            assert (
                0 <= q_idx < batch_size
            ), f"OOB context_lens[{q_idx}] (B={batch_size})"
            return (lens[q_idx] + block_kv - 1) // block_kv

        cur_num_kv = _refresh(cur_q)
        while not (cur_q == end_q and cur_kv == end_kv):
            assert 0 <= cur_q < batch_size * num_next_n_atoms
            tasks.append((cur_q, cur_kv, cur_num_kv))
            cur_kv += num_blocks_per_split
            if cur_kv >= cur_num_kv:
                cur_kv = 0
                cur_q += 1
                if cur_q % num_next_n_atoms == 0 and (
                    cur_q < end_q or (cur_q == end_q and 0 < end_kv)
                ):
                    cur_num_kv = _refresh(cur_q)
    return tasks


class TestSM90MQABucketPad(unittest.TestCase):
    _saved_platform: PlatformInfo | None = None
    _dsa_dg = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_platform = Platform._instance
        if cls._saved_platform is None and not torch.cuda.is_available():
            Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        import tokenspeed_kernel.ops.attention.dsa.deep_gemm as dsa_dg

        cls._dsa_dg = dsa_dg

    @classmethod
    def tearDownClass(cls) -> None:
        Platform._instance = cls._saved_platform

    def setUp(self) -> None:
        self._orig_platform = Platform._instance

    def tearDown(self) -> None:
        Platform._instance = self._orig_platform

    def test_bucket_schedule_alignment_and_smem_bounds(self) -> None:
        buckets = self._dsa_dg._SM90_PAGED_MQA_BUCKETS
        self.assertEqual(buckets, tuple(sorted(set(buckets))))
        for b in buckets:
            self.assertEqual(b % 32, 0)
            self.assertLessEqual(b * 4, 232448)

        bucket_of = self._dsa_dg._sm90_paged_mqa_bucket_size
        self.assertEqual(bucket_of(0), 0)
        self.assertEqual(bucket_of(1), 32)
        self.assertEqual(bucket_of(6), 32)
        self.assertEqual(bucket_of(32), 32)
        self.assertEqual(bucket_of(33), 64)
        self.assertEqual(bucket_of(48), 64)
        self.assertEqual(bucket_of(96), 128)
        self.assertEqual(bucket_of(192), 256)
        self.assertEqual(bucket_of(378), 512)
        # Prefill variable lengths that previously triggered 4.2-5.0s JIT stalls.
        self.assertEqual(bucket_of(1856), 2048)
        self.assertEqual(bucket_of(2560), 4096)
        self.assertEqual(bucket_of(2752), 4096)
        self.assertEqual(bucket_of(3776), 4096)
        self.assertEqual(bucket_of(3840), 4096)
        self.assertEqual(bucket_of(4096), 4096)
        self.assertEqual(bucket_of(15296), 16384)
        self.assertEqual(bucket_of(16384), 16384)
        self.assertEqual(bucket_of(32769), 58112)
        self.assertEqual(bucket_of(58112), 58112)
        # Never pad above SM90 shared memory capacity (58112 rows).
        self.assertEqual(bucket_of(58113), 58113)

    def test_sm90_padded_schedule_is_bitwise_identical_and_in_bounds(self) -> None:
        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        gen = torch.Generator().manual_seed(2026)

        cases: list[tuple[torch.Tensor, int]] = []
        # Variable prefill & decode batch sizes, multiple next_n and SM counts.
        for batch_size in (1, 6, 17, 32, 33, 48, 63, 96, 129, 192, 378, 1856, 2752):
            for next_n in (1, 2):
                lens = torch.randint(
                    1, 16385, (batch_size, next_n), dtype=torch.int32, generator=gen
                )
                cases.append((lens, 78))
        # Also check H100 SM count (132) and next_n=3,4.
        cases.append(
            (torch.randint(1, 8192, (137, 3), dtype=torch.int32, generator=gen), 132)
        )
        cases.append(
            (torch.randint(1, 8192, (137, 4), dtype=torch.int32, generator=gen), 132)
        )
        # Edge case: total < num_sms (sparse work, many idle SMs).
        cases.append((torch.full((7, 1), 64, dtype=torch.int32), 78))
        # Edge case: trailing zero rows inside [0 : orig_batch_size].
        trailing_zero = torch.tensor([[512], [1024], [0], [0], [0]], dtype=torch.int32)
        cases.append((trailing_zero, 78))
        # Edge case: single nonzero row at the end, leading zeros.
        leading_zero = torch.tensor([[0], [0], [0], [700]], dtype=torch.int32)
        cases.append((leading_zero, 78))
        # Edge case: all zeros (total == 0).
        cases.append((torch.zeros((19, 1), dtype=torch.int32), 78))

        for context_lens, num_sms in cases:
            unpadded = _ref_sm90_paged_mqa_logits_metadata(
                context_lens, 64, num_sms, indices=None
            )
            seen_shapes: list[tuple[int, int]] = []

            def wrapped_ref(cl, page_size, sms, *, indices=None):
                seen_shapes.append(tuple(cl.shape))
                # Zero tail invariant.
                orig_b = context_lens.shape[0]
                self.assertTrue(torch.equal(cl[:orig_b], context_lens))
                if cl.shape[0] > orig_b:
                    self.assertTrue(torch.all(cl[orig_b:] == 0))
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            padded_plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                context_lens,
                64,
                num_sms,
                indices=None,
                metadata_fn=wrapped_ref,
            )
            orig_b = context_lens.shape[0]
            target_bucket = self._dsa_dg._sm90_paged_mqa_bucket_size(orig_b + 1)
            aligned_orig = ((orig_b + 31) // 32) * 32
            if orig_b >= self._dsa_dg._SM90_PAGED_MQA_MAX_BUCKET or (
                orig_b < aligned_orig and target_bucket <= aligned_orig
            ):
                expected_rows = orig_b
            else:
                expected_rows = target_bucket - 1
            self.assertEqual(seen_shapes, [(expected_rows, context_lens.shape[1])])
            self.assertEqual(((expected_rows + 31) // 32) * 32, target_bucket)
            self.assertTrue(
                torch.equal(padded_plan, unpadded),
                f"Mismatch for shape={tuple(context_lens.shape)}, num_sms={num_sms}",
            )
            # Simulate SM90PagedMQALogitsScheduler on non-empty work and verify
            # zero OOB context_lens accesses and identical task streams.
            if int(context_lens[:, -1].sum().item()) > 0:
                tasks_padded = _simulate_sm90_scheduler_tasks(context_lens, padded_plan)
                tasks_unpadded = _simulate_sm90_scheduler_tasks(context_lens, unpadded)
                self.assertEqual(tasks_padded, tasks_unpadded)

    def test_exact_bucket_avoids_copy_and_sm100_stays_unpadded(self) -> None:
        # Non-32-multiple shapes whose 32-aligned size already hits the target
        # bucket pass the exact same tensor object with zero copy/clamp while
        # remaining strictly < aligned_orig for SMEM safety (Decode C1..C10).
        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        for unpadded_rows in (1, 6, 17, 31, 33, 48, 63, 97, 127, 225, 255, 58111):
            exact = torch.full((unpadded_rows, 1), 1024, dtype=torch.int32)
            seen: list[torch.Tensor] = []

            def spy(cl, page_size, sms, *, indices=None):
                seen.append(cl)
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            self._dsa_dg._get_paged_mqa_logits_metadata(
                exact, 64, 78, indices=None, metadata_fn=spy
            )
            self.assertEqual(len(seen), 1)
            self.assertIs(
                seen[0], exact, f"Expected zero-copy for rows={unpadded_rows}"
            )

        # Inference mode safety on non-bucket shape that requires padding.
        non_bucket = torch.full((1856, 1), 512, dtype=torch.int32)
        seen = []

        def pad_spy(cl, page_size, sms, *, indices=None):
            seen.append(cl)
            return _ref_sm90_paged_mqa_logits_metadata(
                cl, page_size, sms, indices=indices
            )

        with torch.inference_mode():
            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                non_bucket, 64, 78, indices=None, metadata_fn=pad_spy
            )
        self.assertEqual(int(plan[-1, 0].item()), 1856)
        self.assertIsNot(seen[0], non_bucket)
        self.assertEqual(seen[0].shape[0], 2047)

        # SM100 Blackwell: never pads, forwards indices unchanged.
        Platform.override(_make_platform("nvidia", 10, 0, sm_count=148))
        sm100_lens = torch.full((1856, 1), 512, dtype=torch.int32)
        sm100_indices = torch.arange(1856, dtype=torch.int32)
        captured: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        def sm100_spy(cl, page_size, sms, *, indices=None):
            captured.append((cl, indices))
            return torch.zeros((sms + 1, 2), dtype=torch.int32)

        self._dsa_dg._get_paged_mqa_logits_metadata(
            sm100_lens, 64, 148, indices=sm100_indices, metadata_fn=sm100_spy
        )
        self.assertEqual(len(captured), 1)
        self.assertIs(captured[0][0], sm100_lens)
        self.assertIs(captured[0][1], sm100_indices)

    def test_all_zero_padded_buckets_avoid_smem_oob_including_max_bucket(self) -> None:
        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        # Direct 32-aligned all-zero call reproduces the exact CUDA SMEM OOB fault.
        with self.assertRaises(IndexError):
            _ref_sm90_paged_mqa_logits_metadata(
                torch.zeros((128, 1), dtype=torch.int32), 64, 78, indices=None
            )
        with self.assertRaises(IndexError):
            _ref_sm90_paged_mqa_logits_metadata(
                torch.zeros((58112, 1), dtype=torch.int32), 64, 78, indices=None
            )

        # Both exact 32-multiple buckets (< 58112) and intermediate padded shapes
        # (including max bucket 58112 via 32768 / 33000 rows) pad to target_bucket - 1,
        # keeping align(rows, 32) == target_bucket and strictly in-bounds SMEM.
        for orig_rows, expected_bucket in (
            (32, 64),
            (64, 128),
            (65, 128),
            (128, 256),
            (192, 256),
            (1856, 2048),
            (4096, 8192),
            (32768, 58112),
            (33000, 58112),
        ):
            zeros = torch.zeros((orig_rows, 1), dtype=torch.int32)
            seen_rows: list[int] = []

            def spy(cl, page_size, sms, *, indices=None):
                seen_rows.append(cl.shape[0])
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                zeros, 64, 78, indices=None, metadata_fn=spy
            )
            self.assertEqual(seen_rows, [expected_bucket - 1])
            self.assertEqual(((seen_rows[0] + 31) // 32) * 32, expected_bucket)
            self.assertTrue(torch.all(plan[:, 0] == orig_rows))
            self.assertTrue(torch.all(plan[:, 1] == 0))

    def test_padding_uses_new_empty_and_zeroes_tail_only(self) -> None:
        from unittest import mock

        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        orig = torch.arange(1, 130, dtype=torch.int32).view(129, 1)
        captured_tensors: list[torch.Tensor] = []

        def poisoned_new_empty(self_tensor, size, *args, **kwargs):
            return torch.full(
                size, 77777, dtype=self_tensor.dtype, device=self_tensor.device
            )

        def spy(cl, page_size, sms, *, indices=None):
            captured_tensors.append(cl)
            return _ref_sm90_paged_mqa_logits_metadata(
                cl, page_size, sms, indices=indices
            )

        with (
            mock.patch.object(
                torch.Tensor,
                "new_zeros",
                side_effect=AssertionError("new_zeros double-writes prefix"),
            ),
            mock.patch.object(torch.Tensor, "new_empty", poisoned_new_empty),
        ):
            self._dsa_dg._get_paged_mqa_logits_metadata(
                orig, 64, 78, indices=None, metadata_fn=spy
            )

        self.assertEqual(len(captured_tensors), 1)
        self.assertEqual(tuple(captured_tensors[0].shape), (255, 1))
        self.assertTrue(torch.equal(captured_tensors[0][:129], orig))
        self.assertTrue(torch.all(captured_tensors[0][129:] == 0))

    def test_allow_zero_total_false_preserves_exact_buckets_and_pads_intermediates(
        self,
    ) -> None:
        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        # Exact power-of-2 / max buckets take zero-copy direct path into their
        # exact cubin when caller guarantees total > 0 (no 2x SMEM upshift).
        for exact_rows in (32, 64, 128, 256, 512, 1024, 4096, 16384, 32768, 58112):
            lens = torch.full((exact_rows, 1), 1024, dtype=torch.int32)
            seen: list[torch.Tensor] = []

            def spy(cl, page_size, sms, *, indices=None):
                seen.append(cl)
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                lens,
                64,
                78,
                indices=None,
                metadata_fn=spy,
                allow_zero_total=False,
            )
            self.assertEqual(len(seen), 1)
            self.assertIs(seen[0], lens, f"Expected zero-copy for rows={exact_rows}")
            self.assertEqual(seen[0].data_ptr(), lens.data_ptr())
            self.assertEqual(tuple(seen[0].shape), (exact_rows, 1))
            ref = _ref_sm90_paged_mqa_logits_metadata(lens, 64, 78, indices=None)
            self.assertTrue(torch.equal(plan, ref))

        # Non-bucket intermediate sizes with allow_zero_total=False still pad to
        # target_bucket - 1 and keep bitwise-identical schedules.
        for orig_rows, expected_bucket in (
            (65, 128),
            (96, 128),
            (129, 256),
            (1856, 2048),
            (33000, 58112),
        ):
            lens = torch.full((orig_rows, 1), 700, dtype=torch.int32)
            seen_shapes: list[tuple[int, int]] = []

            def pad_spy(cl, page_size, sms, *, indices=None):
                seen_shapes.append(tuple(cl.shape))
                self.assertTrue(torch.equal(cl[:orig_rows], lens))
                self.assertTrue(torch.all(cl[orig_rows:] == 0))
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                lens,
                64,
                78,
                indices=None,
                metadata_fn=pad_spy,
                allow_zero_total=False,
            )
            self.assertEqual(seen_shapes, [(expected_bucket - 1, 1)])
            ref = _ref_sm90_paged_mqa_logits_metadata(lens, 64, 78, indices=None)
            self.assertTrue(torch.equal(plan, ref))
            self.assertEqual(
                _simulate_sm90_scheduler_tasks(lens, plan),
                _simulate_sm90_scheduler_tasks(lens, ref),
            )

        # Default allow_zero_total=True keeps all-zero OOB protection (32->63, 64->127).
        for orig_rows, expected_padded in ((32, 63), (64, 127)):
            zeros = torch.zeros((orig_rows, 1), dtype=torch.int32)
            seen_rows: list[int] = []

            def default_spy(cl, page_size, sms, *, indices=None):
                seen_rows.append(cl.shape[0])
                return _ref_sm90_paged_mqa_logits_metadata(
                    cl, page_size, sms, indices=indices
                )

            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                zeros, 64, 78, indices=None, metadata_fn=default_spy
            )
            self.assertEqual(seen_rows, [expected_padded])
            self.assertTrue(torch.all(plan[:, 0] == orig_rows))

    def test_index_candidates_impl_passes_allow_zero_total_false(self) -> None:
        if not self._dsa_dg._HAS_DEEP_GEMM:
            self.skipTest("Requires deep_gemm module availability")
        from types import SimpleNamespace
        from unittest import mock

        Platform.override(_make_platform("nvidia", 9, 0, sm_count=78))
        rows = 64
        pages_obj = SimpleNamespace(
            pages=torch.zeros((rows, 2), dtype=torch.int32),
            positions=torch.zeros((rows, 2), dtype=torch.int32),
            # All-zero lengths are clamped to >= 1 inside _deep_gemm_dsa_index_candidates_impl.
            lengths=torch.zeros((rows, 1), dtype=torch.int32),
        )
        queries = (
            torch.zeros((rows, 1, 32, 128), dtype=torch.uint8),
            torch.ones((rows, 1, 32), dtype=torch.float32),
        )
        weights = torch.ones((rows, 32), dtype=torch.float32)
        index_k_cache = torch.zeros((2, 64, 1, 132), dtype=torch.uint8)
        local_page_table = torch.zeros((rows, 2), dtype=torch.int32)
        query_requests = torch.arange(rows, dtype=torch.int32)
        causal_lens = torch.zeros((rows,), dtype=torch.int32)

        meta_calls: list[dict] = []
        dg_seen_cl: list[torch.Tensor] = []
        orig_get_meta = self._dsa_dg._get_paged_mqa_logits_metadata

        def spy_get_meta(*args, **kwargs):
            meta_calls.append({"args": args, "kwargs": dict(kwargs)})
            return orig_get_meta(*args, **kwargs)

        def fake_dg_meta(cl, page_size, num_sms, *, indices=None):
            dg_seen_cl.append(cl)
            return _ref_sm90_paged_mqa_logits_metadata(
                cl, page_size, num_sms, indices=indices
            )

        fake_dg = SimpleNamespace(
            get_pdl=lambda: False,
            set_pdl=lambda _v: None,
            get_num_sms=lambda: 78,
            get_paged_mqa_logits_metadata=fake_dg_meta,
            fp8_fp4_paged_mqa_logits=lambda *a, **kw: torch.zeros(
                (rows, 128), dtype=torch.float32
            ),
        )
        sentinel = (torch.zeros((rows, 4), dtype=torch.int32), torch.zeros((rows,)))

        with (
            mock.patch.object(self._dsa_dg, "deep_gemm", fake_dg),
            mock.patch.object(self._dsa_dg, "pdl_enabled", return_value=False),
            mock.patch.object(self._dsa_dg, "_request_rows", return_value=None),
            mock.patch.object(
                self._dsa_dg, "_get_paged_mqa_logits_metadata", side_effect=spy_get_meta
            ),
            mock.patch.object(
                self._dsa_dg, "_select_dcp_index_candidates", return_value=sentinel
            ),
        ):
            out = self._dsa_dg._deep_gemm_dsa_index_candidates_impl(
                queries,
                weights,
                index_k_cache,
                local_page_table,
                query_requests,
                causal_lens,
                page_size=64,
                topk=4,
                initial_tokens=0,
                local_tokens=0,
                pages=pages_obj,
                scores_out=None,
            )
        self.assertIs(out, sentinel)
        self.assertEqual(len(meta_calls), 1)
        self.assertIs(meta_calls[0]["kwargs"].get("allow_zero_total"), False)
        scoring_lengths = meta_calls[0]["args"][0]
        self.assertTrue(torch.all(scoring_lengths == 1))
        # Exact 64-row scoring_lengths passes zero-copy straight to deep_gemm (cubin 64).
        self.assertEqual(len(dg_seen_cl), 1)
        self.assertIs(dg_seen_cl[0], scoring_lengths)
        self.assertEqual(tuple(dg_seen_cl[0].shape), (rows, 1))

    def test_live_sm90_deep_gemm_metadata_bitwise_parity(self) -> None:
        if not (
            torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (9, 0)
            and self._dsa_dg._HAS_DEEP_GEMM
        ):
            self.skipTest("Requires live SM90 GPU with deep_gemm installed")
        import deep_gemm

        num_sms = deep_gemm.get_num_sms()
        gen = torch.Generator(device="cuda").manual_seed(90)
        for next_n in (1, 2):
            for batch_size in (17, 48, 96, 192, 1856):
                context_lens = torch.randint(
                    1,
                    8193,
                    (batch_size, next_n),
                    dtype=torch.int32,
                    device="cuda",
                    generator=gen,
                )
                expected = deep_gemm.get_paged_mqa_logits_metadata(
                    context_lens, 64, num_sms, indices=None
                )
                actual = self._dsa_dg._get_paged_mqa_logits_metadata(
                    context_lens,
                    64,
                    num_sms,
                    indices=None,
                    metadata_fn=deep_gemm.get_paged_mqa_logits_metadata,
                )
                self.assertTrue(
                    torch.equal(actual, expected),
                    f"Live SM90 deep_gemm mismatch at batch_size={batch_size}, next_n={next_n}",
                )
        # Verify all-zero exact & padded buckets (including max bucket 58112) stay SMEM-safe.
        for batch_size in (32, 64, 65, 128, 192, 1856, 33000):
            zeros = torch.zeros((batch_size, 1), dtype=torch.int32, device="cuda")
            plan = self._dsa_dg._get_paged_mqa_logits_metadata(
                zeros,
                64,
                num_sms,
                indices=None,
                metadata_fn=deep_gemm.get_paged_mqa_logits_metadata,
            )
            self.assertTrue(torch.all(plan[:, 0] == batch_size))
            self.assertTrue(torch.all(plan[:, 1] == 0))


if __name__ == "__main__":
    unittest.main()
