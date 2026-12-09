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

"""SM90 lossless BF16 FlashMLA sparse decode, split-KV, and fast empty-row masking."""

from __future__ import annotations

import math
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.ops.attention.dsa import cuda as dsa_cuda
from tokenspeed_kernel.ops.attention.dsa import dsa_decode, dsa_prefill
from tokenspeed_kernel.platform import (
    ArchVersion,
    Platform,
    PlatformInfo,
    current_platform,
)
from tokenspeed_kernel.registry import KernelRegistry, Priority
from tokenspeed_kernel.selection import KernelPlan, NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from utils import assert_no_triton_compile

_H20_PLATFORM = PlatformInfo(
    vendor="nvidia",
    arch_version=ArchVersion(9, 0),
    device_name="NVIDIA H20-3e",
    sm_count=78,
    device_count=8,
    total_memory=141 << 30,
    memory_bandwidth=4800.0,
    max_threads_per_sm=2048,
    max_shared_memory_per_sm=232448,
)
_B200_PLATFORM = PlatformInfo(
    vendor="nvidia",
    arch_version=ArchVersion(10, 0),
    device_name="NVIDIA B200",
    sm_count=148,
    device_count=8,
    total_memory=180 << 30,
    memory_bandwidth=8000.0,
    max_threads_per_sm=2048,
    max_shared_memory_per_sm=232448,
)


def _reference_sparse_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    slots: torch.Tensor,
    lengths: torch.Tensor | None,
    sm_scale: float,
    d_v: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 sparse MLA reference matching FlashMLA's valid-slot contract."""
    q_flat = q.reshape(-1, q.shape[-2], q.shape[-1]).float()
    kv_flat = kv.reshape(-1, kv.shape[-1]).float()
    tokens, heads, _ = q_flat.shape
    s_kv = kv_flat.shape[0]
    slots_2d = slots.reshape(tokens, -1).to(torch.int64)
    topk = slots_2d.shape[1]
    cols = torch.arange(topk, device=slots_2d.device).unsqueeze(0)
    if lengths is None:
        in_len = torch.ones_like(slots_2d, dtype=torch.bool)
    else:
        clamped = lengths.reshape(tokens, 1).clamp(0, topk)
        in_len = cols < clamped
    valid = in_len & (slots_2d >= 0) & (slots_2d < s_kv)
    safe_slots = slots_2d.clamp(0, max(s_kv - 1, 0))
    gathered = kv_flat[safe_slots]  # [tokens, topk, d_qk]
    scores = torch.einsum("thd,tkd->thk", q_flat, gathered) * sm_scale
    scores = scores.masked_fill(~valid.unsqueeze(1), -float("inf"))
    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    out = torch.einsum("thk,tkd->thd", probs, gathered[..., :d_v]).to(q.dtype)
    empty = ~valid.any(dim=-1)
    out = out.masked_fill(empty[:, None, None], 0)
    lse = lse.masked_fill(empty[:, None], -float("inf"))
    return out, lse


def _make_mock_flash_mla_sparse_fwd(*, poison_empty: bool = False):
    """Emulate SM90 flash_mla_sparse_fwd (including +inf empty-row LSE sentinel)."""
    calls: list[dict] = []

    def _mock_sparse_fwd(
        *,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        sm_scale: float,
        d_v: int = 512,
        topk_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert q.ndim == 3 and q.dtype == torch.bfloat16 and q.is_contiguous()
        assert q.shape[0] > 0, "flash_mla_sparse_fwd must not be called with 0 rows"
        assert q.shape[1] % 64 == 0, f"SM90 requires 64-aligned heads, got {q.shape[1]}"
        assert kv.ndim == 3 and kv.shape[1] == 1 and kv.dtype == torch.bfloat16
        assert indices.ndim == 3 and indices.shape[1] == 1
        assert indices.dtype == torch.int32 and indices.is_contiguous()
        assert (
            indices.shape[2] % 128 == 0
        ), f"SM90 requires 128-aligned topk, got {indices.shape[2]}"
        if topk_length is not None:
            assert topk_length.ndim == 1 and topk_length.shape[0] == q.shape[0]
            assert topk_length.dtype == torch.int32 and topk_length.is_contiguous()
            assert int(topk_length.min()) >= 0
            assert int(topk_length.max()) <= indices.shape[2]

        calls.append(
            {
                "s_q": q.shape[0],
                "h_q": q.shape[1],
                "topk": indices.shape[2],
                "topk_length": None if topk_length is None else topk_length.clone(),
            }
        )
        slots = indices.squeeze(1)
        out, lse = _reference_sparse_attention(q, kv, slots, topk_length, sm_scale, d_v)
        # FlashMLA's SM90 kernel writes +inf (not -inf) to lse for empty rows.
        empty_rows = torch.isneginf(lse)
        lse = torch.where(empty_rows, torch.full_like(lse, float("inf")), lse)
        if poison_empty:
            # Verify empty-row masking and split-merge never leak NaN from empty rows.
            out = torch.where(
                empty_rows.unsqueeze(-1),
                torch.full_like(out, float("nan")),
                out,
            )
        max_logits = torch.zeros_like(lse)
        return out, max_logits, lse

    return _mock_sparse_fwd, calls


def test_choose_bf16_sparse_decode_splits_schedule() -> None:
    prev = Platform.get()
    Platform.override(_H20_PLATFORM)
    try:
        # H20-3e (78 SMs), 64 heads (1 CTA/token), topk=2048 -> single-wave integer
        # splits minimizing 128-aligned WGMMA iterations (tie-broken to smallest s).
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=0, padded_heads=64, topk=2048
            )
            == 1
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=1, padded_heads=64, topk=2048
            )
            == 16
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=4, padded_heads=64, topk=2048
            )
            == 16
        )
        # T=5,6,7 stay at S=8 (256 slots = 2 WGMMA iters), avoiding S=11 bloat.
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=5, padded_heads=64, topk=2048
            )
            == 8
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=6, padded_heads=64, topk=2048
            )
            == 8
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=8, padded_heads=64, topk=2048
            )
            == 8
        )
        # T=10 stays at S=6 (384 slots = 3 WGMMA iters), avoiding S=7 bloat.
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=10, padded_heads=64, topk=2048
            )
            == 6
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=12, padded_heads=64, topk=2048
            )
            == 6
        )
        # T=14,15 stay at S=4 (512 slots = 4 WGMMA iters), avoiding S=5 bloat.
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=14, padded_heads=64, topk=2048
            )
            == 4
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=15, padded_heads=64, topk=2048
            )
            == 4
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=16, padded_heads=64, topk=2048
            )
            == 4
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=20, padded_heads=64, topk=2048
            )
            == 3
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=24, padded_heads=64, topk=2048
            )
            == 3
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=30, padded_heads=64, topk=2048
            )
            == 2
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=39, padded_heads=64, topk=2048
            )
            == 2
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=40, padded_heads=64, topk=2048
            )
            == 1
        )

        # Smaller topk respects 128-slot WGMMA step and non-pow2 splits.
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=1, padded_heads=64, topk=1024
            )
            == 8
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=24, padded_heads=64, topk=1024
            )
            == 3
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=1, padded_heads=64, topk=512
            )
            == 4
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=24, padded_heads=64, topk=512
            )
            == 2
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=1, padded_heads=64, topk=128
            )
            == 1
        )

        # 128 heads doubles CTAs per token.
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=4, padded_heads=128, topk=2048
            )
            == 8
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=6, padded_heads=128, topk=2048
            )
            == 6
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=12, padded_heads=128, topk=2048
            )
            == 3
        )
        assert (
            dsa_cuda._choose_bf16_sparse_decode_splits(
                tokens=20, padded_heads=128, topk=2048
            )
            == 1
        )
    finally:
        Platform.override(prev)


def test_sm90_registry_selection_and_isolation() -> None:
    if not dsa_cuda._HAS_FLASH_MLA:
        pytest.skip("flash_mla optional package is not present in this environment")

    spec = KernelRegistry.get().get_by_name("flashmla_dsa_decode_bf16")
    assert spec is not None
    assert spec.solution == "flashmla"
    assert spec.priority == Priority.PERFORMANT
    assert spec.capability.min_arch_version == ArchVersion(9, 0)
    assert spec.capability.max_arch_version == ArchVersion(9, 0)
    assert spec.capability.vendors == frozenset({"nvidia"})
    assert "batch_invariant" not in spec.features
    assert "slot_order" not in spec.traits

    sig = format_signature(q=dense_tensor_format(torch.bfloat16))
    base_traits = {
        "qk_nope_head_dim": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "page_size": 64,
        "topk": 2048,
        "has_kv_cache": True,
        "has_sparse_kv_cache": False,
        "topk_layout": "global_slots",
        "logit_cap": False,
        "slot_order": "selection",
    }

    prev = Platform.get()
    Platform.override(_H20_PLATFORM)
    try:
        for q_len in (1, 4, 8):
            for return_lse in (False, True):
                picked = select_kernel(
                    "attention",
                    "dsa_decode",
                    sig,
                    traits={**base_traits, "q_len": q_len, "return_lse": return_lse},
                )
                assert picked.name == "flashmla_dsa_decode_bf16"

        # FP8 sparse_kv_cache path stays on flashmla_dsa_decode (disjoint).
        picked_fp8 = select_kernel(
            "attention",
            "dsa_decode",
            sig,
            traits={
                **base_traits,
                "q_len": 1,
                "return_lse": False,
                "has_kv_cache": False,
                "has_sparse_kv_cache": True,
            },
        )
        assert picked_fp8.name == "flashmla_dsa_decode"

        # Explicit triton solution still selects triton_dsa_decode.
        picked_triton = select_kernel(
            "attention",
            "dsa_decode",
            sig,
            traits={**base_traits, "q_len": 1, "return_lse": False},
            solution="triton",
        )
        assert picked_triton.name == "triton_dsa_decode"

        # Sorted slot order and batch_invariant must never pick flashmla_dsa_decode_bf16.
        with pytest.raises(NoKernelFoundError):
            select_kernel(
                "attention",
                "dsa_decode",
                sig,
                traits={**base_traits, "q_len": 1, "return_lse": False},
                features=frozenset({"batch_invariant"}),
                solution="flashmla",
            )
        with pytest.raises(NoKernelFoundError):
            KernelPlan.select(
                "attention",
                "dsa_decode",
                sig,
                features=frozenset(),
                static_traits={
                    **base_traits,
                    "q_len": 1,
                    "return_lse": False,
                    "slot_order": "sorted",
                },
                variable_traits=frozenset(),
                declared_traits=frozenset({"slot_order"}),
                solution="flashmla",
                ignore_layout=False,
            )

        # Non-BF16 kv_cache and layouts/heads unsupported zero-copy by SM90
        # FlashMLA must fall back cleanly to triton_dsa_decode without copying.
        from tokenspeed_kernel.ops.attention.dsa import triton as dsa_triton

        fallback_calls: list[dict] = []
        prev_triton_decode = dsa_triton.triton_dsa_decode
        sentinel = torch.zeros((2, 8, 512), dtype=torch.bfloat16)

        def _fake_triton_decode(**kw):
            fallback_calls.append(kw)
            return sentinel

        dsa_triton.triton_dsa_decode = _fake_triton_decode
        try:
            strided_4d_kv = torch.zeros((4, 71, 1, 576), dtype=torch.bfloat16)[
                :, :64, :, :
            ]
            pages_1_ps_kv = torch.zeros((4, 1, 64, 576), dtype=torch.bfloat16)
            pages_3d_kv = torch.zeros((4, 64, 576), dtype=torch.bfloat16)
            non_unit_last_kv = torch.zeros((64, 576 * 2), dtype=torch.bfloat16)[:, ::2]
            unaligned_ptr_kv = torch.zeros((64 * 576 + 1,), dtype=torch.bfloat16)[
                1:
            ].view(64, 576)
            unaligned_stride_2d = torch.zeros((8, 578), dtype=torch.bfloat16)[:, :576]

            rejected_cases = [
                (
                    torch.zeros((2, 8, 576), dtype=torch.bfloat16),
                    torch.zeros((64, 576), dtype=torch.float8_e4m3fn),
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    strided_4d_kv,
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    pages_1_ps_kv,
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    pages_3d_kv,
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    non_unit_last_kv,
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    unaligned_ptr_kv,
                ),
                (
                    torch.zeros((2, 64, 576), dtype=torch.bfloat16),
                    unaligned_stride_2d,
                ),
                (
                    torch.zeros((2, 192, 576), dtype=torch.bfloat16),
                    torch.zeros((64, 576), dtype=torch.bfloat16),
                ),
                (
                    torch.zeros((2, 0, 576), dtype=torch.bfloat16),
                    torch.zeros((64, 576), dtype=torch.bfloat16),
                ),
            ]
            for q_case, kv_case in rejected_cases:
                fallback_calls.clear()
                assert not dsa_cuda._can_use_flashmla_bf16_decode(q_case, kv_case, 64)
                res = dsa_cuda.flashmla_dsa_decode_bf16(
                    q=q_case,
                    kv_cache=kv_case,
                    sparse_kv_cache=None,
                    topk_slots=torch.full((2, 512), -1, dtype=torch.int32),
                    topk_lens=torch.zeros((2,), dtype=torch.int32),
                    max_seqlen_k=64,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    softmax_scale=1.0,
                    page_size=64,
                    q_len_per_req=1,
                    kv_seq_lens=None,
                    logit_cap=0.0,
                    k_scale=1.0,
                    return_lse=False,
                    out=None,
                    enable_pdl=False,
                )
                assert res is sentinel
                assert len(fallback_calls) == 1
                assert fallback_calls[0]["kv_cache"].data_ptr() == kv_case.data_ptr()

            # Valid zero-copy layouts are accepted and flatten without copying.
            valid_q = torch.zeros((2, 64, 576), dtype=torch.bfloat16)
            for valid_kv in (
                torch.zeros((128, 576), dtype=torch.bfloat16),
                torch.zeros((128, 1, 576), dtype=torch.bfloat16),
                torch.zeros((2, 64, 1, 576), dtype=torch.bfloat16),
                torch.zeros((128, 584), dtype=torch.bfloat16)[:, :576],
            ):
                assert dsa_cuda._can_use_flashmla_bf16_decode(valid_q, valid_kv, 64)
                flat = dsa_cuda._flatten_regular_kv_cache(valid_kv, 64)
                assert flat.data_ptr() == valid_kv.data_ptr()
                assert flat.shape == (128, 1, 576)
        finally:
            dsa_triton.triton_dsa_decode = prev_triton_decode

        # Blackwell SM100 must NOT select SM90-only flashmla_dsa_decode_bf16.
        Platform.override(_B200_PLATFORM)
        with pytest.raises(NoKernelFoundError):
            select_kernel(
                "attention",
                "dsa_decode",
                sig,
                traits={**base_traits, "q_len": 1, "return_lse": False},
                solution="flashmla",
            )
    finally:
        Platform.override(prev)


def test_bf16_sparse_decode_and_prefill_cpu_parity_and_edge_cases() -> None:
    torch.manual_seed(42)
    prev_platform = Platform.get()
    prev_sparse_fwd = dsa_cuda.flash_mla_sparse_fwd
    mock_fwd, calls = _make_mock_flash_mla_sparse_fwd(poison_empty=True)
    Platform.override(_H20_PLATFORM)
    dsa_cuda.flash_mla_sparse_fwd = mock_fwd
    try:
        kv_slots = 320  # 5 pages of 64
        kv_2d = torch.randn((kv_slots, 576), dtype=torch.bfloat16)
        kv_4d = kv_2d.view(5, 64, 1, 576)
        scale = 1.0 / math.sqrt(576)

        # Test power-of-2 splits (S=8 at T=5, S=4 at T=5/topk=512), non-power-of-2
        # splits (S=3 at T=24, S=6 at T=12), and unsplit (T=40 -> 1 split) across
        # small (8), exact (64), and multi-block (96) head counts.
        for tokens, actual_heads, topk, expected_splits, expected_chunk_topk in (
            (5, 8, 512, 4, 128),
            (5, 64, 2048, 8, 256),
            (12, 64, 2048, 6, 384),
            (24, 64, 2048, 3, 768),
            (24, 8, 512, 2, 256),
            (4, 96, 512, 4, 128),
            (40, 64, 512, 1, 512),
        ):
            q = torch.randn((tokens, actual_heads, 576), dtype=torch.bfloat16)
            slots = torch.full((tokens, topk), -1, dtype=torch.int32)
            # Row 0: normal prefix + stale valid slot past topk_lens + -1 hole inside prefix.
            slots[0, :70] = torch.arange(0, 70, dtype=torch.int32)
            slots[0, 13] = -1
            slots[0, 70] = 200  # stale valid slot past length
            # Row 1: zero length, non-empty stale slots.
            slots[1, :16] = torch.arange(10, 26, dtype=torch.int32)
            # Row 2: nonzero length, but all -1 or out-of-bounds (>= s_kv).
            slots[2, 0] = -1
            slots[2, 1] = kv_slots + 5
            # Row 3: exact boundary length > 128 across multiple splits.
            span = min(topk, 260)
            slots[3, :span] = torch.arange(span, dtype=torch.int32) % kv_slots
            if tokens > 4:
                slots[4, :3] = torch.tensor([5, 6, 7], dtype=torch.int32)
            # Last row (when tokens > 5): full topk valid slots exercising max_split_len
            # and non-uniform final-split tail (e.g. 704+704+640=2048 for S=3).
            if tokens > 5:
                slots[-1, :] = torch.arange(topk, dtype=torch.int32) % kv_slots
            lengths = torch.full((tokens,), 10, dtype=torch.int32)
            lengths[0] = 70
            lengths[1] = 0
            lengths[2] = 4
            lengths[3] = span
            if tokens > 4:
                lengths[4] = 3
            if tokens > 5:
                lengths[-1] = topk

            calls.clear()
            out, lse = dsa_cuda._run_flashmla_sparse_bf16(
                q=q,
                kv_cache=kv_4d,
                topk_slots=slots.to(torch.int64),  # also test int64 cast
                topk_lens=lengths.to(torch.int64),
                kv_lora_rank=512,
                softmax_scale=scale,
                page_size=64,
                logit_cap=0.0,
                k_scale=1.0,
                return_lse=True,
                out=None,
                allow_split_kv=True,
                op_label="BF16 sparse decode",
            )
            assert len(calls) == 1
            assert calls[0]["s_q"] == tokens * expected_splits
            assert calls[0]["topk"] == expected_chunk_topk
            ref_out, ref_lse = _reference_sparse_attention(
                q, kv_2d, slots, lengths, scale, 512
            )
            torch.testing.assert_close(
                out.float(), ref_out.float(), atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=2e-3)
            # Empty rows (row 1 and row 2) must be exact 0 and -inf (no NaN leak).
            assert not out[1].any() and not out[2].any()
            assert torch.isneginf(lse[1]).all() and torch.isneginf(lse[2]).all()

            # return_lse=False + preallocated contiguous out preserves identity.
            prealloc = torch.empty_like(out)
            out_plain = dsa_cuda._run_flashmla_sparse_bf16(
                q=q,
                kv_cache=kv_2d,
                topk_slots=slots,
                topk_lens=lengths,
                kv_lora_rank=512,
                softmax_scale=scale,
                page_size=64,
                logit_cap=0.0,
                k_scale=1.0,
                return_lse=False,
                out=prealloc,
                allow_split_kv=True,
                op_label="BF16 sparse decode",
            )
            assert out_plain is prealloc
            torch.testing.assert_close(out_plain, out)

        # 4D query + 4D out + topk_lens=None + non-contiguous out slice.
        q_4d = torch.randn((2, 3, 64, 576), dtype=torch.bfloat16)
        slots_6 = torch.full((6, 512), -1, dtype=torch.int32)
        slots_6[0, :5] = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
        slots_6[4, :2] = torch.tensor([10, 11], dtype=torch.int32)
        out_4d = torch.empty((2, 3, 64, 512), dtype=torch.bfloat16)
        ret_4d, lse_4d = dsa_cuda._run_flashmla_sparse_bf16(
            q=q_4d,
            kv_cache=kv_2d,
            topk_slots=slots_6,
            topk_lens=None,
            kv_lora_rank=512,
            softmax_scale=scale,
            page_size=64,
            logit_cap=0.0,
            k_scale=1.0,
            return_lse=True,
            out=out_4d,
            allow_split_kv=True,
            op_label="BF16 sparse decode",
        )
        assert ret_4d is out_4d
        ref_4d, ref_lse_4d = _reference_sparse_attention(
            q_4d, kv_2d, slots_6, None, scale, 512
        )
        torch.testing.assert_close(
            ret_4d.reshape(6, 64, 512).float(), ref_4d.float(), atol=1e-2, rtol=1e-2
        )
        torch.testing.assert_close(lse_4d, ref_lse_4d, atol=2e-3, rtol=2e-3)

        # Prefill path (allow_split_kv=False) never splits and clamps topk_length.
        calls.clear()
        raw_lens = torch.tensor([-3, 0, 5, 9999, 2, 1], dtype=torch.int32)
        pf_out, pf_lse = dsa_cuda._run_flashmla_sparse_bf16(
            q=q_4d.reshape(6, 64, 576),
            kv_cache=kv_2d,
            topk_slots=slots_6,
            topk_lens=raw_lens,
            kv_lora_rank=512,
            softmax_scale=scale,
            page_size=64,
            logit_cap=0.0,
            k_scale=1.0,
            return_lse=True,
            out=None,
            allow_split_kv=False,
            op_label="sparse prefill",
        )
        assert len(calls) == 1 and calls[0]["s_q"] == 6 and calls[0]["topk"] == 512
        assert torch.equal(
            calls[0]["topk_length"],
            torch.tensor([0, 0, 5, 512, 2, 1], dtype=torch.int32),
        )
        ref_pf, ref_pf_lse = _reference_sparse_attention(
            q_4d.reshape(6, 64, 576), kv_2d, slots_6, raw_lens, scale, 512
        )
        torch.testing.assert_close(pf_out.float(), ref_pf.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(pf_lse, ref_pf_lse, atol=2e-3, rtol=2e-3)

        # Non-contiguous 3D out slice preserves identity and copies cleanly on both split & unsplit.
        for allow_split in (True, False):
            big_buf = torch.full((6, 128, 512), -7.0, dtype=torch.bfloat16)
            out_slice = big_buf[:, ::2, :]
            assert not out_slice.is_contiguous()
            ret_slice = dsa_cuda._run_flashmla_sparse_bf16(
                q=q_4d.reshape(6, 64, 576),
                kv_cache=kv_2d,
                topk_slots=slots_6,
                topk_lens=None,
                kv_lora_rank=512,
                softmax_scale=scale,
                page_size=64,
                logit_cap=0.0,
                k_scale=1.0,
                return_lse=False,
                out=out_slice,
                allow_split_kv=allow_split,
                op_label="BF16 sparse decode",
            )
            assert ret_slice is out_slice
            torch.testing.assert_close(
                out_slice.float(), ref_4d.float(), atol=1e-2, rtol=1e-2
            )
            assert (big_buf[:, 1::2, :] == -7.0).all()

        # Empty batch (tokens == 0) skips flash_mla_sparse_fwd completely.
        calls.clear()
        q_empty = torch.empty((0, 64, 576), dtype=torch.bfloat16)
        slots_empty = torch.empty((0, 512), dtype=torch.int32)
        lens_empty = torch.empty((0,), dtype=torch.int32)
        empty_out, empty_lse = dsa_cuda._run_flashmla_sparse_bf16(
            q=q_empty,
            kv_cache=kv_2d,
            topk_slots=slots_empty,
            topk_lens=lens_empty,
            kv_lora_rank=512,
            softmax_scale=scale,
            page_size=64,
            logit_cap=0.0,
            k_scale=1.0,
            return_lse=True,
            out=None,
            allow_split_kv=True,
            op_label="BF16 sparse decode",
        )
        assert calls == []
        assert empty_out.shape == (0, 64, 512) and empty_lse.shape == (0, 64)
    finally:
        dsa_cuda.flash_mla_sparse_fwd = prev_sparse_fwd
        Platform.override(prev_platform)


def test_non_pow2_gpu_kernel_launch_contract() -> None:
    """Verify Triton launch args (chunk_topk, runtime num_splits, bucketed NUM_SPLITS_PAD)."""

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    split_calls: list[tuple[tuple[int, ...], tuple, dict]] = []
    merge_calls: list[tuple[tuple[int, ...], tuple, dict]] = []

    class _Recorder:
        def __init__(self, log: list) -> None:
            self._log = log

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._log.append((grid, args, kwargs))

            return _launch

    prev_split = dsa_cuda._split_mask_sparse_slots_kernel
    prev_merge = dsa_cuda._merge_sparse_splits_kernel
    dsa_cuda._split_mask_sparse_slots_kernel = _Recorder(split_calls)
    dsa_cuda._merge_sparse_splits_kernel = _Recorder(merge_calls)
    try:
        for tokens, topk, num_splits, expected_chunk, expected_pad in (
            (24, 2048, 3, 768, 16),
            (12, 2048, 6, 384, 16),
            (5, 2048, 11, 256, 16),
            (16, 2048, 4, 512, 16),
            (4, 2048, 16, 128, 16),
            (2, 2048, 17, 128, 32),
        ):
            split_calls.clear()
            merge_calls.clear()
            slots = torch.zeros((tokens, topk), dtype=torch.int32).as_subclass(
                _FakeCudaTensor
            )
            lens = torch.full((tokens,), topk, dtype=torch.int32).as_subclass(
                _FakeCudaTensor
            )
            split_slots, split_lens, split_empty = dsa_cuda._split_mask_sparse_slots(
                slots, lens, num_splits=num_splits, kv_len=4096
            )
            assert split_slots.shape == (tokens * num_splits, expected_chunk)
            assert split_lens.shape == (tokens * num_splits,)
            assert split_empty.shape == (tokens * num_splits,)
            assert len(split_calls) == 1
            grid, args, kwargs = split_calls[0]
            assert grid == (tokens * num_splits,)
            assert args[6] == topk
            assert args[7] == expected_chunk
            assert args[8] == num_splits
            assert "NUM_SPLITS" not in kwargs

            po = torch.zeros(
                (tokens * num_splits, 64, 512), dtype=torch.bfloat16
            ).as_subclass(_FakeCudaTensor)
            plse = torch.zeros(
                (tokens * num_splits, 64), dtype=torch.float32
            ).as_subclass(_FakeCudaTensor)
            se = torch.zeros((tokens * num_splits,), dtype=torch.uint8).as_subclass(
                _FakeCudaTensor
            )
            dsa_cuda._merge_sparse_splits(
                po,
                plse,
                se,
                tokens=tokens,
                actual_heads=64,
                num_splits=num_splits,
                out=None,
                return_lse=True,
            )
            assert len(merge_calls) == 1
            m_grid, m_args, m_kwargs = merge_calls[0]
            assert m_grid == (tokens * 64, 4)
            assert m_args[13] == num_splits
            assert "NUM_SPLITS" not in m_kwargs
            assert m_kwargs["NUM_SPLITS_PAD"] == expected_pad
    finally:
        dsa_cuda._split_mask_sparse_slots_kernel = prev_split
        dsa_cuda._merge_sparse_splits_kernel = prev_merge


@pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and current_platform().is_nvidia
        and current_platform().is_hopper
        and dsa_cuda._HAS_FLASH_MLA
    ),
    reason="SM90 Hopper GPU with flash_mla required for live FlashMLA BF16 sparse decode verification",
)
@pytest.mark.parametrize(
    "tokens,q_len,topk",
    [
        (1, 1, 2048),
        (5, 1, 2048),
        (12, 6, 2048),
        (16, 4, 2048),
        (24, 6, 2048),
        (48, 4, 512),
    ],
)
@pytest.mark.parametrize("actual_heads", [8, 64, 96])
def test_sm90_gpu_bf16_sparse_decode_parity_and_cudagraph(
    tokens: int, q_len: int, topk: int, actual_heads: int
) -> None:
    torch.manual_seed(123)
    kv_slots = 4096
    kv = torch.randn((kv_slots, 576), device="cuda", dtype=torch.bfloat16)
    q = torch.randn((tokens, actual_heads, 576), device="cuda", dtype=torch.bfloat16)
    slots = torch.full((tokens, topk), -1, device="cuda", dtype=torch.int32)
    lengths = torch.full((tokens,), min(topk, 300), device="cuda", dtype=torch.int32)
    for row in range(tokens):
        if row == tokens - 1 and tokens > 1:
            lengths[row] = 0
            slots[row, :8] = torch.arange(8, device="cuda", dtype=torch.int32)
        elif row == 0:
            lengths[row] = topk
            slots[row, :] = torch.randperm(kv_slots, device="cuda", dtype=torch.int32)[
                :topk
            ]
            if topk > 20:
                slots[row, 17] = -1  # internal hole
        else:
            cnt = int(lengths[row].item())
            slots[row, :cnt] = torch.randperm(
                kv_slots, device="cuda", dtype=torch.int32
            )[:cnt]
            if cnt > 20:
                slots[row, 17] = -1  # internal hole
            if cnt < topk:
                slots[row, cnt] = 42  # stale valid slot past length

    scale = 576**-0.5
    out, lse = dsa_decode(
        q=q,
        kv_cache=kv,
        sparse_kv_cache=None,
        topk_slots=slots,
        topk_lens=lengths,
        max_seqlen_k=kv_slots,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=scale,
        page_size=64,
        q_len_per_req=q_len,
        return_lse=True,
        solution="flashmla",
        slot_order="selection",
    )
    ref_out, ref_lse = _reference_sparse_attention(q, kv, slots, lengths, scale, 512)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=0.015, rtol=0.015)
    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=2e-3)

    # Also verify prefill fast Triton empty-row masking on GPU.
    pf_out, pf_lse = dsa_prefill(
        q=q,
        kv_cache=kv,
        sparse_kv_cache=None,
        topk_slots=slots,
        topk_lens=lengths,
        max_seqlen_k=kv_slots,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=scale,
        page_size=64,
        return_lse=True,
        solution="flashmla",
        slot_order="selection",
    )
    torch.testing.assert_close(pf_out.float(), ref_out.float(), atol=0.015, rtol=0.015)
    torch.testing.assert_close(pf_lse, ref_lse, atol=2e-3, rtol=2e-3)

    # CUDA Graph capture + replay with all-empty mutation.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_out, g_lse = dsa_decode(
            q=q,
            kv_cache=kv,
            sparse_kv_cache=None,
            topk_slots=slots,
            topk_lens=lengths,
            max_seqlen_k=kv_slots,
            qk_nope_head_dim=128,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            softmax_scale=scale,
            page_size=64,
            q_len_per_req=q_len,
            return_lse=True,
            solution="flashmla",
            slot_order="selection",
        )
    graph.replay()
    torch.testing.assert_close(g_out, out)
    torch.testing.assert_close(g_lse, lse)

    slots.fill_(-1)
    graph.replay()
    assert not g_out.any()
    assert torch.isneginf(g_lse).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for real Triton non-pow2 split-KV verification",
)
@pytest.mark.parametrize("num_splits", [3, 6, 11])
def test_cuda_non_pow2_split_merge_triton_poisoned_guard(num_splits: int) -> None:
    """Launch real _split_mask_sparse_slots_kernel and _merge_sparse_splits_kernel
    on CUDA for non-power-of-two split counts with poisoned trailing memory so
    any missing in_split mask immediately surfaces as NaN/Inf corruption."""
    torch.manual_seed(1600 + num_splits)
    tokens, heads, d_v, topk, kv_len = 5, 16, 512, 2048, 4096
    slots_cpu = torch.full((tokens, topk), -1, dtype=torch.int32)
    slots_cpu[0, :700] = torch.arange(700, dtype=torch.int32)
    slots_cpu[0, 17] = -1
    slots_cpu[0, 700] = 99  # stale past length
    slots_cpu[1, :32] = torch.arange(
        32, dtype=torch.int32
    )  # zero length -> all splits empty
    slots_cpu[2, :8] = torch.tensor(
        [-1, kv_len, kv_len + 3, -1, -1, -1, -1, -1], dtype=torch.int32
    )
    slots_cpu[3, :1300] = torch.arange(1300, dtype=torch.int32) % kv_len
    slots_cpu[4, :] = torch.arange(topk, dtype=torch.int32) % kv_len
    lens_cpu = torch.tensor([700, 0, 8, 1300, topk], dtype=torch.int32)

    sp_slots_g, sp_lens_g, sp_empty_g = dsa_cuda._split_mask_sparse_slots(
        slots_cpu.cuda(), lens_cpu.cuda(), num_splits=num_splits, kv_len=kv_len
    )
    sp_slots_r, sp_lens_r, sp_empty_r = dsa_cuda._split_mask_sparse_slots(
        slots_cpu, lens_cpu, num_splits=num_splits, kv_len=kv_len
    )
    assert torch.equal(sp_slots_g.cpu(), sp_slots_r)
    assert torch.equal(sp_lens_g.cpu(), sp_lens_r)
    assert torch.equal(sp_empty_g.cpu(), sp_empty_r)

    # Place live partial buffers inside oversized allocations whose trailing guard
    # rows (covered by NUM_SPLITS_PAD > NUM_SPLITS) are poisoned with NaN / +1e30 / 0.
    total_rows = tokens * num_splits
    guard_rows = 16
    po_cpu = torch.randn((total_rows, heads, d_v), dtype=torch.bfloat16)
    plse_cpu = torch.randn((total_rows, heads), dtype=torch.float32)
    # Also poison legitimately empty splits (matching FlashMLA's +inf sentinel).
    empty_mask = sp_empty_r != 0
    po_cpu[empty_mask] = float("nan")
    plse_cpu[empty_mask] = float("inf")

    po_backing = torch.full(
        (total_rows + guard_rows, heads, d_v),
        float("nan"),
        dtype=torch.bfloat16,
        device="cuda",
    )
    plse_backing = torch.full(
        (total_rows + guard_rows, heads),
        1e30,
        dtype=torch.float32,
        device="cuda",
    )
    se_backing = torch.zeros(
        (total_rows + guard_rows,), dtype=torch.uint8, device="cuda"
    )
    po_backing[:total_rows].copy_(po_cpu.cuda())
    plse_backing[:total_rows].copy_(plse_cpu.cuda())
    se_backing[:total_rows].copy_(sp_empty_g)

    out_g, lse_g = dsa_cuda._merge_sparse_splits(
        po_backing[:total_rows],
        plse_backing[:total_rows],
        se_backing[:total_rows],
        tokens=tokens,
        actual_heads=heads,
        num_splits=num_splits,
        out=None,
        return_lse=True,
    )
    out_r, lse_r = dsa_cuda._merge_sparse_splits(
        po_cpu,
        plse_cpu,
        sp_empty_r,
        tokens=tokens,
        actual_heads=heads,
        num_splits=num_splits,
        out=None,
        return_lse=True,
    )
    assert not torch.isnan(out_g).any()
    assert not torch.isnan(lse_g).any()
    torch.testing.assert_close(out_g.cpu().float(), out_r.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_g.cpu(), lse_r, atol=1e-4, rtol=1e-4)
    # Empty rows (token 1 and 2) must be exact 0 and -inf.
    assert not out_g[1].any() and not out_g[2].any()
    assert torch.isneginf(lse_g[1]).all() and torch.isneginf(lse_g[2]).all()

    out_plain = dsa_cuda._merge_sparse_splits(
        po_backing[:total_rows],
        plse_backing[:total_rows],
        se_backing[:total_rows],
        tokens=tokens,
        actual_heads=heads,
        num_splits=num_splits,
        out=None,
        return_lse=False,
    )
    torch.testing.assert_close(out_plain.cpu(), out_g.cpu())


def test_dynamic_head_multiple_3d_fp8_slots_and_non_pow2_dv_block() -> None:
    """Verify dynamic platform head multiple, 3D FP8 topk_slots, and pow2 block_d."""
    saved = Platform._instance
    try:
        Platform.override(_H20_PLATFORM)
        assert dsa_cuda._flashmla_sparse_prefill_head_multiple() == 64
        Platform.override(_B200_PLATFORM)
        assert dsa_cuda._flashmla_sparse_prefill_head_multiple() == 128
    finally:
        Platform._instance = saved

    # _merge_sparse_splits rounds non-power-of-two d_v (e.g. 96) to pow2 BLOCK_D=128.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    merge_calls: list[dict] = []

    class _Recorder:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                merge_calls.append({"grid": grid, "kwargs": kwargs})

            return _launch

    po = torch.zeros((4, 8, 96), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    plse = torch.zeros((4, 8), dtype=torch.float32).as_subclass(_FakeCudaTensor)
    se = torch.zeros((4,), dtype=torch.uint8).as_subclass(_FakeCudaTensor)
    with mock.patch.object(dsa_cuda, "_merge_sparse_splits_kernel", _Recorder()):
        dsa_cuda._merge_sparse_splits(
            po,
            plse,
            se,
            tokens=2,
            actual_heads=8,
            num_splits=2,
            out=None,
            return_lse=True,
        )
    assert len(merge_calls) == 1
    assert merge_calls[0]["kwargs"]["BLOCK_D"] == 128

    # FP8 flashmla_dsa_decode accepts 3D [B, q_len, topk] topk_slots cleanly.
    if hasattr(dsa_cuda, "flashmla_dsa_decode"):
        q_4d = torch.zeros((2, 3, 64, 576), dtype=torch.bfloat16)
        sparse_kv = torch.zeros((128, 656), dtype=torch.uint8)
        slots_3d = torch.full((2, 3, 512), 1, dtype=torch.int32)
        seen_shapes: list[tuple[int, ...]] = []

        def fake_flash_mla_with_kvcache(**kw):
            seen_shapes.append(tuple(kw["indices"].shape))
            return (
                torch.zeros((2, 3, 64, 512), dtype=torch.bfloat16),
                torch.zeros((2, 64, 3), dtype=torch.float32),
            )

        with (
            mock.patch.object(
                dsa_cuda, "_get_decode_sched_meta", return_value=object()
            ),
            mock.patch.object(
                dsa_cuda,
                "flash_mla_with_kvcache",
                side_effect=fake_flash_mla_with_kvcache,
            ),
        ):
            out = dsa_cuda.flashmla_dsa_decode(
                q=q_4d,
                kv_cache=None,
                sparse_kv_cache=sparse_kv,
                topk_slots=slots_3d,
                topk_lens=None,
                max_seqlen_k=128,
                qk_nope_head_dim=128,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                softmax_scale=1.0,
                page_size=64,
                q_len_per_req=3,
                kv_seq_lens=None,
                logit_cap=0.0,
                k_scale=1.0,
                return_lse=False,
                out=None,
                enable_pdl=False,
            )
        assert tuple(out.shape) == (6, 64, 512)
        assert seen_shapes == [(2, 3, 512)]


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required for Triton no-recompile guard",
)
def test_sparse_helper_triton_kernels_do_not_recompile_across_runtime_shapes() -> None:
    """Varying tokens, kv_len, and batch-derived num_splits trigger zero recompiles."""
    device = torch.device("cuda")
    topk, heads, d_v = 2048, 64, 512

    def _run_once(tokens: int, kv_len: int, num_splits: int) -> None:
        slots = torch.randint(
            -1, kv_len + 2, (tokens, topk), dtype=torch.int32, device=device
        )
        lens = torch.full((tokens,), min(topk, 1024), dtype=torch.int32, device=device)
        masked, empty, _ = dsa_cuda._mask_sparse_slots_with_empty(
            slots, lens, kv_len=kv_len
        )
        res = torch.zeros((tokens, heads, d_v), dtype=torch.bfloat16, device=device)
        lse = torch.zeros((tokens, heads), dtype=torch.float32, device=device)
        dsa_cuda._finish_sparse_attention(res, lse, masked, None, True, empty=empty)
        _, _, split_empty = dsa_cuda._split_mask_sparse_slots(
            slots, lens, num_splits=num_splits, kv_len=kv_len
        )
        po = torch.zeros(
            (tokens * num_splits, heads, d_v), dtype=torch.bfloat16, device=device
        )
        plse = torch.zeros(
            (tokens * num_splits, heads), dtype=torch.float32, device=device
        )
        dsa_cuda._merge_sparse_splits(
            po,
            plse,
            split_empty,
            tokens=tokens,
            actual_heads=heads,
            num_splits=num_splits,
            out=None,
            return_lse=True,
        )

    # Warm once before asserting zero recompilations across num_splits in 2..16
    # and div16 / non-div16 / 1 runtime counts.
    _run_once(tokens=4, kv_len=4096, num_splits=2)
    with assert_no_triton_compile(
        dsa_cuda._mask_sparse_slots_and_empty_kernel,
        dsa_cuda._mask_empty_sparse_rows_kernel,
        dsa_cuda._split_mask_sparse_slots_kernel,
        dsa_cuda._merge_sparse_splits_kernel,
    ):
        for tokens, kv_len, num_splits in (
            (1, 1, 2),
            (3, 64, 3),
            (5, 1025, 4),
            (7, 4097, 6),
            (12, 8192, 8),
            (16, 16385, 11),
            (24, 65537, 16),
        ):
            _run_once(tokens=tokens, kv_len=kv_len, num_splits=num_splits)
