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

"""SM90 lossless BF16 FlashMLA/Triton sparse decode and fast empty-row masking."""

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


def test_prefer_triton_bf16_sparse_decode_crossover() -> None:
    prev = Platform.get()
    Platform.override(_H20_PLATFORM)
    try:
        # Zero tokens, zero heads, or tiny topk never select Triton split-KV.
        assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=0, actual_heads=64, topk=2048
        )
        assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=4, actual_heads=0, topk=2048
        )
        assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=4, actual_heads=64, topk=32
        )

        # H20-3e (78 SMs), 64 heads (4 Triton 16-head blocks/token):
        # tokens * 4 <= 78 <=> tokens <= 19 routes to Triton FP32 split-KV;
        # tokens >= 20 routes to single-pass SM90 FlashMLA.
        for tokens in (1, 6, 12, 18, 19):
            assert dsa_cuda._prefer_triton_bf16_sparse_decode(
                tokens=tokens, actual_heads=64, topk=2048
            )
        for tokens in (20, 24, 36, 48, 96):
            assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
                tokens=tokens, actual_heads=64, topk=2048
            )

        # 128 heads (8 blocks/token): tokens <= 9 -> Triton, tokens >= 10 -> FlashMLA.
        assert dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=9, actual_heads=128, topk=2048
        )
        assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=10, actual_heads=128, topk=2048
        )

        # 8 heads (1 block/token): tokens <= 78 -> Triton, tokens >= 79 -> FlashMLA.
        assert dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=78, actual_heads=8, topk=512
        )
        assert not dsa_cuda._prefer_triton_bf16_sparse_decode(
            tokens=79, actual_heads=8, topk=512
        )

        if dsa_cuda._HAS_FLASH_MLA:
            from tokenspeed_kernel.ops.attention.dsa import triton as dsa_triton

            triton_calls: list[dict] = []
            mock_fwd, flash_calls = _make_mock_flash_mla_sparse_fwd(poison_empty=True)
            kv = torch.randn((128, 576), dtype=torch.bfloat16)
            sentinel = torch.zeros((19, 64, 512), dtype=torch.bfloat16)

            def _fake_triton(**kw):
                triton_calls.append(kw)
                return sentinel

            with (
                mock.patch.object(
                    dsa_triton, "triton_dsa_decode", side_effect=_fake_triton
                ),
                mock.patch.object(
                    dsa_cuda, "flash_mla_sparse_fwd", side_effect=mock_fwd
                ),
            ):
                # T=19 (<= 19) delegates to triton_dsa_decode with flattened 2D slots/1D lens.
                res_small = dsa_cuda.flashmla_dsa_decode_bf16(
                    q=torch.randn((19, 1, 64, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    sparse_kv_cache=None,
                    topk_slots=torch.full((19, 1, 512), 1, dtype=torch.int32),
                    topk_lens=torch.full((19, 1), 16, dtype=torch.int32),
                    max_seqlen_k=128,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    softmax_scale=576**-0.5,
                    page_size=64,
                    q_len_per_req=1,
                    kv_seq_lens=None,
                    logit_cap=0.0,
                    k_scale=1.0,
                    return_lse=False,
                    out=None,
                    enable_pdl=False,
                )
                assert res_small is sentinel
                assert len(triton_calls) == 1 and flash_calls == []
                assert triton_calls[0]["topk_slots"].shape == (19, 512)
                assert triton_calls[0]["topk_lens"].shape == (19,)

                # T=20 (>= 20) runs single-pass flash_mla_sparse_fwd (s_q=20, topk=512).
                triton_calls.clear()
                res_large = dsa_cuda.flashmla_dsa_decode_bf16(
                    q=torch.randn((20, 64, 576), dtype=torch.bfloat16),
                    kv_cache=kv,
                    sparse_kv_cache=None,
                    topk_slots=torch.full((20, 512), 1, dtype=torch.int32),
                    topk_lens=torch.full((20,), 16, dtype=torch.int32),
                    max_seqlen_k=128,
                    qk_nope_head_dim=128,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    softmax_scale=576**-0.5,
                    page_size=64,
                    q_len_per_req=1,
                    kv_seq_lens=None,
                    logit_cap=0.0,
                    k_scale=1.0,
                    return_lse=False,
                    out=None,
                    enable_pdl=False,
                )
                assert res_large.shape == (20, 64, 512)
                assert triton_calls == []
                assert len(flash_calls) == 1
                assert flash_calls[0]["s_q"] == 20 and flash_calls[0]["topk"] == 512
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

        # Single-pass FlashMLA runs exact FP32 accumulation to the final BF16
        # store across small (8), exact (64), and multi-block (96) head counts.
        for tokens, actual_heads, topk in (
            (5, 8, 512),
            (12, 64, 2048),
            (24, 64, 2048),
            (4, 96, 512),
            (40, 64, 512),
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
            # Row 3: exact boundary length > 128.
            span = min(topk, 260)
            slots[3, :span] = torch.arange(span, dtype=torch.int32) % kv_slots
            if tokens > 4:
                slots[4, :3] = torch.tensor([5, 6, 7], dtype=torch.int32)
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
                op_label="BF16 sparse decode",
            )
            assert len(calls) == 1
            assert calls[0]["s_q"] == tokens
            assert calls[0]["topk"] == topk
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
                op_label="BF16 sparse decode",
            )
            assert out_plain is prealloc
            torch.testing.assert_close(out_plain, out)

        # 4D query + 4D out + topk_lens=None.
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

        # Clamped topk_length handling (negative and > topk lengths).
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

        # Non-contiguous 3D out slice preserves identity and leaves interleaved lanes untouched.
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
            op_label="BF16 sparse decode",
        )
        assert calls == []
        assert empty_out.shape == (0, 64, 512) and empty_lse.shape == (0, 64)
    finally:
        dsa_cuda.flash_mla_sparse_fwd = prev_sparse_fwd
        Platform.override(prev_platform)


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
        (36, 6, 2048),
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
    not (
        torch.cuda.is_available()
        and current_platform().is_nvidia
        and current_platform().is_hopper
        and dsa_cuda._HAS_FLASH_MLA
    ),
    reason="SM90 Hopper GPU with flash_mla required for BF16 cancellation regression",
)
@pytest.mark.parametrize("tokens", [6, 12, 19, 20, 24, 36, 48])
def test_sm90_gpu_bf16_sparse_decode_preserves_fp32_cancellation(tokens: int) -> None:
    """Both small-wave Triton FP32 split-KV and large-wave single-pass FlashMLA
    keep FP32 accumulation until the final BF16 store (no BF16 partial rounding)."""
    num_heads = 64
    topk = 2048
    page_size = 64
    d_qk = 576
    q = torch.zeros((tokens, num_heads, d_qk), device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(
        (topk // page_size, page_size, 1, d_qk), device="cuda", dtype=torch.bfloat16
    )
    kv_flat = kv.view(topk, d_qk)
    kv_flat[:512, 0] = 1.0
    kv_flat[512:1024, 0] = 1.0 + 2.0**-7
    kv_flat[1024:, 0] = -1.0
    slots = (
        torch.arange(topk, device="cuda", dtype=torch.int32)
        .unsqueeze(0)
        .expand(tokens, topk)
        .contiguous()
    )
    lengths = torch.full((tokens,), topk, device="cuda", dtype=torch.int32)

    out = dsa_decode(
        q=q,
        kv_cache=kv,
        sparse_kv_cache=None,
        topk_slots=slots,
        topk_lens=lengths,
        max_seqlen_k=topk,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        softmax_scale=192**-0.5,
        page_size=page_size,
        q_len_per_req=1,
        return_lse=False,
        solution="flashmla",
        slot_order="selection",
    )
    expected = torch.full(
        (tokens, num_heads), 0.001953125, device="cuda", dtype=torch.bfloat16
    )
    assert torch.equal(out[..., 0], expected)


def test_dynamic_head_multiple_and_3d_fp8_slots() -> None:
    """Verify dynamic platform head multiple and 3D FP8 topk_slots handling."""
    saved = Platform._instance
    try:
        Platform.override(_H20_PLATFORM)
        assert dsa_cuda._flashmla_sparse_prefill_head_multiple() == 64
        Platform.override(_B200_PLATFORM)
        assert dsa_cuda._flashmla_sparse_prefill_head_multiple() == 128
    finally:
        Platform.override(saved)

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
    """Varying tokens and kv_len trigger zero recompiles in empty-row masking helpers."""
    device = torch.device("cuda")
    topk, heads, d_v = 2048, 64, 512

    def _run_once(tokens: int, kv_len: int) -> None:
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

    _run_once(tokens=4, kv_len=4096)
    with assert_no_triton_compile(
        dsa_cuda._mask_sparse_slots_and_empty_kernel,
        dsa_cuda._mask_empty_sparse_rows_kernel,
    ):
        for tokens, kv_len in (
            (1, 1),
            (3, 64),
            (5, 1025),
            (7, 4097),
            (12, 8192),
            (16, 16385),
            (24, 65537),
        ):
            _run_once(tokens=tokens, kv_len=kv_len)
