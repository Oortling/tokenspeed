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

"""Length-aware (ragged) DSA decode indexer top-k via the CUDA persistent kernel.

Selects the per-row top-k over a dense indexer-logits matrix with the native CUDA
persistent-radix ``persistent_topk`` kernel: each row's valid context length is
read from ``lengths`` so padded columns beyond a request's context are never
scanned, and tie handling is delegated to the kernel. This is the ragged path
behind the DSA decode top-k selection, so callers pre-mask nothing. On devices
with cluster-launch support, long-row kernels use CUDA programmatic dependent
launch: their shared-memory setup can overlap the preceding grid's tail while
an in-kernel dependency wait keeps score reads ordered. Rows through 128K use a
single-load, register-resident cluster-8 specialization, 128K--256K rows use a
cluster-16 streaming specialization when the device supports it, and longer
rows retain the portable cluster-8 path. Devices without cluster-launch support
fall back to the original single-CTA streaming kernel. CUDA Graphs may capture
a static maximum width because each replay still dispatches from runtime
lengths.
"""

from __future__ import annotations

import math

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsa._triton.candidate_exchange import (
    rank_major_scores,
    select_through_threshold,
)
from tokenspeed_kernel.ops.attention.dsv4.cuda import (
    has_persistent_topk,
    persistent_topk,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

__all__ = [
    "has_ragged_decode_topk",
    "ragged_decode_topk",
]

platform = current_platform()

# FlashMLA's DSA kernels register only where the package is present.
_HAS_FLASH_MLA = (
    platform.is_nvidia and platform.is_hopper_plus and has_optional_package("flash_mla")
)

if platform.is_hopper_plus:
    from tokenspeed_kernel.ops.attention.mla.cuda import (
        flash_mla_sparse_fwd,
        flash_mla_with_kvcache,
        get_mla_metadata,
    )

_decode_sched_meta_cache: dict[tuple, object] = {}


def _flashmla_sparse_prefill_head_multiple() -> int:
    cur = current_platform()
    return 128 if cur.is_nvidia and cur.is_blackwell_plus else 64


def _flashmla_sparse_prefill_padded_heads(num_heads: int) -> int:
    head_multiple = _flashmla_sparse_prefill_head_multiple()
    return ((int(num_heads) + head_multiple - 1) // head_multiple) * head_multiple


def _flashmla_sparse_decode_padded_heads(num_heads: int) -> int:
    num_heads = int(num_heads)
    if num_heads <= 64:
        return 64
    if num_heads <= 128:
        return 128
    return num_heads


def _pad_prefill_query(q: torch.Tensor) -> tuple[torch.Tensor, int]:
    q = q.reshape(-1, q.shape[-2], q.shape[-1]).contiguous()
    actual_heads = q.shape[1]
    padded_heads = _flashmla_sparse_prefill_padded_heads(actual_heads)
    if padded_heads == actual_heads:
        return q, actual_heads
    # Call-local storage lets the allocator track stream ordering and graph
    # pool lifetime without retaining every prefill length in a global cache.
    q_padded = q.new_empty((q.shape[0], padded_heads, q.shape[2]))
    q_padded[:, :actual_heads, :].copy_(q)
    q_padded[:, actual_heads:, :].zero_()
    return q_padded, actual_heads


def _pad_decode_query(q: torch.Tensor, q_len_per_req: int) -> tuple[torch.Tensor, int]:
    if q.dim() == 3:
        q = q.reshape(-1, int(q_len_per_req), q.shape[1], q.shape[2])
    elif q.dim() != 4:
        raise ValueError(
            "FlashMLA sparse decode q must be [tokens, heads, dim] or "
            f"[batch, q_len, heads, dim], got {tuple(q.shape)}"
        )
    q = q.contiguous()
    actual_heads = q.shape[2]
    padded_heads = _flashmla_sparse_decode_padded_heads(actual_heads)
    if padded_heads == actual_heads:
        return q, actual_heads
    # Each capture owns its storage; eager calls cannot overwrite graph buffers.
    q_padded = q.new_empty((q.shape[0], q.shape[1], padded_heads, q.shape[3]))
    q_padded[:, :, :actual_heads, :].copy_(q)
    q_padded[:, :, actual_heads:, :].zero_()
    return q_padded, actual_heads


def _flatten_regular_kv_cache(kv_cache: torch.Tensor, page_size: int) -> torch.Tensor:
    if kv_cache.dim() == 2:
        return kv_cache.unsqueeze(1)
    if kv_cache.dim() == 3:
        if kv_cache.shape[1] == 1:
            return kv_cache
        return kv_cache.reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])
    if kv_cache.dim() == 4:
        if kv_cache.shape[1] != int(page_size):
            raise ValueError(
                f"paged kv_cache page size mismatch: got {kv_cache.shape[1]}, "
                f"expected {page_size}"
            )
        return kv_cache.reshape(-1, kv_cache.shape[-2], kv_cache.shape[-1])
    raise ValueError(f"unsupported kv_cache shape {tuple(kv_cache.shape)}")


def _can_use_flashmla_bf16_decode(
    q: torch.Tensor, kv_cache: torch.Tensor, page_size: int
) -> bool:
    """O(1) zero-copy layout, alignment, and head-count guard for SM90
    ``flash_mla_sparse_fwd`` BF16 decode.

    Layouts not accepted zero-copy by SM90 FlashMLA (non-BF16 KV, strided 4D
    paged KV from padded arenas, ``[pages, 1, page_size, d]``, 3D
    ``[pages, page_size, d]``, non-unit channel stride, <16B alignment, or
    ``heads == 0`` / ``heads > 128``) fall back to ``triton_dsa_decode``
    without allocating a full-pool copy.
    """
    if kv_cache.dtype != torch.bfloat16:
        return False
    actual_heads = q.shape[-2]
    if actual_heads <= 0 or actual_heads > 128:
        return False
    if kv_cache.ndim not in (2, 3, 4):
        return False
    if kv_cache.stride(-1) != 1 or (kv_cache.data_ptr() % 16) != 0:
        return False
    d_qk = kv_cache.shape[-1]
    if kv_cache.ndim == 2:
        return kv_cache.shape[0] <= 1 or (kv_cache.stride(0) % 8 == 0)
    if kv_cache.ndim == 3:
        return kv_cache.shape[1] == 1 and (
            kv_cache.shape[0] <= 1 or kv_cache.stride(0) % 8 == 0
        )
    # 4D paged layout must flatten to [pages * page_size, 1, d_qk] zero-copy.
    ps = int(page_size)
    return (
        kv_cache.shape[1] == ps
        and kv_cache.shape[2] == 1
        and kv_cache.stride(1) == d_qk
        and (d_qk % 8 == 0)
        and (kv_cache.shape[0] <= 1 or kv_cache.stride(0) == ps * kv_cache.stride(1))
    )


def _paged_sparse_kv_cache(
    sparse_kv_cache: torch.Tensor, page_size: int
) -> torch.Tensor:
    if sparse_kv_cache.dim() == 2:
        return sparse_kv_cache.view(-1, int(page_size), 1, sparse_kv_cache.shape[-1])
    if sparse_kv_cache.dim() == 4:
        return sparse_kv_cache
    raise ValueError(
        f"unsupported sparse_kv_cache shape {tuple(sparse_kv_cache.shape)}"
    )


def _get_decode_sched_meta(
    *,
    q: torch.Tensor,
    num_reqs: int,
    q_len_per_req: int,
    actual_heads: int,
    topk: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
) -> object:
    key = (
        q.device,
        q.dtype,
        int(num_reqs),
        int(q_len_per_req),
        int(actual_heads),
        int(topk),
        int(kv_lora_rank),
        int(qk_rope_head_dim),
    )
    meta = _decode_sched_meta_cache.get(key)
    if meta is None:
        meta = get_mla_metadata()[0]
        _decode_sched_meta_cache[key] = meta
    return meta


def has_ragged_decode_topk() -> bool:
    """Whether the length-aware CUDA persistent-radix top-k path is importable."""
    return has_persistent_topk()


def ragged_decode_topk(
    logits: torch.Tensor,
    out: torch.Tensor,
    topk: int,
    *,
    lengths: torch.Tensor,
    max_seq_len: int | None = None,
    q_len_per_req: int,
    enable_pdl: bool,
) -> None:
    """Select per-row top-``topk`` local offsets over ragged (length-aware) logits.

    Args:
        logits: Indexer logits ``[num_rows, num_cols]``; padded columns beyond
            each row's valid length are skipped in-kernel (no pre-masking).
        out: int32 output buffer ``[num_rows, topk]`` written in place with the
            selected column indices.
        topk: Number of candidates to select per row.
        lengths: Per-row valid context length, cast to int32 and flattened.
        max_seq_len: Max scanned columns; defaults to ``logits.shape[1]``.
        q_len_per_req: Query rows per request (speculative decode); 1 for decode.
        enable_pdl: Enable programmatic CUDA launch dependencies.

    Raises:
        RuntimeError: if the CUDA persistent kernel is unavailable.
    """
    if not has_ragged_decode_topk():
        raise RuntimeError("length-aware DSA decode top-k is unavailable.")
    persistent_topk(
        logits.contiguous(),
        lengths.to(torch.int32).contiguous().reshape(-1),
        out,
        int(topk),
        int(logits.shape[1] if max_seq_len is None else max_seq_len),
        int(q_len_per_req),
        enable_pdl=enable_pdl,
    )


if has_persistent_topk():

    @register_kernel(
        "attention",
        "dsa_merge_candidates",
        name="cuda_dsa_merge_candidates",
        solution="cuda",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset(
            {format_signature(records=dense_tensor_format(torch.int32))}
        ),
        traits={"topk": frozenset({512, 1024, 2048})},
        priority=Priority.PERFORMANT,
    )
    def cuda_dsa_merge_candidates(
        records: torch.Tensor, *, topk: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``dsa_merge_candidates`` with the persistent-radix top-k. Its
        atomics pick among tied scores in arrival order, so only its k-th
        score is used: the selection is redone from it deterministically,
        as every KVP rank must select the same candidates."""
        scores = rank_major_scores(records)
        rows, columns = scores.shape
        order = torch.empty((rows, topk), device=scores.device, dtype=torch.int32)
        if rows:
            persistent_topk(
                scores,
                torch.full((rows,), columns, device=scores.device, dtype=torch.int32),
                order,
                topk,
                columns,
                1,
                enable_pdl=pdl_enabled(),
            )
        return select_through_threshold(records, scores, order, topk=topk)


@triton.jit(do_not_specialize=["kv_len", "topk"])
def _mask_sparse_slots_and_empty_kernel(
    slots_in_ptr,
    lengths_ptr,
    slots_out_ptr,
    clamped_lengths_out_ptr,
    empty_out_ptr,
    kv_len,
    topk,
    HAS_LENGTHS: tl.constexpr,
    HAS_KV_LEN: tl.constexpr,
    WRITE_SLOTS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if HAS_LENGTHS:
        vlen = tl.load(lengths_ptr + row).to(tl.int32)
        vlen = tl.minimum(tl.maximum(vlen, 0), topk)
        tl.store(clamped_lengths_out_ptr + row, vlen)
    else:
        vlen = topk
    row_off = row * topk
    in_base = slots_in_ptr + row_off
    out_base = slots_out_ptr + row_off
    valid_count = tl.zeros((), dtype=tl.int32)
    for start in range(0, topk, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        in_range = cols < topk
        vals = tl.load(in_base + cols, mask=in_range, other=-1)
        keep = in_range & (cols < vlen)
        if WRITE_SLOTS:
            masked = tl.where(keep, vals, -1)
            tl.store(out_base + cols, masked, mask=in_range)
        valid = keep & (vals >= 0)
        if HAS_KV_LEN:
            valid = valid & (vals < kv_len)
        valid_count += tl.sum(valid.to(tl.int32), axis=0)
    tl.store(empty_out_ptr + row, (valid_count == 0).to(tl.uint8))


@triton.jit(
    do_not_specialize=[
        "stride_r_row",
        "stride_r_head",
        "stride_l_row",
        "stride_l_head",
        "actual_heads",
        "d_v",
    ]
)
def _mask_empty_sparse_rows_kernel(
    result_ptr,
    lse_ptr,
    empty_ptr,
    stride_r_row,
    stride_r_head,
    stride_l_row,
    stride_l_head,
    actual_heads,
    d_v,
    RETURN_LSE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_empty = tl.load(empty_ptr + row)
    if is_empty != 0:
        zero = tl.zeros((BLOCK_D,), dtype=result_ptr.dtype.element_ty)
        r_base = result_ptr + row * stride_r_row
        l_base = lse_ptr + row * stride_l_row
        for h in range(0, actual_heads):
            h64 = tl.zeros((), dtype=tl.int64) + h
            h_r_base = r_base + h64 * stride_r_head
            for d0 in range(0, d_v, BLOCK_D):
                offs = d0 + tl.arange(0, BLOCK_D)
                tl.store(h_r_base + offs, zero, mask=offs < d_v)
            if RETURN_LSE:
                tl.store(
                    l_base + h64 * stride_l_head,
                    tl.full((), -float("inf"), tl.float32),
                )


def _prefer_triton_bf16_sparse_decode(
    *,
    tokens: int,
    actual_heads: int,
    topk: int,
) -> bool:
    """Whether ``triton_dsa_decode`` beats single-pass SM90 ``flash_mla_sparse_fwd``.

    Single-pass ``flash_mla_sparse_fwd`` keeps FP32 accumulation until the final
    BF16 store, but has no internal split-KV and launches only
    ``tokens * ceil(actual_heads / 64)`` CTAs. When the grid is small enough
    that ``triton_dsa_decode`` splits the KV dimension across at least two
    FP32-partial programs per (token, 16-head block)
    (``tokens * ceil(actual_heads / 16) <= sm_count`` and ``topk >= 64``, e.g.
    ``tokens <= 19`` for 64 heads or ``tokens <= 9`` for 128 heads on 78-SM
    H20), Triton fills the SMs faster while preserving FP32 accumulation across
    all splits; larger grids run single-pass ``flash_mla_sparse_fwd``.
    """
    if tokens <= 0 or actual_heads <= 0 or topk < 64:
        return False
    triton_head_blocks = (actual_heads + 15) // 16
    sm_count = max(int(current_platform().sm_count), 1)
    return tokens * triton_head_blocks <= sm_count


def _mask_sparse_slots_with_empty(
    slots: torch.Tensor,
    lengths: torch.Tensor | None,
    *,
    kv_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Mask slots past ``lengths`` and compute a per-row empty-candidate flag.

    Returns ``(masked_slots, empty_u8, clamped_lengths)`` in a single CUDA
    kernel launch (or PyTorch fallback on CPU), avoiding PyTorch's int64
    ``arange`` comparison and separate ``.any(dim=-1)`` reduction.
    """
    if slots.dtype != torch.int32 or not slots.is_contiguous():
        slots = slots.to(torch.int32).contiguous()
    tokens, topk = slots.shape
    lengths_i32 = (
        None if lengths is None else lengths.reshape(-1).to(torch.int32).contiguous()
    )
    if tokens == 0:
        empty = torch.empty((0,), device=slots.device, dtype=torch.uint8)
        clamped = (
            None
            if lengths_i32 is None
            else torch.empty((0,), device=slots.device, dtype=torch.int32)
        )
        return slots, empty, clamped

    if slots.is_cuda:
        has_lengths = lengths_i32 is not None
        slots_out = torch.empty_like(slots) if has_lengths else slots
        clamped_out = (
            torch.empty((tokens,), device=slots.device, dtype=torch.int32)
            if has_lengths
            else slots
        )
        empty = torch.empty((tokens,), device=slots.device, dtype=torch.uint8)
        _mask_sparse_slots_and_empty_kernel[(tokens,)](
            slots,
            lengths_i32 if has_lengths else slots,
            slots_out,
            clamped_out,
            empty,
            0 if kv_len is None else int(kv_len),
            topk,
            HAS_LENGTHS=has_lengths,
            HAS_KV_LEN=kv_len is not None,
            WRITE_SLOTS=has_lengths,
            BLOCK_K=512,
        )
        return slots_out, empty, clamped_out if has_lengths else None

    clamped = None if lengths_i32 is None else lengths_i32.clamp(0, topk).contiguous()
    if clamped is None:
        masked = slots
    else:
        columns = torch.arange(topk, device=slots.device, dtype=torch.int32)
        masked = slots.masked_fill(columns >= clamped.reshape(-1, 1), -1)
    valid = masked >= 0 if kv_len is None else (masked >= 0) & (masked < int(kv_len))
    empty = (~valid.any(dim=-1)).to(torch.uint8)
    return masked, empty, clamped


def _mask_sparse_slots(
    slots: torch.Tensor, lengths: torch.Tensor | None
) -> torch.Tensor:
    masked, _, _ = _mask_sparse_slots_with_empty(slots, lengths)
    return masked


def _finish_sparse_attention(
    result: torch.Tensor,
    lse: torch.Tensor,
    slots: torch.Tensor,
    out: torch.Tensor | None,
    return_lse: bool,
    *,
    empty: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # Empty ranks contribute the identity element to the shared DCP reduction.
    tokens = result.shape[0]
    if tokens > 0:
        if empty is None:
            empty_u8 = (~(slots >= 0).any(dim=-1)).to(torch.uint8)
        else:
            empty_u8 = empty
        if result.is_cuda and result.stride(-1) == 1:
            _mask_empty_sparse_rows_kernel[(tokens,)](
                result,
                lse,
                empty_u8,
                result.stride(0),
                result.stride(1),
                lse.stride(0) if return_lse else 0,
                lse.stride(1) if return_lse else 0,
                result.shape[1],
                result.shape[2],
                RETURN_LSE=return_lse,
                BLOCK_D=128,
                num_warps=4,
            )
            if return_lse:
                lse = lse.contiguous()
        else:
            empty_bool = empty_u8.bool()
            result.masked_fill_(empty_bool[:, None, None], 0)
            if return_lse:
                lse = lse.contiguous().masked_fill(empty_bool[:, None], -float("inf"))
    elif return_lse:
        lse = lse.contiguous()
    if out is not None:
        out.copy_(result.reshape(out.shape))
        result = out
    return (result, lse) if return_lse else result


def _run_flashmla_sparse_bf16(
    *,
    q: torch.Tensor,
    kv_cache: torch.Tensor | None,
    topk_slots: torch.Tensor,
    topk_lens: torch.Tensor | None,
    kv_lora_rank: int,
    softmax_scale: float,
    page_size: int,
    logit_cap: float,
    k_scale: float,
    return_lse: bool,
    out: torch.Tensor | None,
    op_label: str,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if kv_cache is None:
        raise RuntimeError(f"FlashMLA {op_label} requires kv_cache")
    if logit_cap != 0.0:
        raise RuntimeError(f"FlashMLA {op_label} does not support logit_cap")
    q_kernel, actual_heads = _pad_prefill_query(q)
    tokens = q_kernel.shape[0]
    if tokens == 0:
        result = (
            out
            if out is not None
            else torch.empty(
                (0, actual_heads, int(kv_lora_rank)),
                device=q.device,
                dtype=q.dtype,
            )
        )
        if not return_lse:
            return result
        lse = torch.empty((0, actual_heads), device=q.device, dtype=torch.float32)
        return result, lse

    kv = _flatten_regular_kv_cache(kv_cache, page_size)
    slots_in = topk_slots.reshape(tokens, -1)
    if slots_in.dtype != torch.int32 or not slots_in.is_contiguous():
        slots_in = slots_in.to(torch.int32).contiguous()

    slots, empty, topk_length = _mask_sparse_slots_with_empty(
        slots_in, topk_lens, kv_len=kv.shape[0]
    )
    result, _, lse = flash_mla_sparse_fwd(
        q=q_kernel,
        kv=kv,
        indices=slots.unsqueeze(1),
        sm_scale=float(softmax_scale) * float(k_scale),
        d_v=int(kv_lora_rank),
        topk_length=topk_length,
    )
    result = result[:, :actual_heads, :]
    lse = lse[:, :actual_heads]
    return _finish_sparse_attention(result, lse, slots, out, return_lse, empty=empty)


if _HAS_FLASH_MLA:

    @register_kernel(
        "attention",
        "dsa_decode",
        name="flashmla_dsa_decode",
        solution="flashmla",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
        traits={
            "q_len": frozenset({1, 2, 3, 4, 5, 6}),
            "qk_nope_head_dim": frozenset({128, 192}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "has_kv_cache": frozenset({False, True}),
            "has_sparse_kv_cache": frozenset({True}),
            "topk_layout": frozenset({"global_slots"}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
        priority=Priority.PERFORMANT,
    )
    def flashmla_dsa_decode(
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        sparse_kv_cache: torch.Tensor | None,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor | None,
        max_seqlen_k: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        softmax_scale: float,
        page_size: int,
        q_len_per_req: int,
        kv_seq_lens: torch.Tensor | None,
        logit_cap: float,
        k_scale: float,
        return_lse: bool,
        out: torch.Tensor | None,
        enable_pdl: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del kv_seq_lens
        if sparse_kv_cache is None:
            raise RuntimeError("FlashMLA sparse decode requires sparse_kv_cache")
        if logit_cap != 0.0:
            raise RuntimeError("FlashMLA sparse decode does not support logit_cap")
        q_padded, actual_heads = _pad_decode_query(q, q_len_per_req)
        num_reqs = q_padded.shape[0]
        kv_paged = _paged_sparse_kv_cache(sparse_kv_cache, page_size)
        slots_2d = topk_slots.reshape(-1, topk_slots.shape[-1])
        slots, empty, _ = _mask_sparse_slots_with_empty(
            slots_2d,
            topk_lens,
            kv_len=kv_paged.shape[0] * kv_paged.shape[1],
        )
        result, lse = flash_mla_with_kvcache(
            q=q_padded,
            k_cache=kv_paged,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=int(kv_lora_rank),
            tile_scheduler_metadata=_get_decode_sched_meta(
                q=q_padded,
                num_reqs=num_reqs,
                q_len_per_req=q_padded.shape[1],
                actual_heads=actual_heads,
                topk=topk_slots.shape[-1],
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
            ),
            softmax_scale=float(softmax_scale) * float(k_scale),
            is_fp8_kvcache=True,
            indices=slots.view(num_reqs, q_padded.shape[1], -1),
        )
        if result.dim() == 4:
            result = result[:, :, :actual_heads, :].reshape(
                -1, actual_heads, result.shape[-1]
            )
        else:
            result = result[:, :actual_heads, :]
        lse = lse[:, :actual_heads, :].transpose(1, 2).reshape(-1, actual_heads)
        return _finish_sparse_attention(
            result, lse, slots, out, return_lse, empty=empty
        )

    @register_kernel(
        "attention",
        "dsa_decode",
        name="flashmla_dsa_decode_bf16",
        solution="flashmla",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            max_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
        traits={
            "q_len": frozenset({1, 2, 3, 4, 5, 6, 7, 8}),
            "qk_nope_head_dim": frozenset({128, 192}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False}),
            "topk_layout": frozenset({"global_slots"}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
        priority=Priority.PERFORMANT,
    )
    def flashmla_dsa_decode_bf16(
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        sparse_kv_cache: torch.Tensor | None,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor | None,
        max_seqlen_k: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        softmax_scale: float,
        page_size: int,
        q_len_per_req: int,
        kv_seq_lens: torch.Tensor | None,
        logit_cap: float,
        k_scale: float,
        return_lse: bool,
        out: torch.Tensor | None,
        enable_pdl: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del sparse_kv_cache
        if kv_cache is None:
            raise RuntimeError("FlashMLA BF16 sparse decode requires kv_cache")
        if logit_cap != 0.0:
            raise RuntimeError("FlashMLA BF16 sparse decode does not support logit_cap")
        tokens = math.prod(q.shape[:-2])
        actual_heads = q.shape[-2]
        slots_2d = topk_slots.reshape(tokens, topk_slots.shape[-1])
        lens_1d = None if topk_lens is None else topk_lens.reshape(tokens)
        if tokens > 0 and (
            not _can_use_flashmla_bf16_decode(q, kv_cache, page_size)
            or _prefer_triton_bf16_sparse_decode(
                tokens=tokens,
                actual_heads=actual_heads,
                topk=slots_2d.shape[-1],
            )
        ):
            from tokenspeed_kernel.ops.attention.dsa.triton import triton_dsa_decode

            return triton_dsa_decode(
                q=q,
                kv_cache=kv_cache,
                sparse_kv_cache=None,
                topk_slots=slots_2d,
                topk_lens=lens_1d,
                max_seqlen_k=max_seqlen_k,
                qk_nope_head_dim=qk_nope_head_dim,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                softmax_scale=softmax_scale,
                page_size=page_size,
                q_len_per_req=q_len_per_req,
                kv_seq_lens=kv_seq_lens,
                logit_cap=logit_cap,
                k_scale=k_scale,
                return_lse=return_lse,
                out=out,
                enable_pdl=enable_pdl,
            )
        return _run_flashmla_sparse_bf16(
            q=q,
            kv_cache=kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            kv_lora_rank=kv_lora_rank,
            softmax_scale=softmax_scale,
            page_size=page_size,
            logit_cap=logit_cap,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            op_label="BF16 sparse decode",
        )


if _HAS_FLASH_MLA:

    @register_kernel(
        "attention",
        "dsa_prefill",
        name="flashmla_dsa_prefill",
        solution="flashmla",
        capability=CapabilityRequirement(
            min_arch_version=ArchVersion(9, 0),
            vendors=frozenset({"nvidia"}),
        ),
        signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
        traits={
            "q_len": frozenset({1}),
            "qk_nope_head_dim": frozenset({128, 192}),
            "kv_lora_rank": frozenset({512}),
            "qk_rope_head_dim": frozenset({64}),
            "page_size": frozenset({64}),
            "topk": frozenset({512, 1024, 2048}),
            "has_kv_cache": frozenset({True}),
            "has_sparse_kv_cache": frozenset({False, True}),
            "topk_layout": frozenset({"global_slots"}),
            "logit_cap": frozenset({False}),
            "return_lse": frozenset({False, True}),
        },
        priority=Priority.PERFORMANT,
    )
    def flashmla_dsa_prefill(
        q: torch.Tensor,
        kv_cache: torch.Tensor | None,
        sparse_kv_cache: torch.Tensor | None,
        topk_slots: torch.Tensor,
        topk_lens: torch.Tensor | None,
        max_seqlen_k: int,
        qk_nope_head_dim: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        softmax_scale: float,
        page_size: int,
        q_len_per_req: int,
        kv_seq_lens: torch.Tensor | None,
        logit_cap: float,
        k_scale: float,
        return_lse: bool,
        out: torch.Tensor | None,
        enable_pdl: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        del (
            sparse_kv_cache,
            max_seqlen_k,
            qk_nope_head_dim,
            qk_rope_head_dim,
            q_len_per_req,
            kv_seq_lens,
            enable_pdl,
        )
        return _run_flashmla_sparse_bf16(
            q=q,
            kv_cache=kv_cache,
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            kv_lora_rank=kv_lora_rank,
            softmax_scale=softmax_scale,
            page_size=page_size,
            logit_cap=logit_cap,
            k_scale=k_scale,
            return_lse=return_lse,
            out=out,
            op_label="sparse prefill",
        )
