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

"""Inference-only GLM 5 model."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.dsa import (
    dsa_decode_topk,
    dsa_prefill_topk,
    dsa_quantize_index_query_mxfp4,
)
from tokenspeed_kernel.ops.attention.dsa.triton import (
    local_topk_to_global_slots,
    workspace_topk_to_global_slots,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import mla_query_absorb_folds
from tokenspeed_kernel.ops.attention.prologue import mla_prologue_kernel
from tokenspeed_kernel.ops.attention.prologue.checks import check_mla_request
from tokenspeed_kernel.ops.attention.prologue.types import (
    KVCacheFormat,
    LatentKVCache,
)
from tokenspeed_kernel.ops.embedding import FusedMLASetKVBufferArg
from tokenspeed_kernel.ops.embedding.triton import mla_rope_set_kv_buffer_args
from tokenspeed_kernel.ops.metadata import expand_k_row_requests
from tokenspeed_kernel.ops.quantization import quantize_fp8
from tokenspeed_kernel.platform import current_platform
from torch import nn
from transformers import PretrainedConfig

from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.distributed import Mapping
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import (
    all_gather_single,
    token_all_gather_rows,
)
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    current_valid_rows,
    slice_to_real_tokens,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.paged.dsa import HistoryPrefillPlan
from tokenspeed.runtime.layers.attention.configs.dsa import dsa_layer_skips_indexer
from tokenspeed.runtime.layers.attention.dcp.comm import ValueProjection
from tokenspeed.runtime.layers.attention.dcp.indexer import (
    DCPIndexMetadata,
    build_dcp_index_metadata,
    owned_dsa_topk_fits,
    select_dsa_topk,
    select_owned_dsa_topk,
)
from tokenspeed.runtime.layers.attention.dcp.placement import (
    CachePlacement,
    resolve_write_slots,
)
from tokenspeed.runtime.layers.attention.page_table import (
    build_prefill_kv_workspace_slots,
)
from tokenspeed.runtime.layers.layernorm import LayerNorm, RMSNorm
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from tokenspeed.runtime.layers.moe.block import MoEBlock, MoEBlockFusion
from tokenspeed.runtime.layers.moe.expert import MoELayer, moe_expert_weight_dtype
from tokenspeed.runtime.layers.moe.topk import TopK
from tokenspeed.runtime.layers.moe.utils import (
    RoutingMethodType,
    get_all2all_backend,
    get_moe_backend,
    use_deepep_low_latency,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.quantization.utils import (
    block_dequant,
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.layers.utils import get_layer_id
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base.decoder_layer import capture_layer_input
from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3AttentionMLA,
    DeepseekV3DecoderLayer,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3Model,
    DeepseekV3MoE,
    MoEGate,
)
from tokenspeed.runtime.utils import add_prefix, set_weight_attrs
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict

_INDEXER_PREFILL_MAX_LOGITS_MB_ARG = "deepseek_v4_indexer_prefill_max_logits_mb"
logger = logging.getLogger(__name__)
_WARNED_DEEPEP_OPT_OUT: set[str] = set()
# Fewer rows: the all-gather costs more than split scoring saves (TP8 50K, MI350X).
_PREFILL_TOPK_TP_SPLIT_MIN_ROWS = 384
_PREFILL_TOPK_ROW_ALIGN = 16
# Below this many rows every rank merges every KVP prefill row: the row-owner merge's two extra collectives cost more.
_KVP_PREFILL_ROW_OWNER_MIN_ROWS = 1024


def _record_stream_tensors(stream: Any | None, *tensors: Any) -> None:
    """Register cross-stream tensor usage with the device caching allocator."""
    if stream is None:
        return
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor):
            tensor.record_stream(stream)


def _int32_to_device(
    tensors: tuple[torch.Tensor, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Copy 1-D host integer tensors to ``device`` as int32 in one async copy.

    A pageable host-to-device copy blocks the host until the device has
    drained its queue, so the host loses its lead over the device for the
    rest of the forward. The tensors go through one pinned staging buffer
    instead; each device view starts 64-byte aligned.
    """
    align = _PREFILL_TOPK_ROW_ALIGN
    starts = [0]
    for tensor in tensors:
        starts.append(starts[-1] + -(-tensor.numel() // align) * align)
    staging = torch.empty(
        starts[-1], dtype=torch.int32, pin_memory=device.type != "cpu"
    )
    for tensor, start in zip(tensors, starts):
        staging[start : start + tensor.numel()] = tensor
    on_device = staging.to(device, non_blocking=True)
    return tuple(
        on_device[start : start + tensor.numel()]
        for tensor, start in zip(tensors, starts)
    )


def _select_every_candidate(
    row_starts: torch.Tensor, row_ends: torch.Tensor, topk: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-k rows with at most ``topk`` candidates: every one, by position.

    Returns the ``[rows, topk]`` int32 workspace indices, ``-1`` past each
    row's candidates, and the per-row lengths, as the scored selection does.
    """
    lens = (row_ends - row_starts).clamp_min(0)
    offsets = torch.arange(topk, dtype=row_starts.dtype, device=row_starts.device)
    selected = torch.where(
        offsets < lens.unsqueeze(1), offsets + row_starts.unsqueeze(1), -1
    )
    return selected, lens


def _active_query_shard(ctx: ForwardContext):
    """Return ``ctx.query_shard`` when query context parallelism is active (> 1 rank)."""
    shard = getattr(ctx, "query_shard", None)
    return shard if shard is not None and shard.size > 1 else None


def _prefill_query_requests(
    seq_lens: torch.Tensor, row_starts: torch.Tensor
) -> torch.Tensor:
    """The request of every prefill query row, as int32: the request whose
    span of the request-major history holds the row's start."""
    return torch.searchsorted(
        torch.cumsum(seq_lens.to(device=row_starts.device, dtype=torch.int64), 0),
        row_starts.long(),
        right=True,
    ).to(torch.int32)


@dataclass
class GlmDsaIndexerOutput:
    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    # When set, key is pre-norm and the index-K write applies this LayerNorm.
    key_norm: LayerNorm | None = None
    # When set, query holds input rows and ranks project only their top-k share.
    query_proj: Callable[[torch.Tensor], torch.Tensor] | None = None
    # When set, the decode rows' E4M3 query and FP32 weights folding its scales and the score scale.
    quantized_query: tuple[torch.Tensor, torch.Tensor] | None = None
    # mxfp4 index queries the index-K write packed: codes and scale words.
    packed_query: tuple[torch.Tensor, torch.Tensor] | None = None

    def query_rows(self, start: int, end: int) -> torch.Tensor:
        rows = self.query[start:end]
        return rows if self.query_proj is None else self.query_proj(rows)


@dataclass
class GlmDsaPrefillTopK:
    # int32, or int16 holding unsigned 16-bit indices with -1 where empty.
    workspace_indices: torch.Tensor
    topk_lens: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    kv_seq_lens: torch.Tensor
    max_seq_len: int
    kv_workspace_slots: torch.Tensor
    row_starts: torch.Tensor | None = None
    row_ends: torch.Tensor | None = None
    candidate_lens_cpu: torch.Tensor | None = None
    # DCP index metadata for owned-width tiles, reused by later indexer layers.
    dcp_index: DCPIndexMetadata | None = None
    # Each row's request, and the page table and page size kv_workspace_slots
    # was built from, which the slot conversion reads instead.
    row_requests: torch.Tensor | None = None
    slot_page_table: torch.Tensor | None = None
    slot_page_size: int = 0


@dataclass
class GlmDsaDecodeTopK:
    topk_indices: torch.Tensor
    topk_lens: torch.Tensor
    # DCP index metadata and its source, reused by the forward's later indexer layers.
    dcp_index: Any = None
    dcp_source: Any = None
    dcp_q_len: int = 0
    dcp_capturing: bool = False
    # Under a cache placement whose ranks each selected their own share: that
    # placement. ``topk_indices`` then holds this rank's local cache slots,
    # its share first, and ``topk_lens`` their counts.
    owned_placement: Any = None
    # Every rank's decode query rows, uint8 [ranks, rows, bytes], carried by
    # the selecting layer's score gather; only that layer's core reads them.
    gathered_query: torch.Tensor | None = None


@dataclass(frozen=True)
class GlmDsaDecodeWindow:
    start: int
    end: int
    num_tokens: int
    num_reqs: int
    q_len_per_req: int


_glm_dsa_skip_indexer_topk = dsa_layer_skips_indexer


def _glm_dsa_rope_scaling(
    rope_scaling: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not rope_scaling or "factor" not in rope_scaling:
        return None

    rope_scaling = dict(rope_scaling)
    rope_scaling["rope_type"] = "deepseek_yarn"
    return rope_scaling


class GlmDsaIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        hidden_size: int,
        q_lora_rank: int,
        qk_rope_head_dim: int,
        rope_theta: float,
        rope_scaling: dict[str, Any] | None,
        max_position_embeddings: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_topk = config.index_topk
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = int(qk_rope_head_dim)
        self.softmax_scale = self.index_head_dim**-0.5
        # Top-k scale with the per-head normalization folded in, so forward
        # needs no separate weights-scale kernel.
        self.weights_softmax_scale = self.softmax_scale * (self.index_n_heads**-0.5)

        if self.rope_head_dim <= 0 or self.rope_head_dim > self.index_head_dim:
            raise ValueError(
                "GLM DSA indexer requires 0 < qk_rope_head_dim <= index_head_dim; "
                f"got qk_rope_head_dim={self.rope_head_dim}, "
                f"index_head_dim={self.index_head_dim}"
            )

        self.wq_b = ReplicatedLinear(
            q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            hidden_size,
            self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            hidden_size,
            self.index_n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size,
            [self.index_head_dim, self.index_n_heads],
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self._wk_weights_proj_loaded = False
        self.k_norm = LayerNorm(self.index_head_dim, eps=1e-6)

        rope_scaling = _glm_dsa_rope_scaling(rope_scaling)
        self.rotary_emb = get_rope(
            self.rope_head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=not getattr(config, "indexer_rope_interleave", False),
        )

    def set_wk_weights_proj_loaded(self, loaded: bool = True) -> None:
        self._wk_weights_proj_loaded = bool(loaded)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
    ) -> GlmDsaIndexerOutput:
        if hidden_states.shape[0] == 0:
            return GlmDsaIndexerOutput(
                query=q_lora.new_empty(0, self.index_n_heads, self.index_head_dim),
                key=hidden_states.new_empty(0, self.index_head_dim),
                weights=hidden_states.new_empty(0, self.index_n_heads),
            )
        index_q = self.wq_b(q_lora)[0]
        index_q = index_q.view(-1, self.index_n_heads, self.index_head_dim)
        if self._wk_weights_proj_loaded:
            key_weights = self.wk_weights_proj(hidden_states)[0]
            index_k, weights = key_weights.split(
                [self.index_head_dim, self.index_n_heads],
                dim=-1,
            )
        else:
            index_k = self.wk(hidden_states)[0]
            weights = self.weights_proj(hidden_states)[0]
        index_k = self.k_norm(index_k)

        q_rope, k_rope = self.rotary_emb(
            positions,
            index_q[..., : self.rope_head_dim],
            index_k[:, None, : self.rope_head_dim],
        )
        # Noops if the RoPE is in-place applied
        index_q[..., : self.rope_head_dim] = q_rope
        index_k[:, : self.rope_head_dim] = k_rope.squeeze(1)

        return GlmDsaIndexerOutput(
            query=index_q,
            key=index_k,
            # Raw BF16 weights: the head-normalization constant is folded into
            # weights_softmax_scale, while the top-k scorer upcasts each signed
            # head weight before the per-head ReLU reduction.
            weights=weights,
        )


class GlmDsaSparseAttentionMixin:
    """DSA sparse MLA shared by the GLM-DSA and Kimi-K3.1 attention layers.

    The index-K write, the decode/prefill top-k selection, and the sparse
    prefill and decode cores. A host class derives from this mixin and a
    ``DeepseekV3AttentionMLA`` subclass, and declares in its ``__init__``:
    ``indexer`` (its forward returns :class:`GlmDsaIndexerOutput`, and it has
    ``weights_softmax_scale``), ``index_topk``, ``skip_indexer_topk``,
    ``is_nextn``, the decode top-k workspaces
    ``_decode_topk_indices_buffer`` / ``_decode_topk_lens_buffer`` /
    ``_retired_decode_workspaces``, ``prefill_topk_tp_split``, and
    ``decode_topk_fork``: a :class:`StreamFork` whose open scope runs a
    decode round's top-k beside the query absorption, or, for an owned
    top-k, the absorption beside the indexer and the top-k
    (``StreamFork(None)`` keeps both on the main stream).

    ``prefill_topk_tp_split`` lets a host whose indexer is replicated on every
    attention-TP rank divide the prefill top-k rows among those ranks: each
    rank selects for its contiguous slice of rows and an all-gather assembles
    the selection every rank's sparse attention reads. A host sets it only
    when every rank holds the same indexer output.

    ``index_query_fp8`` (default off) makes the paged top-k scorers of an
    ``fp8_scaled`` plane take FP8 E4M3 index queries with per-(token, head)
    scales (:meth:`_scorer_index_query`); a host sets it only where the
    platform registers such scorers.

    ``index_query_mxfp4`` (default off) makes them take mxfp4 index queries
    instead, as the scorers of an ``mxfp4`` plane require.

    ``owned_decode_topk`` (default off) lets decode over a sharded cache
    select every rank's share of the top-k as its local cache slots
    (:func:`select_owned_dsa_topk`) where the layer's backend takes them; a
    host sets it only when no other model, such as an MTP head reusing the
    target's top-k, reads its decode top-k.

    ``decode_topk_solution`` (default None: normal selection) pins the
    tensor-parallel decode top-k to one ``dsa_decode_topk`` solution; a host
    sets it only to a solution it validated and that selects on the platform.

    ``index_k_write_quantizes_query`` (default off) quantizes a decode round's
    index query in the launch of its index-K write (an ``fp8_scaled`` plane,
    keys with ``key_norm``) and hands the decode top-k E4M3 queries with unit
    scales; a host sets it only where its ``decode_topk_solution`` takes them.

    A host that hands ``forward_dsa_core`` the index keys and head weights it
    projected itself (``index_key_weights``) gives its indexer
    ``from_key_weights(q_lora, key_weights)``, which returns the indexer
    output over them without projecting the attention input.

    ``group_value_weight`` (default None) holds every KVP rank's
    ``owned_decode_value_weight`` heads (``gather_group_value_weight``), set
    before graph capture where the group's decode value tail projects before
    it merges.
    """

    index_query_fp8: bool = False
    index_query_mxfp4: bool = False
    owned_decode_topk: bool = False
    decode_topk_solution: str | None = None
    index_k_write_quantizes_query: bool = False
    group_value_weight: torch.Tensor | None = None

    def _scorer_index_query(
        self, q: torch.Tensor, index_k_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The index query and its scales as the paged top-k scorer takes them.

        With ``index_query_mxfp4`` set, the query is quantized to mxfp4 by
        the plane's own row codec (:func:`dsa_quantize_index_query_mxfp4`):
        uint8 ``[tokens, index_heads, head_dim / 2]`` E2M1 codes and int32
        ``[tokens, index_heads]`` UE8M0 scale words (K3.1 refuses an mxfp4
        plane under bitwise numerics).
        With ``index_query_fp8`` set and an ``fp8_scaled`` (uint8) plane, the
        query is quantized to FP8 E4M3 with one FP32 scale
        ``max(amax, 1e-10) / 448`` per (token, head) over ``head_dim``.
        Otherwise, a bf16 plane included, the BF16 query passes through, as it
        does under bitwise numerics: the quantizer's rounding path follows the
        batch's token count.

        Args:
            q: ``[tokens, index_heads, head_dim]`` BF16 index query, heads and
                head_dim contiguous.
            index_k_cache: The layer's index-K plane.

        Returns:
            ``(q, q_scales)``: mxfp4 codes and scale words, FP8
            ``[tokens, index_heads, head_dim]`` and contiguous FP32
            ``[tokens, index_heads]``, or ``q`` itself and ``None``.
        """
        if self.index_query_mxfp4:
            return dsa_quantize_index_query_mxfp4(q)
        if (
            not self.index_query_fp8
            or index_k_cache.dtype != torch.uint8
            or global_server_args_dict["numerics"] in BITWISE_ENVELOPES
        ):
            return q, None
        tokens, heads, head_dim = q.shape
        q_fp8, q_scales = quantize_fp8(
            q.view(tokens, heads * head_dim),
            granularity="token_group",
            group_size=head_dim,
        )
        return q_fp8.view(tokens, heads, head_dim), q_scales

    def _get_decode_topk_workspace(
        self,
        rows: int,
        cols: int,
        device: torch.device,
        fill_value: int | None = -1,
    ) -> torch.Tensor:
        buffer = self._decode_topk_indices_buffer
        if (
            buffer is None
            or buffer.device != device
            or buffer.shape[0] < rows
            or buffer.shape[1] != cols
        ):
            # A captured CUDA graph may still reference the old buffer; keep
            # it alive so a regrow never frees memory a graph replays into.
            if buffer is not None:
                self._retire_decode_workspace(buffer)
            buffer = torch.empty(
                (rows, cols),
                dtype=torch.int32,
                device=device,
            )
            self._decode_topk_indices_buffer = buffer
        workspace = buffer[:rows]
        if fill_value is not None:
            workspace.fill_(fill_value)
        return workspace

    def _get_decode_topk_lens_workspace(
        self,
        rows: int,
        device: torch.device,
        fill: bool = True,
    ) -> torch.Tensor:
        buffer = self._decode_topk_lens_buffer
        if buffer is None or buffer.device != device or buffer.numel() < rows:
            if buffer is not None:
                self._retire_decode_workspace(buffer)
            buffer = torch.empty(
                (rows,),
                dtype=torch.int32,
                device=device,
            )
            self._decode_topk_lens_buffer = buffer
        workspace = buffer[:rows]
        if fill:
            workspace.fill_(0)
        return workspace

    @staticmethod
    def _resolve_decode_q_len(
        ctx: ForwardContext,
        num_decode_tokens: int,
        num_decode_reqs: int,
    ) -> int:
        """Per-request query rows, derived from the actual batch shape.

        Spec-verify and the draft first step can both feed multiple query rows
        per request, while the draft model's later decode steps feed one row.
        The draft attention backend inherits the target verify width from the
        shared config, so trust the actual input row count instead of backend
        metadata.
        """
        if num_decode_reqs > 0 and num_decode_tokens > 0:
            q_len, rem = divmod(int(num_decode_tokens), int(num_decode_reqs))
            if rem == 0 and q_len > 0:
                return q_len
        return 1

    @staticmethod
    def _resolve_num_decode_tokens(
        ctx: ForwardContext,
        *,
        total_tokens: int,
        num_decode_reqs: int,
    ) -> int:
        if num_decode_reqs <= 0 or total_tokens <= 0:
            return 0
        spec_width = int(getattr(ctx.attn_backend, "spec_num_tokens", 1) or 1)
        expected_decode_tokens = num_decode_reqs * spec_width
        return min(int(total_tokens), int(expected_decode_tokens))

    @staticmethod
    def _resolve_decode_req_count(
        ctx: ForwardContext,
        metadata: Any,
    ) -> int:
        num_extends = int(getattr(metadata, "num_extends", 0) or 0)
        limits = [max(0, int(ctx.bs) - int(ctx.num_extends))]

        seq_lens = getattr(metadata, "seq_lens_k", None)
        if seq_lens is not None:
            limits.append(max(0, int(seq_lens.shape[0]) - num_extends))

        page_table = getattr(metadata, "page_table", None)
        if page_table is not None:
            limits.append(max(0, int(page_table.shape[0]) - num_extends))

        return min(limits)

    @staticmethod
    def _resolve_decode_window(
        ctx: ForwardContext,
        metadata: Any,
        *,
        total_tokens: int,
    ) -> GlmDsaDecodeWindow:
        num_decode_reqs = GlmDsaSparseAttentionMixin._resolve_decode_req_count(
            ctx, metadata
        )
        num_decode_tokens = GlmDsaSparseAttentionMixin._resolve_num_decode_tokens(
            ctx,
            total_tokens=total_tokens,
            num_decode_reqs=num_decode_reqs,
        )
        if total_tokens < num_decode_tokens:
            raise RuntimeError(
                "GLM DSA decode token split is invalid: "
                f"tokens={total_tokens}, decode_tokens={num_decode_tokens}"
            )
        q_len_per_req = GlmDsaSparseAttentionMixin._resolve_decode_q_len(
            ctx, num_decode_tokens, num_decode_reqs
        )
        decode_start = int(total_tokens) - int(num_decode_tokens)
        return GlmDsaDecodeWindow(
            start=decode_start,
            end=decode_start + int(num_decode_tokens),
            num_tokens=int(num_decode_tokens),
            num_reqs=int(num_decode_reqs),
            q_len_per_req=int(q_len_per_req),
        )

    @staticmethod
    def _slice_decode_topk(
        decode_topk: GlmDsaDecodeTopK,
        start: int,
        end: int,
        *,
        owned_placement: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows ``[start, end)`` of the decode top-k. An owned top-k holds one
        placement's local slots: only a reader of that ``owned_placement``
        may take it."""
        if (
            decode_topk.owned_placement is not None
            and decode_topk.owned_placement != owned_placement
        ):
            raise RuntimeError(
                "the decode top-k holds local cache slots of another placement"
            )
        return decode_topk.topk_indices[start:end], decode_topk.topk_lens[start:end]

    def _retire_decode_workspace(self, buffer: torch.Tensor) -> None:
        self._retired_decode_workspaces.append(buffer)

    @staticmethod
    def _check_decode_q_len_per_req(q_len_per_req: int) -> None:
        # DSpark verifies 7 drafts plus a bonus; leaves handle each row's causal bound.
        if not 1 <= q_len_per_req <= 8:
            raise NotImplementedError(
                "GLM DSA sparse decode supports 1-8 query tokens per request, "
                f"got {q_len_per_req}."
            )

    def _should_record_fork_streams(self, tensor: torch.Tensor) -> bool:
        return (
            self.decode_topk_fork._active
            and tensor.is_cuda
            and not is_current_stream_capturing(tensor.device)
        )

    def _compute_decode_topk_indices(
        self,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        *,
        logical_num_tokens: int | None = None,
        query_rider: torch.Tensor | None = None,
        rider_ready: Callable[[], None] | None = None,
    ) -> GlmDsaDecodeTopK | None:
        """The decode rows' top-k. ``query_rider`` (the backend's
        ``dcp_decode_query_rider``) rides an owned top-k's score gather,
        every rank's rows coming back as ``gathered_query``; a top-k
        selected otherwise leaves the query to its core's own gather.
        ``rider_ready`` orders the current stream after the rider's producer
        once the scores are enqueued, or is None when the rider is ordered or
        absent."""
        metadata = getattr(ctx.attn_backend, "forward_decode_metadata", None)
        if metadata is None or metadata.page_table is None:
            return None
        num_tokens = indexer_output.query.shape[0]
        if logical_num_tokens is None:
            logical_num_tokens = num_tokens
        if logical_num_tokens < 0 or logical_num_tokens > num_tokens:
            raise RuntimeError(
                "GLM DSA logical token count is outside the input capacity: "
                f"logical={logical_num_tokens}, capacity={num_tokens}"
            )
        decode_window = self._resolve_decode_window(
            ctx, metadata, total_tokens=logical_num_tokens
        )
        if decode_window.num_reqs <= 0 or num_tokens == 0:
            return None
        self._check_decode_q_len_per_req(decode_window.q_len_per_req)

        num_extends = int(metadata.num_extends or 0)
        seq_lens = metadata.seq_lens_k[
            num_extends : num_extends + decode_window.num_reqs
        ]
        if seq_lens.numel() == 0:
            return None

        page_table = metadata.page_table[
            num_extends : num_extends + decode_window.num_reqs
        ]
        topk = self.index_topk
        return self._compute_decode_topk_indices_portable(
            indexer_output=indexer_output,
            ctx=ctx,
            seq_lens=seq_lens,
            page_table=page_table,
            q_len_per_req=decode_window.q_len_per_req,
            decode_start=decode_window.start,
            num_tokens=num_tokens,
            num_decode_tokens=decode_window.num_tokens,
            topk=topk,
            query_rider=query_rider,
            rider_ready=rider_ready,
        )

    def _compute_decode_topk_indices_portable(
        self,
        *,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        q_len_per_req: int,
        decode_start: int,
        num_tokens: int,
        num_decode_tokens: int,
        topk: int,
        query_rider: torch.Tensor | None = None,
        rider_ready: Callable[[], None] | None = None,
    ) -> GlmDsaDecodeTopK:
        quantized = indexer_output.quantized_query
        if quantized is None:
            q = indexer_output.query_rows(
                decode_start, decode_start + num_decode_tokens
            )
            weights = indexer_output.weights[
                decode_start : decode_start + num_decode_tokens
            ]
        elif decode_start != 0 or quantized[0].shape[0] != num_decode_tokens:
            raise RuntimeError(
                "the index-K write quantized rows [0, "
                f"{quantized[0].shape[0]}), not the decode window [{decode_start}, "
                f"{decode_start + num_decode_tokens})"
            )
        else:
            q, weights = quantized
        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
        if index_k_cache is None:
            raise RuntimeError("GLM DSA top-k requires an index-K cache.")

        # The top-k kernels overwrite the whole workspace when they cover all
        # rows; the sentinel pre-fills are only needed for mixed prefill,
        # where leading rows stay unwritten but readable.
        writes_full_workspace = decode_start == 0 and num_decode_tokens == num_tokens
        topk_indices = self._get_decode_topk_workspace(
            num_tokens,
            topk,
            q.device,
            fill_value=None if writes_full_workspace else -1,
        )
        topk_slice = topk_indices[decode_start : decode_start + num_decode_tokens]
        topk_lens = self._get_decode_topk_lens_workspace(
            num_tokens, q.device, fill=not writes_full_workspace
        )
        topk_lens_slice = topk_lens[decode_start : decode_start + num_decode_tokens]

        metadata = ctx.attn_backend.forward_decode_metadata
        # _dsa_seq_lens_2d is per-token ([bs * q_len_per_req, 1]); skip the extend
        # requests' per-token rows to align with this decode window.
        seq_lens_2d = (
            metadata._dsa_seq_lens_2d[ctx.num_extends * q_len_per_req :]
            if q_len_per_req > 1
            else seq_lens.unsqueeze(1)
        )
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        dcp_index = None
        capturing = False
        owned_placement = None
        gathered_query = None
        if placement is not None and quantized is not None:
            raise RuntimeError(
                "the KV-parallel decode top-k quantizes its own index queries"
            )
        softmax_scale = self.indexer.weights_softmax_scale
        if quantized is None and indexer_output.packed_query is not None:
            if (
                decode_start != 0
                or q.shape[0] != indexer_output.packed_query[0].shape[0]
            ):
                raise RuntimeError(
                    "the index-K write packed rows outside the decode window"
                )
            q, q_scales = indexer_output.packed_query
        elif quantized is None:
            q, q_scales = self._scorer_index_query(q, index_k_cache)
        else:
            # Unit query scales: the weights carry them and the score scale.
            q_scales, softmax_scale = None, 1.0
        if placement is not None:
            page_size = ctx.token_to_kv_pool.index_k_page_size
            capturing = is_current_stream_capturing(q.device)
            dcp_index = self._reusable_dcp_index(
                ctx,
                metadata,
                placement=placement,
                page_table=page_table,
                q_len_per_req=q_len_per_req,
                rows=q.shape[0],
                capturing=capturing,
            )
            if dcp_index is None:
                requests = torch.empty(q.shape[0], device=q.device, dtype=torch.int32)
                causal_lens = torch.empty_like(requests)
                expand_k_row_requests(
                    seq_lens,
                    k=q_len_per_req,
                    requests_out=requests,
                    ends_out=causal_lens,
                )
                dcp_index = build_dcp_index_metadata(
                    q,
                    weights,
                    index_k_cache,
                    page_table,
                    requests,
                    causal_lens,
                    placement=placement,
                    page_size=page_size,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
                )
            if (
                self.owned_decode_topk
                and ctx.attn_backend.takes_owned_decode_topk(self.attn_mqa)
                and owned_dsa_topk_fits(
                    q.shape[0],
                    dcp_index,
                    page_size=page_size,
                    topk=topk,
                    rider_bytes=0 if query_rider is None else query_rider.numel(),
                )
            ):
                _, _, gathered_query = select_owned_dsa_topk(
                    q,
                    weights,
                    index_k_cache,
                    metadata=dcp_index,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    rider=query_rider,
                    rider_ready=rider_ready,
                    q_scales=q_scales,
                    query_group_size=q_len_per_req,
                    out=topk_slice,
                    lens_out=topk_lens_slice,
                )
                owned_placement = placement
            else:
                offsets, _ = select_dsa_topk(
                    q,
                    weights,
                    index_k_cache,
                    page_table,
                    dcp_index.query_requests,
                    dcp_index.causal_lens,
                    placement=placement,
                    page_size=page_size,
                    topk=topk,
                    softmax_scale=softmax_scale,
                    initial_tokens=0,
                    local_tokens=0,
                    max_logits_bytes=None,
                    metadata=dcp_index,
                    q_scales=q_scales,
                    query_group_size=q_len_per_req,
                    index_k_format=ctx.token_to_kv_pool.index_k_format,
                    logits_dtype=self.indexer_logits_dtype,
                )
                local_topk_to_global_slots(
                    local_topk_offsets=offsets,
                    block_table=page_table,
                    block_size=page_size,
                    seq_lens=None,
                    q_len_per_req=q_len_per_req,
                    topk_layout="global_slots",
                    out=topk_slice,
                    lens_out=topk_lens_slice,
                )
        else:
            dsa_decode_topk(
                q,
                weights,
                seq_lens,
                page_table,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                topk=topk,
                softmax_scale=softmax_scale,
                batch_invariant=False,
                q_len_per_req=q_len_per_req,
                index_k_cache=index_k_cache,
                q_scales=q_scales,
                seq_lens_2d=seq_lens_2d,
                plan=metadata._dsa_plan,
                out=topk_slice,
                lens_out=topk_lens_slice,
                slot_order=global_server_args_dict["dsa_slot_order"],
                index_k_format=ctx.token_to_kv_pool.index_k_format,
                solution=self.decode_topk_solution,
                logits_dtype=self.indexer_logits_dtype,
            )
        return GlmDsaDecodeTopK(
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            dcp_index=dcp_index,
            dcp_source=None if dcp_index is None else metadata,
            dcp_q_len=q_len_per_req,
            dcp_capturing=capturing,
            owned_placement=owned_placement,
            gathered_query=gathered_query,
        )

    @staticmethod
    def _reusable_dcp_index(
        ctx: ForwardContext,
        metadata: Any,
        *,
        placement: Any,
        page_table: torch.Tensor,
        q_len_per_req: int,
        rows: int,
        capturing: bool,
    ) -> Any:
        """The DCP index metadata of this forward's previous indexer layer.

        The shared top-k is cleared whenever a forward's metadata is built,
        so its decode record is this forward's. Its metadata is reused when
        it was built from the same decode metadata, page table and rows, in
        the same capture state: an eager step followed by a capture on the
        same metadata (as a graph runner's warm-up does when the share is not
        cleared in between) must not bake the eager build into the graph,
        whose replays refresh lengths in place. A draft backend carries the
        share across draft steps whose lengths advance in place, so it always
        rebuilds.
        """
        if getattr(ctx.attn_backend, "is_draft", False):
            return None
        prev = ctx.attn_backend.sparse_topk.decode
        index = getattr(prev, "dcp_index", None)
        if (
            index is None
            or prev.dcp_source is not metadata
            or prev.dcp_capturing != capturing
            or prev.dcp_q_len != q_len_per_req
            or index.placement != placement
            or index.query_requests.shape[0] != rows
            or index.page_table.data_ptr() != page_table.data_ptr()
            or index.page_table.shape != page_table.shape
            or index.page_table.stride() != page_table.stride()
        ):
            return None
        return index

    def _compute_prefill_topk_indices(
        self,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        num_prefill_tokens: int,
    ) -> GlmDsaPrefillTopK | None:
        shard = _active_query_shard(ctx)
        cached = ctx.attn_backend.sparse_topk.prefill
        if (
            isinstance(cached, GlmDsaPrefillTopK)
            and cached.row_starts is not None
            and cached.row_ends is not None
            and cached.candidate_lens_cpu is not None
            and cached.row_starts.numel() == num_prefill_tokens
        ):
            if shard is not None:
                # Global max_seq_len agrees on every rank, so all skip gathers together.
                if cached.max_seq_len <= self.index_topk:
                    return cached
                return self._compute_prefill_topk_indices_query_shard(
                    indexer_output=indexer_output,
                    ctx=ctx,
                    seq_lens=cached.seq_lens,
                    row_starts=cached.row_starts,
                    row_ends=cached.row_ends,
                    candidate_lens_cpu=cached.candidate_lens_cpu,
                    kv_seq_lens=cached.kv_seq_lens,
                    max_seq_len=cached.max_seq_len,
                    num_prefill_tokens=num_prefill_tokens,
                    topk=self.index_topk,
                    row_requests=cached.row_requests,
                )
            # Every candidate is the selection whatever the layer: the last layer's stands.
            if ctx.attn_backend.cache_placement(self.attn_mqa) is None and (
                num_prefill_tokens == 0
                or int(cached.candidate_lens_cpu.max()) <= self.index_topk
            ):
                return cached
            return self._compute_prefill_topk_indices_portable(
                indexer_output=indexer_output,
                ctx=ctx,
                seq_lens=cached.seq_lens,
                page_table=cached.page_table,
                kv_workspace_slots=cached.kv_workspace_slots,
                row_starts=cached.row_starts,
                row_ends=cached.row_ends,
                candidate_lens_cpu=cached.candidate_lens_cpu,
                kv_seq_lens=cached.kv_seq_lens,
                max_seq_len=cached.max_seq_len,
                num_prefill_tokens=num_prefill_tokens,
                topk=self.index_topk,
                dcp_index=cached.dcp_index,
                row_requests=cached.row_requests,
            )

        chunk_meta = ctx.attn_backend.chunked_prefill_metadata
        prefix_lens = getattr(chunk_meta, "extend_prefix_lens_cpu", None)
        if prefix_lens is None:
            prefix_lens = chunk_meta.extend_prefix_lens
        prefix_lens_cpu = torch.as_tensor(
            prefix_lens[: ctx.num_extends], dtype=torch.int64, device="cpu"
        )
        extend_lens_cpu = torch.as_tensor(
            chunk_meta.extend_seq_lens_cpu[: ctx.num_extends],
            dtype=torch.int64,
            device="cpu",
        )
        if extend_lens_cpu.numel() == 0:
            return None
        metadata_tokens = int(extend_lens_cpu.sum().item())
        expected_tokens = shard.total_rows if shard is not None else num_prefill_tokens
        if metadata_tokens != expected_tokens:
            raise RuntimeError(
                "GLM DSA prefill token count mismatch: "
                f"metadata={metadata_tokens}, tokens={expected_tokens}"
            )
        if shard is not None and num_prefill_tokens != shard.local_rows:
            raise RuntimeError(
                "GLM DSA query-shard prefill token count mismatch: "
                f"local_rows={shard.local_rows}, tokens={num_prefill_tokens}"
            )
        if shard is None and chunk_meta.page_table is None:
            raise RuntimeError(
                "GLM DSA sparse prefill requires the chunked-prefill block tables"
            )

        device = indexer_output.query.device
        seq_lens_cpu = prefix_lens_cpu + extend_lens_cpu
        max_seq_len = int(seq_lens_cpu.max().item())
        req_ids_cpu = torch.arange(seq_lens_cpu.numel(), dtype=torch.int64)
        token_req_cpu = torch.repeat_interleave(
            req_ids_cpu,
            extend_lens_cpu,
            output_size=expected_tokens,
        )
        extend_cu_cpu = torch.zeros(extend_lens_cpu.numel() + 1, dtype=torch.int64)
        torch.cumsum(extend_lens_cpu, dim=0, out=extend_cu_cpu[1:])
        token_offsets_cpu = torch.arange(expected_tokens, dtype=torch.int64)
        token_offsets_cpu -= extend_cu_cpu.index_select(0, token_req_cpu)
        candidate_lens_cpu = (
            prefix_lens_cpu.index_select(0, token_req_cpu) + token_offsets_cpu + 1
        )
        seq_cu_cpu = torch.zeros(seq_lens_cpu.numel() + 1, dtype=torch.int64)
        torch.cumsum(seq_lens_cpu, dim=0, out=seq_cu_cpu[1:])
        row_starts_cpu = seq_cu_cpu.index_select(0, token_req_cpu)
        row_ends_cpu = row_starts_cpu + candidate_lens_cpu
        if shard is not None:
            local_ids = shard.local_row_ids_cpu
            candidate_lens_cpu = candidate_lens_cpu.index_select(0, local_ids)
            row_starts_cpu = row_starts_cpu.index_select(0, local_ids)
            row_ends_cpu = row_ends_cpu.index_select(0, local_ids)
            token_req_cpu = token_req_cpu.index_select(0, local_ids)
        seq_lens, row_starts, row_ends, kv_seq_lens, row_requests = _int32_to_device(
            (
                seq_lens_cpu,
                row_starts_cpu,
                row_ends_cpu,
                candidate_lens_cpu,
                token_req_cpu,
            ),
            device,
        )
        if shard is not None:
            return self._compute_prefill_topk_indices_query_shard(
                indexer_output=indexer_output,
                ctx=ctx,
                seq_lens=seq_lens,
                row_starts=row_starts,
                row_ends=row_ends,
                candidate_lens_cpu=candidate_lens_cpu,
                kv_seq_lens=kv_seq_lens,
                max_seq_len=max_seq_len,
                num_prefill_tokens=num_prefill_tokens,
                topk=self.index_topk,
                row_requests=row_requests,
            )
        page_size = ctx.token_to_kv_pool.index_k_page_size
        max_pages = (max_seq_len + page_size - 1) // page_size
        page_table = chunk_meta.page_table[:, :max_pages].to(
            device=device,
            dtype=torch.int32,
        )
        kv_workspace_slots = build_prefill_kv_workspace_slots(
            page_table=page_table,
            seq_lens=seq_lens,
            max_seq_len=max_seq_len,
            page_size=page_size,
            device=device,
            num_tokens=int(seq_lens_cpu.sum().item()),
        )

        return self._compute_prefill_topk_indices_portable(
            indexer_output=indexer_output,
            ctx=ctx,
            seq_lens=seq_lens,
            page_table=page_table,
            kv_workspace_slots=kv_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            num_prefill_tokens=num_prefill_tokens,
            topk=self.index_topk,
            dcp_index=None,
            row_requests=row_requests,
        )

    def _compute_prefill_topk_indices_query_shard(
        self,
        *,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        seq_lens: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        kv_seq_lens: torch.Tensor,
        max_seq_len: int,
        num_prefill_tokens: int,
        topk: int,
        row_requests: torch.Tensor | None,
    ) -> GlmDsaPrefillTopK:
        """Query-sharded prefill top-k over gathered history index-K groups.

        Every rank joins ``gather_history_index_k`` for each request group in
        ``ctx.attn_backend.require_query_shard_metadata().groups`` whose
        ``max_history_len`` exceeds ``topk`` (including ranks with empty
        ``group.local_query``; short groups whose every request fits in
        ``topk`` skip the collective uniformly on all ranks) and emits global
        history-workspace row indices consumed directly by
        ``DSABackend._forward_sharded_sparse_prefill``.
        """
        q = indexer_output.query[:num_prefill_tokens].contiguous()
        weights = indexer_output.weights[:num_prefill_tokens]
        device = q.device
        meta = ctx.attn_backend.require_query_shard_metadata()
        empty_table = torch.empty((0, 0), dtype=torch.int32, device=device)
        empty_slots = torch.empty(0, dtype=torch.int64, device=device)

        # Global max_seq_len is identical across QCP ranks: skip all gathers together.
        if max_seq_len <= topk:
            workspace_indices, topk_lens = _select_every_candidate(
                row_starts, row_ends, topk
            )
            return GlmDsaPrefillTopK(
                workspace_indices=workspace_indices,
                topk_lens=topk_lens,
                page_table=empty_table,
                seq_lens=seq_lens,
                kv_seq_lens=kv_seq_lens,
                max_seq_len=max_seq_len,
                kv_workspace_slots=empty_slots,
                row_starts=row_starts,
                row_ends=row_ends,
                candidate_lens_cpu=candidate_lens_cpu,
                row_requests=row_requests,
            )

        max_logits_mb = int(global_server_args_dict[_INDEXER_PREFILL_MAX_LOGITS_MB_ARG])
        max_logits_bytes = max(1, max_logits_mb) * 1024 * 1024
        pool = ctx.token_to_kv_pool
        workspace_indices = torch.full(
            (num_prefill_tokens, topk), -1, dtype=torch.int32, device=device
        )
        topk_lens = torch.zeros(num_prefill_tokens, dtype=torch.int32, device=device)

        for group in meta.groups:
            rows = group.local_query
            # Group-level max_history_len is identical across QCP ranks: when
            # every request in the group fits within topk, all ranks skip the
            # index-K gather together and select every causal candidate.
            if group.max_history_len is not None and group.max_history_len <= topk:
                if rows.stop > rows.start:
                    selected, selected_lens = _select_every_candidate(
                        row_starts[rows], row_ends[rows], topk
                    )
                    workspace_indices[rows] = selected
                    topk_lens[rows] = selected_lens
                continue
            keys, scales = ctx.attn_backend.gather_history_index_k(
                self.attn_mqa.layer_id, pool, group
            )
            if rows.stop <= rows.start:
                continue
            group_cand_cpu = candidate_lens_cpu[rows]
            if int(group_cand_cpu.max()) <= topk:
                selected, selected_lens = _select_every_candidate(
                    row_starts[rows], row_ends[rows], topk
                )
                workspace_indices[rows] = selected
                topk_lens[rows] = selected_lens
                continue
            q_rows = (
                q[rows]
                if indexer_output.query_proj is None
                else indexer_output.query_proj(q[rows])
            )
            query, q_scales = self._scorer_index_query(q_rows, keys)
            index_k_kwargs = (
                {"index_k_bf16": keys}
                if scales is None
                else {"index_k_fp8": keys, "index_k_scale": scales}
            )
            group_starts = (
                (row_starts[rows] - group.row_base).to(torch.int32).contiguous()
            )
            group_ends = (row_ends[rows] - group.row_base).to(torch.int32).contiguous()
            group_out = workspace_indices[rows]
            group_lens = topk_lens[rows]
            workspace_slots = ctx.attn_backend.identity_workspace_slots(
                group.rows, device
            )
            selected, selected_lens = dsa_prefill_topk(
                query,
                weights[rows],
                workspace_slots,
                group_starts,
                group_ends,
                topk=topk,
                softmax_scale=self.indexer.weights_softmax_scale,
                batch_invariant=(
                    global_server_args_dict["numerics"] in BITWISE_ENVELOPES
                ),
                page_size=pool.index_k_page_size,
                q_scales=q_scales,
                max_logits_bytes=max_logits_bytes,
                candidate_lens_cpu=group_cand_cpu,
                slot_order=global_server_args_dict["dsa_slot_order"],
                out=group_out,
                lens_out=group_lens,
                index_k_format=pool.index_k_format,
                logits_dtype=self.indexer_logits_dtype,
                **index_k_kwargs,
            )
            if selected.data_ptr() != group_out.data_ptr():
                group_out.copy_(selected)
            if selected_lens.data_ptr() != group_lens.data_ptr():
                group_lens.copy_(selected_lens)
            if group.row_base:
                group_out.copy_(
                    torch.where(group_out >= 0, group_out + group.row_base, -1)
                )

        return GlmDsaPrefillTopK(
            workspace_indices=workspace_indices,
            topk_lens=topk_lens,
            page_table=empty_table,
            seq_lens=seq_lens,
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            kv_workspace_slots=empty_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            row_requests=row_requests,
        )

    def _select_prefill_topk_rows(
        self,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_size: int,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None = None,
        index_k_format: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k over the whole index-K plane, rows split over TP.

        Without the split (or with too few rows to pay for the gather) every
        rank selects for every row. With it, rank ``r`` selects for rows
        ``[r * per_rank, (r + 1) * per_rank)`` and the ranks all-gather the
        ``[rows, topk]`` selection and the per-row lengths. A workspace of
        fewer than 65535 rows gathers the selection as int16 (unsigned 16-bit
        indices, ``-1`` where empty), which halves the gathered bytes.
        With ``query_proj`` set, ``q`` holds its input rows and each rank
        projects (and, see :meth:`_scorer_index_query`, quantizes) only the
        rows it selects for. When no row has more than ``topk`` candidates,
        every rank selects all of them by position without scoring.
        """
        # The host lengths are equal on every rank, so all skip the gather together.
        if q.shape[0] == 0 or int(candidate_lens_cpu.max()) <= topk:
            return _select_every_candidate(row_starts, row_ends, topk)

        def select(rows: slice, out=None, lens_out=None):
            query, q_scales = self._scorer_index_query(
                q[rows] if query_proj is None else query_proj(q[rows]),
                index_k_cache,
            )
            return dsa_prefill_topk(
                query,
                weights[rows],
                kv_workspace_slots,
                row_starts[rows],
                row_ends[rows],
                topk=topk,
                softmax_scale=self.indexer.weights_softmax_scale,
                batch_invariant=False,
                index_k_cache=index_k_cache,
                page_size=page_size,
                q_scales=q_scales,
                max_logits_bytes=max_logits_bytes,
                candidate_lens_cpu=candidate_lens_cpu[rows],
                slot_order=global_server_args_dict["dsa_slot_order"],
                out=out,
                lens_out=lens_out,
                index_k_format=index_k_format,
                logits_dtype=self.indexer_logits_dtype,
            )

        num_rows = q.shape[0]
        tp_size = self.mapping.attn.tp_size
        if (
            not self.prefill_topk_tp_split
            or tp_size == 1
            or num_rows < _PREFILL_TOPK_TP_SPLIT_MIN_ROWS
        ):
            return select(slice(0, num_rows))
        # 16-row slices stay 64-byte aligned, so Triton never recompiles during serving.
        per_rank = -(-num_rows // (tp_size * _PREFILL_TOPK_ROW_ALIGN)) * (
            _PREFILL_TOPK_ROW_ALIGN
        )
        begin = min(num_rows, self.mapping.attn.tp_rank * per_rank)
        end = min(num_rows, begin + per_rank)
        gather_dtype = (
            torch.int16 if kv_workspace_slots.numel() < 0xFFFF else torch.int32
        )
        local = torch.empty((per_rank, topk), dtype=torch.int32, device=q.device)
        local_lens = torch.zeros((per_rank,), dtype=torch.int32, device=q.device)
        if end > begin:
            select(
                slice(begin, end),
                out=local[: end - begin],
                lens_out=local_lens[: end - begin],
            )
        gathered, gathered_lens = self._gather_prefill_topk_rows(
            local, local_lens, gather_dtype
        )
        return gathered[:num_rows], gathered_lens[:num_rows]

    def _gather_prefill_topk_rows(
        self, local: torch.Tensor, local_lens: torch.Tensor, gather_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-gather every rank's int32 selection rows (as ``gather_dtype``) and lengths."""
        tp_size = self.mapping.attn.tp_size
        per_rank = local.shape[0]
        gathered = torch.empty(
            (tp_size * per_rank, local.shape[1]),
            dtype=gather_dtype,
            device=local.device,
        )
        gathered_lens = torch.empty(
            (tp_size * per_rank,), dtype=torch.int32, device=local.device
        )
        group = self.mapping.attn.tp_group
        # The int32 -> int16 cast keeps the low 16 bits, so -1 stays 0xFFFF.
        local = local.to(gather_dtype)
        if gather_dtype == torch.int16:
            # NCCL has no int16; the gather copies bytes, so ship bf16 bit patterns.
            all_gather_single(
                gathered.view(torch.bfloat16), local.view(torch.bfloat16), group
            )
        else:
            all_gather_single(gathered, local, group)
        all_gather_single(gathered_lens, local_lens, group)
        return gathered, gathered_lens

    def _compute_prefill_topk_indices_portable(
        self,
        *,
        indexer_output: GlmDsaIndexerOutput,
        ctx: ForwardContext,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        kv_workspace_slots: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        kv_seq_lens: torch.Tensor,
        max_seq_len: int,
        num_prefill_tokens: int,
        topk: int,
        dcp_index: DCPIndexMetadata | None,
        row_requests: torch.Tensor | None,
    ) -> GlmDsaPrefillTopK:
        """Prefill top-k of the round's rows. ``dcp_index`` is this forward's
        previous indexer layer's DCP index metadata, or ``None``;
        ``row_requests`` each row's request, if known."""
        q = indexer_output.query[:num_prefill_tokens].contiguous()
        # Raw BF16 weights view (may be column-split and noncompact); the top-k
        # scorer consumes the row/head strides and upcasts weights in-kernel.
        weights = indexer_output.weights[:num_prefill_tokens]

        index_k_cache = ctx.token_to_kv_pool.get_index_k_buffer(self.attn_mqa.layer_id)
        if index_k_cache is None:
            raise RuntimeError("GLM DSA top-k requires an index-K cache.")

        max_logits_mb = int(global_server_args_dict[_INDEXER_PREFILL_MAX_LOGITS_MB_ARG])
        max_logits_bytes = max(1, max_logits_mb) * 1024 * 1024
        placement = ctx.attn_backend.cache_placement(self.attn_mqa)
        history = None if placement is None else ctx.attn_backend.history_prefill_plan()
        owned_index = None
        slot_page_table = page_table
        slot_page_size = ctx.token_to_kv_pool.index_k_page_size
        if history is not None:
            kv_workspace_slots = history.slots
            slot_page_table, slot_page_size = history.page_table, history.page_size
            workspace_indices, topk_lens = self._select_history_prefill_topk_rows(
                ctx,
                history,
                q=q,
                weights=weights,
                row_starts=row_starts,
                row_ends=row_ends,
                candidate_lens_cpu=candidate_lens_cpu,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                query_proj=indexer_output.query_proj,
            )
        elif placement is not None:
            if indexer_output.query_proj is not None:
                q = indexer_output.query_proj(q)
            q, q_scales = self._scorer_index_query(q, index_k_cache)
            softmax_scale = self.indexer.weights_softmax_scale
            # Both gates read host values equal on every KVP rank, so the ranks issue the same collectives.
            row_owner = q.shape[0] >= _KVP_PREFILL_ROW_OWNER_MIN_ROWS
            global_starts, global_ends = row_starts, row_ends
            owned_index = self._owned_width_dcp_index(
                ctx,
                dcp_index,
                q,
                weights,
                index_k_cache,
                page_table,
                seq_lens,
                row_starts,
                row_ends,
                placement=placement,
            )
            offsets, topk_lens = select_dsa_topk(
                q,
                weights,
                index_k_cache,
                page_table,
                (
                    _prefill_query_requests(seq_lens, row_starts)
                    if owned_index is None
                    else owned_index.query_requests
                ),
                (
                    global_ends - global_starts
                    if owned_index is None
                    else owned_index.causal_lens
                ),
                placement=placement,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                topk=topk,
                softmax_scale=softmax_scale,
                initial_tokens=0,
                local_tokens=0,
                max_logits_bytes=max_logits_bytes,
                metadata=owned_index,
                row_owner=row_owner,
                q_scales=q_scales,
                index_k_format=ctx.token_to_kv_pool.index_k_format,
                logits_dtype=self.indexer_logits_dtype,
            )
            workspace_indices = torch.where(
                offsets >= 0, offsets + global_starts.unsqueeze(1), -1
            ).to(torch.int32)
        else:
            workspace_indices, topk_lens = self._select_prefill_topk_rows(
                q=q,
                weights=weights,
                kv_workspace_slots=kv_workspace_slots,
                row_starts=row_starts.to(torch.int32).contiguous(),
                row_ends=row_ends.to(torch.int32).contiguous(),
                candidate_lens_cpu=candidate_lens_cpu,
                index_k_cache=index_k_cache,
                page_size=ctx.token_to_kv_pool.index_k_page_size,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                query_proj=indexer_output.query_proj,
                index_k_format=ctx.token_to_kv_pool.index_k_format,
            )
        return GlmDsaPrefillTopK(
            workspace_indices=workspace_indices,
            topk_lens=topk_lens,
            page_table=page_table,
            seq_lens=seq_lens.to(device=q.device, dtype=torch.int32),
            kv_seq_lens=kv_seq_lens,
            max_seq_len=max_seq_len,
            kv_workspace_slots=kv_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            dcp_index=owned_index,
            row_requests=row_requests,
            slot_page_table=None if row_requests is None else slot_page_table,
            slot_page_size=slot_page_size,
        )

    def _select_history_prefill_topk_rows(
        self,
        ctx: ForwardContext,
        plan: HistoryPrefillPlan,
        *,
        q: torch.Tensor,
        weights: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        candidate_lens_cpu: torch.Tensor,
        max_logits_bytes: int,
        topk: int,
        query_proj: Callable[[torch.Tensor], torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prefill top-k over KVP pages gathered per request group from their
        owners, scored as an unsharded cache's plane through ``plan``'s slot
        map (:meth:`_select_prefill_topk_rows`)."""
        backend = ctx.attn_backend
        pool = ctx.token_to_kv_pool
        row_starts = row_starts.to(torch.int32).contiguous()
        row_ends = row_ends.to(torch.int32).contiguous()
        indices, lens = [], []
        for group in plan.groups:
            # Every rank joins every group's gather.
            plane = backend.gather_history_index_k_pages(
                self.attn_mqa.layer_id, pool, group
            )
            rows = group.query
            selected, selected_lens = self._select_prefill_topk_rows(
                q=q[rows],
                weights=weights[rows],
                kv_workspace_slots=plan.slots,
                row_starts=row_starts[rows],
                row_ends=row_ends[rows],
                candidate_lens_cpu=candidate_lens_cpu[rows],
                index_k_cache=plane,
                page_size=pool.index_k_page_size,
                max_logits_bytes=max_logits_bytes,
                topk=topk,
                query_proj=query_proj,
                index_k_format=pool.index_k_format,
            )
            indices.append(selected)
            lens.append(selected_lens)
        if len(indices) == 1:
            return indices[0], lens[0]
        if any(t.dtype != indices[0].dtype for t in indices):
            # TP-split groups return unsigned int16 (-1 == 0xFFFF) while
            # unsplit groups return int32; widen int16 unsigned before cat.
            indices = [
                (
                    torch.where((w := t.to(torch.int32)) == -1, w, w & 0xFFFF)
                    if t.dtype == torch.int16
                    else t
                )
                for t in indices
            ]
        return torch.cat(indices), torch.cat(lens)

    def _owned_width_dcp_index(
        self,
        ctx: ForwardContext,
        previous: DCPIndexMetadata | None,
        q: torch.Tensor,
        weights: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        *,
        placement: CachePlacement,
    ) -> DCPIndexMetadata | None:
        """This forward's DCP index metadata at the leaf's owned width, or
        ``None`` to keep the page table's width.

        The leaf plans the width per forward from the host page table, the
        same on every rank (``prefill_index_columns``). Every indexer layer
        of a forward scores the same rows against the same page table, so the
        first builds the local table, the row geometry and, within the memory
        cap, the owned-width pages; later layers reuse ``previous``, the
        shared prefill record that every forward's metadata build clears.
        """
        columns = ctx.attn_backend.prefill_index_columns()
        if columns is None:
            return None
        if (
            previous is not None
            and previous.placement == placement
            and previous.page_table is page_table
            and previous.query_requests.shape[0] == q.shape[0]
        ):
            return previous
        return build_dcp_index_metadata(
            q,
            weights,
            index_k_cache,
            page_table,
            _prefill_query_requests(seq_lens, row_starts),
            row_ends - row_starts,
            placement=placement,
            page_size=ctx.token_to_kv_pool.index_k_page_size,
            columns=columns,
            index_k_format=ctx.token_to_kv_pool.index_k_format,
            logits_dtype=self.indexer_logits_dtype,
        )

    def _index_launch_prologue(
        self,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
    ) -> tuple[torch.Tensor, dict, bool] | None:
        """``forward_absorb_qkv_proj``'s prologue as a write the index-K
        launch makes: the attention query it fills, the launch's
        ``mla_rope`` / ``mla_absorb`` arguments, and whether the query is
        absorbed by the time the launch has run; None where the prologue runs
        on its own (an exchange, a query shard, RoPE, or another prologue
        solution).

        The rows are this rank's own, every one written, and NoPE, so the
        prologue is ``triton_mla_prologue``'s unrotated
        ``apply_rope_mla_set_kv_buffer_triton`` call. The launch also absorbs
        the query where ``mla_query_absorb_folds`` holds; otherwise an FP8
        cache's query is absorbed here first, and a native one afterwards by
        :meth:`absorb_query`.
        """
        mqa = self.attn_mqa
        num_tokens = q.shape[0]
        if (
            num_tokens == 0
            or mqa.rotary_emb is not None
            or self.head_tp_exchanges(ctx)
            or ctx.query_shard is not None
        ):
            return None
        cache = mqa._local_target(out_cache_loc[:num_tokens], ctx)
        if not isinstance(cache, LatentKVCache) or cache.format not in (
            KVCacheFormat.NATIVE,
            KVCacheFormat.FP8,
        ):
            return None
        kernel = mla_prologue_kernel(
            q.dtype,
            num_tokens,
            self.num_local_heads,
            expanded=None,
            rotary=None,
            cache=cache,
            solution=None,
            override=None,
        )
        if kernel != "triton_mla_prologue":
            return None
        rank = self.kv_lora_rank
        fp8 = cache.format is KVCacheFormat.FP8
        q_nope, q_pe = q.view(-1, self.num_local_heads, self.qk_head_dim).split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )
        shape = (num_tokens, self.num_local_heads, rank + self.qk_rope_head_dim)
        query = torch.empty(
            shape, dtype=torch.float8_e4m3fn if fp8 else q.dtype, device=q.device
        )
        mla_absorb = None
        if self.absorption_kernel_plan is None and mla_query_absorb_folds(
            q_nope, self.w_kc
        ):
            # The check reads the layout of the BF16 query mla_prologue takes,
            # which this launch never materializes.
            prologue_query = torch.empty(shape, dtype=q.dtype, device="meta")
            mla_absorb = (q_nope, self.w_kc, query[..., :rank])
            nope_source, rope_out = None, query[..., rank:]
        elif fp8:
            prologue_query, q_pe = self.absorb_query(q, None)
            nope_source, rope_out = prologue_query[..., :rank], query
        else:
            prologue_query = query
            nope_source, rope_out = None, query[..., rank:]
        check_mla_request(prologue_query, q_pe, latent_cache, None, None, cache)
        latent = latent_cache.unsqueeze(1)
        launch = mla_rope_set_kv_buffer_args(
            # NoPE never reads positions; the launch only takes their length.
            positions=cache.slots,
            q_rope=q_pe,
            k_rope=latent[..., rank:],
            cos_sin_cache=None,
            is_neox=False,
            fused_mla_set_kv_buffer_arg=FusedMLASetKVBufferArg(
                k_nope=latent[..., :rank],
                kv_buffer=cache.kv_cache.squeeze(-2),
                cache_loc=cache.slots,
                q_nope=nope_source,
                sanitize=cache.sanitize,
                write_mask=cache.write_mask,
            ),
            q_rope_out=rope_out,
        )
        write = {"mla_rope": launch, "mla_absorb": mla_absorb}
        return query, write, fp8 or mla_absorb is not None

    def forward_dsa_core(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_norm: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        output_gate: torch.Tensor | None = None,
        projected_q: torch.Tensor | None = None,
        index_query: torch.Tensor | None = None,
        index_key_weights: torch.Tensor | None = None,
        written_index_query: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """DSA sparse MLA after the a-projections.

        It runs the indexer and its index-K write, the shared prefill/decode
        top-k, then the sparse prefill and decode cores over the round's rows.

        Args:
            positions: ``[T]`` token positions.
            hidden_states: ``[T, hidden]`` attention input (the indexer's
                ``wk`` / ``weights_proj`` input).
            q_norm: ``[T, q_lora_rank]`` normalized q latent (the indexer's
                ``wq_b`` input and the ``q_b_proj`` input).
            latent_cache: ``[T, kv_lora_rank + qk_rope_head_dim]`` latent rows,
                the latent part already normalized.
            ctx: The forward context; ``ctx.attn_backend`` is the DSA router.
            comm_manager: The layer's attention communication.
            output_gate: Optional raw ``[T, num_local_heads * v_head_dim]``
                sigmoid gate the value projection applies; decode rounds only.
            projected_q: Optional ``q_b_proj(q_norm)`` rows a caller projected
                ahead; None projects them here.
            index_query: Optional ``[T, index_heads, index_head_dim]`` index
                query a caller projected ahead; None leaves the indexer's.
            index_key_weights: Optional ``[T, index_head_dim + index_heads]``
                pre-norm index keys then head weights a caller projected
                ahead from the attention input, unit inner stride; the
                indexer then skips its own projection of ``hidden_states``.
                None projects them in the indexer.
            written_index_query: Optional decode-round E4M3 index queries
                ``[T, index_heads, index_head_dim]`` and FP32 head weights
                ``[T, index_heads]`` (``quantize_index_query_weights``' outputs)
                from a launch that also wrote the round's index keys
                (``index_k_layernorm_fp8_scatter``'s bytes); the core then skips
                its index-K write. Every row must decode, under
                ``index_k_write_quantizes_query``, and the keys must be the
                caller's ``index_key_weights``. Under KV placement the launch
                wrote only this rank's keys and the KV-parallel top-k
                quantizes its own index queries. None writes the keys here.

        Returns:
            ``[T, num_local_heads * v_head_dim]`` attention output before
            ``o_proj`` (gated when ``output_gate`` is given).
        """
        if output_gate is not None and ctx.num_extends > 0:
            raise ValueError("the DSA value projection gates decode rounds only")
        if written_index_query is not None and (
            ctx.num_extends > 0
            or not self.index_k_write_quantizes_query
            or index_key_weights is None
        ):
            raise ValueError(
                "a written index query serves decode rounds whose index-K write "
                "quantizes the query (index_k_write_quantizes_query) over the "
                "keys the caller projected (index_key_weights)"
            )
        decode_metadata = getattr(ctx.attn_backend, "forward_decode_metadata", None)
        num_attn_tokens = int(q_norm.shape[0])
        # Narrow padded-replay inputs to live rows; _land_in restores the bucket shape.
        valid_rows = current_valid_rows()
        if valid_rows is not None and valid_rows < num_attn_tokens:
            if written_index_query is not None:
                raise RuntimeError("a written index query cannot be narrowed")
            if positions.dim() != 1:
                raise RuntimeError("padded DSA replay expects 1-D positions")
            if comm_manager.needs_pre_attn_all_gather():
                raise RuntimeError(
                    "padded DSA replay needs an identity pre-attention comm"
                )
            (
                positions,
                q_norm,
                latent_cache,
                output_gate,
                projected_q,
                index_query,
                index_key_weights,
            ) = slice_to_real_tokens(
                valid_rows,
                positions,
                q_norm,
                latent_cache,
                output_gate,
                projected_q,
                index_query,
                index_key_weights,
            )
            num_attn_tokens = valid_rows
        decode_window = self._resolve_decode_window(
            ctx,
            decode_metadata,
            total_tokens=num_attn_tokens,
        )
        num_decode_tokens = decode_window.num_tokens
        num_prefill_tokens = decode_window.start
        decode_start = decode_window.start
        decode_end = decode_window.end

        # The round's KV write slots, by sub-mode: the extend span for the
        # prefill rows, the decode rows' verify window behind them. The
        # indexer's full-round index_k write consumes the concatenation
        # (an eager break; under a padded replay the rows were narrowed above).
        backend = ctx.attn_backend
        shard = _active_query_shard(ctx)
        # The forward's shared top-k: an indexer layer publishes, "shared"
        # layers (and the MTP head reusing the target's) consume.
        shared_topk = backend.sparse_topk
        has_prefill = num_prefill_tokens > 0 or (
            shard is not None and ctx.num_extends > 0
        )
        prefill_locs = (
            backend.write_locations(self.attn_mqa, ForwardMode.EXTEND)
            if has_prefill
            else None
        )
        decode_locs = (
            backend.write_locations(self.attn_mqa, ForwardMode.DECODE)
            if num_decode_tokens > 0
            else None
        )
        if prefill_locs is not None and decode_locs is not None:
            out_cache_loc = torch.cat((prefill_locs, decode_locs))
        elif prefill_locs is not None:
            out_cache_loc = prefill_locs
        elif decode_locs is not None:
            out_cache_loc = decode_locs
        else:
            out_cache_loc = torch.empty(0, dtype=torch.int64, device=q_norm.device)
        expected_write_tokens = (
            shard.total_rows if shard is not None else num_attn_tokens
        )
        if valid_rows is not None and out_cache_loc.numel() != expected_write_tokens:
            # Host metadata only, checked before the first cache write.
            raise RuntimeError(
                f"padded DSA replay: write span {out_cache_loc.numel()} "
                f"!= live rows {expected_write_tokens}"
            )

        should_compute_indexer = not self.skip_indexer_topk or (
            self.is_nextn
            and (
                (has_prefill and shared_topk.prefill is None)
                or (num_decode_tokens > 0 and shared_topk.decode is None)
            )
        )
        if written_index_query is not None and not should_compute_indexer:
            raise RuntimeError("a written index query needs the layer's own top-k")
        decode_ctx = None
        if num_decode_tokens > 0:
            decode_ctx = replace(
                ctx,
                bs=decode_window.num_reqs,
                num_extends=0,
                input_num_tokens=num_decode_tokens,
                forward_mode=ForwardMode.DECODE,
            )
        # An owned decode top-k's score gather can carry the absorbed query
        # to the sparse decode, which then skips its own gather.
        exchanges = self.head_tp_exchanges(ctx)
        if exchanges and has_prefill and num_decode_tokens > 0:
            raise RuntimeError(
                "attention head TP does not support mixed prefill+decode forwards"
            )
        q = decode_query = query_rider = gathered_query = folded_prologue = None
        record_fork_streams = self._should_record_fork_streams(q_norm)
        aux_stream = self.decode_topk_fork.aux_stream if record_fork_streams else None
        main_stream = self.decode_topk_fork._current if record_fork_streams else None
        if (
            not exchanges
            and should_compute_indexer
            and num_prefill_tokens == 0
            and decode_ctx is not None
            and self.owned_decode_topk
            and backend.takes_owned_decode_topk(self.attn_mqa)
        ):
            q = projected_q
            if q is None and not self.dcp_gather_projects_query(
                q_norm[decode_start:decode_end], decode_ctx
            ):
                q = self.q_b_proj(q_norm)[0]
            # Absorbed on the fork's stream, beside the indexer on main.
            with self.decode_topk_fork.branch_after_main():
                _record_stream_tensors(
                    aux_stream, q, q_norm, latent_cache, positions, decode_locs
                )
                gathered = self.dcp_gathered_decode_query(
                    None if q is None else q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                    q_norm=q_norm[decode_start:decode_end],
                )
                if gathered is not None:
                    decode_query, gathered_query = gathered
                else:
                    if q is None:
                        q = self.q_b_proj(q_norm)[0]
                    decode_query = self.forward_absorb_qkv_proj(
                        q[decode_start:decode_end],
                        latent_cache[decode_start:decode_end],
                        positions[decode_start:decode_end],
                        decode_ctx,
                        decode_locs,
                    )
                    query_rider = backend.dcp_decode_query_rider(
                        self.attn_mqa, decode_query
                    )
            _record_stream_tensors(
                main_stream, decode_query, gathered_query, query_rider
            )
        if should_compute_indexer and (num_attn_tokens > 0 or shard is not None):
            if index_key_weights is None:
                hidden_states = comm_manager.pre_attn_comm(hidden_states, ctx)
                if valid_rows is not None:
                    (hidden_states,) = slice_to_real_tokens(
                        num_attn_tokens, hidden_states
                    )
                indexer_output = self.indexer(hidden_states, q_norm, positions)
            else:
                indexer_output = self.indexer.from_key_weights(
                    q_norm, index_key_weights
                )
            if index_query is not None:
                indexer_output = replace(
                    indexer_output, query=index_query, query_proj=None
                )
            placement = backend.cache_placement(self.attn_mqa)
            if written_index_query is not None:
                if num_prefill_tokens > 0:
                    raise RuntimeError("a written index query needs a decode round")
                # The KV-parallel top-k quantizes its own index queries.
                if placement is None:
                    indexer_output = replace(
                        indexer_output, quantized_query=written_index_query
                    )
            # Decode rounds only (every row decodes); the KV-parallel top-k
            # quantizes its own index queries.
            elif (
                self.index_k_write_quantizes_query
                and not has_prefill
                and placement is None
                and out_cache_loc.numel() > 0
            ):
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                quantized = ctx.token_to_kv_pool.set_index_k_buffer_and_quantize_query(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                    query=indexer_output.query_rows(0, num_attn_tokens),
                    query_weights=indexer_output.weights,
                    softmax_scale=self.indexer.weights_softmax_scale,
                )
                indexer_output = replace(indexer_output, quantized_query=quantized)
            elif (
                self.index_query_mxfp4
                and not has_prefill
                and placement is None
                and out_cache_loc.numel() > 0
                and indexer_output.key_norm is not None
                and ctx.token_to_kv_pool.index_k_format == "mxfp4"
            ):
                # A decode round packs its mxfp4 index queries in the write's
                # launch, which also makes the MLA prologue's absorption and
                # write when the query was projected ahead.
                index_slots, index_mask = resolve_write_slots(
                    out_cache_loc, placement, shared_topk
                )
                if (
                    not exchanges
                    and projected_q is not None
                    and decode_query is None
                    and decode_ctx is not None
                    and decode_start == 0
                    and decode_end == num_attn_tokens
                ):
                    folded_prologue = self._index_launch_prologue(
                        projected_q, latent_cache, decode_ctx, decode_locs
                    )
                packed = ctx.token_to_kv_pool.set_index_k_buffer_and_pack_query(
                    self.attn_mqa.layer_id,
                    index_slots,
                    indexer_output.key,
                    write_mask=index_mask,
                    key_norm=indexer_output.key_norm,
                    query=indexer_output.query_rows(0, num_attn_tokens),
                    **({} if folded_prologue is None else folded_prologue[1]),
                )
                indexer_output = replace(indexer_output, packed_query=packed)
            else:
                if shard is not None:
                    if shard.total_rows > 0:
                        local_key = indexer_output.key
                        if (
                            indexer_output.key_norm is not None
                            and local_key.shape[0] > 0
                        ):
                            local_key = indexer_output.key_norm(local_key)
                        gathered_keys = token_all_gather_rows(
                            local_key.contiguous(),
                            self.mapping.attn.qcp_group,
                            list(shard.row_counts),
                        )
                        index_keys = shard.to_span_order(gathered_keys)
                        index_slots, index_mask = resolve_write_slots(
                            out_cache_loc, placement, shared_topk
                        )
                        ctx.token_to_kv_pool.set_index_k_buffer(
                            self.attn_mqa.layer_id,
                            index_slots,
                            index_keys,
                            write_mask=index_mask,
                            key_norm=None,
                        )
                else:
                    if out_cache_loc.numel() > 0:
                        index_slots, index_mask = resolve_write_slots(
                            out_cache_loc, placement, shared_topk
                        )
                        ctx.token_to_kv_pool.set_index_k_buffer(
                            self.attn_mqa.layer_id,
                            index_slots,
                            indexer_output.key,
                            write_mask=index_mask,
                            key_norm=indexer_output.key_norm,
                        )
            if ctx.num_extends > 0:
                shared_topk.prefill = self._compute_prefill_topk_indices(
                    indexer_output,
                    ctx,
                    num_prefill_tokens,
                )
            if ctx.num_extends < ctx.bs:
                if decode_query is None:
                    # After the index-K write; joined before attention reads it.
                    with self.decode_topk_fork.branch_after_main():
                        _record_stream_tensors(
                            aux_stream,
                            indexer_output.query,
                            indexer_output.weights,
                            *(indexer_output.quantized_query or ()),
                            *(indexer_output.packed_query or ()),
                        )
                        decode_topk = self._compute_decode_topk_indices(
                            indexer_output, ctx, query_rider=None, rider_ready=None
                        )
                    if decode_topk is not None:
                        _record_stream_tensors(
                            main_stream, decode_topk.topk_indices, decode_topk.topk_lens
                        )
                else:
                    # Beside the absorption; a rider joins it after scoring.
                    decode_topk = self._compute_decode_topk_indices(
                        indexer_output,
                        ctx,
                        query_rider=query_rider,
                        rider_ready=(
                            None if query_rider is None else self.decode_topk_fork.join
                        ),
                    )
                if decode_topk is not None and decode_topk.gathered_query is not None:
                    gathered_query = decode_topk.gathered_query
                    decode_topk = replace(decode_topk, gathered_query=None)
                elif decode_topk is None or decode_topk.owned_placement is None:
                    # A gathered query serves an owned top-k's decode only;
                    # any other gathers the local query heads itself.
                    gathered_query = None
                shared_topk.decode = decode_topk

        if q is None and decode_query is None:
            if projected_q is not None:
                q = projected_q
            else:
                q_in = self.head_tp_gather_tokens(q_norm, ctx) if exchanges else q_norm
                if q_in.shape[0] == 0:
                    q = q_in.new_empty(0, self.num_local_heads * self.qk_head_dim)
                else:
                    q = self.q_b_proj(q_in)[0]

        narrow_ids: torch.Tensor | None = None
        if exchanges:
            if ctx.draft_narrowing is not None:
                if shard is not None:
                    narrow_ids = shard.local_sampled_index
                elif ctx.forward_mode.is_idle():
                    narrow_ids = q_norm.new_empty(0, dtype=torch.long)
                else:
                    narrow_ids = ctx.gather_ids
                local_out_rows = int(narrow_ids.numel())
            else:
                local_out_rows = num_attn_tokens
            out_counts = self.head_tp_leg_row_counts(
                ctx, local_out_rows, collective=True
            )
            attn_output = torch.empty(
                sum(out_counts),
                self.num_local_heads * self.v_head_dim,
                dtype=q_norm.dtype,
                device=q_norm.device,
            )
        else:
            out_counts = None
            attn_output = torch.empty(
                num_attn_tokens,
                self.num_local_heads * self.v_head_dim,
                dtype=q_norm.dtype,
                device=q_norm.device,
            )

        if ctx.num_extends > 0:
            prefill_ctx = replace(
                ctx,
                bs=ctx.num_extends,
                input_num_tokens=num_prefill_tokens,
                forward_mode=ForwardMode.EXTEND,
            )
            if shared_topk.prefill is None:
                raise RuntimeError(
                    "GLM DSA sparse prefill requires computed top-k indices."
                )
            self.forward_dsa_sparse_prefill(
                positions[:num_prefill_tokens],
                q if exchanges else q[:num_prefill_tokens],
                latent_cache[:num_prefill_tokens],
                prefill_ctx,
                prefill_locs,
                attn_output if exchanges else attn_output[:num_prefill_tokens],
                prefill_topk=shared_topk.prefill,
                narrow_ids=narrow_ids,
            )

        run_decode = num_decode_tokens > 0 or (
            exchanges and not has_prefill and sum(out_counts) > 0
        )
        if run_decode:
            if num_decode_tokens > 0 and shared_topk.decode is None:
                raise RuntimeError(
                    "GLM DSA sparse decode requires computed top-k indices."
                )
            if decode_ctx is None:
                decode_ctx = replace(
                    ctx,
                    bs=0,
                    num_extends=0,
                    input_num_tokens=0,
                    forward_mode=ForwardMode.DECODE,
                )
                decode_locs = positions.new_empty(0, dtype=torch.int64)
            topk_owned = (
                shared_topk.decode is not None
                and shared_topk.decode.owned_placement is not None
            )
            if decode_query is None and folded_prologue is not None:
                decode_query, _, absorbed = folded_prologue
                if not absorbed:
                    self.absorb_query(
                        q.view(-1, self.num_local_heads, self.qk_head_dim)[
                            ..., : self.qk_nope_head_dim
                        ],
                        decode_query,
                    )
            elif decode_query is None:
                decode_query = self.forward_absorb_qkv_proj(
                    q if exchanges else q[decode_start:decode_end],
                    latent_cache[decode_start:decode_end],
                    positions[decode_start:decode_end],
                    decode_ctx,
                    decode_locs,
                )
            self.decode_topk_fork.join()
            if num_decode_tokens > 0:
                topk_indices, topk_lens = self._slice_decode_topk(
                    shared_topk.decode,
                    decode_start,
                    decode_end,
                    owned_placement=(
                        backend.cache_placement(self.attn_mqa)
                        if topk_owned and backend.takes_owned_decode_topk(self.attn_mqa)
                        else None
                    ),
                )
            else:
                topk_indices = topk_lens = None
            self.forward_absorb_attn_v_proj(
                decode_query,
                decode_ctx,
                attn_output if exchanges else attn_output[decode_start:decode_end],
                topk_indices=topk_indices,
                topk_lens=topk_lens,
                output_gate=(
                    None
                    if output_gate is None
                    else output_gate[decode_start:decode_end]
                ),
                topk_owned=topk_owned,
                gathered_query=gathered_query,
                narrow_ids=narrow_ids,
            )

        return attn_output

    def forward_dsa_sparse_prefill(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        output: torch.Tensor,
        *,
        prefill_topk: GlmDsaPrefillTopK,
        cache_num_tokens: int | None = None,
        narrow_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q = self.forward_absorb_qkv_proj(
            q,
            latent_cache,
            positions,
            ctx,
            out_cache_loc,
            cache_num_tokens=cache_num_tokens,
        )
        # Under a query shard, _forward_sharded_sparse_prefill consumes
        # history-workspace row indices directly instead of global KV slots.
        topk_slots = (
            prefill_topk.workspace_indices
            if _active_query_shard(ctx) is not None
            else workspace_topk_to_global_slots(
                workspace_indices=prefill_topk.workspace_indices,
                kv_workspace_slots=prefill_topk.kv_workspace_slots,
                page_table=prefill_topk.slot_page_table,
                page_size=prefill_topk.slot_page_size,
                row_starts=prefill_topk.row_starts,
                row_requests=prefill_topk.row_requests,
            )
        )
        if narrow_ids is not None:
            attn_output = ctx.attn_backend.forward_sparse_prefill(
                q=Q,
                layer=self.attn_mqa,
                token_to_kv_pool=ctx.token_to_kv_pool,
                kv_seq_lens=prefill_topk.kv_seq_lens,
                topk_slots=topk_slots,
                topk_lens=prefill_topk.topk_lens,
                max_seq_len=prefill_topk.max_seq_len,
            )
            attn_output = attn_output.index_select(0, narrow_ids)
            return self.project_attended_heads(attn_output, ctx, output, gate=None)
        # The host's sparse core + value projection (``mla_project_value``
        # is this bmm on NVIDIA; the gluon kernel elsewhere).
        return self.sparse_prefill_attn_v_proj(
            Q,
            ctx,
            output,
            kv_seq_lens=prefill_topk.kv_seq_lens,
            topk_slots=topk_slots,
            topk_lens=prefill_topk.topk_lens,
            max_seq_len=prefill_topk.max_seq_len,
        )

    def forward_absorb(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        output: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
        topk_lens: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q = self.forward_absorb_qkv_proj(
            q,
            latent_cache,
            positions,
            ctx,
            out_cache_loc,
        )
        return self.forward_absorb_attn_v_proj(
            Q,
            ctx,
            output,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
            output_gate=output_gate,
        )

    def forward_absorb_attn_v_proj(
        self,
        Q,
        ctx: ForwardContext,
        output: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
        topk_lens: torch.Tensor | None = None,
        output_gate: torch.Tensor | None = None,
        topk_owned: bool = False,
        gathered_query: torch.Tensor | None = None,
        narrow_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        exchanges = self.head_tp_exchanges(ctx)
        if exchanges and output_gate is not None:
            raise NotImplementedError(
                "attention head TP does not support an output gate"
            )
        # Backends that neither take an owned top-k nor project decode values
        # keep their signature.
        owned = {"topk_owned": True} if topk_owned else {}
        if gathered_query is not None:
            owned["gathered_query"] = gathered_query
        value_weight = None if exchanges else self.owned_decode_value_weight()
        if value_weight is not None and not (
            topk_owned
            or (
                topk_indices is not None
                and ctx.attn_backend.projects_decode_values(
                    self.attn_mqa,
                    tokens=Q.shape[0],
                    topk=topk_indices.shape[-1],
                    q_len_per_req=Q.shape[0] // max(ctx.bs, 1),
                    value_head_dim=value_weight.shape[2],
                    gated=output_gate is not None,
                )
            )
        ):
            value_weight = None
        if value_weight is not None:
            owned["value_projection"] = ValueProjection(
                weight=value_weight,
                gate=output_gate,
                out=output,
                group_weight=self.group_value_weight,
            )
        if Q.shape[0] == 0 and _active_query_shard(ctx) is None:
            attn_output = Q.new_empty(0, Q.shape[1] * self.kv_lora_rank)
        else:
            attn_output = self.attn_mqa(
                Q,
                k=None,
                v=None,
                positions=None,
                ctx=ctx,
                topk_indices=topk_indices,
                topk_lens=topk_lens,
                **owned,
            )
        if value_weight is not None:
            return output
        if narrow_ids is not None:
            attn_output = attn_output.index_select(0, narrow_ids)
        if exchanges:
            attn_output = self.head_tp_gather_heads(
                attn_output.view(-1, self.num_heads, self.kv_lora_rank), ctx
            )
        else:
            attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)
        if attn_output.shape[0] > 0:
            self.project_latent_values(attn_output, output, output_gate)
        return output

    def owned_decode_value_weight(self) -> torch.Tensor | None:
        """The ``w_vc`` a decode projects with as it merges, or None: an owned
        top-k's KVP combine, or a backend that ``projects_decode_values``.

        With a weight the merge projects (``ValueProjection``); without one the
        values project after it.
        """
        return None

    def dcp_gather_projects_query(
        self, q_norm: torch.Tensor, ctx: ForwardContext
    ) -> bool:
        """Whether ``dcp_gathered_decode_query`` projects these decode rows'
        ``q_b_proj`` from ``q_norm`` itself, so the caller need not."""
        return False

    def dcp_gathered_decode_query(
        self,
        q: torch.Tensor | None,
        latent_cache: torch.Tensor,
        ctx: ForwardContext,
        out_cache_loc: torch.Tensor,
        q_norm: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """An owned decode top-k's query, gathered in one launch: the
        absorption and latent prologue of ``forward_absorb_qkv_proj`` over
        these decode rows with every KVP rank's heads gathered as the score
        gather's rider would land them. ``q`` is None where
        ``dcp_gather_projects_query`` admitted the rows, which then project
        from ``q_norm``. Returns ``(decode_query, gathered_query)``, or None
        where the rows take the unfused path.
        """
        return None

    def project_latent_values(
        self,
        attn_output: torch.Tensor,
        output: torch.Tensor,
        gate: torch.Tensor | None,
    ) -> None:
        """``output = (attn_output @ w_vc) * sigmoid(gate)`` per local head.

        ``attn_output`` is ``[T, heads, kv_lora_rank]``; ``output`` and the
        optional raw ``gate`` are ``[T, heads * v_head_dim]``.
        """
        torch.bmm(
            attn_output.transpose(0, 1),
            self.w_vc,
            out=output.view(-1, self.num_local_heads, self.v_head_dim).transpose(0, 1),
        )
        if gate is not None:
            sigmoid_mul(output, gate)


class GlmMoeDsaAttention(GlmDsaSparseAttentionMixin, DeepseekV3AttentionMLA):
    _RAGGED_PREFILL_BACKENDS = ("trtllm_mla", "tokenspeed_mla", "dsa")
    rope_is_neox_style = False

    @property
    def supports_head_tp(self) -> bool:
        return type(self).forward is GlmMoeDsaAttention.forward

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        rope_theta: float = 10000,
        rope_scaling: dict[str, Any] | None = None,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        layer_id=None,
        prefix: str = "",
        reduce_attn_results=True,
        alt_stream: torch.cuda.Stream | None = None,
        skip_rope: bool = False,
        is_nextn: bool = False,
    ) -> None:
        if q_lora_rank is None:
            raise ValueError("GLM DSA requires q_lora_rank.")
        rope_scaling = _glm_dsa_rope_scaling(rope_scaling)
        super().__init__(
            config=config,
            mapping=mapping,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            reduce_attn_results=reduce_attn_results,
            alt_stream=alt_stream,
            skip_rope=skip_rope,
        )
        self.index_topk = config.index_topk
        self.indexer_logits_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
        }[global_server_args_dict["indexer_logits_dtype"]]
        self.is_nextn = is_nextn
        # The replicated indexer lets ranks split prefill top-k rows and all-gather.
        self.prefill_topk_tp_split = True
        # Target KVP decode can select each rank's share as local slots: NextN
        # computes its own top-k on step 0, and stays global so mixed-batch MTP
        # compaction never mixes global prefill slots with local decode slots.
        # Invariant: every "full" producer layer and the "shared" consumer layers
        # that reuse its sparse_topk.decode must share the same CachePlacement
        # and KV-offload policy.
        self.owned_decode_topk = not is_nextn
        # NextN may reuse the prior draft's top-k; shared layers lack indexer weights.
        self.skip_indexer_topk = (
            True if is_nextn else _glm_dsa_skip_indexer_topk(config, layer_id)
        )
        if self.skip_indexer_topk and not self.is_nextn:
            self.indexer = None
        else:
            self.indexer = GlmDsaIndexer(
                config=config,
                hidden_size=hidden_size,
                q_lora_rank=q_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                quant_config=quant_config,
                prefix=add_prefix("indexer", prefix),
            )
        self._decode_topk_indices_buffer: torch.Tensor | None = None
        self._decode_topk_lens_buffer: torch.Tensor | None = None
        self._retired_decode_workspaces: list[torch.Tensor] = []
        # NVIDIA only: on AMD the forked round was not bit-identical to one stream.
        # Shared non-NextN layers have no indexer and never fork.
        self.decode_topk_fork = StreamFork(
            alt_stream
            if current_platform().is_nvidia and self.indexer is not None
            else None
        )

    @break_point
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """GLM-5 DSA attention, one COARSE breakable-graph break point.

        Like DeepSeek V4.1 it does cache-group writes, a data-dependent indexer
        -> top-k stage and the FlashMLA sparse kernel (plus pre-attn
        collectives), none capturable. Under a prefill-graph capture the whole
        attention runs eager (reading the live ``ctx``) while the layer's
        norms + MoE stay graphed; direct call otherwise (see ``break_point``).
        """
        shard = _active_query_shard(ctx)
        # Empty (idle / DP-idle) batch: explicit skip unless a query shard or
        # head-TP group requires joining collectives.
        if hidden_states.shape[0] == 0 and shard is None and not self.has_head_tp:
            return hidden_states
        _qkv_width = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
        if hidden_states.shape[0] == 0:
            qkv_dtype = (
                hidden_states.dtype
                if hidden_states.dtype.is_floating_point
                and hidden_states.dtype.itemsize >= 2
                else torch.bfloat16
            )
            qkv = hidden_states.new_empty(0, _qkv_width, dtype=qkv_dtype)
        else:
            qkv = self.fused_qkv_a_proj_with_mqa(
                hidden_states,
                block_scale,
                torch.bfloat16,
            )
            # Drop the FP8 block-scale padding columns of the fused QKV-A output, if any.
            if qkv.shape[-1] != _qkv_width:
                qkv = qkv[..., :_qkv_width]
        qkv = comm_manager.pre_attn_comm(qkv, ctx)

        q_a, latent_cache = qkv.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        kv_a = latent_cache[..., : self.kv_lora_rank]
        q_norm = torch.empty_like(q_a)
        if q_a.size(0) > 0:
            self.fused_qk_layernorm(input_q_a=q_a, input_kv_a=kv_a, output_q_a=q_norm)

        # Keep decode top-k synchronous under head-TP exchanges or when KVP
        # top-k runs an unowned NCCL all_gather (SM90 KVP>1), so collectives
        # never contend across streams.
        fork_decode_topk = (
            not self.head_tp_exchanges(ctx)
            and ctx.num_extends == 0
            and ctx.bs > 0
            and (
                not self.skip_indexer_topk
                or (self.is_nextn and ctx.attn_backend.sparse_topk.decode is None)
            )
            and (
                ctx.attn_backend.cache_placement(self.attn_mqa) is None
                or (
                    self.owned_decode_topk
                    and ctx.attn_backend.takes_owned_decode_topk(self.attn_mqa)
                )
            )
        )
        with self.decode_topk_fork.scope(enable=fork_decode_topk):
            attn_output = self.forward_dsa_core(
                positions, hidden_states, q_norm, latent_cache, ctx, comm_manager
            )
        if ctx.draft_narrowing is not None:
            if shard is not None:
                gather_ids = shard.local_sampled_index
            elif ctx.forward_mode.is_idle():
                gather_ids = attn_output.new_empty(0, dtype=torch.long)
            else:
                gather_ids = ctx.gather_ids
            if not self.head_tp_exchanges(ctx):
                attn_output = attn_output.index_select(0, gather_ids)
            num_out_rows = int(gather_ids.numel())
        else:
            valid_rows = current_valid_rows()
            num_out_rows = (
                valid_rows
                if valid_rows is not None and valid_rows < q_norm.shape[0]
                else q_norm.shape[0]
            )
        if not self.has_head_tp and attn_output.shape[0] == 0:
            return attn_output.new_empty(0, self.hidden_size)
        return self.project_output(attn_output, ctx, num_out_rows)


def _glm_moe_uses_deepep(
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> bool:
    """Whether a GLM-MoE-DSA MoE layer should execute via DeepEP all-to-all EP.

    Block-scale FP8 (128x128) routed experts run over DeepGEMM's DeepEP kernel
    when ``--all2all-backend deepep`` is enabled under ``deep_gemm`` or
    ``auto``. Unquantized layers (e.g. a BF16 NextN draft) and explicit
    non-DeepEP backends (e.g. ``--draft-moe-backend triton``) opt out so they
    take the standard host-reduced MoE path.

    Scope / numerics note:
    - On SM90 (Hopper), ``normal`` (prefill/extend) mode keeps native
      FP32 block scales losslessly, whereas SM100 (Blackwell) requantizes
      block-FP8 scales to UE8M0 via ``deep_gemm_requires_ue8m0()``.
    """
    if not get_all2all_backend().is_deepep():
        return False
    moe_backend = get_moe_backend()
    if not (moe_backend.is_deep_gemm() or moe_backend.is_auto()):
        return False
    if moe_expert_weight_dtype(quant_config, prefix) != "fp8":
        return False
    moe_quant_config = quant_config.get_moe_quant_config(prefix)
    weight_block_size = getattr(moe_quant_config, "weight_block_size", None)
    return weight_block_size is not None and tuple(weight_block_size) == (128, 128)


def _is_layer_quant_ignored(
    quant_config: QuantizationConfig | None,
    prefix: str,
) -> bool:
    if quant_config is None:
        return False
    return should_ignore_quant_layer(
        prefix, getattr(quant_config, "ignored_layers", None)
    ) or should_exclude_quant_module(
        f"{prefix}.experts", getattr(quant_config, "exclude_modules", None)
    )


def _warn_deepep_opt_out_once(key: str, message: str) -> None:
    if key not in _WARNED_DEEPEP_OPT_OUT:
        _WARNED_DEEPEP_OPT_OUT.add(key)
        logger.warning(message)


class GlmMoeDsaMoE(DeepseekV3MoE):
    """GLM-MoE-DSA MoE block with optional DeepEP all-to-all EP dispatch.

    When DeepEP is active, routed experts own token dispatch/combine over the
    EP group while ``shared_experts`` is replicated across ranks and overlapped
    inside DeepEP's dispatch window. Parameter names match ``DeepseekV3MoE`` so
    target and NextN checkpoint loading and weight updates stay unchanged.
    """

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        layer_index: int = -1,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        is_nextn: bool = False,
    ) -> None:
        if mapping.moe.ep_size > config.n_routed_experts:
            raise ValueError(
                f"EP size {mapping.moe.ep_size} is greater than the number of experts "
                f"{config.n_routed_experts}."
            )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {config.hidden_act}. Only silu is supported for now."
            )

        self.mapping = mapping
        self.use_deepep = _glm_moe_uses_deepep(quant_config, prefix)
        if get_all2all_backend().is_deepep() and not self.use_deepep:
            moe_backend = get_moe_backend()
            if not is_nextn:
                if not (moe_backend.is_deep_gemm() or moe_backend.is_auto()):
                    raise ValueError(
                        "GlmMoeDsa with --all2all-backend deepep requires "
                        "--moe-backend deep_gemm or auto; got "
                        f"--moe-backend {moe_backend.value}."
                    )
                if not _is_layer_quant_ignored(quant_config, prefix):
                    weight_dtype = moe_expert_weight_dtype(quant_config, prefix)
                    raise ValueError(
                        "GlmMoeDsa with --all2all-backend deepep requires 128x128 "
                        f"block-scale FP8 routed experts; layer {prefix!r} has "
                        f"weight_dtype={weight_dtype!r}."
                    )
                _warn_deepep_opt_out_once(
                    "ignored_layer",
                    "GlmMoeDsa MoE layer(s) excluded by quantization ignored_layers/"
                    f"exclude_modules (first: {prefix!r}) opt out of DeepEP and use "
                    "host-reduced EP.",
                )
            else:
                _warn_deepep_opt_out_once(
                    "nextn",
                    f"GlmMoeDsa NextN draft MoE ({prefix!r}) opts out of DeepEP "
                    f"(moe_backend={moe_backend.value}) and uses host-reduced EP.",
                )
        if self.use_deepep and (mapping.moe.tp_size != 1 or mapping.moe.ep_size <= 1):
            raise ValueError(
                "GlmMoeDsa DeepEP requires MoE TP=1 and EP>1; got "
                f"moe_tp_size={mapping.moe.tp_size}, ep_size={mapping.moe.ep_size}."
            )

        gate = MoEGate(config=config, prefix=add_prefix("gate", prefix))

        shared_experts = None
        if config.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            shared_experts = DeepseekV3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                mapping=mapping,
                quant_config=quant_config,
                prefix=add_prefix("shared_experts", prefix),
                is_shared_expert=True,
                batch_invariant=False,
                # DeepEP operates on each rank's disjoint token shard without
                # a host-side post-MoE reduction, so the shared expert must
                # keep full weights and produce complete local outputs.
                replicate_weights=self.use_deepep,
            )

        deepep_opted_out = get_all2all_backend().is_deepep() and not self.use_deepep
        a2a_backend: str | None = (
            "deepep" if self.use_deepep else ("none" if deepep_opted_out else None)
        )
        # Layers that opt out of DeepEP (ignored_layers or unquantized NextN)
        # cannot run on the FP8-only DeepGEMM backend; relax only deep_gemm to
        # auto so explicit non-DeepEP draft backends (e.g. triton) still apply.
        moe_backend_override: str | None = (
            "auto" if deepep_opted_out and get_moe_backend().is_deep_gemm() else None
        )
        experts = MoELayer(
            top_k=config.num_experts_per_tok,
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=mapping.moe.tp_rank,
            tp_size=mapping.moe.tp_size,
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
            routing_mode=getattr(config, "moe_routing_mode", None),
            routing_config={
                "n_group": getattr(config, "n_group", 0),
                "topk_group": getattr(config, "topk_group", 0),
                "routed_scaling_factor": getattr(config, "routed_scaling_factor", 1.0),
                "normalize_topk_weights": config.norm_topk_prob,
                "correction_bias": gate.e_score_correction_bias,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "precision_policy": getattr(config, "moe_precision_policy", "default"),
                "output_scale": getattr(config, "moe_output_scale", 1.0),
            },
            a2a_backend=a2a_backend,
            moe_backend=moe_backend_override,
        )
        if self.use_deepep and not experts.supports_all_to_all_ep:
            raise RuntimeError(
                "GlmMoeDsa DeepEP selected a MoE plan without all-to-all EP "
                f"support: {experts.plan.get('apply_kernel_name')!r}"
            )

        topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            num_fused_shared_experts=0,
            topk_group=config.topk_group,
            correction_bias=gate.e_score_correction_bias,
            routed_scaling_factor=config.routed_scaling_factor,
            output_format=experts.topk_output_format,
        )
        MoEBlock.__init__(
            self,
            gate,
            topk,
            experts,
            shared_experts,
            alt_stream,
            fusions=() if self.use_deepep else (MoEBlockFusion.FINALIZE_ADD_SHARED,),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
    ) -> torch.Tensor:
        if self.use_deepep:
            raise RuntimeError(
                "GlmMoeDsaMoE with DeepEP requires forward_deepep(..., ctx)"
            )
        return super().forward(hidden_states, num_global_tokens, max_num_tokens_per_gpu)

    def forward_deepep(
        self,
        hidden_states: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Route local tokens over DeepEP and overlap replicated shared experts."""
        num_tokens = hidden_states.shape[0]
        if num_tokens > 0:
            hidden_states = hidden_states.contiguous()
            router_logits = self.router_logits(hidden_states)
            topk_output = self.topk(hidden_states, router_logits)
        else:
            router_logits = hidden_states.new_empty(
                (0, self.experts.num_experts), dtype=torch.float32
            )
            topk_output = self.topk.empty_topk_output(
                hidden_states.device,
                hidden_states=hidden_states,
                router_logits=router_logits,
            )

        shared_output = None
        overlap_fn = None
        if self.shared_experts is not None and num_tokens > 0:

            def overlap_fn() -> None:
                nonlocal shared_output
                shared_output = self.shared_experts(hidden_states)

        routed_output = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            low_latency=use_deepep_low_latency(
                ctx, self.mapping.attn.dp_size, max_num_tokens_per_gpu
            ),
            overlap_fn=overlap_fn,
        )

        if shared_output is None:
            return routed_output
        return routed_output + shared_output


class GlmMoeDsaDecoderLayer(DeepseekV3DecoderLayer):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        is_nextn: bool = False,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ) -> None:
        # Construct directly instead of BaseDecoderLayer.__init__, which
        # hardcodes CommManager(..., query_sharded=False) and rejects QCP.
        nn.Module.__init__(self)
        self.config = config
        self.quant_config = quant_config
        self.layer_id = layer_id
        self.total_layers = config.num_hidden_layers
        self.mapping = mapping
        self.is_nextn = is_nextn
        self.alt_stream = alt_stream
        self.hidden_size = config.hidden_size

        self.input_layernorm = self.resolve_norm()
        self.post_attention_layernorm = self.resolve_norm()

        self.self_attn = self.resolve_attn(prefix)
        self.mlp = self.resolve_mlp(prefix)
        self._moe_uses_deepep = (
            isinstance(self.mlp, GlmMoeDsaMoE) and self.mlp.use_deepep
        )
        # Keep the fused all-reduce+norm veto uniform across dense and MoE
        # layers whenever the model's MoE blocks use DeepEP, so the dense->MoE
        # layer boundary agrees on whether post_mlp_fused deferred an all-reduce
        # and no subsequent input_reduce_norm / final_norm re-reduces DeepEP's
        # already-complete output.
        moe_all_to_all_ep = self._resolve_model_moe_all_to_all_ep(prefix)

        self.comm_manager = CommManager(
            mapping=self.mapping,
            layer_id=layer_id,
            is_moe=self.is_moe_layer,
            prev_is_moe=self.is_prev_moe_layer,
            dense_batch_invariant=self.dense_batch_invariant,
            input_layernorm=self.input_layernorm,
            post_attn_layernorm=self.post_attention_layernorm,
            query_sharded=self.mapping.attn.has_qcp,
            moe_all_to_all_ep=moe_all_to_all_ep,
        )

    def _resolve_model_moe_all_to_all_ep(self, prefix: str) -> bool:
        if self.is_nextn or self._moe_uses_deepep:
            return self._moe_uses_deepep
        if not get_all2all_backend().is_deepep():
            return False
        layer_tag = f"layers.{self.layer_id}"
        for candidate_id in range(self.total_layers):
            if self._is_moe_layer(candidate_id, False, self.config):
                moe_layer_prefix = (
                    prefix.replace(layer_tag, f"layers.{candidate_id}", 1)
                    if layer_tag in prefix
                    else prefix
                )
                if _glm_moe_uses_deepep(
                    self.quant_config, add_prefix("mlp", moe_layer_prefix)
                ):
                    return True
        return False

    @property
    def attention_cls(self) -> type[nn.Module]:
        return GlmMoeDsaAttention

    def attention_kwargs(self, prefix: str) -> dict:
        return {**super().attention_kwargs(prefix), "is_nextn": self.is_nextn}

    def resolve_mlp(self, prefix: str) -> nn.Module:
        if self.is_moe_layer:
            return GlmMoeDsaMoE(
                config=self.config,
                mapping=self.mapping,
                quant_config=self.quant_config,
                layer_index=self.layer_id,
                prefix=add_prefix("mlp", prefix),
                alt_stream=self.alt_stream,
                is_nextn=self.is_nextn,
            )
        return super().resolve_mlp(prefix)

    def forward_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        ctx: ForwardContext,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
    ) -> torch.Tensor:
        if not self._moe_uses_deepep:
            return super().forward_mlp(
                hidden_states,
                residual,
                ctx,
                num_global_tokens,
                max_num_tokens_per_gpu,
            )

        # Under replicated-row layouts (pure TP/EP, or an unsharded forward on
        # a QCP model such as warmup or MTP decode steps), every attention-TP
        # rank holds the same full rows. Slice to disjoint per-rank shares
        # before DeepEP so tokens are dispatched once rather than tp_size times,
        # then all-gather the complete per-rank outputs back to full rows.
        # Under sharded QCP extends, Attention DP, or RSAG (e.g. DP4/TP2/EP8),
        # each rank already holds disjoint rows and enters DeepEP directly.
        replicated = (
            _active_query_shard(ctx) is None
            and self.mapping.has_attn_tp
            and self.comm_manager.use_all_reduce(is_moe=True)
        )
        if replicated:
            hidden_states = self.comm_manager.slice_scattered_rows(hidden_states, ctx)
        hidden_states = self.mlp.forward_deepep(
            hidden_states,
            num_global_tokens,
            max_num_tokens_per_gpu,
            ctx,
        )
        if replicated:
            hidden_states = self.comm_manager.gather_scattered_rows(hidden_states, ctx)
        return hidden_states

    def narrow_residual(
        self, residual: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None:
            return residual
        shard = _active_query_shard(ctx)
        gather_ids = shard.local_sampled_index if shard is not None else ctx.gather_ids
        return residual.index_select(0, gather_ids)

    def forward_idle_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> None:
        if self.self_attn.has_head_tp:
            self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                comm_manager=self.comm_manager,
            )
        # No rows, but the tap and its gather stay aligned across ranks.
        capture_layer_input(self.comm_manager, hidden_states, ctx, aux_hidden_states)


class GlmMoeDsaModel(DeepseekV3Model):
    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.mapping = mapping
        self.vocab_size = config.vocab_size

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.alt_stream = torch.cuda.Stream()
        self.layers = nn.ModuleList(
            [
                GlmMoeDsaDecoderLayer(
                    config,
                    layer_id,
                    mapping=self.mapping,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                    alt_stream=self.alt_stream,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers_to_capture: set = set()
        # DFLASH: each capture layer's positional tap index.
        self._dflash_capture_idx_map: dict[int, int] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        if input_embeds is not None:
            hidden_states = input_embeds
        else:
            hidden_states = self.embed_tokens(input_ids, query_shard=ctx.query_shard)
        residual = None
        aux_hidden_states = [] if self.layers_to_capture else None
        for i in range(len(self.layers)):
            layer = self.layers[i]
            capture = i in self.layers_to_capture
            hidden_states, residual = layer(
                positions,
                hidden_states,
                ctx,
                residual,
                aux_hidden_states=aux_hidden_states if capture else None,
            )
            if capture and ctx.target_capture_sink is not None:
                notify_target_capture(
                    ctx.target_capture_sink,
                    self._dflash_capture_idx_map,
                    i,
                    aux_hidden_states,
                )
        if not ctx.forward_mode.is_idle():
            hidden_states, _ = layer.comm_manager.final_norm(
                hidden_states, residual, ctx, self.norm
            )
        return hidden_states, aux_hidden_states


def pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn) -> None:
    """Pad one attention module's fused QKV-A projection output dim to 128.

    The FP8 block-scale dense GEMM (deep_gemm / default ``mm`` path) returns NaN
    when the output dim ``N`` is not a multiple of the 128 scale block. GLM-5.1's
    fused QKV-A projection has ``N = q_lora_rank + kv_lora_rank + qk_rope_head_dim``
    (e.g. 2624), which is not 128-aligned, so attention output goes NaN. We
    zero-pad the FP8 weight rows up to the next 128 multiple;
    ``weight_scale_inv`` already has ``ceil(N/128)`` row blocks (covering the
    padded rows) and the downstream ``qkv.split(...)`` drops the padding rows, so
    real outputs are unchanged. No-op for bf16 weights or already-aligned ``N``.

    Shared by the main model (per decoder layer) and the NextN draft model (its
    single DSA decoder), both of which carry the same fused QKV-A projection.

    Args:
        attn: A GLM DSA attention module exposing ``fused_qkv_a_proj_with_mqa``.
    """
    fp8_dtypes = (torch.float8_e4m3fn, getattr(torch, "float8_e4m3fnuz", None))
    fp8_dtypes = tuple(d for d in fp8_dtypes if d is not None)
    proj = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    weight = getattr(proj, "weight", None)
    if weight is None or weight.dtype not in fp8_dtypes:
        return
    n = weight.shape[0]
    if n % 128 == 0:
        return
    n_pad = ((n + 127) // 128) * 128
    pad = weight.new_zeros(n_pad - n, weight.shape[1])
    padded = torch.nn.Parameter(
        torch.cat([weight.data, pad], dim=0), requires_grad=False
    )
    # Keep the attributes the quant method attached (``weight_loader``,
    # ``input_dim`` / ``output_dim``, ...): a live weight update streams the
    # q_a / kv_a shards into this parameter by row offset through
    # ``weight_loader``, and the padding rows stay zero.
    set_weight_attrs(padded, dict(vars(weight)))
    proj.weight = padded


def load_fused_indexer_projection(
    name: str,
    loaded_weight: torch.Tensor,
    *,
    params_dict: dict[str, torch.Tensor],
    modules_dict: dict[str, nn.Module],
    pending_fp8_wk: dict[str, dict[str, torch.Tensor]],
    loaded_shards: dict[str, set[int]],
    weight_block_size: list[int] | None,
) -> None:
    """Copy an indexer ``wk`` / ``weights_proj`` checkpoint tensor into shard
    0 / 1 of the bf16 fused ``wk_weights_proj``.

    An FP8 ``wk`` and its ``weight_scale_inv`` wait in ``pending_fp8_wk`` for
    each other, then load block-dequantized. Once both shards of a module have
    loaded, its indexer switches to the fused projection.
    """
    if ".indexer.weights_proj.weight" in name:
        module_name, shard_id = name.rsplit(".weights_proj.weight", 1)[0], 1
    elif ".indexer.wk." in name:
        module_name, shard_id = name.rsplit(".wk.", 1)[0], 0
        is_fp8_weight = name.endswith(".weight") and loaded_weight.dtype in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        )
        if is_fp8_weight or "weight_scale_inv" in name:
            entry = pending_fp8_wk.setdefault(module_name, {})
            entry["weight" if is_fp8_weight else "scale"] = loaded_weight
            if len(entry) < 2 or weight_block_size is None:
                return
            del pending_fp8_wk[module_name]
            loaded_weight = block_dequant(
                entry["weight"], entry["scale"], list(weight_block_size)
            ).to(torch.bfloat16)
        elif not name.endswith(".weight"):
            return
    else:
        return

    param = params_dict.get(f"{module_name}.wk_weights_proj.weight")
    if param is None:
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight, shard_id)
    shards = loaded_shards.setdefault(module_name, set())
    shards.add(shard_id)
    module = modules_dict.get(module_name)
    if shards == {0, 1} and isinstance(module, GlmDsaIndexer):
        module.set_wk_weights_proj_loaded()


class GlmMoeDsaForCausalLM(DeepseekV3ForCausalLM):
    model_cls = GlmMoeDsaModel

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config,
            mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        self._init_indexer_pairing_state()

    def _init_indexer_pairing_state(self) -> None:
        """Declare the indexer pairing caches (also for subclasses that skip
        ``__init__``, such as the NextN draft)."""
        # FP8 indexer ``wk`` weight and block scale waiting for each other
        # before the bf16 fused projection shard is written; a live update
        # streams the checkpoint in chunks, so the pair may straddle a
        # ``load_weights`` call.
        self._pending_fp8_wk: dict[str, dict[str, torch.Tensor]] = {}
        # Fused indexer projection shards seen so far, per module; both must
        # arrive before the module switches to the fused path.
        self._loaded_fused_indexer_shards: dict[str, set[int]] = {}

    def begin_weight_update(self) -> None:
        super().begin_weight_update()
        self._pending_fp8_wk.clear()
        self._loaded_fused_indexer_shards.clear()

    def abort_weight_update(self) -> None:
        super().abort_weight_update()
        self._pending_fp8_wk.clear()
        self._loaded_fused_indexer_shards.clear()

    def end_weight_update(self) -> None:
        """Close the session; an FP8 indexer weight without its scale fails it.

        Raises:
            RuntimeError: An FP8 ``indexer.wk`` weight or its block scale was
                streamed without the other, so the bf16 fused projection still
                holds the previous values.
        """
        if self._pending_fp8_wk:
            unpaired = sorted(self._pending_fp8_wk)
            self.abort_weight_update()
            raise RuntimeError(
                f"{type(self).__name__}: the update streamed an FP8 indexer wk "
                f"weight or scale without its partner for {unpaired}"
            )
        super().end_weight_update()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Quark MXFP4 checkpoints name block-FP8 weight scales
        # ``weight_scale``; the loaders below read ``weight_scale_inv``.
        weights = preprocess_mxfp4_checkpoint_weights(
            weights, self.quant_config, dequantize_mxfp4_module=lambda module: False
        )
        params_dict = dict(self.named_parameters())
        modules_dict = dict(self.named_modules())
        pending_fp8_wk = self._pending_fp8_wk
        loaded_fused_indexer_shards = self._loaded_fused_indexer_shards
        # ``get_param`` remaps checkpoint names; report the parameter's own.
        param_names = {id(param): name for name, param in params_dict.items()}
        loaded: set[str] = set()

        def base_weights():
            for name, loaded_weight in weights:
                layer_id = get_layer_id(name)
                if layer_id is not None and layer_id >= self.config.num_hidden_layers:
                    continue
                if "rotary_emb.inv_freq" in name:
                    continue
                if ".indexer." not in name:
                    yield name, loaded_weight
                    continue

                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = self.get_param(params_dict, name)
                if param is None:
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded.add(param_names[id(param)])
                load_fused_indexer_projection(
                    name,
                    loaded_weight,
                    params_dict=params_dict,
                    modules_dict=modules_dict,
                    pending_fp8_wk=pending_fp8_wk,
                    loaded_shards=loaded_fused_indexer_shards,
                    weight_block_size=getattr(
                        self.quant_config, "weight_block_size", None
                    ),
                )

        loaded |= super().load_weights(base_weights())
        self._pad_fused_qkv_a_proj_for_fp8_blockscale()
        return loaded

    def _pad_fused_qkv_a_proj_for_fp8_blockscale(self) -> None:
        """Pad each decoder layer's fused QKV-A projection to a 128-multiple.

        See :func:`pad_fused_qkv_a_proj_weight_for_fp8_blockscale` for why this
        is needed (FP8 block-scale GEMM returns NaN for non-128-aligned ``N``).
        """
        for layer in getattr(self.model, "layers", []):
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                pad_fused_qkv_a_proj_weight_for_fp8_blockscale(attn)


EntryClass = [GlmMoeDsaForCausalLM]
