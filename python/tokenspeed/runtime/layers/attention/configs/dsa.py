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

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from tokenspeed_kernel.platform import current_platform

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.configs.numerics import BITWISE_ENVELOPES
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kernel_page_sizes import (
    DSA_SPARSE_PAGE_SIZE,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import FULL_ATTENTION
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import ServerArgs

_INDEX_K_FP8_GROUP_SIZE = 128
_INDEX_K_SCALE_BYTES = torch._utils._element_size(torch.float32)

# Storage of the indexer's key rows (``tokenspeed_kernel`` DSA README, "Index-K
# plane formats"): ``fp8_scaled`` packs FP8 keys with one fp32 scale per 128
# elements into uint8 rows and is what the in-tree scoring leaves read;
# ``bf16`` keeps the keys as the indexer produced them, no scale plane. The
# model config selects one (``index_k_format``); the pool writes exactly that
# layout and the top-k facades read it off the plane's dtype, so a plane is
# never converted on the way in or out. ``mxfp4`` packs E2M1 keys with one
# UE8M0 scale per 32 elements (DSV4.1's 68-byte index rows) into uint8 rows;
# its dtype is fp8_scaled's, so every reader names it explicitly.
INDEX_K_FORMATS = ("fp8_scaled", "bf16", "mxfp4")
_INDEX_K_PLANE_DTYPES = {
    "fp8_scaled": torch.uint8,
    "bf16": torch.bfloat16,
    "mxfp4": torch.uint8,
}
_INDEX_K_MXFP4_GROUP_SIZE = 32


def index_k_plane_dtype(index_k_format: str) -> torch.dtype:
    """The storage dtype of an index-K plane in ``index_k_format``."""
    if index_k_format not in _INDEX_K_PLANE_DTYPES:
        raise ValueError(
            f"index_k_format must be one of {list(INDEX_K_FORMATS)}, got "
            f"{index_k_format!r}"
        )
    return _INDEX_K_PLANE_DTYPES[index_k_format]


def dsa_index_k_row_bytes(index_head_dim: int) -> int:
    """Bytes of one ``fp8_scaled`` index-K row (FP8 keys plus fp32 scales)."""
    if index_head_dim <= 0 or index_head_dim % _INDEX_K_FP8_GROUP_SIZE != 0:
        raise ValueError(
            f"DSA index_head_dim must be a positive multiple of {_INDEX_K_FP8_GROUP_SIZE}, got {index_head_dim}"
        )
    return (
        index_head_dim
        + index_head_dim // _INDEX_K_FP8_GROUP_SIZE * _INDEX_K_SCALE_BYTES
    )


def index_k_row_bytes(index_head_dim: int, index_k_format: str) -> int:
    """Bytes of one index-K row in ``index_k_format``."""
    if index_k_format == "fp8_scaled":
        return dsa_index_k_row_bytes(index_head_dim)
    if index_k_format == "mxfp4":
        if index_head_dim <= 0 or index_head_dim % _INDEX_K_MXFP4_GROUP_SIZE:
            raise ValueError(
                f"mxfp4 index_head_dim must be a positive multiple of "
                f"{_INDEX_K_MXFP4_GROUP_SIZE}, got {index_head_dim}"
            )
        return index_head_dim // 2 + index_head_dim // _INDEX_K_MXFP4_GROUP_SIZE
    return index_head_dim * torch._utils._element_size(
        index_k_plane_dtype(index_k_format)
    )


def dsa_history_gather_workspace_rows(max_model_len: int, *, page_size: int) -> int:
    """Rows of the query-context-parallel history gather workspace.

    One request's whole history (``max_model_len`` rows), rounded up to whole
    kernel pages: the sharded extend arm hands ``dsa_prefill`` each group's
    gathered rows as a flat ``[slots, dim]`` cache, and the paged solutions
    view such a buffer as ``[slots / page_size, page_size, dim]``, so the view
    every solution takes must be a whole number of pages. The rows past a
    group's history are never selected.

    Args:
        max_model_len: Longest history a request can have.
        page_size: The DSA leaf's kernel page size.
    """
    if max_model_len <= 0:
        raise ValueError("history workspace needs a positive max_model_len")
    if page_size <= 0:
        raise ValueError("history workspace needs a positive kernel page size")
    return -(-int(max_model_len) // int(page_size)) * int(page_size)


def dsa_kernel_page_size(config: AttnConfig) -> int:
    """The kernel page size the GPU DSA leaf runs at under ``config``: the
    explicit override, else the sparse kernels' fixed page
    (``DSABackend.resolve_kernel_page_size`` makes the same choice)."""
    if config.kernel_page_size is not None:
        return int(config.kernel_page_size)
    return DSA_SPARSE_PAGE_SIZE


def dsa_history_gather_page_size(config: AttnConfig) -> int:
    """The kernel page size the history gather workspace rounds rows to."""
    return dsa_kernel_page_size(config)


def dsa_kv_cache_row_elements(config: AttnConfig) -> int:
    """Stored elements per latent row, including packed scales and padding."""
    spec = config.component(DSAConfig)
    if spec is None:
        raise ValueError("latent row geometry requires a DSA component")
    return spec.cache_row_elements(config)


def dsa_history_gather_workspace_bytes(
    config: AttnConfig, *, max_model_len: int
) -> int:
    """Bytes of the query-context-parallel history gather workspace.

    One whole history (``max_model_len`` rows, padded to kernel pages by
    :func:`dsa_history_gather_workspace_rows`) of latent rows in the KV cache
    dtype, index-K rows packed in the plane's own format
    (:func:`index_k_row_bytes` of ``spec.index_k_format``: FP8 keys with
    their scales, or bf16 keys), and ``int64`` identity workspace slots
    (``[0, ..., rows - 1]``) reused by query-sharded prefill top-k; a KVP
    prefill over gathered histories (:func:`dsa_kvp_history_prefill`) does not
    use identity slots and shares one buffer between latent and index-K rows,
    so it holds the wider of the two. The sharded extend arm gathers each
    request group's history into it, so a request's history may never exceed
    the model length. ``DSABackend.preallocate_history_gather_workspace``
    allocates exactly these bytes.
    """
    spec = config.component(DSAConfig)
    if spec is None:
        raise ValueError("the history gather workspace is a DSA quantity")
    rows = dsa_history_gather_workspace_rows(
        max_model_len, page_size=dsa_history_gather_page_size(config)
    )
    kv_bytes = (
        dsa_kv_cache_row_elements(config)
        * torch.tensor([], dtype=config.kv_cache_dtype).element_size()
    )
    row_bytes = index_k_row_bytes(spec.index_head_dim, spec.index_k_format)
    if dsa_kvp_history_prefill(config):
        return rows * max(kv_bytes, row_bytes)
    return rows * (kv_bytes + row_bytes + torch.int64.itemsize)


def dsa_kvp_history_prefill(config: AttnConfig) -> bool:
    """Whether the target DSA leaf runs its KVP prefill over gathered
    histories, and so needs the history gather workspace: each rank gathers
    the chunk's history pages from their owners and scores and attends them
    with its own attention-TP heads, as an unsharded cache would, in place of
    the sharded arm's query gather and partials exchange.

    The target over KVP pages without query context parallelism (which has
    its own sharded arm) on AMD GPUs, where it is validated; NVIDIA and the
    Ascend leaf keep their KVP prefill. A bitwise envelope keeps the sharded
    arm too: this one attends each row in one pass where the sharded arm
    merges per-owner partials, so it rounds differently."""
    if config.qcp_size > 1 or config.kvp_size == 1:
        return False
    if config.component(DSAConfig) is None or config.is_draft:
        return False
    if not current_platform().is_amd:
        return False
    return global_server_args_dict["numerics"] not in BITWISE_ENVELOPES


def dsa_padded_prefill_replay(
    server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
) -> bool:
    """Whether the DSA target replays breakable prefill graphs (padded to a
    token bucket) with its DSA attention at eager breaks.

    The model declares the contract (``dsa_padded_prefill_replay``: every DSA
    operation sits in one eager break that narrows a padded replay to its live
    rows). The target admits it without pipeline stages, on the PD prefill role
    with layerwise KV transfer off (its step counter turns the inline KDA route
    off), and on the aggregated role, where a mixed round's decode rows ride in
    the narrowed break with the extend's. ``--disable-prefill-graph`` turns it
    off.
    """
    if server_args.disaggregation_mode == "prefill":
        role_admits = server_args.disaggregation_layerwise_interval <= 0
    elif server_args.disaggregation_mode == "null":
        role_admits = True
    else:
        role_admits = False
    return (
        model_config.dsa_padded_prefill_replay
        and not is_draft
        and role_admits
        and server_args.pipeline_parallel_size == 1
        and not server_args.disable_prefill_graph
    )


def dsa_layer_skips_indexer(hf_config, layer_id: int | None) -> bool:
    """Whether ``layer_id`` reuses a prior layer's indexer selection and owns
    no indexer of its own."""
    if layer_id is None:
        return False
    indexer_types = getattr(hf_config, "indexer_types", None)
    if indexer_types is not None and layer_id < len(indexer_types):
        return indexer_types[layer_id] in ("S", "shared")
    pattern = getattr(hf_config, "index_topk_pattern", None)
    if pattern is not None and layer_id < len(pattern):
        return pattern[layer_id] in ("S", "shared")
    freq = int(getattr(hf_config, "index_topk_freq", 1) or 1)
    if freq <= 1:
        return False
    offset = getattr(hf_config, "index_skip_topk_offset", None)
    if offset is None:
        return max(layer_id - 1, 0) % freq != 0
    if offset <= 0:
        raise ValueError(
            "index_skip_topk_offset must be positive; offset <= 0 marks "
            "layer 0 as shared with no prior top-k to reuse"
        )
    return max(layer_id - offset + 1, 0) % freq != 0


_DSA_CACHE_LAYER_TYPES = frozenset({FULL_ATTENTION, "deepseek_sparse_attention"})


def resolve_dsa_index_k_layer_ids(
    hf_config,
    *,
    num_layers: int,
    is_draft: bool,
    cache_layer_types: tuple[str, ...] = (),
) -> frozenset[int] | None:
    """Local layer ids that own a DSA indexer and require an index-K plane.

    Returns ``None`` when every layer on this model side owns an index-K plane
    (NextN / draft layers always instantiate their own indexer; models without
    shared-indexer or non-DSA hybrid layers also return ``None``). Returns a
    strict subset ``frozenset`` when some layers are non-DSA (e.g.
    ``"linear_attention"`` / ``"sliding_attention"`` in hybrid models) or reuse
    an earlier layer's top-k selection (e.g. GLM-5.3's 21 ``"full"`` target
    layers out of 78).
    """
    if is_draft or num_layers <= 0 or hf_config is None:
        return None
    kept = frozenset(
        layer_id
        for layer_id in range(num_layers)
        if (
            not cache_layer_types
            or layer_id >= len(cache_layer_types)
            or cache_layer_types[layer_id] in _DSA_CACHE_LAYER_TYPES
        )
        and not dsa_layer_skips_indexer(hf_config, layer_id)
    )
    if len(kept) == num_layers:
        return None
    return kept


@dataclass(kw_only=True)
class DSAConfig(MLAConfig):
    is_dsa: ClassVar[bool] = True
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    # Storage of the index-key plane, one of INDEX_K_FORMATS.
    index_k_format: str
    indexer_logits_dtype: torch.dtype
    index_kpool: int | None = None
    # The DSA leaf admits breakable prefill graphs (dsa_padded_prefill_replay).
    padded_prefill_replay: bool = False
    # Local layer ids that own an indexer and store an index-K plane; None means
    # every layer on this model side stores an index-K plane.
    index_k_layer_ids: frozenset[int] | None = None
    # Total attention layers on this model side when index_k_layer_ids is a
    # strict subset, used to amortize index-K bytes per layer in cache_cell_size.
    num_index_k_total_layers: int | None = None

    def __post_init__(self) -> None:
        # None is a DSA configure-attention hook that named no plane.
        index_k_plane_dtype(self.index_k_format)
        if self.index_topk < 0:
            raise ValueError(f"index_topk must be nonnegative, got {self.index_topk}")
        if self.index_k_layer_ids is not None:
            if any(
                isinstance(layer_id, bool)
                or not isinstance(layer_id, int)
                or layer_id < 0
                for layer_id in self.index_k_layer_ids
            ):
                raise ValueError(
                    "index_k_layer_ids must contain non-negative integer layer ids"
                )
        if self.num_index_k_total_layers is not None:
            if (
                isinstance(self.num_index_k_total_layers, bool)
                or not isinstance(self.num_index_k_total_layers, int)
                or self.num_index_k_total_layers <= 0
            ):
                raise ValueError(
                    "num_index_k_total_layers must be a positive integer, got "
                    f"{self.num_index_k_total_layers!r}"
                )
            if self.index_k_layer_ids is not None and any(
                layer_id >= self.num_index_k_total_layers
                for layer_id in self.index_k_layer_ids
            ):
                raise ValueError(
                    "index_k_layer_ids contains a layer id outside "
                    f"[0, {self.num_index_k_total_layers})"
                )

    def has_index_k_layer(self, local_layer_id: int) -> bool:
        """Whether ``local_layer_id`` owns an indexer and needs an index-K plane."""
        return (
            self.index_k_layer_ids is None or local_layer_id in self.index_k_layer_ids
        )

    @classmethod
    def _spec_kwargs(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
    ) -> dict:
        mla_kwargs = super()._spec_kwargs(server_args, model_config, is_draft)
        hf_text = model_config.hf_text_config
        mla_config = (
            hf_text
            if hf_text is not None and hasattr(hf_text, "kv_lora_rank")
            else model_config.hf_config
        )
        num_layers = int(model_config.num_attention_layers or 0)
        cache_layer_types = tuple(mla_kwargs["cache_layer_types"])
        if not cache_layer_types and not is_draft and mla_config is not None:
            cache_layer_types = tuple(
                getattr(mla_config, "cache_layer_types", None)
                or getattr(mla_config, "layer_types", None)
                or ()
            )
        index_k_layer_ids = resolve_dsa_index_k_layer_ids(
            mla_config,
            num_layers=num_layers,
            is_draft=is_draft,
            cache_layer_types=cache_layer_types,
        )
        return dict(
            **mla_kwargs,
            index_topk=model_config.index_topk,
            index_head_dim=model_config.index_head_dim,
            index_n_heads=model_config.index_n_heads,
            # Named by the model's configure-attention hook: the in-tree hook
            # keeps the FP8-with-scale rows every in-tree scoring leaf reads; a
            # plugin that scores the checkpoint's bf16 keys names "bf16".
            index_k_format=model_config.index_k_format,
            indexer_logits_dtype={"float32": torch.float32, "bfloat16": torch.bfloat16}[
                server_args.indexer_logits_dtype
            ],
            index_kpool=getattr(model_config, "index_kpool", None),
            padded_prefill_replay=dsa_padded_prefill_replay(
                server_args, model_config, is_draft
            ),
            index_k_layer_ids=index_k_layer_ids,
            num_index_k_total_layers=(
                num_layers if index_k_layer_ids is not None else None
            ),
        )

    @classmethod
    def generate(
        cls,
        server_args: ServerArgs,
        model_config: ModelConfig,
        is_draft: bool = False,
    ) -> AttnConfig:
        config = super().generate(server_args, model_config, is_draft)
        if config.kv_cache_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            platform = current_platform()
            if not (platform.is_blackwell_plus or platform.is_cdna4_plus):
                raise ValueError(
                    "GLM DSA FP8 KV cache currently requires NVIDIA Blackwell "
                    "or AMD CDNA4 sparse attention support; use --kv-cache-dtype "
                    "auto or bfloat16 on this platform, got "
                    f"{server_args.kv_cache_dtype}."
                )
        return config

    def cache_cell_size(self, config: AttnConfig) -> int:
        index_k_cell_size = index_k_row_bytes(self.index_head_dim, self.index_k_format)
        if (
            self.index_k_layer_ids is not None
            and self.num_index_k_total_layers is not None
        ):
            index_k_cell_size = (
                index_k_cell_size * len(self.index_k_layer_ids)
                + self.num_index_k_total_layers
                - 1
            ) // self.num_index_k_total_layers
        return super().cache_cell_size(config) + index_k_cell_size
