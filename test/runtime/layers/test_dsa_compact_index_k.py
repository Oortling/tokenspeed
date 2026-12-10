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

"""Compact DSA index-K allocation: only indexer-bearing layers reserve planes."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from test.runtime.cache_pool_test_utils import make_pool
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.cache.transfer.layout import combine_cache_transfer_layouts
from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_history_gather_workspace_bytes,
    dsa_index_k_row_bytes,
    dsa_layer_skips_indexer,
    resolve_dsa_index_k_layer_ids,
)
from tokenspeed.runtime.layers.attention.kv_cache.dsa import DSATokenToKVPool
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    OrdinaryRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
    cache_field_placement,
    pipeline_cache_ownership,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import pack
from tokenspeed.runtime.models.glm5 import _glm_dsa_skip_indexer_topk
from tokenspeed.runtime.pd.cache_protocol import (
    build_arena_cache_transfer_contract,
    build_cache_fields_by_producer_step,
)

register_cuda_ci(est_time=5, suite="runtime-1gpu")

_PAGE_SIZE = 64
_KV_LORA_RANK = 512
_QK_ROPE_DIM = 64
_KV_CACHE_DIM = _KV_LORA_RANK + _QK_ROPE_DIM
_INDEX_HEAD_DIM = 128
_INDEX_K_ROW_BYTES = dsa_index_k_row_bytes(_INDEX_HEAD_DIM)  # 132

_GLM53_NUM_LAYERS = 78
_GLM53_INDEXER_TYPES = [
    "full" if max(layer_id - 3 + 1, 0) % 4 == 0 else "shared"
    for layer_id in range(_GLM53_NUM_LAYERS)
]
_GLM53_EXPECTED_FULL = frozenset(
    {
        0,
        1,
        2,
        6,
        10,
        14,
        18,
        22,
        26,
        30,
        34,
        38,
        42,
        46,
        50,
        54,
        58,
        62,
        66,
        70,
        74,
    }
)


def _dsa_spec(
    *,
    index_k_layer_ids: frozenset[int] | None = None,
    num_index_k_total_layers: int | None = None,
) -> DSAConfig:
    return DSAConfig(
        backend_name="dsa",
        num_attention_heads=64,
        num_kv_heads=64,
        attn_tp_size=1,
        head_dim=192,
        kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=128,
        qk_rope_head_dim=_QK_ROPE_DIM,
        v_head_dim=128,
        scaling=1.0,
        kv_cache_dim=_KV_CACHE_DIM,
        index_topk=2048,
        index_head_dim=_INDEX_HEAD_DIM,
        index_n_heads=32,
        index_k_format="fp8_scaled",
        indexer_logits_dtype=torch.float32,
        index_k_layer_ids=index_k_layer_ids,
        num_index_k_total_layers=num_index_k_total_layers,
    )


def _attn_config(
    spec: DSAConfig,
    *,
    is_draft: bool = False,
    kvp_size: int = 1,
    qcp_size: int = 1,
    pd_disaggregation_enabled: bool = False,
    device: str = "cpu",
) -> AttnConfig:
    return AttnConfig(
        device=device,
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_quant_method="none",
        context_len=256,
        max_bs=2,
        max_resident_requests=2,
        kernel_page_size=_PAGE_SIZE,
        pd_disaggregation_enabled=pd_disaggregation_enabled,
        is_draft=is_draft,
        kvp_size=kvp_size,
        kvp_rank=0,
        kvp_group=tuple(range(kvp_size)),
        qcp_size=qcp_size,
        qcp_rank=0,
        qcp_group=tuple(range(qcp_size)),
        components=(spec,),
    )


def _recipe(
    *,
    num_target_layers: int,
    target_config: AttnConfig,
    num_draft_layers: int = 0,
    draft_config: AttnConfig | None = None,
    num_lcm_blocks: int = 2,
) -> OrdinaryRecipe:
    return OrdinaryRecipe(
        family="dsa",
        server_args=SimpleNamespace(
            max_total_tokens=num_lcm_blocks * _PAGE_SIZE,
            kv_offload_config=None,
        ),
        model_config=SimpleNamespace(num_attention_layers=num_target_layers),
        attn_config=target_config,
        draft_model_config=(
            SimpleNamespace(num_attention_layers=num_draft_layers)
            if draft_config is not None
            else None
        ),
        draft_attn_config=draft_config,
        cache_budget_bytes=1 << 30,
        probe_batch_rows=None,
        decode_input_tokens=1,
        overlap_schedule_depth=0,
    )


def test_resolve_dsa_index_k_layer_ids_matches_glm5_skip_rules() -> None:
    assert _glm_dsa_skip_indexer_topk is dsa_layer_skips_indexer
    assert (
        dsa_layer_skips_indexer(SimpleNamespace(indexer_types=["shared"]), None)
        is False
    )
    configs = [
        # GLM-5.3 explicit indexer_types (21 full / 57 shared)
        SimpleNamespace(indexer_types=_GLM53_INDEXER_TYPES),
        # Short "F"/"S" shorthand
        SimpleNamespace(indexer_types=["F", "S", "S", "F", "S"]),
        # index_topk_pattern fallback
        SimpleNamespace(index_topk_pattern=["F", "shared", "F", "S"]),
        # index_topk_freq + explicit offset (matches GLM-5.3 exactly)
        SimpleNamespace(index_topk_freq=4, index_skip_topk_offset=3),
        # index_topk_freq with default offset=None
        SimpleNamespace(index_topk_freq=3),
        # DeepSeek-V3.2 / Kimi-K3.1: no shared layers
        SimpleNamespace(),
        SimpleNamespace(index_topk_freq=1),
        SimpleNamespace(indexer_types=["full"] * 8),
    ]
    for hf_cfg in configs:
        num_layers = (
            _GLM53_NUM_LAYERS
            if getattr(hf_cfg, "indexer_types", None) is _GLM53_INDEXER_TYPES
            or getattr(hf_cfg, "index_topk_freq", 1) == 4
            else 8
        )
        expected = frozenset(
            layer_id
            for layer_id in range(num_layers)
            if not _glm_dsa_skip_indexer_topk(hf_cfg, layer_id)
        )
        resolved = resolve_dsa_index_k_layer_ids(
            hf_cfg, num_layers=num_layers, is_draft=False
        )
        if len(expected) == num_layers:
            assert resolved is None
        else:
            assert resolved == expected

        # NextN / draft layers always own an indexer regardless of target config.
        assert (
            resolve_dsa_index_k_layer_ids(hf_cfg, num_layers=1, is_draft=True) is None
        )

    assert (
        resolve_dsa_index_k_layer_ids(
            SimpleNamespace(indexer_types=_GLM53_INDEXER_TYPES),
            num_layers=_GLM53_NUM_LAYERS,
            is_draft=False,
        )
        == _GLM53_EXPECTED_FULL
    )
    assert (
        resolve_dsa_index_k_layer_ids(
            SimpleNamespace(index_topk_freq=4, index_skip_topk_offset=3),
            num_layers=_GLM53_NUM_LAYERS,
            is_draft=False,
        )
        == _GLM53_EXPECTED_FULL
    )
    with pytest.raises(ValueError, match="index_skip_topk_offset must be positive"):
        resolve_dsa_index_k_layer_ids(
            SimpleNamespace(index_topk_freq=4, index_skip_topk_offset=0),
            num_layers=8,
            is_draft=False,
        )


def test_dsa_spec_kwargs_and_validation() -> None:
    glm53_hf = SimpleNamespace(
        kv_lora_rank=_KV_LORA_RANK,
        indexer_types=_GLM53_INDEXER_TYPES,
    )
    model_config = SimpleNamespace(
        hf_config=glm53_hf,
        hf_text_config=glm53_hf,
        num_attention_layers=_GLM53_NUM_LAYERS,
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=192,
        kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=128,
        qk_rope_head_dim=_QK_ROPE_DIM,
        v_head_dim=128,
        scaling=1.0,
        index_topk=2048,
        index_head_dim=_INDEX_HEAD_DIM,
        index_n_heads=32,
        index_k_format="fp8_scaled",
        dsa_padded_prefill_replay=False,
    )
    server_args = SimpleNamespace(
        attention_backend="dsa",
        drafter_attention_backend="dsa",
        attn_tp_size=1,
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1)),
        min_kv_split=None,
        indexer_logits_dtype="float32",
        speculative_algorithm="NEXTN",
        disaggregation_mode="null",
        disaggregation_layerwise_interval=1,
        pipeline_parallel_size=1,
        disable_prefill_graph=False,
    )

    target_kwargs = DSAConfig._spec_kwargs(server_args, model_config, is_draft=False)
    assert target_kwargs["index_k_layer_ids"] == _GLM53_EXPECTED_FULL
    assert target_kwargs["num_index_k_total_layers"] == _GLM53_NUM_LAYERS

    # Fallback to hf_config when hf_text_config lacks kv_lora_rank.
    fallback_model_config = SimpleNamespace(**vars(model_config))
    fallback_model_config.hf_text_config = SimpleNamespace()
    fallback_kwargs = DSAConfig._spec_kwargs(
        server_args, fallback_model_config, is_draft=False
    )
    assert fallback_kwargs["index_k_layer_ids"] == _GLM53_EXPECTED_FULL
    assert fallback_kwargs["num_index_k_total_layers"] == _GLM53_NUM_LAYERS

    draft_model_config = SimpleNamespace(**vars(model_config))
    draft_model_config.num_attention_layers = 1
    draft_kwargs = DSAConfig._spec_kwargs(
        server_args, draft_model_config, is_draft=True
    )
    assert draft_kwargs["index_k_layer_ids"] is None
    assert draft_kwargs["num_index_k_total_layers"] is None

    assert resolve_dsa_index_k_layer_ids(None, num_layers=8, is_draft=False) is None
    assert resolve_dsa_index_k_layer_ids(glm53_hf, num_layers=0, is_draft=False) is None

    # Empty subset and unamortized subset cache_cell_size edge cases.
    empty_spec = _dsa_spec(index_k_layer_ids=frozenset(), num_index_k_total_layers=4)
    assert empty_spec.cache_cell_size(_attn_config(empty_spec)) == _KV_CACHE_DIM * 2
    unamortized_spec = _dsa_spec(
        index_k_layer_ids=frozenset({0}), num_index_k_total_layers=None
    )
    assert unamortized_spec.cache_cell_size(_attn_config(unamortized_spec)) == (
        _KV_CACHE_DIM * 2 + _INDEX_K_ROW_BYTES
    )

    # Validation checks on invalid layer ids / total layers.
    with pytest.raises(ValueError, match="non-negative integer"):
        _dsa_spec(index_k_layer_ids=frozenset({-1}))
    with pytest.raises(ValueError, match="non-negative integer"):
        _dsa_spec(index_k_layer_ids=frozenset({True}))
    with pytest.raises(ValueError, match="positive integer"):
        _dsa_spec(index_k_layer_ids=frozenset({0}), num_index_k_total_layers=0)
    with pytest.raises(ValueError, match="positive integer"):
        _dsa_spec(index_k_layer_ids=frozenset({0}), num_index_k_total_layers=True)
    with pytest.raises(ValueError, match="outside"):
        _dsa_spec(index_k_layer_ids=frozenset({0, 4}), num_index_k_total_layers=4)


def test_glm53_target_and_nextn_compact_22l_layout_and_bytes() -> None:
    target_spec = _dsa_spec(
        index_k_layer_ids=_GLM53_EXPECTED_FULL,
        num_index_k_total_layers=_GLM53_NUM_LAYERS,
    )
    draft_spec = _dsa_spec(index_k_layer_ids=None)
    target_cfg = _attn_config(target_spec, is_draft=False)
    draft_cfg = _attn_config(draft_spec, is_draft=True)

    # Amortized cache_cell_size mirrors MSAConfig (ceiling per-layer index_k bytes).
    assert target_spec.cache_cell_size(target_cfg) == (
        _KV_CACHE_DIM * 2 + (_INDEX_K_ROW_BYTES * 21 + 78 - 1) // 78
    )
    assert draft_spec.cache_cell_size(draft_cfg) == (
        _KV_CACHE_DIM * 2 + _INDEX_K_ROW_BYTES
    )

    recipe = _recipe(
        num_target_layers=_GLM53_NUM_LAYERS,
        target_config=target_cfg,
        num_draft_layers=1,
        draft_config=draft_cfg,
        num_lcm_blocks=2,
    )
    groups = recipe.groups()
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )
    field_ids = {field.field_id for field in layout.fields}
    index_k_layers = {
        int(fid.split(".")[1]) for fid in field_ids if fid.endswith(".index_k")
    }
    latent_layers = {
        int(fid.split(".")[1]) for fid in field_ids if fid.endswith(".latent_kv")
    }

    assert latent_layers == set(range(79))
    assert index_k_layers == _GLM53_EXPECTED_FULL | {78}
    assert len(index_k_layers) == 22

    # Exact lossless BF16 bytes per token: 79 * 1152 + 22 * 132 = 93,912 B/tok
    # (saves 57 * 132 = 7,524 B/tok vs dense 79L = 101,436 B/tok).
    expected_bytes_per_tok = 79 * (_KV_CACHE_DIM * 2) + 22 * _INDEX_K_ROW_BYTES
    assert expected_bytes_per_tok == 93_912
    assert layout.lcm_block_bytes == _PAGE_SIZE * expected_bytes_per_tok

    # DeepSeek-V3.2 / unshared config keeps all layers.
    dense_spec = _dsa_spec(index_k_layer_ids=None)
    dense_cfg = _attn_config(dense_spec, is_draft=False)
    dense_recipe = _recipe(
        num_target_layers=6,
        target_config=dense_cfg,
        num_draft_layers=0,
        draft_config=None,
        num_lcm_blocks=2,
    )
    dense_groups = dense_recipe.groups()
    dense_layout = pack(
        dense_groups,
        prefix_granularity=dense_recipe.prefix_granularity,
        cache_blocks_per_lcm_block=dense_recipe.packing(dense_groups),
        alignment=dense_recipe.alignment,
        max_padding_fraction=dense_recipe.max_padding_fraction,
    )
    dense_index_k = {
        int(f.field_id.split(".")[1])
        for f in dense_layout.fields
        if f.field_id.endswith(".index_k")
    }
    assert dense_index_k == set(range(6))
    assert dense_layout.lcm_block_bytes == _PAGE_SIZE * 6 * (
        _KV_CACHE_DIM * 2 + _INDEX_K_ROW_BYTES
    )


def test_dsa_pool_handles_none_index_k_planes_and_transfer_contracts() -> None:
    # 6 target layers (full: 0, 1, 4; shared: 2, 3, 5) + 1 NextN draft layer (6).
    full_layers = frozenset({0, 1, 4})
    target_spec = _dsa_spec(index_k_layer_ids=full_layers, num_index_k_total_layers=6)
    draft_spec = _dsa_spec(index_k_layer_ids=None)
    target_cfg = _attn_config(target_spec, pd_disaggregation_enabled=True)
    draft_cfg = _attn_config(draft_spec, is_draft=True, pd_disaggregation_enabled=True)

    recipe = _recipe(
        num_target_layers=6,
        target_config=target_cfg,
        num_draft_layers=1,
        draft_config=draft_cfg,
        num_lcm_blocks=2,
    )
    groups = recipe.groups()
    specs = tuple(spec for spec, _ in groups)
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )
    plan = layout.bind(2)
    arena, target_pool = make_pool(
        DSATokenToKVPool,
        plan,
        device="cpu",
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=6,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        cache_group_specs=specs,
        token_capacity=2 * _PAGE_SIZE,
    )
    draft_pool = DSATokenToKVPool(
        arena=arena,
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=1,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        field_layer_offset=6,
    )

    for layer_id in range(6):
        assert target_pool.get_key_buffer(layer_id) is not None
        if layer_id in full_layers:
            assert target_pool.index_k_buffer[layer_id] is not None
            assert target_pool.get_index_k_buffer(layer_id).dtype == torch.uint8
        else:
            assert target_pool.index_k_buffer[layer_id] is None
            with pytest.raises(ValueError, match="has no DSA index-K plane"):
                target_pool.get_index_k_buffer(layer_id)
            with pytest.raises(ValueError, match="has no DSA index-K plane"):
                target_pool.gather_index_k_rows(
                    layer_id, torch.tensor([0]), index_k_format="fp8_scaled"
                )
            with pytest.raises(ValueError, match="has no DSA index-K plane"):
                target_pool.set_index_k_buffer(
                    layer_id,
                    torch.tensor([0]),
                    torch.zeros((1, _INDEX_HEAD_DIM), dtype=torch.bfloat16),
                    write_mask=None,
                )

    # Layerwise load tracker is NOT waited on for invalid shared-layer index_k access,
    # and IS waited on for valid indexer-bearing layers.
    waited: list[int] = []
    target_pool.register_layerwise_load_tracker(
        SimpleNamespace(wait_for_layer=waited.append)
    )
    with pytest.raises(ValueError, match="has no DSA index-K plane"):
        target_pool.get_index_k_buffer(2)
    assert waited == []
    _ = target_pool.get_index_k_buffer(4)
    assert waited == [4]

    # NextN draft view binds layer.6.index_k cleanly at local layer 0.
    assert draft_pool.get_index_k_buffer(0).dtype == torch.uint8

    # Pool byte totals match the shared arena exactly (no None crash).
    assert (
        target_pool.get_kv_size_bytes() + draft_pool.get_kv_size_bytes()
        == arena.buffer.nbytes
    )

    # L2 transfer layout + combined target/draft layout cover every planned field.
    target_l2 = target_pool.cache_transfer_layout()
    draft_l2 = draft_pool.cache_transfer_layout()
    combined_l2 = combine_cache_transfer_layouts(target_l2, draft_l2)
    assert [len(c) for c in target_l2.consumers] == [2, 2, 1, 1, 2, 1]
    assert [len(c) for c in draft_l2.consumers] == [2]
    assert len(combined_l2.consumers) == 7

    # PD transfer contract + producer schedule (PP=1 and PP=2 with shared-only slice).
    contract, _ = build_arena_cache_transfer_contract(arena)
    assert set(contract.field_addresses) == {f.field_id for f in plan.fields}
    owners = pipeline_cache_ownership(6, 1, ((0, 3), (3, 6)))
    resident, schedules = cache_field_placement(plan, owners)
    assert set(resident[0]) == {
        "layer.0.latent_kv",
        "layer.0.index_k",
        "layer.1.latent_kv",
        "layer.1.index_k",
        "layer.2.latent_kv",
    }
    assert set(resident[1]) == {
        "layer.3.latent_kv",
        "layer.4.latent_kv",
        "layer.4.index_k",
        "layer.5.latent_kv",
        "layer.6.latent_kv",
        "layer.6.index_k",
    }
    assert [set(step) for step in schedules[0]] == [
        {"layer.0.latent_kv", "layer.0.index_k"},
        {"layer.1.latent_kv", "layer.1.index_k"},
        {"layer.2.latent_kv"},
    ]
    assert [set(step) for step in schedules[1]] == [
        {"layer.3.latent_kv"},
        {"layer.4.latent_kv", "layer.4.index_k"},
        {"layer.5.latent_kv"},
        {"layer.6.latent_kv", "layer.6.index_k"},
    ]
    narrowed_stage0 = plan.narrow_to_layers(*owners[0].resident_cache_window)
    stage0_schedule = build_cache_fields_by_producer_step(
        narrowed_stage0, producer_fields_by_step=schedules[0]
    )
    assert stage0_schedule.step_count == 3
    narrowed_stage1 = plan.narrow_to_layers(*owners[1].resident_cache_window)
    stage1_schedule = build_cache_fields_by_producer_step(
        narrowed_stage1, producer_fields_by_step=schedules[1]
    )
    assert stage1_schedule.step_count == 4


def test_compact_index_k_preserves_qcp_workspace_and_heterogeneous_kvp_fields() -> None:
    # QCP=8 + KVP=8 Prefill vs DP8/KVP1 Decode must emit identical field_ids
    # while QCP still reserves its full single-history gather workspace.
    full_layers = frozenset({0, 1, 2, 6})
    p_spec = _dsa_spec(index_k_layer_ids=full_layers, num_index_k_total_layers=8)
    d_spec = _dsa_spec(index_k_layer_ids=full_layers, num_index_k_total_layers=8)
    p_cfg = _attn_config(
        p_spec,
        kvp_size=8,
        qcp_size=8,
        pd_disaggregation_enabled=True,
        device="cuda",
    )
    d_cfg = _attn_config(
        d_spec,
        kvp_size=1,
        qcp_size=1,
        pd_disaggregation_enabled=True,
        device="cuda",
    )
    p_recipe = _recipe(num_target_layers=8, target_config=p_cfg)
    d_recipe = _recipe(num_target_layers=8, target_config=d_cfg)
    assert p_recipe.workspace_bytes() == dsa_history_gather_workspace_bytes(
        p_cfg, max_model_len=p_cfg.context_len
    )
    assert p_recipe.workspace_bytes() == 256 * (
        _KV_CACHE_DIM * 2 + _INDEX_K_ROW_BYTES + torch.int64.itemsize
    )

    p_fields = {f.field_id for _, fs in p_recipe.groups() for f in fs}
    d_fields = {f.field_id for _, fs in d_recipe.groups() for f in fs}
    assert p_fields == d_fields
    assert {
        int(fid.split(".")[1]) for fid in p_fields if fid.endswith(".index_k")
    } == full_layers


def test_subclass_get_index_k_buffer_preserves_none_contract() -> None:
    """Overriding subclasses (e.g. LongCat2DSATokenToKVPool) receive None from
    super().get_index_k_buffer() on missing planes so they can raise their own
    domain-specific ValueError, while non-overriding subclasses still fail fast."""
    full_layers = frozenset({0})
    cfg = _attn_config(
        _dsa_spec(index_k_layer_ids=full_layers, num_index_k_total_layers=2)
    )
    recipe = _recipe(num_target_layers=2, target_config=cfg, num_lcm_blocks=1)
    groups = recipe.groups()
    specs = tuple(spec for spec, _ in groups)
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )
    plan = layout.bind(1)

    class _CustomPluginPool(DSATokenToKVPool):
        def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
            buffer = super().get_index_k_buffer(layer_id)
            if buffer is None:
                raise ValueError(f"attention layer {layer_id} has no index-key plane")
            return buffer

    class _PlainSubclassPool(DSATokenToKVPool):
        pass

    _, plugin_pool = make_pool(
        _CustomPluginPool,
        plan,
        device="cpu",
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=2,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        cache_group_specs=specs,
        token_capacity=_PAGE_SIZE,
    )
    waited: list[int] = []
    plugin_pool.register_layerwise_load_tracker(
        SimpleNamespace(wait_for_layer=waited.append)
    )
    assert plugin_pool.get_index_k_buffer(0).dtype == torch.uint8
    assert waited == [0]
    with pytest.raises(ValueError, match="no index-key plane"):
        plugin_pool.get_index_k_buffer(1)
    assert waited == [0]
    with pytest.raises(ValueError, match="no index-key plane"):
        plugin_pool.gather_index_k_rows(
            1, torch.tensor([0]), index_k_format="fp8_scaled"
        )

    _, plain_pool = make_pool(
        _PlainSubclassPool,
        plan,
        device="cpu",
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=2,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        cache_group_specs=specs,
        token_capacity=_PAGE_SIZE,
    )
    with pytest.raises(ValueError, match="has no DSA index-K plane"):
        plain_pool.get_index_k_buffer(1)


def test_compact_index_k_host_storage_and_transfer_geometry_mixed_slices(
    monkeypatch,
) -> None:
    """L2 HostCacheStorage and build_transfer_geometry must pack and slice
    mixed 2-field (full) and 1-field (shared) DSA layers without gaps or overlap."""
    from tokenspeed.runtime.cache.host_storage import HostCacheStorage
    from tokenspeed.runtime.cache.transfer.lanes import build_transfer_geometry

    # Pinned Host allocation requires a CUDA runtime; fall back to plain CPU
    # storage when running on CPU-only hosts so layout/slice math runs anywhere.
    if not torch.cuda.is_available():
        allocate = torch.empty

        def _cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return allocate(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", _cpu_empty)
        monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)

    full_layers = frozenset({0, 1, 4})
    target_cfg = _attn_config(
        _dsa_spec(index_k_layer_ids=full_layers, num_index_k_total_layers=6)
    )
    draft_cfg = _attn_config(_dsa_spec(index_k_layer_ids=None), is_draft=True)
    recipe = _recipe(
        num_target_layers=6,
        target_config=target_cfg,
        num_draft_layers=1,
        draft_config=draft_cfg,
        num_lcm_blocks=2,
    )
    groups = recipe.groups()
    specs = tuple(spec for spec, _ in groups)
    layout = pack(
        groups,
        prefix_granularity=recipe.prefix_granularity,
        cache_blocks_per_lcm_block=recipe.packing(groups),
        alignment=recipe.alignment,
        max_padding_fraction=recipe.max_padding_fraction,
    )
    plan = layout.bind(2)
    arena, target_pool = make_pool(
        DSATokenToKVPool,
        plan,
        device="cpu",
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=6,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        cache_group_specs=specs,
        token_capacity=2 * _PAGE_SIZE,
    )
    draft_pool = DSATokenToKVPool(
        arena=arena,
        model_dtype=torch.bfloat16,
        dtype=torch.bfloat16,
        quant_method="none",
        kv_lora_rank=_KV_LORA_RANK,
        qk_rope_head_dim=_QK_ROPE_DIM,
        layer_num=1,
        rank=0,
        index_head_dim=_INDEX_HEAD_DIM,
        field_layer_offset=6,
    )
    combined = combine_cache_transfer_layouts(
        target_pool.cache_transfer_layout(),
        draft_pool.cache_transfer_layout(),
    )
    host_storage = HostCacheStorage(
        combined,
        group_specs=specs,
        num_host_lcm_blocks=4,
        block_alignment=4096,
        align_host_buffer=True,
        register_chunk_bytes=0,
        register_serialize=False,
    )
    assert len(host_storage.host_field_offsets) == 1
    assert len(host_storage.host_field_offsets[0]) == 11  # 7 latent_kv + 4 index_k

    # Verify packed Host field spans are strictly non-overlapping and bounded.
    group_fields = combined.groups[0].fields
    spans = sorted(
        (offset, offset + field.payload_bytes)
        for offset, field in zip(host_storage.host_field_offsets[0], group_fields)
    )
    for (_, prev_end), (cur_start, _) in zip(spans, spans[1:]):
        assert prev_end <= cur_start
    assert spans[-1][1] <= host_storage.host_cache_block_bytes[0]

    geometry = build_transfer_geometry(combined, host_storage, io_backend="direct")
    # Consumers: L0(2), L1(2), L2(1), L3(1), L4(2), L5(1), draft L6(2) -> 11 rows.
    assert geometry.layer_slices == (
        (0, 2),
        (2, 2),
        (4, 1),
        (5, 1),
        (6, 2),
        (8, 1),
        (9, 2),
    )
    assert geometry.host_rows.shape[0] == 11


def test_in_tree_dsa_pool_subclasses_preserve_missing_index_k_errors() -> None:
    """In-tree DSATokenToKVPool subclasses retain their domain-specific missing
    index-K error messages and skip layerwise_load_tracker waits on None."""
    from tokenspeed.runtime.layers.attention.kv_cache.dots3_note import (
        Dots3NoteTokenToKVPool,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.hybrid_kda import (
        HybridKDADSATokenToKVPool,
    )

    dots = object.__new__(Dots3NoteTokenToKVPool)
    dots.index_k_buffer = [torch.zeros((2, 64, 132), dtype=torch.uint8), None]
    dots_waited: list[int] = []
    dots.layerwise_load_tracker = SimpleNamespace(wait_for_layer=dots_waited.append)
    assert dots.get_index_k_buffer(0).shape == (2, 64 * 132)
    assert dots_waited == [0]
    with pytest.raises(ValueError, match="SWA layer 1 has no index-K cache"):
        dots.get_index_k_buffer(1)
    assert dots_waited == [0]

    hybrid = object.__new__(HybridKDADSATokenToKVPool)
    hybrid.index_k_buffer = [torch.zeros((2, 64, 132), dtype=torch.uint8), None]
    hybrid_waited: list[int] = []
    hybrid.layerwise_load_tracker = SimpleNamespace(wait_for_layer=hybrid_waited.append)
    assert hybrid.get_index_k_buffer(0).shape == (2, 64, 132)
    assert hybrid_waited == [0]
    with pytest.raises(ValueError, match="layer 1 has no DSA index-K plane"):
        hybrid.get_index_k_buffer(1)
    assert hybrid_waited == [0]


def test_resolve_dsa_index_k_layer_ids_filters_non_dsa_hybrid_layers() -> None:
    """Hybrid cache_layer_types excludes non-DSA layers (linear/sliding)
    from index_k_layer_ids both with and without shared-indexer frequency."""
    hybrid_types = (
        "linear_attention",
        "full_attention",
        "linear_attention",
        "sliding_attention",
        "deepseek_sparse_attention",
        "full_attention",
    )
    # Without shared-indexer config: only the DSA layers retain index-K planes.
    plain_hf = SimpleNamespace(
        kv_lora_rank=_KV_LORA_RANK,
        cache_layer_types=hybrid_types,
    )
    assert resolve_dsa_index_k_layer_ids(
        plain_hf,
        num_layers=len(hybrid_types),
        is_draft=False,
        cache_layer_types=hybrid_types,
    ) == frozenset({1, 4, 5})

    # Combined with index_topk_freq > 1: intersects DSA layers with non-skipped layers.
    # For offset=2, freq=2: layer 0 (max(-1,0)%2==0), layer 1 (0%2==0),
    # layer 3 (2%2==0), layer 5 (4%2==0). Intersecting with DSA {1, 4, 5} -> {1, 5}.
    shared_hybrid_hf = SimpleNamespace(
        kv_lora_rank=_KV_LORA_RANK,
        cache_layer_types=hybrid_types,
        index_topk_freq=2,
        index_skip_topk_offset=2,
    )
    assert resolve_dsa_index_k_layer_ids(
        shared_hybrid_hf,
        num_layers=len(hybrid_types),
        is_draft=False,
        cache_layer_types=hybrid_types,
    ) == frozenset({1, 5})

    # DSAConfig._spec_kwargs threads cache_layer_types into resolve_dsa_index_k_layer_ids
    # and amortizes cache_cell_size over num_layers.
    model_config = SimpleNamespace(
        hf_config=shared_hybrid_hf,
        hf_text_config=shared_hybrid_hf,
        num_attention_layers=len(hybrid_types),
        num_attention_heads=64,
        num_key_value_heads=64,
        head_dim=192,
        kv_lora_rank=_KV_LORA_RANK,
        qk_nope_head_dim=128,
        qk_rope_head_dim=_QK_ROPE_DIM,
        v_head_dim=128,
        scaling=192**-0.5,
        index_topk=2048,
        index_head_dim=_INDEX_HEAD_DIM,
        index_n_heads=64,
        index_k_format="fp8_scaled",
        dsa_padded_prefill_replay=False,
    )
    server_args = SimpleNamespace(
        attention_backend="dsa",
        drafter_attention_backend="dsa",
        attn_tp_size=1,
        mapping=SimpleNamespace(attn=SimpleNamespace(tp_size=1)),
        min_kv_split=None,
        indexer_logits_dtype="float32",
        speculative_algorithm=None,
        disaggregation_mode="null",
        disaggregation_layerwise_interval=1,
        pipeline_parallel_size=1,
        disable_prefill_graph=False,
    )
    kwargs = DSAConfig._spec_kwargs(server_args, model_config, is_draft=False)
    assert kwargs["index_k_layer_ids"] == frozenset({1, 5})
    assert kwargs["num_index_k_total_layers"] == len(hybrid_types)
    spec = _dsa_spec(
        index_k_layer_ids=kwargs["index_k_layer_ids"],
        num_index_k_total_layers=kwargs["num_index_k_total_layers"],
    )
    expected_index_k = (_INDEX_K_ROW_BYTES * 2 + len(hybrid_types) - 1) // len(
        hybrid_types
    )
    assert (
        spec.cache_cell_size(_attn_config(spec)) == _KV_CACHE_DIM * 2 + expected_index_k
    )
