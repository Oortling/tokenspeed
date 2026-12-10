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

"""Unit tests for GLM-MoE-DSA (GLM-5.3) Query Context Parallelism (QCP)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.comm_manager import (
    CommManager,
    head_tp_row_counts,
)
from tokenspeed.runtime.distributed.comm_ops import token_all_gather
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import (
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers import rotary_embedding, vocab_parallel_embedding
from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
    DSAQueryShardMetadata,
    QueryShardHistoryGroup,
)
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.models import glm5, glm_moe_dsa_nextn
from tokenspeed.runtime.models.deepseek_v3 import _prepare_mla_kv_b_proj_weights
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
    GlmDsaIndexer,
    GlmDsaIndexerOutput,
    GlmDsaPrefillTopK,
    GlmMoeDsaAttention,
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaModel,
)
from tokenspeed.runtime.models.glm_moe_dsa_nextn import (
    GlmMoeDsaForCausalLMNextN,
    GlmMoeDsaModelNextN,
)
from tokenspeed.runtime.utils.env import global_server_args_dict


@pytest.fixture(autouse=True)
def _isolate_runtime_globals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rotary_embedding, "_ROPE_DICT", {})
    monkeypatch.setitem(global_server_args_dict, "tp_batch_invariant", "none")
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "indexer_logits_dtype", "float32")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "selection")
    monkeypatch.setitem(global_server_args_dict, "logprob_order", "torch")
    monkeypatch.setitem(
        global_server_args_dict, "deepseek_v4_indexer_prefill_max_logits_mb", 64
    )


def _tiny_config(
    *,
    num_hidden_layers: int = 2,
    indexer_types: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        q_lora_rank=16,
        kv_lora_rank=8,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        max_position_embeddings=64,
        rope_theta=10000.0,
        rope_scaling=None,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=1.0,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        first_k_dense_replace=2,
        moe_layer_freq=1,
        index_topk=4,
        index_n_heads=2,
        index_head_dim=16,
        indexer_rope_interleave=False,
        indexer_types=indexer_types,
    )


def _qcp_mapping(
    rank: int,
    world_size: int = 4,
    *,
    qcp: bool = True,
    head_tp: bool = False,
) -> Mapping:
    return Mapping(
        rank=rank,
        world_size=world_size,
        attn_tp_size=world_size,
        attn_qcp_size=world_size if qcp else 1,
        attn_head_tp_size=world_size if head_tp else None,
        dense_tp_size=world_size,
        moe_tp_size=world_size,
        nprocs_per_node=world_size,
    )


def _make_attention(
    *,
    mapping: Mapping,
    layer_id: int = 0,
    is_nextn: bool = False,
    indexer_types: list[str] | None = None,
    index_topk: int = 4,
) -> GlmMoeDsaAttention:
    config = _tiny_config(indexer_types=indexer_types)
    config.index_topk = index_topk
    return GlmMoeDsaAttention(
        config=config,
        mapping=mapping,
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        qk_nope_head_dim=config.qk_nope_head_dim,
        qk_rope_head_dim=config.qk_rope_head_dim,
        v_head_dim=config.v_head_dim,
        q_lora_rank=config.q_lora_rank,
        kv_lora_rank=config.kv_lora_rank,
        max_position_embeddings=config.max_position_embeddings,
        layer_id=layer_id,
        is_nextn=is_nextn,
    )


def _make_query_shard_metadata(
    plan: QueryShardPlan,
    *,
    extend_lens: list[int],
    prefix_lens: list[int],
    group_slices: list[slice],
) -> DSAQueryShardMetadata:
    history_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    groups: list[QueryShardHistoryGroup] = []
    local_start = 0
    row_base = 0
    for req_slice in group_slices:
        rows = sum(history_lens[req_slice])
        local_rows = sum(plan.local_rows_per_request[req_slice])
        groups.append(
            QueryShardHistoryGroup(
                requests=req_slice,
                row_base=row_base,
                rows=rows,
                local_query=slice(local_start, local_start + local_rows),
                gather=None,
            )
        )
        local_start += local_rows
        row_base += rows
    return DSAQueryShardMetadata(plan=plan, groups=tuple(groups))


@pytest.mark.parametrize("qcp", [False, True])
@pytest.mark.parametrize("is_nextn", [False, True])
def test_decoder_layer_comm_manager_follows_mapping_has_qcp(
    qcp: bool, is_nextn: bool
) -> None:
    """GlmMoeDsaDecoderLayer constructs CommManager(query_sharded=mapping.attn.has_qcp)."""
    config = _tiny_config()
    mapping = _qcp_mapping(rank=0, world_size=4, qcp=qcp)
    layer = GlmMoeDsaDecoderLayer(
        config=config,
        layer_id=0,
        mapping=mapping,
        quant_config=None,
        is_nextn=is_nextn,
    )
    assert layer.comm_manager.query_sharded is qcp
    assert layer.self_attn.is_nextn is is_nextn


@pytest.mark.parametrize("with_shard", [False, True])
def test_target_and_nextn_models_forward_query_shard_to_embed_tokens(
    with_shard: bool,
) -> None:
    """Both GlmMoeDsaModel and GlmMoeDsaModelNextN pass query_shard=ctx.query_shard."""
    plan = (
        QueryShardPlan.from_forward(
            total_tokens=6, input_lengths=[6], size=4, rank=0, device="cpu"
        )
        if with_shard
        else None
    )
    rows = plan.local_rows if plan is not None else 6
    input_ids = torch.arange(rows, dtype=torch.long)
    positions = torch.arange(rows, dtype=torch.long)
    ctx = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        query_shard=plan,
        target_capture_sink=None,
    )

    # 1. Target GlmMoeDsaModel.forward
    seen_target_shards: list = []
    model = GlmMoeDsaModel.__new__(GlmMoeDsaModel)
    nn.Module.__init__(model)
    model.layers_to_capture = set()
    model._dflash_capture_idx_map = {}

    def target_embed(ids, *, query_shard=None):
        seen_target_shards.append(query_shard)
        return torch.ones((ids.shape[0], 4), dtype=torch.float32)

    class _PassLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.comm_manager = SimpleNamespace(
                final_norm=lambda h, r, _ctx, _norm: (h, r)
            )

        def forward(self, pos, hidden, _ctx, residual, aux_hidden_states=None):
            del pos, _ctx, aux_hidden_states
            return hidden + 1.0, residual

    model.embed_tokens = target_embed
    model.layers = nn.ModuleList([_PassLayer()])
    model.norm = nn.Identity()

    out, aux = model(input_ids, positions, ctx)
    assert seen_target_shards == [plan]
    assert aux is None
    assert out.shape == (rows, 4)

    # 2. NextN GlmMoeDsaModelNextN.forward
    seen_nextn_shards: list = []
    nextn = GlmMoeDsaModelNextN.__new__(GlmMoeDsaModelNextN)
    nn.Module.__init__(nextn)

    def nextn_embed(ids, *, query_shard=None):
        seen_nextn_shards.append(query_shard)
        return torch.ones((ids.shape[0], 4), dtype=torch.float32)

    nextn.embed_tokens = nextn_embed
    nextn.enorm = nn.Identity()
    nextn.hnorm = nn.Identity()
    nextn.eh_proj = nn.Linear(8, 4, bias=False)
    nextn.decoder = _PassLayer()
    nextn.shared_head = nn.Module()
    nextn.shared_head.norm = nn.Identity()

    nextn_out, nextn_extra = nextn(
        input_ids,
        positions,
        ctx,
        captured_hidden_states=torch.ones((rows, 4), dtype=torch.float32),
    )
    assert seen_nextn_shards == [plan]
    assert nextn_extra is None
    assert nextn_out.shape == (rows, 4)


def test_empty_qcp_shard_joins_collectives_and_skips_zero_row_projections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank with local_rows == 0 under QCP skips 0-row GEMMs yet joins every collective."""
    # 3 tokens across 4 ranks -> row_counts == (1, 1, 1, 0); rank 3 is empty.
    plan = QueryShardPlan.from_forward(
        total_tokens=3, input_lengths=[3], size=4, rank=3, device="cpu"
    )
    assert plan.row_counts == (1, 1, 1, 0)
    assert plan.local_rows == 0

    mapping = _qcp_mapping(rank=3, world_size=4, qcp=True, head_tp=False)
    attn = _make_attention(mapping=mapping, layer_id=0, index_topk=2)

    class _FailModule(nn.Module):
        def forward(self, *_args, **_kwargs):
            raise AssertionError("0-row projection must not run on an empty QCP shard")

    attn.fused_qkv_a_proj_with_mqa = _FailModule()
    attn.fused_qk_layernorm = _FailModule()
    attn.q_b_proj = _FailModule()
    attn.o_proj = _FailModule()
    attn.indexer.wq_b = _FailModule()
    attn.indexer.wk = _FailModule()
    attn.indexer.weights_proj = _FailModule()

    events: list[str] = []

    def fake_token_all_gather_rows(local_key, group, counts):
        assert local_key.shape == (0, 16)
        assert group == mapping.attn.qcp_group
        assert counts == [1, 1, 1, 0]
        events.append("index_k_gather")
        return torch.arange(3 * 16, dtype=local_key.dtype).reshape(3, 16)

    monkeypatch.setattr(glm5, "token_all_gather_rows", fake_token_all_gather_rows)
    monkeypatch.setattr(
        glm5,
        "workspace_topk_to_global_slots",
        lambda **_kw: (_ for _ in ()).throw(
            AssertionError("QCP must not map workspace indices to global slots")
        ),
    )

    meta = _make_query_shard_metadata(
        plan, extend_lens=[3], prefix_lens=[5], group_slices=[slice(0, 1)]
    )
    share = SparseTopKShare()

    def fake_gather_history_index_k(layer_id, pool, group):
        del pool, group
        assert layer_id == 0
        events.append("history_index_k_gather")
        return torch.zeros((8, 16), dtype=torch.uint8), torch.ones((8, 1))

    backend = SimpleNamespace(
        sparse_topk=share,
        forward_decode_metadata=None,
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=torch.tensor([5], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
            page_table=None,
        ),
        cache_placement=lambda _layer: None,
        write_locations=lambda _layer, _mode: torch.tensor(
            [10, 11, 12], dtype=torch.int64
        ),
        require_query_shard_metadata=lambda: meta,
        gather_history_index_k=fake_gather_history_index_k,
        forward_sparse_prefill=lambda **kw: (
            events.append("forward_sparse_prefill"),
            kw["q"].new_empty(0, attn.num_local_heads * attn.kv_lora_rank),
        )[1],
    )

    def fake_set_index_k_buffer(layer_id, slots, keys, write_mask=None, key_norm=None):
        del write_mask
        assert layer_id == 0
        assert slots.tolist() == [10, 11, 12]
        assert keys.shape == (3, 16)
        assert key_norm is None
        events.append("set_index_k_buffer")

    pool = SimpleNamespace(
        index_k_page_size=64,
        index_k_format="fp8_scaled",
        set_index_k_buffer=fake_set_index_k_buffer,
    )
    attn.forward_absorb_qkv_proj = lambda q, latent, pos, ctx, locs, **kw: (
        events.append("forward_absorb_qkv_proj"),
        assert_empty_qkv_args(q, latent, pos, locs, kw),
    )[1]

    def assert_empty_qkv_args(q, latent, pos, locs, kw):
        assert q.shape[0] == 0 and latent.shape[0] == 0 and pos.shape[0] == 0
        assert locs.tolist() == [10, 11, 12]
        assert kw.get("cache_num_tokens") is None
        return q.new_empty(
            0, attn.num_local_heads, attn.kv_lora_rank + attn.qk_rope_head_dim
        )

    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        input_num_tokens=3,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        draft_narrowing=None,
        query_shard=plan,
    )
    comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)

    out = attn.forward(
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 32), dtype=torch.bfloat16),
        ctx,
        comm,
    )
    assert out.shape == (0, 32)
    assert events == [
        "index_k_gather",
        "set_index_k_buffer",
        "history_index_k_gather",
        "forward_absorb_qkv_proj",
        "forward_sparse_prefill",
    ]


@pytest.mark.parametrize("with_key_norm", [False, True])
def test_index_k_write_gathers_and_reorders_to_span_order_across_qcp_ranks(
    monkeypatch: pytest.MonkeyPatch, with_key_norm: bool
) -> None:
    """QCP index-K write applies local key_norm, gathers over qcp_group, and restores span order."""
    extend_lens = [4, 1, 5]
    total = sum(extend_lens)
    world = 4
    plans = [
        QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=extend_lens,
            size=world,
            rank=r,
            device="cpu",
        )
        for r in range(world)
    ]
    full_span_keys = (
        torch.arange(total * 16, dtype=torch.bfloat16).reshape(total, 16) + 1.0
    )
    key_norm_fn = (lambda x: x * 2.0) if with_key_norm else None
    expected_written = full_span_keys * 2.0 if with_key_norm else full_span_keys

    # Simulate all-gather across the 4 ranks.
    sent: dict[int, torch.Tensor] = {}
    written_by_rank: dict[int, torch.Tensor] = {}

    for pass_idx in (0, 1):
        for rank in range(world):
            mapping = _qcp_mapping(rank=rank, world_size=world, qcp=True, head_tp=False)
            attn = _make_attention(mapping=mapping, layer_id=0, index_topk=16)
            plan = plans[rank]
            local_keys = full_span_keys[plan.local_row_ids].contiguous()

            def fake_gather(local_key, group, counts, *, _rank=rank):
                assert group == mapping.attn.qcp_group
                assert counts == list(plan.row_counts)
                sent[_rank] = local_key.clone()
                if len(sent) == world:
                    return torch.cat([sent[r] for r in range(world)], dim=0)
                return torch.zeros((total, 16), dtype=local_key.dtype)

            monkeypatch.setattr(glm5, "token_all_gather_rows", fake_gather)

            class _StubIndexer(nn.Module):
                def __init__(self, lk):
                    super().__init__()
                    self._lk = lk
                    self.weights_softmax_scale = 1.0

                def forward(self, h, qn, pos):
                    del qn, pos
                    return GlmDsaIndexerOutput(
                        query=torch.zeros((h.shape[0], 2, 16), dtype=torch.bfloat16),
                        key=self._lk,
                        weights=torch.zeros((h.shape[0], 2), dtype=torch.bfloat16),
                        key_norm=key_norm_fn,
                    )

            class _StubQB(nn.Module):
                def forward(self, qn):
                    return (
                        torch.zeros((qn.shape[0], 4 * 16), dtype=torch.bfloat16),
                        None,
                    )

            attn.indexer = _StubIndexer(local_keys)
            attn.q_b_proj = _StubQB()
            attn.forward_dsa_sparse_prefill = lambda *a, **kw: None

            meta = _make_query_shard_metadata(
                plan,
                extend_lens=extend_lens,
                prefix_lens=[0, 0, 0],
                group_slices=[slice(0, 3)],
            )
            backend = SimpleNamespace(
                sparse_topk=SparseTopKShare(),
                forward_decode_metadata=None,
                chunked_prefill_metadata=SimpleNamespace(
                    extend_prefix_lens_cpu=torch.tensor([0, 0, 0], dtype=torch.int32),
                    extend_seq_lens_cpu=torch.tensor(extend_lens, dtype=torch.int32),
                    page_table=None,
                ),
                cache_placement=lambda _layer: None,
                write_locations=lambda _layer, _mode: torch.arange(
                    total, dtype=torch.int64
                ),
                require_query_shard_metadata=lambda: meta,
            )

            def record_write(
                layer_id, slots, keys, write_mask=None, key_norm=None, _r=rank
            ):
                del layer_id, slots, write_mask
                assert key_norm is None
                written_by_rank[_r] = keys.clone()

            pool = SimpleNamespace(
                index_k_page_size=64,
                index_k_format="fp8_scaled",
                set_index_k_buffer=record_write,
            )
            ctx = ForwardContext(
                attn_backend=backend,
                token_to_kv_pool=pool,
                bs=3,
                num_extends=3,
                input_num_tokens=total,
                forward_mode=ForwardMode.EXTEND,
                output_layout=None,
                draft_narrowing=None,
                query_shard=plan,
            )
            comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)
            attn.forward_dsa_core(
                torch.arange(plan.local_rows, dtype=torch.long),
                torch.zeros((plan.local_rows, 32), dtype=torch.bfloat16),
                torch.zeros((plan.local_rows, 16), dtype=torch.bfloat16),
                torch.zeros((plan.local_rows, 16), dtype=torch.bfloat16),
                ctx,
                comm,
            )
        if pass_idx == 1:
            for rank in range(world):
                torch.testing.assert_close(written_by_rank[rank], expected_written)


@pytest.mark.parametrize("index_k_format", ["fp8_scaled", "bf16"])
def test_query_shard_prefill_topk_multi_group_row_base_and_shared_reuse(
    monkeypatch: pytest.MonkeyPatch, index_k_format: str
) -> None:
    """Multi-group QCP top-k shifts by row_base, takes local <=topk fast path, and reuses on shared layers."""
    # Group 0: req 0 (prefix=0, extend=2 -> history=2, row_base=0, all <= topk=3!)
    # Group 1: req 1 (prefix=4, extend=4 -> history=8, row_base=2, > topk=3!)
    extend_lens = [2, 4]
    prefix_lens = [0, 4]
    total = sum(extend_lens)
    topk = 3

    # Rank 1 owns zigzag rows from both requests (or test across all 4 ranks).
    for rank in range(4):
        plan = QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=extend_lens,
            size=4,
            rank=rank,
            device="cpu",
        )
        mapping = _qcp_mapping(rank=rank, world_size=4, qcp=True, head_tp=False)
        full_layer0 = _make_attention(
            mapping=mapping,
            layer_id=0,
            indexer_types=["full", "shared", "full"],
            index_topk=topk,
        )
        shared_layer1 = _make_attention(
            mapping=mapping,
            layer_id=1,
            indexer_types=["full", "shared", "full"],
            index_topk=topk,
        )
        full_layer2 = _make_attention(
            mapping=mapping,
            layer_id=2,
            indexer_types=["full", "shared", "full"],
            index_topk=topk,
        )
        assert not full_layer0.skip_indexer_topk
        assert shared_layer1.skip_indexer_topk and shared_layer1.indexer is None
        assert not full_layer2.skip_indexer_topk

        meta = _make_query_shard_metadata(
            plan,
            extend_lens=extend_lens,
            prefix_lens=prefix_lens,
            group_slices=[slice(0, 1), slice(1, 2)],
        )
        gather_calls: list[tuple[int, int]] = []
        scorer_calls: list[dict] = []

        def fake_gather_history_index_k(layer_id, _pool, group):
            gather_calls.append((layer_id, group.row_base))
            if index_k_format == "fp8_scaled":
                return (
                    torch.zeros((group.rows, 16), dtype=torch.uint8),
                    torch.ones((group.rows, 1), dtype=torch.float32),
                )
            return torch.zeros((group.rows, 16), dtype=torch.bfloat16), None

        def fake_dsa_prefill_topk(
            q,
            weights,
            kv_workspace_slots,
            row_starts,
            row_ends,
            *,
            topk: int,
            out=None,
            lens_out=None,
            **kw,
        ):
            del weights
            assert kv_workspace_slots.dtype == torch.int64
            assert torch.equal(
                kv_workspace_slots,
                torch.arange(kv_workspace_slots.numel(), dtype=torch.int64),
            )
            if index_k_format == "fp8_scaled":
                assert kw.get("index_k_fp8") is not None
                assert kw.get("index_k_scale") is not None
                assert kw.get("index_k_bf16") is None
            else:
                assert kw.get("index_k_bf16") is not None
                assert kw.get("index_k_fp8") is None
                assert kw.get("index_k_scale") is None
            scorer_calls.append(
                {
                    "rows": q.shape[0],
                    "starts": row_starts.tolist(),
                    "ends": row_ends.tolist(),
                }
            )
            # Emit group-local indices [end - 2, end - 1, -1] to verify +row_base & -1 sentinel.
            vals = torch.stack(
                (row_ends - 2, row_ends - 1, torch.full_like(row_ends, -1)), dim=1
            )[:, :topk]
            lens = torch.full_like(row_ends, 2)
            out.copy_(vals)
            lens_out.copy_(lens)
            return out, lens_out

        monkeypatch.setattr(glm5, "dsa_prefill_topk", fake_dsa_prefill_topk)

        share = SparseTopKShare()
        backend = SimpleNamespace(
            sparse_topk=share,
            chunked_prefill_metadata=SimpleNamespace(
                extend_prefix_lens_cpu=torch.tensor(prefix_lens, dtype=torch.int32),
                extend_seq_lens_cpu=torch.tensor(extend_lens, dtype=torch.int32),
                page_table=None,
            ),
            cache_placement=lambda _layer: None,
            require_query_shard_metadata=lambda: meta,
            gather_history_index_k=fake_gather_history_index_k,
            identity_workspace_slots=lambda rows, device: torch.arange(
                rows, device=device, dtype=torch.int64
            ),
        )
        pool = SimpleNamespace(index_k_page_size=64, index_k_format=index_k_format)
        ctx = SimpleNamespace(
            attn_backend=backend,
            token_to_kv_pool=pool,
            bs=2,
            num_extends=2,
            input_num_tokens=total,
            forward_mode=ForwardMode.EXTEND,
            query_shard=plan,
        )
        idx_out = GlmDsaIndexerOutput(
            query=torch.zeros((plan.local_rows, 2, 16), dtype=torch.bfloat16),
            key=torch.zeros((plan.local_rows, 16), dtype=torch.bfloat16),
            weights=torch.zeros((plan.local_rows, 2), dtype=torch.bfloat16),
        )

        # Layer 0 (full): joins BOTH group gathers; group 0 takes local <=topk fast path!
        rec0 = full_layer0._compute_prefill_topk_indices(idx_out, ctx, plan.local_rows)
        share.prefill = rec0
        assert gather_calls == [(0, 0), (0, 2)]
        # Group 0 has max cand 2 <= topk=3, so scorer runs ONLY on group 1 (if rank has rows there).
        g0 = meta.groups[0].local_query
        g1 = meta.groups[1].local_query
        if g1.stop > g1.start:
            assert len(scorer_calls) == 1
            assert scorer_calls[0]["starts"] == [0] * (g1.stop - g1.start)
        else:
            assert scorer_calls == []

        # Verify global history-workspace row indices:
        # Req 0 (group 0, row_base=0): row 0 -> [0,-1,-1], row 1 -> [0,1,-1]
        # Req 1 (group 1, row_base=2): global ends are [7,8,9,10], local ends [5,6,7,8]
        #   scorer emitted [local_end-2, local_end-1, -1] -> shifted +2 -> [global_end-2, global_end-1, -1]!
        local_ids = plan.local_row_ids_cpu.tolist()
        for local_i, span_row in enumerate(local_ids):
            if span_row == 0:
                assert rec0.workspace_indices[local_i].tolist() == [0, -1, -1]
                assert int(rec0.topk_lens[local_i]) == 1
            elif span_row == 1:
                assert rec0.workspace_indices[local_i].tolist() == [0, 1, -1]
                assert int(rec0.topk_lens[local_i]) == 2
            else:
                req1_pos = (
                    span_row - 2
                )  # 0..3 -> candidate len 5..8 -> global end 7..10
                global_end = 2 + 4 + req1_pos + 1
                assert rec0.workspace_indices[local_i].tolist() == [
                    global_end - 2,
                    global_end - 1,
                    -1,
                ]
                assert int(rec0.topk_lens[local_i]) == 2

        # Layer 1 (shared): passes workspace_indices directly without touching indexer/gather/slot map!
        monkeypatch.setattr(
            glm5,
            "workspace_topk_to_global_slots",
            lambda **_kw: (_ for _ in ()).throw(AssertionError("must skip slot map")),
        )
        seen_topk_slots: list[torch.Tensor] = []
        shared_layer1.forward_absorb_qkv_proj = lambda q, *a, **kw: q
        shared_layer1.sparse_prefill_attn_v_proj = (
            lambda Q, ctx_, out, *, topk_slots, **kw: (
                seen_topk_slots.append(topk_slots),
                out,
            )[1]
        )
        shared_layer1.forward_dsa_sparse_prefill(
            torch.zeros(plan.local_rows, dtype=torch.long),
            torch.zeros((plan.local_rows, 4 * 16), dtype=torch.bfloat16),
            torch.zeros((plan.local_rows, 16), dtype=torch.bfloat16),
            ctx,
            torch.arange(total, dtype=torch.int64),
            torch.zeros((plan.local_rows, 4 * 16), dtype=torch.bfloat16),
            prefill_topk=share.prefill,
        )
        assert seen_topk_slots == [rec0.workspace_indices]
        assert gather_calls == [(0, 0), (0, 2)]  # Zero gathers on shared layer!

        # Layer 2 (second full layer): reuses cached geometry & runs gathers for layer_id=2!
        rec2 = full_layer2._compute_prefill_topk_indices(idx_out, ctx, plan.local_rows)
        assert gather_calls == [(0, 0), (0, 2), (2, 0), (2, 2)]
        torch.testing.assert_close(rec2.workspace_indices, rec0.workspace_indices)


def test_query_shard_prefill_topk_global_short_fast_path_skips_all_gathers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When global max_seq_len <= topk, all ranks (and later full layers) skip history gathers."""
    plan = QueryShardPlan.from_forward(
        total_tokens=3, input_lengths=[3], size=4, rank=3, device="cpu"
    )
    mapping = _qcp_mapping(rank=3, world_size=4, qcp=True, head_tp=False)
    attn = _make_attention(mapping=mapping, layer_id=0, index_topk=8)

    meta = _make_query_shard_metadata(
        plan, extend_lens=[3], prefix_lens=[2], group_slices=[slice(0, 1)]
    )
    share = SparseTopKShare()
    backend = SimpleNamespace(
        sparse_topk=share,
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=torch.tensor([2], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
            page_table=None,
        ),
        cache_placement=lambda _layer: object(),  # Even with KVP placement!
        require_query_shard_metadata=lambda: meta,
        gather_history_index_k=lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError(
                "gather_history_index_k must not run when max_seq_len <= topk"
            )
        ),
    )
    monkeypatch.setattr(
        glm5,
        "dsa_prefill_topk",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("dsa_prefill_topk must not run when max_seq_len <= topk")
        ),
    )
    ctx = SimpleNamespace(
        attn_backend=backend,
        token_to_kv_pool=SimpleNamespace(
            index_k_page_size=64, index_k_format="fp8_scaled"
        ),
        bs=1,
        num_extends=1,
        input_num_tokens=3,
        forward_mode=ForwardMode.EXTEND,
        query_shard=plan,
    )
    idx_out = GlmDsaIndexerOutput(
        query=torch.zeros((0, 2, 16), dtype=torch.bfloat16),
        key=torch.zeros((0, 16), dtype=torch.bfloat16),
        weights=torch.zeros((0, 2), dtype=torch.bfloat16),
    )
    rec0 = attn._compute_prefill_topk_indices(idx_out, ctx, 0)
    assert rec0.workspace_indices.shape == (0, 8)
    assert rec0.max_seq_len == 5
    share.prefill = rec0
    # Second full layer hits cached global max_seq_len <= topk fast path directly.
    rec1 = attn._compute_prefill_topk_indices(idx_out, ctx, 0)
    assert rec1 is rec0


def test_draft_narrowing_uses_local_sampled_index_under_qcp_and_gather_ids_otherwise() -> (
    None
):
    """QCP draft narrowing indexes with local_sampled_index; unsharded uses ctx.gather_ids."""
    extend_lens = [4, 1, 5]
    total = sum(extend_lens)
    global_gather_ids = torch.tensor([3, 4, 9], dtype=torch.long)

    # Under QCP (4 ranks): local_rows is 2 or 3 (< max(global_gather_ids) == 9!).
    for rank in range(4):
        plan = QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=extend_lens,
            size=4,
            rank=rank,
            device="cpu",
        )
        attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
        nn.Module.__init__(attn)
        attn.mapping = _qcp_mapping(rank=rank, world_size=4, qcp=True, head_tp=False)
        attn.has_head_tp = False
        attn.hidden_size = 8
        attn.q_lora_rank = 4
        attn.kv_lora_rank = 4
        attn.qk_rope_head_dim = 2
        attn.decode_topk_fork = glm5.StreamFork(None)
        attn.fused_qkv_a_proj_with_mqa = lambda x, _s, _dt: torch.zeros(
            (x.shape[0], 10), dtype=torch.bfloat16
        )
        attn.fused_qk_layernorm = lambda *, input_q_a, input_kv_a, output_q_a: (
            output_q_a.copy_(input_q_a)
        )
        attn.forward_dsa_core = lambda pos, h, qn, lc, ctx_, cm: h.clone()
        attn.o_proj = lambda x: (x, None)

        layer = GlmMoeDsaDecoderLayer.__new__(GlmMoeDsaDecoderLayer)
        nn.Module.__init__(layer)

        local_rows = plan.local_rows
        hidden = (
            plan.local_row_ids.to(torch.bfloat16)
            .unsqueeze(1)
            .expand(local_rows, 8)
            .clone()
        )
        ctx = SimpleNamespace(
            num_extends=len(extend_lens),
            bs=len(extend_lens),
            forward_mode=ForwardMode.EXTEND,
            draft_narrowing=object(),
            gather_ids=global_gather_ids,
            query_shard=plan,
        )
        comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)

        out = attn.forward(torch.arange(local_rows), hidden, ctx, comm)
        res = layer.narrow_residual(hidden, ctx)

        expected_rows = hidden.index_select(0, plan.local_sampled_index)
        assert out.shape == (plan.local_sampled_rows, 8)
        torch.testing.assert_close(out, expected_rows)
        torch.testing.assert_close(res, expected_rows)

    # Unsharded (query_shard is None): uses ctx.gather_ids unchanged.
    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.mapping = _qcp_mapping(rank=0, world_size=1, qcp=False, head_tp=False)
    attn.has_head_tp = False
    attn.hidden_size = 8
    attn.q_lora_rank = 4
    attn.kv_lora_rank = 4
    attn.qk_rope_head_dim = 2
    attn.decode_topk_fork = glm5.StreamFork(None)
    attn.fused_qkv_a_proj_with_mqa = lambda x, _s, _dt: torch.zeros(
        (x.shape[0], 10), dtype=torch.bfloat16
    )
    attn.fused_qk_layernorm = lambda *, input_q_a, input_kv_a, output_q_a: (
        output_q_a.copy_(input_q_a)
    )
    attn.forward_dsa_core = lambda pos, h, qn, lc, ctx_, cm: h.clone()
    attn.o_proj = lambda x: (x, None)
    layer = GlmMoeDsaDecoderLayer.__new__(GlmMoeDsaDecoderLayer)
    nn.Module.__init__(layer)

    hidden_full = (
        torch.arange(total, dtype=torch.bfloat16).unsqueeze(1).expand(total, 8).clone()
    )
    ctx_unsharded = SimpleNamespace(
        num_extends=len(extend_lens),
        bs=len(extend_lens),
        forward_mode=ForwardMode.EXTEND,
        draft_narrowing=object(),
        gather_ids=global_gather_ids,
        query_shard=None,
    )
    comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)
    out = attn.forward(torch.arange(total), hidden_full, ctx_unsharded, comm)
    res = layer.narrow_residual(hidden_full, ctx_unsharded)
    torch.testing.assert_close(out, hidden_full.index_select(0, global_gather_ids))
    torch.testing.assert_close(res, hidden_full.index_select(0, global_gather_ids))


def test_nextn_forward_gathers_narrowed_sampled_rows_and_marks_logits_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NextN Step 0 under QCP gathers narrowed sampled rows in request order and sets logits_rows_selected."""
    extend_lens = [3, 4]  # global sampled rows are 2 (req 0) and 6 (req 1)
    plans = [
        QueryShardPlan.from_forward(
            total_tokens=sum(extend_lens),
            input_lengths=extend_lens,
            size=4,
            rank=r,
            device="cpu",
        )
        for r in range(4)
    ]
    # Unique vector per global token row, then per-rank narrowed sampled rows.
    full_hidden = (
        torch.arange(1, 8, dtype=torch.bfloat16).unsqueeze(1).expand(7, 8).clone()
    )
    per_rank_narrowed = [
        full_hidden.index_select(0, p.local_row_ids).index_select(
            0, p.local_sampled_index
        )
        for p in plans
    ]
    # Verify our batch has both active and empty sampled-row ranks.
    assert any(p.local_sampled_rows == 0 for p in plans)
    assert any(p.local_sampled_rows > 0 for p in plans)

    expected_request_order = full_hidden.index_select(
        0, torch.tensor([2, 6], dtype=torch.long)
    )
    gather_calls: list[tuple[int, tuple[int, ...], list[int]]] = []

    def fake_gather(tensor, group, counts):
        gather_calls.append((tensor.shape[0], tuple(group), list(counts)))
        assert list(counts) == [t.shape[0] for t in per_rank_narrowed]
        return torch.cat(per_rank_narrowed, dim=0)

    monkeypatch.setattr(glm_moe_dsa_nextn, "token_all_gather_rows", fake_gather)

    for rank, plan in enumerate(plans):
        mapping = _qcp_mapping(rank=rank, world_size=4, qcp=True, head_tp=False)
        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = mapping
        draft.lm_head = object()
        seen_logits: list[tuple[torch.Tensor, object]] = []
        draft.model = lambda ids, pos, ctx, captured_hidden_states=None: (
            per_rank_narrowed[rank],
            None,
        )
        draft.logits_processor = lambda ids, h, lm, meta: (
            seen_logits.append((h, meta)),
            "ok",
        )[1]

        ctx = ForwardContext(
            attn_backend=SimpleNamespace(),
            token_to_kv_pool=SimpleNamespace(),
            bs=2,
            num_extends=2,
            input_num_tokens=7,
            forward_mode=ForwardMode.EXTEND,
            output_layout=None,
            gather_ids=torch.tensor([2, 6], dtype=torch.long),
            draft_narrowing=object(),
            query_shard=plan,
            logits_rows_selected=False,
        )
        out = draft.forward(
            ctx,
            torch.zeros(plan.local_rows, dtype=torch.long),
            torch.zeros(plan.local_rows, dtype=torch.long),
            captured_hidden_states=torch.zeros(
                (plan.local_rows, 8), dtype=torch.bfloat16
            ),
        )
        assert out == "ok"
        assert ctx.logits_rows_selected is False  # ctx itself is not mutated
        assert len(seen_logits) == 1
        h_in, meta = seen_logits[0]
        assert meta.logits_rows_selected is True
        torch.testing.assert_close(h_in, expected_request_order)

    assert len(gather_calls) == 4
    assert all(group == (0, 1, 2, 3) for _, group, _ in gather_calls)

    # Without draft_narrowing (or without query_shard), bypass gather and leave logits_rows_selected False.
    monkeypatch.setattr(
        glm_moe_dsa_nextn,
        "token_all_gather_rows",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError(
                "must not gather when draft_narrowing or query_shard is absent"
            )
        ),
    )
    for shard_arg, narrowing_arg in [(plans[0], None), (None, object())]:
        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = _qcp_mapping(rank=0, world_size=4, qcp=True, head_tp=False)
        draft.lm_head = object()
        seen = []
        raw = torch.ones((2, 8), dtype=torch.bfloat16)
        draft.model = lambda *a, **kw: (raw, None)
        draft.logits_processor = lambda ids, h, lm, meta: (
            seen.append((h, meta)),
            "ok",
        )[1]
        ctx = ForwardContext(
            attn_backend=SimpleNamespace(),
            token_to_kv_pool=SimpleNamespace(),
            bs=2,
            num_extends=2,
            input_num_tokens=7,
            forward_mode=ForwardMode.EXTEND,
            output_layout=None,
            gather_ids=torch.tensor([2, 6], dtype=torch.long),
            draft_narrowing=narrowing_arg,
            query_shard=shard_arg,
            logits_rows_selected=False,
        )
        assert (
            draft.forward(
                ctx, torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.long)
            )
            == "ok"
        )
        assert seen[0][0] is raw
        assert seen[0][1].logits_rows_selected is False


def test_unsharded_prefill_invariance_when_query_shard_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without query_shard, empty batch returns early and sparse prefill maps global slots."""
    mapping = _qcp_mapping(rank=0, world_size=1, qcp=False, head_tp=False)
    attn = _make_attention(mapping=mapping, layer_id=0)

    # Empty batch returns early without entering forward_dsa_core.
    attn.forward_dsa_core = lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("empty unsharded batch must return early")
    )
    empty = torch.empty((0, 32), dtype=torch.bfloat16)
    ctx_empty = SimpleNamespace(query_shard=None)
    assert (
        attn.forward(
            torch.empty(0, dtype=torch.long), empty, ctx_empty, SimpleNamespace()
        )
        is empty
    )

    # forward_dsa_sparse_prefill still invokes workspace_topk_to_global_slots.
    mapped_sentinel = torch.tensor([[100, 101]], dtype=torch.int32)
    map_calls = []

    def fake_map(**kw):
        map_calls.append(kw)
        return mapped_sentinel

    monkeypatch.setattr(glm5, "workspace_topk_to_global_slots", fake_map)
    seen_slots = []
    attn.forward_absorb_qkv_proj = lambda q, *a, **kw: q
    attn.sparse_prefill_attn_v_proj = lambda Q, ctx_, out, *, topk_slots, **kw: (
        seen_slots.append(topk_slots),
        out,
    )[1]
    prefill_topk = GlmDsaPrefillTopK(
        workspace_indices=torch.tensor([[0, 1]], dtype=torch.int32),
        topk_lens=torch.tensor([2], dtype=torch.int32),
        page_table=torch.empty((0, 0), dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        kv_seq_lens=torch.tensor([2], dtype=torch.int32),
        max_seq_len=2,
        kv_workspace_slots=torch.tensor([100, 101], dtype=torch.int64),
    )
    attn.forward_dsa_sparse_prefill(
        torch.tensor([0], dtype=torch.long),
        torch.zeros((1, 4 * 16), dtype=torch.bfloat16),
        torch.zeros((1, 16), dtype=torch.bfloat16),
        SimpleNamespace(query_shard=None),
        torch.tensor([100], dtype=torch.int64),
        torch.zeros((1, 4 * 16), dtype=torch.bfloat16),
        prefill_topk=prefill_topk,
    )
    assert len(map_calls) == 1
    assert seen_slots == [mapped_sentinel]


# ---------------------------------------------------------------------------
# Attention Head-TP exchanges on GlmMoeDsaAttention
# ---------------------------------------------------------------------------


def test_supports_head_tp_enabled_for_glm_moe_dsa_and_not_leaked_to_subclasses() -> (
    None
):
    """GlmMoeDsaAttention supports head TP; subclasses overriding forward do not inherit it."""
    head_tp_mapping = _qcp_mapping(rank=0, world_size=4, qcp=True, head_tp=True)
    replicated_mapping = _qcp_mapping(rank=0, world_size=4, qcp=True, head_tp=False)

    sharded = _make_attention(mapping=head_tp_mapping, layer_id=0)
    replicated = _make_attention(mapping=replicated_mapping, layer_id=0)

    assert sharded.supports_head_tp is True
    assert sharded.has_head_tp is True
    assert sharded.num_local_heads == 1
    assert sharded.attn_mqa.tp_q_head_num == 4

    assert replicated.has_head_tp is False
    assert replicated.num_local_heads == 4

    class _OverridingSubclass(GlmMoeDsaAttention):
        def forward(self, *args, **kwargs):
            raise AssertionError("not called")

    cfg = _tiny_config()
    with pytest.raises(NotImplementedError, match="head-TP"):
        _OverridingSubclass(
            config=cfg,
            mapping=head_tp_mapping,
            hidden_size=cfg.hidden_size,
            num_heads=cfg.num_attention_heads,
            qk_nope_head_dim=cfg.qk_nope_head_dim,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            v_head_dim=cfg.v_head_dim,
            q_lora_rank=cfg.q_lora_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            max_position_embeddings=cfg.max_position_embeddings,
            layer_id=0,
        )


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("rank", [0, 3])
def test_qcp_head_tp_exchange_threads_gather_scatter_narrowing_and_project_output(
    monkeypatch: pytest.MonkeyPatch, narrow: bool, rank: int
) -> None:
    """QCP + head_tp=4 gathers full q_norm, keeps full q/output, narrows pre-scatter, and runs project_output."""
    # 3 tokens across 4 ranks -> row_counts=(1,1,1,0), sampled_rows_per_rank=(1,0,0,0).
    # Rank 3 has 0 local rows and 0 sampled rows; rank 0 has 1 local row and 1 sampled row.
    plan = QueryShardPlan.from_forward(
        total_tokens=3, input_lengths=[3], size=4, rank=rank, device="cpu"
    )
    mapping = _qcp_mapping(rank=rank, world_size=4, qcp=True, head_tp=True)
    attn = _make_attention(mapping=mapping, layer_id=0, index_topk=8)

    log: list[tuple] = []

    monkeypatch.setattr(
        glm5,
        "token_all_gather_rows",
        lambda local_key, group, counts: torch.zeros((3, 16), dtype=local_key.dtype),
    )

    def fake_head_tp_gather_tokens(x, ctx):
        del ctx
        log.append(("gather_tokens", x.shape[0]))
        return torch.ones((3, x.shape[1]), dtype=x.dtype)

    class _RecordingQB(nn.Module):
        def forward(self, x):
            log.append(("q_b_proj", x.shape[0]))
            return (
                torch.ones(
                    (x.shape[0], attn.num_local_heads * attn.qk_head_dim), dtype=x.dtype
                ),
                None,
            )

    def fake_absorb_qkv(q, latent, pos, ctx, locs, **kw):
        del pos, ctx, locs, kw
        log.append(("absorb_qkv", q.shape[0], latent.shape[0]))
        return torch.ones(
            (
                latent.shape[0],
                attn.num_heads,
                attn.kv_lora_rank + attn.qk_rope_head_dim,
            ),
            dtype=q.dtype,
        )

    def fake_project_attended_heads(raw_attn, ctx, output, *, gate):
        del ctx, gate
        log.append(("project_attended_heads", raw_attn.shape[0], output.shape[0]))
        output.fill_(7.0)
        return output

    def fake_project_output(attn_out, ctx, num_out_rows):
        del ctx
        log.append(("project_output", attn_out.shape[0], num_out_rows))
        return attn_out.new_full((num_out_rows, attn.hidden_size), 9.0)

    class _StubQKV(nn.Module):
        def forward(self, x, _s, dt):
            return torch.ones(
                (
                    x.shape[0],
                    attn.q_lora_rank + attn.kv_lora_rank + attn.qk_rope_head_dim,
                ),
                dtype=dt,
            )

    class _StubNorm(nn.Module):
        def forward(self, *, input_q_a, input_kv_a, output_q_a):
            del input_kv_a
            output_q_a.copy_(input_q_a)

    class _StubIndexer(nn.Module):
        weights_softmax_scale = 1.0

        def forward(self, h, qn, pos):
            del qn, pos
            return GlmDsaIndexerOutput(
                query=torch.zeros((h.shape[0], 2, 16), dtype=torch.bfloat16),
                key=torch.zeros((h.shape[0], 16), dtype=torch.bfloat16),
                weights=torch.zeros((h.shape[0], 2), dtype=torch.bfloat16),
            )

    attn.fused_qkv_a_proj_with_mqa = _StubQKV()
    attn.fused_qk_layernorm = _StubNorm()
    attn.indexer = _StubIndexer()
    attn.head_tp_gather_tokens = fake_head_tp_gather_tokens
    attn.q_b_proj = _RecordingQB()
    attn.forward_absorb_qkv_proj = fake_absorb_qkv
    attn.project_attended_heads = fake_project_attended_heads
    attn.project_output = fake_project_output

    meta = _make_query_shard_metadata(
        plan, extend_lens=[3], prefix_lens=[0], group_slices=[slice(0, 1)]
    )
    backend = SimpleNamespace(
        sparse_topk=SparseTopKShare(),
        forward_decode_metadata=None,
        chunked_prefill_metadata=SimpleNamespace(
            extend_prefix_lens_cpu=torch.tensor([0], dtype=torch.int32),
            extend_seq_lens_cpu=torch.tensor([3], dtype=torch.int32),
            page_table=None,
        ),
        cache_placement=lambda _layer: None,
        write_locations=lambda _layer, _mode: torch.tensor(
            [0, 1, 2], dtype=torch.int64
        ),
        require_query_shard_metadata=lambda: meta,
        forward_sparse_prefill=lambda **kw: (
            log.append(("sparse_prefill", kw["q"].shape[0])),
            torch.ones(
                (kw["q"].shape[0], attn.num_heads * attn.kv_lora_rank),
                dtype=kw["q"].dtype,
            ),
        )[1],
    )
    pool = SimpleNamespace(
        index_k_page_size=64,
        index_k_format="fp8_scaled",
        set_index_k_buffer=lambda *a, **kw: None,
    )
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=1,
        input_num_tokens=3,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        gather_ids=torch.tensor([2], dtype=torch.long),
        draft_narrowing=object() if narrow else None,
        query_shard=plan,
    )
    comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)
    hidden = torch.ones((plan.local_rows, attn.hidden_size), dtype=torch.bfloat16)
    positions = torch.arange(plan.local_rows, dtype=torch.long)

    if narrow:
        with report_collective_sizing(ctx, 1, 1):
            out = attn.forward(positions, hidden, ctx, comm)
        expected_out_rows = plan.local_sampled_rows
        expected_collective_rows = plan.sampled_rows_total  # 1
    else:
        out = attn.forward(positions, hidden, ctx, comm)
        expected_out_rows = plan.local_rows
        expected_collective_rows = plan.total_rows  # 3

    assert out.shape == (expected_out_rows, attn.hidden_size)
    assert log == [
        ("gather_tokens", plan.local_rows),
        ("q_b_proj", 3),
        ("absorb_qkv", 3, plan.local_rows),
        ("sparse_prefill", plan.local_rows),
        ("project_attended_heads", expected_out_rows, expected_collective_rows),
        ("project_output", expected_collective_rows, expected_out_rows),
    ]


def test_idle_dp_rank_joins_head_tp_decode_exchange_and_plain_idle_skips_attn() -> None:
    """DP idle rank joins head-TP decode exchanges; plain layer still skips self_attn."""
    # 1. Plain layer (has_head_tp=False): forward_idle_attn skips self_attn (test_aux_capture contract).
    plain_layer = GlmMoeDsaDecoderLayer.__new__(GlmMoeDsaDecoderLayer)
    nn.Module.__init__(plain_layer)
    plain_calls = []

    class _PlainAttn(nn.Module):
        has_head_tp = False

        def forward(self, **kw):
            plain_calls.append(kw)

    plain_layer.self_attn = _PlainAttn()
    plain_layer.comm_manager = SimpleNamespace(gather_residual=lambda r, c: r)
    idle_ctx = SimpleNamespace(forward_mode=ForwardMode.IDLE)
    plain_layer.forward_idle_attn(
        torch.empty(0, dtype=torch.long), torch.empty((0, 32)), idle_ctx, None
    )
    assert plain_calls == []

    # 2. DP + head_tp=4 idle rank: forward_idle_attn enters self_attn and joins exchanges.
    dp_head_tp = Mapping(
        rank=3,
        world_size=4,
        attn_tp_size=1,
        attn_dp_size=4,
        attn_head_tp_size=4,
        dense_tp_size=1,
        dense_dp_size=4,
        moe_tp_size=1,
        moe_ep_size=4,
        nprocs_per_node=4,
    )
    attn = _make_attention(mapping=dp_head_tp, layer_id=0)
    assert attn.has_head_tp is True

    events: list[tuple] = []
    attn.head_tp_gather_tokens = lambda x, ctx: (
        events.append(("gather_tokens", x.shape[0])),
        torch.ones((2, x.shape[1]), dtype=x.dtype),
    )[1]

    class _StubQB(nn.Module):
        def forward(self, x):
            events.append(("q_b_proj", x.shape[0]))
            return (
                torch.ones(
                    (x.shape[0], attn.num_local_heads * attn.qk_head_dim), dtype=x.dtype
                ),
                None,
            )

    attn.q_b_proj = _StubQB()
    attn.forward_absorb_qkv_proj = lambda q, latent, pos, ctx, locs, **kw: (
        events.append(("absorb_qkv", q.shape[0], latent.shape[0])),
        q.new_empty(0, attn.num_heads, attn.kv_lora_rank + attn.qk_rope_head_dim),
    )[1]

    class _FailIndexer(nn.Module):
        def forward(self, *a, **kw):
            raise AssertionError(
                "idle DP rank without query shard must not invoke indexer"
            )

    attn.indexer = _FailIndexer()

    class _FailMQA(nn.Module):
        layer_id = 0

        def forward(self, *a, **kw):
            raise AssertionError("idle DP rank with 0 rows must not invoke attn_mqa")

    attn.attn_mqa = _FailMQA()
    attn.head_tp_gather_heads = lambda x, ctx: (
        events.append(("gather_heads", x.shape[0])),
        torch.ones((2, attn.num_local_heads, attn.kv_lora_rank), dtype=x.dtype),
    )[1]
    attn.project_latent_values = lambda x, out, gate: (
        events.append(("project_values", x.shape[0], out.shape[0])),
        out.fill_(1.0),
    )
    attn.project_output = lambda out, ctx, num_rows: (
        events.append(("project_output", out.shape[0], num_rows)),
        out.new_empty(num_rows, attn.hidden_size),
    )[1]

    layer = GlmMoeDsaDecoderLayer.__new__(GlmMoeDsaDecoderLayer)
    nn.Module.__init__(layer)
    layer.self_attn = attn
    layer.comm_manager = SimpleNamespace(
        pre_attn_comm=lambda x, _ctx: x,
        gather_residual=lambda r, _ctx: r,
    )
    backend = SimpleNamespace(
        sparse_topk=SparseTopKShare(),
        forward_decode_metadata=None,
        cache_placement=lambda _layer: None,
        takes_owned_decode_topk=lambda _layer: False,
    )
    pool = SimpleNamespace(
        set_index_k_buffer=lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("idle DP rank must not call set_index_k_buffer with 0 slots")
        )
    )
    # Peer rank 0 holds 2 decode rows; this rank (rank 3) is idle (0 rows).
    dp_ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=0,
        num_extends=0,
        input_num_tokens=0,
        forward_mode=ForwardMode.IDLE,
        output_layout=None,
        global_num_tokens=[2, 0, 0, 0],
        collective_global_num_tokens=[2, 0, 0, 0],
        query_shard=None,
    )
    layer.forward_idle_attn(
        torch.empty(0, dtype=torch.long),
        torch.empty((0, attn.hidden_size), dtype=torch.bfloat16),
        dp_ctx,
        None,
    )
    assert events == [
        ("gather_tokens", 0),
        ("q_b_proj", 2),
        ("absorb_qkv", 2, 0),
        ("gather_heads", 0),
        ("project_values", 2, 2),
        ("project_output", 2, 0),
    ]


# ---------------------------------------------------------------------------
# QCP / Head-TP invariants & 4-rank gloo numerical parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank", [0, 3])
def test_qcp_nextn_real_embed_after_set_embed_and_head_avoids_modulo_corruption(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    """Real QCP NextN embed_tokens rebuilt by set_embed_and_head matches target with zero collectives."""
    vocab_size, hidden_size, world = 154880, 8, 4
    shard_rows = vocab_size // world  # 38720
    mapping = _qcp_mapping(rank=rank, world_size=world, qcp=True, head_tp=False)

    # Target GlmMoeDsaModel builds replicated (tp_size=1) embed_tokens.
    target_embed = VocabParallelEmbedding(
        vocab_size, hidden_size, params_dtype=torch.bfloat16
    )
    row_vals = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)
    col_vals = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0) * 0.01
    with torch.no_grad():
        target_embed.weight.copy_((row_vals + col_vals).to(torch.bfloat16))
    target_head = nn.Parameter(
        torch.ones((shard_rows, hidden_size), dtype=torch.bfloat16), requires_grad=False
    )

    # Draft GlmMoeDsaForCausalLMNextN initially holds attn-TP sharded embed_tokens.
    draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size)
    draft.mapping = mapping
    model = GlmMoeDsaModelNextN.__new__(GlmMoeDsaModelNextN)
    nn.Module.__init__(model)
    model.mapping = mapping
    model.embed_tokens = VocabParallelEmbedding(
        vocab_size,
        hidden_size,
        params_dtype=torch.bfloat16,
        tp_rank=mapping.attn.tp_rank,
        tp_size=mapping.attn.tp_size,
        tp_group=mapping.attn.tp_group,
    )
    seen_enorm_inputs: list[torch.Tensor] = []
    model.enorm = lambda x: (seen_enorm_inputs.append(x.clone()), x)[1]
    model.hnorm = lambda x: x
    model.eh_proj = nn.Linear(
        2 * hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
    )
    with torch.no_grad():
        model.eh_proj.weight.zero_()
        model.eh_proj.weight[:, :hidden_size].copy_(
            torch.eye(hidden_size, dtype=torch.bfloat16)
        )

    class _PassDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.comm_manager = SimpleNamespace(final_norm=lambda h, r, c, n: (h, None))

        def forward(self, positions, hidden_states, ctx, residual):
            return hidden_states, residual

    model.decoder = _PassDecoder()
    model.shared_head = nn.Module()
    model.shared_head.norm = lambda x: x
    draft.model = model
    draft.lm_head = ParallelLMHead(
        vocab_size,
        hidden_size,
        params_dtype=torch.bfloat16,
        tp_rank=mapping.attn.tp_rank,
        tp_size=mapping.attn.tp_size,
        tp_group=mapping.attn.tp_group,
    )

    assert draft.model.embed_tokens.tp_size == world
    draft.set_embed_and_head(target_embed.weight, target_head)
    assert draft.model.embed_tokens.tp_size == 1
    assert draft.model.embed_tokens.weight is target_embed.weight

    # Must run purely locally under QCP without AG+RS or AR.
    for op_name in ("all_reduce", "token_all_gather_rows", "token_reduce_scatter"):
        monkeypatch.setattr(
            vocab_parallel_embedding,
            op_name,
            lambda *_a, _op=op_name, **_kw: (_ for _ in ()).throw(
                AssertionError(f"reconciled QCP NextN embed_tokens must not call {_op}")
            ),
        )

    # Full prompt puts tokens >= shard_rows on every QCP rank plus position 0 on rank 0.
    full_ids = torch.tensor(
        [0, 42000, shard_rows - 1, shard_rows, 90000, 120000, 140000, vocab_size - 1],
        dtype=torch.long,
    )
    full_pos = torch.arange(full_ids.numel(), dtype=torch.long)
    plan = QueryShardPlan.from_forward(
        total_tokens=full_ids.numel(),
        input_lengths=[full_ids.numel()],
        size=world,
        rank=rank,
        device="cpu",
    )
    local_ids = full_ids.index_select(0, plan.local_row_ids)
    local_pos = full_pos.index_select(0, plan.local_row_ids)
    captured = torch.zeros((plan.local_rows, hidden_size), dtype=torch.bfloat16)
    ctx = SimpleNamespace(forward_mode=ForwardMode.EXTEND, query_shard=plan)

    out, extra = draft.model(local_ids, local_pos, ctx, captured_hidden_states=captured)
    assert extra is None
    expected = target_embed.weight[local_ids]
    torch.testing.assert_close(seen_enorm_inputs[0], expected)
    torch.testing.assert_close(out, expected)
    # Confirm tokens >= shard_rows are NOT corrupted to id % shard_rows.
    high_mask = local_ids >= shard_rows
    assert high_mask.any()
    assert not torch.equal(
        out[high_mask], target_embed.weight[local_ids[high_mask] % shard_rows]
    )


@pytest.mark.parametrize(
    ("numerics", "expect_batch_invariant"), [("auto", False), ("rl-bitwise", True)]
)
def test_query_shard_prefill_topk_propagates_batch_invariant_envelope(
    monkeypatch: pytest.MonkeyPatch,
    numerics: str,
    expect_batch_invariant: bool,
) -> None:
    """_compute_prefill_topk_indices_query_shard matches DSABackend.batch_invariant."""
    mapping = _qcp_mapping(rank=0, world_size=4, qcp=True, head_tp=False)
    attn = _make_attention(mapping=mapping, layer_id=0)
    monkeypatch.setitem(global_server_args_dict, "numerics", numerics)
    plan = QueryShardPlan.from_forward(
        total_tokens=4, input_lengths=[4], size=4, rank=0, device="cpu"
    )
    group = QueryShardHistoryGroup(
        requests=slice(0, 1),
        row_base=0,
        rows=10,
        local_query=slice(0, plan.local_rows),
        gather=SimpleNamespace(),
    )
    meta = DSAQueryShardMetadata(plan=plan, groups=(group,))
    captured_flags: list[bool] = []

    def fake_dsa_prefill_topk(
        query,
        weights,
        kv_workspace_slots,
        row_starts,
        row_ends,
        *,
        topk: int,
        batch_invariant: bool = False,
        out=None,
        lens_out=None,
        **_kwargs,
    ):
        captured_flags.append(batch_invariant)
        res = torch.zeros((query.shape[0], topk), dtype=torch.int32)
        lens = torch.ones(query.shape[0], dtype=torch.int32)
        if out is not None:
            out.copy_(res)
            lens_out.copy_(lens)
            return out, lens_out
        return res, lens

    monkeypatch.setattr(glm5, "dsa_prefill_topk", fake_dsa_prefill_topk)

    backend = SimpleNamespace(
        require_query_shard_metadata=lambda: meta,
        gather_history_index_k=lambda _lid, _pool, g: (
            torch.zeros((g.rows, 16), dtype=torch.bfloat16),
            None,
        ),
        identity_workspace_slots=lambda rows, device: torch.arange(
            rows, device=device, dtype=torch.int64
        ),
    )
    pool = SimpleNamespace(index_k_page_size=64, index_k_format="bf16")
    ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool, query_shard=plan)
    indexer_out = GlmDsaIndexerOutput(
        query=torch.zeros((plan.local_rows, 2, 16), dtype=torch.bfloat16),
        key=torch.zeros((plan.local_rows, 16), dtype=torch.bfloat16),
        weights=torch.ones((plan.local_rows, 2), dtype=torch.float32),
    )
    attn._compute_prefill_topk_indices_query_shard(
        indexer_output=indexer_out,
        ctx=ctx,
        seq_lens=torch.tensor([10], dtype=torch.int32),
        row_starts=torch.zeros(plan.local_rows, dtype=torch.int32),
        row_ends=torch.full((plan.local_rows,), 10, dtype=torch.int32),
        candidate_lens_cpu=torch.full((plan.local_rows,), 10, dtype=torch.int64),
        kv_seq_lens=torch.tensor([10], dtype=torch.int32),
        max_seq_len=10,
        num_prefill_tokens=plan.local_rows,
        topk=4,
        row_requests=torch.zeros(plan.local_rows, dtype=torch.int32),
    )
    assert captured_flags == [expect_batch_invariant]


def test_nextn_forward_scopes_report_collective_sizing_to_draft_narrowing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On QCP, NextN reports narrowed collective sizing iff ctx.draft_narrowing is set."""
    extend_lens = [3, 4]
    plan = QueryShardPlan.from_forward(
        total_tokens=sum(extend_lens),
        input_lengths=extend_lens,
        size=4,
        rank=0,
        device="cpu",
    )
    mapping = _qcp_mapping(rank=0, world_size=4, qcp=True, head_tp=False)
    comm = CommManager(
        mapping=mapping,
        layer_id=0,
        is_moe=True,
        prev_is_moe=True,
        dense_batch_invariant=False,
        query_sharded=True,
    )
    monkeypatch.setattr(
        glm_moe_dsa_nextn,
        "token_all_gather_rows",
        lambda tensor, group, counts: torch.zeros(
            (sum(counts), tensor.shape[-1]), dtype=tensor.dtype
        ),
    )

    for has_narrowing, expected_counts in [
        (True, list(plan.sampled_rows_per_rank)),
        (False, list(plan.row_counts)),
    ]:
        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = mapping
        draft.lm_head = object()
        observed_counts: list[list[int]] = []
        observed_collective_tokens: list[int | None] = []

        def fake_model(ids, pos, ctx_, captured_hidden_states=None):
            observed_collective_tokens.append(ctx_.collective_num_tokens)
            observed_counts.append(comm.moe_tp_ep_group_scattered_num_tokens(ctx_))
            rows = plan.local_sampled_rows if has_narrowing else plan.local_rows
            return torch.zeros((rows, 8), dtype=torch.bfloat16), None

        draft.model = fake_model
        draft.logits_processor = lambda ids, h, lm, meta: "ok"
        ctx = ForwardContext(
            attn_backend=SimpleNamespace(),
            token_to_kv_pool=SimpleNamespace(),
            bs=2,
            num_extends=2,
            input_num_tokens=sum(extend_lens),
            forward_mode=ForwardMode.EXTEND,
            output_layout=None,
            gather_ids=torch.tensor([2, 6], dtype=torch.long),
            draft_narrowing=object() if has_narrowing else None,
            query_shard=plan,
            logits_rows_selected=False,
        )
        assert (
            draft.forward(
                ctx,
                torch.zeros(plan.local_rows, dtype=torch.long),
                torch.zeros(plan.local_rows, dtype=torch.long),
            )
            == "ok"
        )
        assert observed_counts == [expected_counts]
        assert observed_collective_tokens == [2 if has_narrowing else None]


def test_nextn_forward_aligns_idle_dp_rank_collective_sizing_without_draft_narrowing() -> (
    None
):
    """With dp_lm_head_tp, active & idle DP ranks report global_bs through model AND LogitsProcessor."""
    global_num_tokens = [8, 0, 0, 0]
    global_bs = [2, 0, 0, 0]
    observed_by_rank: dict[int, dict[str, object]] = {}
    lp_cfg = SimpleNamespace(vocab_size=64, hidden_size=8)

    for rank, own_rows, bs, mode, narrowing, gather_ids in [
        (0, 8, 2, ForwardMode.DECODE, object(), torch.tensor([3, 7], dtype=torch.long)),
        (1, 0, 0, ForwardMode.IDLE, None, None),
    ]:
        mapping = Mapping(
            rank=rank,
            world_size=4,
            attn_tp_size=1,
            attn_dp_size=4,
            attn_head_tp_size=4,
            lm_head_tp_size=4,
            dense_tp_size=4,
            dense_dp_size=1,
            moe_tp_size=1,
            moe_ep_size=4,
            nprocs_per_node=4,
        )
        comm = CommManager(
            mapping=mapping,
            layer_id=0,
            is_moe=True,
            prev_is_moe=True,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        real_lp = LogitsProcessor(
            lp_cfg,
            skip_all_gather=True,
            do_argmax=True,
            tp_rank=mapping.lm_head.tp_rank,
            tp_size=mapping.lm_head.tp_size,
            tp_group=mapping.lm_head.tp_group,
            attn_tp_size=mapping.attn.tp_size,
            dp_lm_head_tp=True,
        )
        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = mapping
        draft.lm_head = object()

        def fake_model(
            _ids,
            _pos,
            ctx_,
            captured_hidden_states=None,
            *,
            _rank=rank,
            _own_rows=own_rows,
            _bs=bs,
            _mapping=mapping,
            _comm=comm,
        ):
            observed_by_rank[_rank] = {
                "collective_num_tokens": ctx_.collective_num_tokens,
                "collective_global_num_tokens": list(ctx_.collective_global_num_tokens),
                "moe_scattered": _comm.moe_tp_ep_group_scattered_num_tokens(ctx_),
                "head_tp_in": head_tp_row_counts(
                    ctx_, _mapping, _own_rows, collective=False
                ),
                "head_tp_out": head_tp_row_counts(ctx_, _mapping, _bs, collective=True),
            }
            return torch.zeros((_bs, 8), dtype=torch.bfloat16), None

        def capture_logits_processor(
            _ids, h, _lm, meta, *, _rank=rank, _real_lp=real_lp
        ):
            observed_by_rank[_rank]["logits_collective_global_num_tokens"] = (
                None
                if meta.collective_global_num_tokens is None
                else list(meta.collective_global_num_tokens)
            )
            observed_by_rank[_rank]["lm_head_tp_row_counts"] = (
                _real_lp._lm_head_tp_row_counts(h, meta)
            )
            return h

        draft.model = fake_model
        draft.logits_processor = capture_logits_processor
        ctx = ForwardContext(
            attn_backend=SimpleNamespace(),
            token_to_kv_pool=SimpleNamespace(),
            bs=bs,
            num_extends=0,
            input_num_tokens=own_rows,
            forward_mode=mode,
            output_layout=None,
            gather_ids=gather_ids,
            draft_narrowing=narrowing,
            all_decode_or_idle=True,
            global_num_tokens=global_num_tokens,
            global_bs=global_bs,
            query_shard=None,
        )
        out = draft.forward(
            ctx,
            torch.zeros(own_rows, dtype=torch.long),
            torch.zeros(own_rows, dtype=torch.long),
        )
        assert tuple(out.shape) == (bs, 8)

    assert observed_by_rank[0] == {
        "collective_num_tokens": 2,
        "collective_global_num_tokens": [2, 0, 0, 0],
        "moe_scattered": [2, 0, 0, 0],
        "head_tp_in": [8, 0, 0, 0],
        "head_tp_out": [2, 0, 0, 0],
        "logits_collective_global_num_tokens": [2, 0, 0, 0],
        "lm_head_tp_row_counts": [2, 0, 0, 0],
    }
    assert observed_by_rank[1] == {
        "collective_num_tokens": 0,
        "collective_global_num_tokens": [2, 0, 0, 0],
        "moe_scattered": [2, 0, 0, 0],
        "head_tp_in": [8, 0, 0, 0],
        "head_tp_out": [2, 0, 0, 0],
        "logits_collective_global_num_tokens": [2, 0, 0, 0],
        "lm_head_tp_row_counts": [2, 0, 0, 0],
    }


@pytest.mark.parametrize(
    ("tp_batch_invariant", "expect_dense_bi"),
    [("attn+dense", True), ("attn", False), ("none", False)],
)
def test_decoder_layer_inherits_dense_batch_invariant_for_attn_plus_dense(
    monkeypatch: pytest.MonkeyPatch,
    tp_batch_invariant: str,
    expect_dense_bi: bool,
) -> None:
    """GlmMoeDsaDecoderLayer honors --tp-batch-invariant attn+dense on dense layers only."""
    monkeypatch.setitem(
        global_server_args_dict, "tp_batch_invariant", tp_batch_invariant
    )
    mapping = Mapping(
        rank=0,
        world_size=4,
        attn_tp_size=1,
        attn_dp_size=4,
        attn_head_tp_size=4,
        dense_tp_size=4,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=4,
        nprocs_per_node=4,
    )
    cfg = _tiny_config(num_hidden_layers=4)
    cfg.first_k_dense_replace = 3
    cfg.moe_layer_freq = 1
    cfg.n_routed_experts = 4
    cfg.n_shared_experts = 1
    cfg.num_experts_per_tok = 2
    cfg.n_group = 1
    cfg.topk_group = 1
    cfg.routed_scaling_factor = 1.0
    cfg.norm_topk_prob = True
    cfg.topk_method = "greedy"
    cfg.scoring_func = "softmax"
    cfg.moe_intermediate_size = 32
    cfg.intermediate_size = 32
    cfg.hidden_act = "silu"

    dense_layer = GlmMoeDsaDecoderLayer(
        config=cfg, layer_id=0, mapping=mapping, prefix="model.layers.0"
    )
    moe_layer = GlmMoeDsaDecoderLayer(
        config=cfg, layer_id=3, mapping=mapping, prefix="model.layers.3"
    )

    assert dense_layer.is_moe_layer is False
    assert dense_layer.dense_batch_invariant is expect_dense_bi
    assert dense_layer.comm_manager.dense_batch_invariant is expect_dense_bi
    assert type(dense_layer.mlp.down_proj).__name__ == (
        "ColumnParallelLinear" if expect_dense_bi else "RowParallelLinear"
    )

    assert moe_layer.is_moe_layer is True
    assert moe_layer.dense_batch_invariant is False
    assert moe_layer.comm_manager.dense_batch_invariant is False


# ---------------------------------------------------------------------------
# Real 4-rank CPU gloo numerical parity directly on GlmMoeDsaAttention
# ---------------------------------------------------------------------------

_GLOO_WORLD = 4
_GLOO_HIDDEN = 32
_GLOO_NUM_HEADS = 8
_GLOO_QK_NOPE, _GLOO_QK_ROPE, _GLOO_V_DIM = 8, 4, 6
_GLOO_Q_LORA, _GLOO_KV_LORA = 16, 12


def _gloo_init(rank: int, rendezvous: str, mapping: Mapping) -> None:
    from tokenspeed.runtime.distributed.comm_backend.nccl import NcclBackend
    from tokenspeed.runtime.distributed.comm_backend.registry import set_global_backend
    from tokenspeed.runtime.distributed.process_group_manager import (
        process_group_manager as pg_manager,
    )

    set_global_backend(NcclBackend())
    pg_manager.init_distributed(
        mapping,
        distributed_init_method=rendezvous,
        backend="gloo",
        timeout=60,
    )
    for group in (
        mapping.attn.tp_group,
        mapping.attn.head_tp_group,
        mapping.attn.qcp_group,
        mapping.dense.tp_group,
        mapping.moe.tp_ep_group,
        mapping.lm_head.tp_group,
    ):
        if len(group) == 1 or pg_manager.has_process_group("nccl", group):
            continue
        pg_manager.init_process_group(group, backend="gloo")
        pg_manager.register_process_group(
            "nccl", group, pg_manager.get_process_group("gloo", group)
        )
    global_server_args_dict["force_deterministic_rsag"] = True
    global_server_args_dict["logprob_order"] = "torch"
    global_server_args_dict["mapping"] = mapping


def _gloo_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def _gloo_weights() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(7)

    def linear(out_f: int, in_f: int) -> torch.Tensor:
        return torch.randn(out_f, in_f, generator=gen) / in_f**0.5

    return {
        "qkv_a": linear(_GLOO_Q_LORA + _GLOO_KV_LORA + _GLOO_QK_ROPE, _GLOO_HIDDEN),
        "q_b": linear(_GLOO_NUM_HEADS * (_GLOO_QK_NOPE + _GLOO_QK_ROPE), _GLOO_Q_LORA),
        "kv_b": linear(_GLOO_NUM_HEADS * (_GLOO_QK_NOPE + _GLOO_V_DIM), _GLOO_KV_LORA),
        "o": linear(_GLOO_HIDDEN, _GLOO_NUM_HEADS * _GLOO_V_DIM),
        "q_norm": torch.rand(_GLOO_Q_LORA, generator=gen) + 0.5,
        "kv_norm": torch.rand(_GLOO_KV_LORA, generator=gen) + 0.5,
    }


class _GlooDsaStubCore:
    """CPU stand-in for PagedAttention + DSABackend.forward_sparse_prefill."""

    def __init__(
        self,
        layer_id: int,
        *,
        slice_heads: int,
        every_heads: int,
        group: tuple[int, ...],
    ) -> None:
        self.layer_id = layer_id
        self.tp_q_head_num = every_heads
        self.slice_heads = slice_heads
        self.every_heads = every_heads
        self.group = group
        self.calls_by_heads: dict[int, int] = {slice_heads: 0, every_heads: 0}
        self.gathers = 0
        self.history_gathers = 0
        self.latent: torch.Tensor | None = None

    def latent_prologue(
        self, query, q_pe, latent_cache, positions, ctx, *, slots, expanded, key_rows
    ):
        assert expanded is None
        assert (
            query.shape[0]
            == q_pe.shape[0]
            == latent_cache.shape[0]
            == positions.shape[0]
        )
        assert query.shape[1] in (self.slice_heads, self.every_heads)
        if key_rows is None:
            assert slots.shape[0] == query.shape[0]
            latent = latent_cache
        else:
            plan = key_rows.plan
            assert latent_cache.shape[0] == plan.local_rows
            assert slots.shape[0] == plan.total_rows
            gathered = token_all_gather(
                latent_cache.contiguous(), key_rows.group, list(plan.row_counts)
            )
            self.gathers += 1
            latent = plan.to_span_order(gathered)[plan.local_row_ids]
        rotated = query.clone()
        rotated[..., _GLOO_KV_LORA:] = (
            q_pe * (positions.to(query.dtype) + 1.0)[:, None, None]
        )
        self.latent = latent[:, :_GLOO_KV_LORA].clone()
        return SimpleNamespace(query=rotated)

    def _attend(self, Q: torch.Tensor) -> torch.Tensor:
        heads = Q.shape[1]
        assert heads in (self.slice_heads, self.every_heads)
        self.calls_by_heads[heads] += 1
        kv_gain = 1.0 + self.latent.sum(dim=-1)
        out = Q[..., :_GLOO_KV_LORA] * kv_gain[:, None, None]
        out = out + 0.01 * Q[..., _GLOO_KV_LORA:].sum(dim=-1, keepdim=True)
        return out.reshape(Q.shape[0], heads * _GLOO_KV_LORA)

    def __call__(self, Q, k=None, v=None, positions=None, ctx=None, **kwargs):
        assert k is None and v is None
        return self._attend(Q)

    def sparse_prefill(self, plan: QueryShardPlan, *, q, layer, **kwargs):
        assert layer is self
        assert q.shape[0] == plan.local_rows
        assert q.shape[1] == self.every_heads
        token_all_gather(self.latent.contiguous(), self.group, list(plan.row_counts))
        self.history_gathers += 1
        return self._attend(q)


def _gloo_build_glm_attn(
    mapping: Mapping,
    weights: dict[str, torch.Tensor],
    *,
    is_nextn: bool = False,
) -> GlmMoeDsaAttention:
    cfg = SimpleNamespace(
        rms_norm_eps=1e-5,
        index_topk=4,
        index_n_heads=2,
        index_head_dim=16,
        indexer_rope_interleave=False,
        indexer_types=["shared"],
    )
    attn = GlmMoeDsaAttention(
        config=cfg,
        mapping=mapping,
        hidden_size=_GLOO_HIDDEN,
        num_heads=_GLOO_NUM_HEADS,
        qk_nope_head_dim=_GLOO_QK_NOPE,
        qk_rope_head_dim=_GLOO_QK_ROPE,
        v_head_dim=_GLOO_V_DIM,
        q_lora_rank=_GLOO_Q_LORA,
        kv_lora_rank=_GLOO_KV_LORA,
        max_position_embeddings=128,
        layer_id=0,
        prefix="layers.0.self_attn",
        reduce_attn_results=False,
        is_nextn=is_nextn,
    )
    attn.fused_qkv_a_proj_with_mqa.weight.data.copy_(weights["qkv_a"])
    attn.q_b_proj.weight_loader(attn.q_b_proj.weight, weights["q_b"])
    attn.kv_b_proj.weight_loader(attn.kv_b_proj.weight, weights["kv_b"])
    attn.o_proj.weight_loader(attn.o_proj.weight, weights["o"])
    attn.q_a_layernorm.weight.data.copy_(weights["q_norm"])
    attn.kv_a_layernorm.weight.data.copy_(weights["kv_norm"])
    attn.w_kc, attn.w_vc = _prepare_mla_kv_b_proj_weights(attn.kv_b_proj.weight, attn)

    def fused_norm(input_q_a, input_kv_a, output_q_a):
        output_q_a.copy_(_gloo_rms_norm(input_q_a, weights["q_norm"]))
        input_kv_a.copy_(_gloo_rms_norm(input_kv_a, weights["kv_norm"]))

    del attn.fused_qk_layernorm
    attn.fused_qk_layernorm = fused_norm
    del attn.attn_mqa
    attn.attn_mqa = _GlooDsaStubCore(
        0,
        slice_heads=attn.num_local_heads,
        every_heads=attn.num_heads if attn.has_head_tp else attn.num_local_heads,
        group=mapping.attn.qcp_group,
    )
    return attn


def _gloo_qcp_worker(
    rank: int, rendezvous: str, tp_batch_invariant: str, lengths: list[int]
) -> None:
    qcp_head_tp = _qcp_mapping(
        rank=rank, world_size=_GLOO_WORLD, qcp=True, head_tp=True
    )
    qcp_replicated = _qcp_mapping(
        rank=rank, world_size=_GLOO_WORLD, qcp=True, head_tp=False
    )
    _gloo_init(rank, rendezvous, qcp_head_tp)
    try:
        weights = _gloo_weights()
        total = sum(lengths)
        plan = QueryShardPlan.from_forward(
            total_tokens=total,
            input_lengths=lengths,
            size=_GLOO_WORLD,
            rank=rank,
            device="cpu",
        )
        gen = torch.Generator().manual_seed(11)
        hidden_full = torch.randn(total, _GLOO_HIDDEN, generator=gen)
        positions_full = torch.arange(total, dtype=torch.int64) * 2
        span_slots = torch.arange(total, dtype=torch.int64)
        own = plan.local_row_ids
        hidden = hidden_full[own].contiguous()
        positions = positions_full[own].contiguous()

        global_server_args_dict["tp_batch_invariant"] = "none"
        ref = _gloo_build_glm_attn(qcp_replicated, weights)
        global_server_args_dict["tp_batch_invariant"] = tp_batch_invariant
        sharded = _gloo_build_glm_attn(qcp_head_tp, weights)
        assert sharded.has_head_tp is True
        assert sharded.num_local_heads == _GLOO_NUM_HEADS // _GLOO_WORLD

        comm = CommManager(
            qcp_head_tp,
            layer_id=0,
            is_moe=False,
            prev_is_moe=False,
            dense_batch_invariant=False,
            query_sharded=True,
        )

        def make_extend_ctx(*, narrow: bool) -> ForwardContext:
            dummy_prefill = GlmDsaPrefillTopK(
                workspace_indices=torch.empty((plan.local_rows, 0), dtype=torch.int32),
                topk_lens=torch.zeros(plan.local_rows, dtype=torch.int32),
                page_table=torch.empty((0, 0), dtype=torch.int32),
                seq_lens=torch.tensor(lengths, dtype=torch.int32),
                kv_seq_lens=torch.tensor(lengths, dtype=torch.int32),
                max_seq_len=max(lengths),
                kv_workspace_slots=torch.empty(0, dtype=torch.int64),
            )
            backend = SimpleNamespace(
                spec_num_tokens=1,
                sparse_topk=SparseTopKShare(prefill=dummy_prefill),
                forward_decode_metadata=None,
                write_locations=lambda _layer, _mode: span_slots,
                forward_sparse_prefill=lambda **kw: kw["layer"].sparse_prefill(
                    plan, **kw
                ),
                cache_placement=lambda _layer: None,
                takes_owned_decode_topk=lambda _layer: False,
            )
            return ForwardContext(
                attn_backend=backend,
                token_to_kv_pool=None,
                bs=len(lengths),
                num_extends=len(lengths),
                input_num_tokens=total,
                forward_mode=ForwardMode.EXTEND,
                output_layout=None,
                gather_ids=torch.tensor(lengths, dtype=torch.long).cumsum(0) - 1,
                draft_narrowing=object() if narrow else None,
                query_shard=plan,
            )

        # 1. QCP Target Extend (uneven / empty-shard) through real GlmMoeDsaAttention.forward.
        ctx_ext = make_extend_ctx(narrow=False)
        expected = ref(positions, hidden, ctx_ext, comm)
        actual = sharded(positions, hidden, ctx_ext, comm)
        assert tuple(actual.shape) == (plan.local_rows, _GLOO_HIDDEN)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        assert sharded.attn_mqa.gathers == 1 and sharded.attn_mqa.history_gathers == 1

        # 2. QCP NextN Step-0 Narrowing (exercises local_rows > 0 & local_sampled_rows == 0).
        ctx_narrow = make_extend_ctx(narrow=True)
        with report_collective_sizing(ctx_narrow, ctx_narrow.bs, ctx_narrow.bs):
            expected_n = ref(positions, hidden, ctx_narrow, comm)
            actual_n = sharded(positions, hidden, ctx_narrow, comm)
        assert tuple(actual_n.shape) == (plan.local_sampled_rows, _GLOO_HIDDEN)
        torch.testing.assert_close(actual_n, expected_n, atol=1e-4, rtol=1e-4)

        # 3. QCP NextN Replicated-Row Decode (query_shard=None, head_tp_exchanges=False).
        bs = 2
        gen_d = torch.Generator().manual_seed(13)
        dec_rows = torch.randn(bs, _GLOO_HIDDEN, generator=gen_d)
        dec_pos = torch.tensor([5, 9], dtype=torch.int64)
        dummy_decode = GlmDsaDecodeTopK(
            topk_indices=torch.zeros((bs, 4), dtype=torch.int32),
            topk_lens=torch.ones(bs, dtype=torch.int32),
            dcp_index=None,
        )
        dec_backend = SimpleNamespace(
            spec_num_tokens=1,
            sparse_topk=SparseTopKShare(decode=dummy_decode),
            forward_decode_metadata=None,
            write_locations=lambda _layer, _mode: torch.arange(bs, dtype=torch.int64),
            cache_placement=lambda _layer: None,
            takes_owned_decode_topk=lambda _layer: False,
        )
        dec_ctx = ForwardContext(
            attn_backend=dec_backend,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=0,
            input_num_tokens=bs,
            forward_mode=ForwardMode.DECODE,
            output_layout=None,
            query_shard=None,
        )
        assert not sharded.head_tp_exchanges(dec_ctx)
        expected_d = ref(dec_pos, dec_rows, dec_ctx, comm)
        actual_d = sharded(dec_pos, dec_rows, dec_ctx, comm)
        assert tuple(actual_d.shape) == (bs, _GLOO_HIDDEN)
        torch.testing.assert_close(actual_d, expected_d, atol=1e-4, rtol=1e-4)
        assert sharded.attn_mqa.calls_by_heads == {
            _GLOO_NUM_HEADS // _GLOO_WORLD: 1,
            _GLOO_NUM_HEADS: 2,
        }
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _gloo_dp_worker(rank: int, rendezvous: str, tp_batch_invariant: str) -> None:
    dp_head_tp = Mapping(
        rank=rank,
        world_size=_GLOO_WORLD,
        attn_tp_size=1,
        attn_dp_size=_GLOO_WORLD,
        attn_head_tp_size=_GLOO_WORLD,
        lm_head_tp_size=_GLOO_WORLD,
        dense_tp_size=_GLOO_WORLD,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=_GLOO_WORLD,
        nprocs_per_node=_GLOO_WORLD,
    )
    dp_replicated = Mapping(
        rank=rank,
        world_size=_GLOO_WORLD,
        attn_tp_size=1,
        attn_dp_size=_GLOO_WORLD,
        dense_tp_size=1,
        dense_dp_size=_GLOO_WORLD,
        moe_tp_size=1,
        moe_ep_size=_GLOO_WORLD,
        nprocs_per_node=_GLOO_WORLD,
    )
    _gloo_init(rank, rendezvous, dp_head_tp)
    try:
        weights = _gloo_weights()
        row_counts = [
            2,
            0,
            4,
            2,
        ]  # rank 1 is idle; active ranks carry 2-token verify windows
        own_rows = row_counts[rank]
        gen = torch.Generator().manual_seed(19 + rank)
        hidden = torch.randn(own_rows, _GLOO_HIDDEN, generator=gen)
        positions = torch.arange(own_rows, dtype=torch.int64) + rank

        global_server_args_dict["tp_batch_invariant"] = "none"
        ref = _gloo_build_glm_attn(dp_replicated, weights)
        global_server_args_dict["tp_batch_invariant"] = tp_batch_invariant
        sharded = _gloo_build_glm_attn(dp_head_tp, weights)

        comm = CommManager(
            dp_head_tp,
            layer_id=0,
            is_moe=False,
            prev_is_moe=False,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        idle_layer = GlmMoeDsaDecoderLayer.__new__(GlmMoeDsaDecoderLayer)
        nn.Module.__init__(idle_layer)
        idle_layer.self_attn = sharded
        idle_layer.comm_manager = comm

        def make_dp_ctx(*, narrow: bool) -> ForwardContext:
            # Under narrowing (spec_num_tokens=2), verify windows [2, 0, 4, 2] narrow to bs [1, 0, 2, 1].
            narrow_counts = [1, 0, 2, 1]
            gather_map = {
                0: torch.tensor([1], dtype=torch.long),
                1: None,
                2: torch.tensor([1, 3], dtype=torch.long),
                3: torch.tensor([0], dtype=torch.long),
            }
            dummy_decode = (
                GlmDsaDecodeTopK(
                    topk_indices=torch.zeros((own_rows, 4), dtype=torch.int32),
                    topk_lens=torch.ones(own_rows, dtype=torch.int32),
                    dcp_index=None,
                )
                if own_rows > 0
                else None
            )
            backend = SimpleNamespace(
                spec_num_tokens=2 if narrow else 1,
                sparse_topk=SparseTopKShare(decode=dummy_decode),
                forward_decode_metadata=None,
                write_locations=lambda _layer, _mode: torch.arange(
                    own_rows, dtype=torch.int64
                ),
                cache_placement=lambda _layer: None,
                takes_owned_decode_topk=lambda _layer: False,
            )
            return ForwardContext(
                attn_backend=backend,
                token_to_kv_pool=None,
                bs=narrow_counts[rank] if narrow else own_rows,
                num_extends=0,
                input_num_tokens=own_rows,
                forward_mode=ForwardMode.DECODE if own_rows > 0 else ForwardMode.IDLE,
                output_layout=None,
                gather_ids=gather_map[rank] if narrow else None,
                draft_narrowing=(object() if (narrow and own_rows > 0) else None),
                all_decode_or_idle=True,
                global_num_tokens=row_counts,
                global_bs=narrow_counts if narrow else row_counts,
                query_shard=None,
            )

        # 1. Attention-DP + Head-TP Decode (rank 1 idle enters via forward_idle_attn).
        ctx_dec = make_dp_ctx(narrow=False)
        if own_rows > 0:
            expected = ref(positions, hidden, ctx_dec, comm)
            actual = sharded(positions, hidden, ctx_dec, comm)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        else:
            idle_layer.forward_idle_attn(positions, hidden, ctx_dec, None)
            assert sharded.attn_mqa.calls_by_heads[_GLOO_NUM_HEADS] == 0

        # 2. Attention-DP + Head-TP + LM-Head-TP NextN Step-0 Narrowing across
        # active + idle ranks, driven end-to-end through real
        # GlmMoeDsaForCausalLMNextN.forward + ParallelLMHead + LogitsProcessor
        # (dp_lm_head_tp=True) so idle rank 1 (draft_narrowing=None) exercises
        # both the decoder and LM-head collective sizing gates.
        ctx_narrow = make_dp_ctx(narrow=True)
        vocab_size = 64
        head_gen = torch.Generator().manual_seed(31)
        full_lm_head_w = torch.randn(vocab_size, _GLOO_HIDDEN, generator=head_gen) / (
            _GLOO_HIDDEN**0.5
        )
        shard_v = vocab_size // _GLOO_WORLD
        lm_cfg = SimpleNamespace(vocab_size=vocab_size, hidden_size=_GLOO_HIDDEN)

        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = dp_head_tp
        draft.lm_head = ParallelLMHead(
            vocab_size,
            _GLOO_HIDDEN,
            params_dtype=torch.float32,
            tp_rank=dp_head_tp.lm_head.tp_rank,
            tp_size=dp_head_tp.lm_head.tp_size,
            tp_group=dp_head_tp.lm_head.tp_group,
        )
        with torch.no_grad():
            draft.lm_head.weight.copy_(
                full_lm_head_w[rank * shard_v : (rank + 1) * shard_v]
            )
        draft.logits_processor = LogitsProcessor(
            lm_cfg,
            skip_all_gather=True,
            do_argmax=True,
            tp_rank=dp_head_tp.lm_head.tp_rank,
            tp_size=dp_head_tp.lm_head.tp_size,
            tp_group=dp_head_tp.lm_head.tp_group,
            attn_tp_size=dp_head_tp.attn.tp_size,
            dp_lm_head_tp=True,
        )
        draft.logits_processor.prepare_communication(draft.lm_head)

        expected_narrow_holder: list[torch.Tensor] = []

        def run_nextn_model(_ids, pos, c, captured_hidden_states=None):
            if own_rows > 0:
                actual_n = sharded(pos, hidden, c, comm)
                assert tuple(actual_n.shape) == (c.bs, _GLOO_HIDDEN)
                expected_n = ref(pos, hidden, c, comm)
                torch.testing.assert_close(actual_n, expected_n, atol=1e-4, rtol=1e-4)
                expected_narrow_holder.append(expected_n)
                return actual_n, None
            idle_layer.forward_idle_attn(pos, hidden, c, None)
            assert sharded.attn_mqa.calls_by_heads[_GLOO_NUM_HEADS] == 0
            return hidden, None

        draft.model = run_nextn_model
        out_n = draft.forward(
            ctx_narrow,
            torch.zeros(own_rows, dtype=torch.long),
            positions,
        )
        assert tuple(out_n.next_token_logits.shape) == (ctx_narrow.bs, vocab_size)
        assert tuple(out_n.next_token_ids.shape) == (ctx_narrow.bs,)
        if own_rows > 0:
            expected_logits = expected_narrow_holder[0] @ full_lm_head_w.T
            torch.testing.assert_close(
                out_n.next_token_logits, expected_logits, atol=1e-4, rtol=1e-4
            )
            assert torch.equal(
                out_n.next_token_ids, torch.argmax(expected_logits, dim=-1)
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp_batch_invariant", ["none", "attn"])
@pytest.mark.parametrize("lengths", [[4, 3], [2, 1]])
def test_glm_moe_dsa_qcp_head_tp_gloo_matches_head_replicated(
    tmp_path, tp_batch_invariant: str, lengths: list[int]
) -> None:
    """Real 4-rank gloo parity for QCP Target Extend, NextN Narrowing, and NextN Decode."""
    mp.spawn(
        _gloo_qcp_worker,
        args=((tmp_path / "rv").as_uri(), tp_batch_invariant, lengths),
        nprocs=_GLOO_WORLD,
        join=True,
    )


@pytest.mark.parametrize("tp_batch_invariant", ["none", "attn"])
def test_glm_moe_dsa_dp_head_tp_gloo_matches_head_replicated(
    tmp_path, tp_batch_invariant: str
) -> None:
    """Real 4-rank gloo parity for Attention-DP + Head-TP Decode and NextN Narrowing."""
    mp.spawn(
        _gloo_dp_worker,
        args=((tmp_path / "rv").as_uri(), tp_batch_invariant),
        nprocs=_GLOO_WORLD,
        join=True,
    )


def test_dsa_backend_identity_workspace_slots_cache_and_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DSABackend caches identity workspace slots lazily and QCP prefill reuses them."""
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
        DSABackend,
        DSAQueryShardMetadata,
        QueryShardHistoryGroup,
    )

    backend = DSABackend.__new__(DSABackend)
    backend._identity_workspace_slots_cell = [None]
    backend._workspace_memory_saver = None

    s1 = backend.identity_workspace_slots(64, "cpu")
    assert s1.dtype == torch.int64
    assert torch.equal(s1, torch.arange(64, dtype=torch.int64))
    base_ptr = s1.data_ptr()

    # Smaller / equal request reuses the exact same backing storage (zero reallocation).
    s2 = backend.identity_workspace_slots(32, "cpu")
    assert s2.data_ptr() == base_ptr
    assert torch.equal(s2, torch.arange(32, dtype=torch.int64))

    # Larger request grows on demand.
    s3 = backend.identity_workspace_slots(128, "cpu")
    assert s3.numel() == 128
    assert torch.equal(s3, torch.arange(128, dtype=torch.int64))
    grown_ptr = s3.data_ptr()
    assert backend.identity_workspace_slots(96, "cpu").data_ptr() == grown_ptr

    # Verify _compute_prefill_topk_indices_query_shard passes the cached slice to dsa_prefill_topk.
    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.attn_mqa = SimpleNamespace(layer_id=0)
    attn.index_topk = 2
    attn.index_query_fp8 = False
    attn.index_query_mxfp4 = False
    attn.indexer_logits_dtype = torch.float32
    attn.indexer = SimpleNamespace(weights_softmax_scale=1.0)

    group = QueryShardHistoryGroup(
        requests=slice(0, 1),
        row_base=0,
        rows=8,
        local_query=slice(0, 2),
        gather=SimpleNamespace(),
    )
    meta = DSAQueryShardMetadata(plan=SimpleNamespace(), groups=(group,))
    backend.query_shard_metadata = meta
    backend.gather_history_index_k = lambda _lid, _pool, _g: (
        torch.zeros((8, 4), dtype=torch.bfloat16),
        None,
    )
    pool = SimpleNamespace(index_k_page_size=64, index_k_format="bf16")
    ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool)
    indexer_output = SimpleNamespace(
        query=torch.zeros((2, 2, 4), dtype=torch.bfloat16),
        weights=torch.zeros((2, 2), dtype=torch.float32),
        query_proj=None,
    )

    seen_slots: list[torch.Tensor] = []

    def fake_prefill_topk(_q, _w, slots, *_a, out, lens_out, **_kw):
        seen_slots.append(slots)
        out.zero_()
        lens_out.fill_(2)
        return out, lens_out

    monkeypatch.setattr(glm5, "dsa_prefill_topk", fake_prefill_topk)
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "none")

    call_kw = dict(
        indexer_output=indexer_output,
        ctx=ctx,
        seq_lens=torch.tensor([8], dtype=torch.int32),
        row_starts=torch.tensor([0, 0], dtype=torch.int32),
        row_ends=torch.tensor([4, 8], dtype=torch.int32),
        candidate_lens_cpu=torch.tensor([4, 8], dtype=torch.int32),
        kv_seq_lens=torch.tensor([8], dtype=torch.int32),
        max_seq_len=8,
        num_prefill_tokens=2,
        topk=2,
        row_requests=torch.tensor([0, 0], dtype=torch.int32),
    )
    attn._compute_prefill_topk_indices_query_shard(**call_kw)
    attn._compute_prefill_topk_indices_query_shard(**call_kw)
    assert len(seen_slots) == 2
    assert seen_slots[0].data_ptr() == grown_ptr
    assert seen_slots[1].data_ptr() == grown_ptr
    assert torch.equal(seen_slots[0], torch.arange(8, dtype=torch.int64))

    # Production path: CacheGroupRouter forwards identity_workspace_slots
    # straight to the underlying DSABackend without falling back to torch.arange.
    from tokenspeed.runtime.layers.attention.backends.paged.router import (
        CacheGroupRouter,
    )

    router = CacheGroupRouter.__new__(CacheGroupRouter)
    router.leaves = {0: backend}
    seen_slots.clear()
    attn._compute_prefill_topk_indices_query_shard(
        **{
            **call_kw,
            "ctx": SimpleNamespace(attn_backend=router, token_to_kv_pool=pool),
        }
    )
    assert len(seen_slots) == 1
    assert seen_slots[0].data_ptr() == grown_ptr

    # Indexless "cuda" normalizes to cuda:<current_device> instead of perpetual cache miss.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    class _FakeCudaBuf:
        device = torch.device("cuda", 0)

        def numel(self) -> int:
            return 64

        def __getitem__(self, key):
            return ("sliced", key)

    fake_buf = _FakeCudaBuf()
    backend._identity_workspace_slots = fake_buf
    assert backend.identity_workspace_slots(16, "cuda") == ("sliced", slice(None, 16))
    assert backend._identity_workspace_slots is fake_buf


def test_dsa_backend_identity_workspace_slots_shared_with_draft_and_cleared_on_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """QCP preallocates budgeted identity_slots once, shares with draft, and drops old buffer before fallback growth."""
    import gc
    import weakref
    from contextlib import contextmanager

    from tokenspeed.runtime.layers.attention.backends.paged import dsa as dsa_mod
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import DSABackend

    recorded_regions: list[str] = []

    class _RecordingMemorySaver:
        @contextmanager
        def named_region(self, name: str):
            recorded_regions.append(name)
            yield

    saver = _RecordingMemorySaver()

    def _make_stub_leaf() -> DSABackend:
        leaf = DSABackend.__new__(DSABackend)
        leaf.device = torch.device("cpu")
        leaf.kernel_page_size = 64
        leaf.index_head_dim = 128
        leaf.index_k_format = "bf16"
        leaf.kv_row_elements = 16
        leaf.data_type = torch.bfloat16
        leaf._history_prefill = False
        leaf._history_workspace = None
        leaf._identity_workspace_slots_cell = [None]
        leaf._workspace_memory_saver = saver
        leaf.kpool_runtime = None
        leaf.cache_pool = None
        return leaf

    target = _make_stub_leaf()
    draft = _make_stub_leaf()
    allocated_bytes = target.preallocate_history_gather_workspace(max_model_len=128)
    workspace = target.history_gather_workspace()
    assert workspace is not None
    assert workspace.identity_slots is not None
    assert workspace.identity_slots.shape == (128,)
    assert workspace.identity_slots.dtype == torch.int64
    assert allocated_bytes == workspace.nbytes
    assert allocated_bytes == (
        workspace.kv.nbytes + workspace.index_k.nbytes + workspace.identity_slots.nbytes
    )
    ws_key = id(workspace)
    draft.adopt_history_gather_workspace(workspace)

    # Normal QCP path: target and draft reuse the preallocated workspace buffer
    # with zero lazy allocations or growth.
    t_slots = target.identity_workspace_slots(64, "cpu")
    d_slots = draft.identity_workspace_slots(128, "cpu")
    assert t_slots.data_ptr() == workspace.identity_slots.data_ptr()
    assert d_slots.data_ptr() == workspace.identity_slots.data_ptr()
    assert torch.equal(d_slots, torch.arange(128, dtype=torch.int64))
    assert recorded_regions == []

    # Fallback growth above workspace.rows allocates inside the persistent
    # workspace region and shares the grown buffer across target and draft.
    d_grown = draft.identity_workspace_slots(256, "cpu")
    t_after_grow = target.identity_workspace_slots(192, "cpu")
    assert t_after_grow.data_ptr() == d_grown.data_ptr()
    assert torch.equal(t_after_grow, torch.arange(192, dtype=torch.int64))
    assert recorded_regions == ["workspace"]

    # Rebinding the cache pool drops the oversized fallback buffer and restores
    # the preallocated workspace identity_slots for both leaves.
    target._publish_cache_pool(SimpleNamespace())
    assert target._identity_workspace_slots is workspace.identity_slots
    assert draft._identity_workspace_slots is workspace.identity_slots
    assert target._workspace_memory_saver is None

    # Fallback growth on a standalone (non-preallocated) leaf releases the old
    # buffer BEFORE torch.arange allocates its replacement (no double-live peak).
    standalone = _make_stub_leaf()
    standalone.identity_workspace_slots(64, "cpu")
    old_ref = weakref.ref(standalone._identity_workspace_slots)
    assert old_ref() is not None

    real_arange = torch.arange
    old_alive_during_alloc: list[bool] = []

    def tracking_arange(*args, **kwargs):
        old_alive_during_alloc.append(old_ref() is not None)
        return real_arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", tracking_arange)
    grown = standalone.identity_workspace_slots(128, "cpu")
    assert old_alive_during_alloc == [False]
    assert torch.equal(grown, real_arange(128, dtype=torch.int64))

    # Rebinding a standalone leaf clears its lazy slot buffer to None.
    standalone._publish_cache_pool(SimpleNamespace())
    assert standalone._identity_workspace_slots is None

    # Finalizer removes the weak workspace map entry once the workspace is collected.
    del workspace, target, draft, t_slots, d_slots, d_grown, t_after_grow
    gc.collect()
    assert ws_key not in dsa_mod._WORKSPACE_IDENTITY_SLOTS


def test_nextn_forward_does_not_over_narrow_unnarrowed_multi_token_non_qcp() -> None:
    """Active unnarrowed non-QCP NextN forward preserves input_num_tokens for collectives."""
    mapping = Mapping(rank=0, world_size=2, attn_tp_size=2, moe_ep_size=2)
    cm = CommManager(
        mapping=mapping,
        layer_id=0,
        is_moe=True,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
    nn.Module.__init__(draft)
    draft.mapping = mapping

    seen_scattered: list[list[int]] = []
    seen_collective_num: list[int | None] = []
    seen_collective_global: list[list[int] | None] = []

    def fake_model(input_ids, positions, ctx, captured_hidden_states=None):
        del input_ids, positions, captured_hidden_states
        seen_collective_num.append(ctx.collective_num_tokens)
        seen_collective_global.append(ctx.collective_global_num_tokens)
        seen_scattered.append(cm.attn_tp_group_scattered_num_tokens(ctx))
        return torch.zeros((ctx.input_num_tokens, 8)), None

    draft.model = fake_model
    draft.lm_head = None
    draft.logits_processor = lambda _ids, h, _head, _meta: h

    # 1. Active unnarrowed multi-token forward (bs=2, input_num_tokens=4, draft_narrowing=None):
    # must NOT report bs=2 -> scattered counts stay [2, 2], not [1, 1].
    ctx_unnarrowed = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=2,
        input_num_tokens=4,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        draft_narrowing=None,
        query_shard=None,
        global_bs=[2],
        global_num_tokens=[4],
    )
    draft.forward(
        ctx_unnarrowed,
        torch.zeros(4, dtype=torch.long),
        torch.arange(4, dtype=torch.long),
    )
    assert seen_collective_num == [None]
    assert seen_collective_global == [None]
    assert seen_scattered == [[2, 2]]

    # 2. Active narrowed forward (draft_narrowing != None): narrows to bs=2 -> [1, 1].
    seen_scattered.clear()
    seen_collective_num.clear()
    seen_collective_global.clear()
    ctx_narrowed = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=2,
        num_extends=2,
        input_num_tokens=4,
        forward_mode=ForwardMode.EXTEND,
        output_layout=None,
        draft_narrowing=SimpleNamespace(),
        query_shard=None,
        global_bs=[2],
        global_num_tokens=[4],
    )
    draft.forward(
        ctx_narrowed,
        torch.zeros(4, dtype=torch.long),
        torch.arange(4, dtype=torch.long),
    )
    assert seen_collective_num == [2]
    assert seen_collective_global == [[2]]
    assert seen_scattered == [[1, 1]]

    # 3. Idle non-QCP DP rank (draft_narrowing=None, forward_mode=IDLE): still reports global_bs.
    seen_scattered.clear()
    seen_collective_num.clear()
    seen_collective_global.clear()
    ctx_idle = ForwardContext(
        attn_backend=None,
        token_to_kv_pool=None,
        bs=0,
        num_extends=0,
        input_num_tokens=0,
        forward_mode=ForwardMode.IDLE,
        output_layout=None,
        draft_narrowing=None,
        query_shard=None,
        global_bs=[2, 0],
        global_num_tokens=[4, 0],
    )
    draft.forward(
        ctx_idle,
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, dtype=torch.long),
    )
    assert seen_collective_num == [0]
    assert seen_collective_global == [[2, 0]]


def _gloo_dp2_tp2_ep4_nextn_worker(rank: int, rendezvous: str) -> None:
    """4-rank gloo worker: DP2 / attn_tp=2 / EP4 NextN Step-0 narrowing with 0-row rank & IDLE DP group."""
    mapping = Mapping(
        rank=rank,
        world_size=_GLOO_WORLD,
        attn_dp_size=2,
        attn_tp_size=2,
        dense_tp_size=4,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=4,
        nprocs_per_node=_GLOO_WORLD,
    )
    _gloo_init(rank, rendezvous, mapping)
    try:
        global_server_args_dict["moe_combine_order"] = "rank"
        cm = CommManager(
            mapping=mapping,
            layer_id=0,
            is_moe=True,
            prev_is_moe=False,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        assert not cm.use_all_reduce(is_moe=True)

        # DP group 0 (ranks 0, 1): 1 request with 2-token verify window -> narrows to bs=1,
        # so attn_tp=2 scatters [1, 0] (rank 1 holds 0 scattered rows!).
        # DP group 1 (ranks 2, 3): IDLE (bs=0, input_num_tokens=0, draft_narrowing=None).
        is_dp0 = mapping.attn.dp_rank == 0
        own_tokens = 2 if is_dp0 else 0
        own_bs = 1 if is_dp0 else 0
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=own_bs,
            num_extends=0,
            input_num_tokens=own_tokens,
            forward_mode=ForwardMode.DECODE if is_dp0 else ForwardMode.IDLE,
            output_layout=None,
            gather_ids=torch.tensor([1], dtype=torch.long) if is_dp0 else None,
            draft_narrowing=SimpleNamespace() if is_dp0 else None,
            all_decode_or_idle=True,
            global_num_tokens=[2, 2, 0, 0],
            global_bs=[1, 1, 0, 0],
            query_shard=None,
        )

        # Deterministic per-TP-rank attention partials + narrowed residual on DP0.
        hidden_dim = _GLOO_HIDDEN
        vocab_size = 64
        gen = torch.Generator().manual_seed(101)
        part0 = torch.randn(1, hidden_dim, generator=gen)
        part1 = torch.randn(1, hidden_dim, generator=gen)
        res_full = torch.randn(1, hidden_dim, generator=gen)
        lm_w = torch.randn(vocab_size, hidden_dim, generator=gen) / (hidden_dim**0.5)

        draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
        nn.Module.__init__(draft)
        draft.mapping = mapping
        draft.lm_head = ReplicatedLinear(
            hidden_dim, vocab_size, bias=False, params_dtype=torch.float32
        )
        with torch.no_grad():
            draft.lm_head.weight.copy_(lm_w)
        draft.logits_processor = LogitsProcessor(
            SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_dim),
            skip_all_gather=True,
            do_argmax=True,
            tp_rank=mapping.lm_head.tp_rank,
            tp_size=mapping.lm_head.tp_size,
            tp_group=mapping.lm_head.tp_group,
            attn_tp_size=mapping.attn.tp_size,
            dp_lm_head_tp=False,
        )

        def run_moe_nextn_model(_ids, _pos, c, captured_hidden_states=None):
            del captured_hidden_states
            if is_dp0:
                attn_partial = part0 if mapping.attn.tp_rank == 0 else part1
                h, r = cm.post_attn_comm(attn_partial, res_full, c)
                expected_scattered = 1 if mapping.attn.tp_rank == 0 else 0
                assert h.shape == (expected_scattered, hidden_dim)
                assert r.shape == (expected_scattered, hidden_dim)
                # Post-attention residual add before MoE.
                r = h + r
                h_in = r.clone()
            else:
                h_in = torch.empty((0, hidden_dim), dtype=torch.float32)
                r = h_in

            # All 4 ranks join real EP4 pre_moe_comm / post_moe_comm collectives.
            moe_in = cm.pre_moe_comm(h_in, c)
            assert moe_in.shape == (1, hidden_dim)
            # Each EP rank contributes (rank + 1) * moe_in -> sum across EP4 is 10 * moe_in.
            moe_partial = moe_in * float(rank + 1)
            moe_out, r = cm.post_moe_comm(moe_partial, r, c)
            expected_own = 1 if rank == 0 else 0
            assert moe_out.shape == (expected_own, hidden_dim)
            if not c.forward_mode.is_idle():
                h_final = moe_out + r
                h_final, _ = cm.post_final_norm_comm(h_final, r, c)
                return h_final, None
            return moe_out, None

        draft.model = run_moe_nextn_model
        out = draft.forward(
            ctx,
            torch.zeros(own_tokens, dtype=torch.long),
            torch.arange(own_tokens, dtype=torch.long),
        )
        assert tuple(out.next_token_logits.shape) == (own_bs, vocab_size)
        assert tuple(out.next_token_ids.shape) == (own_bs,)
        if is_dp0:
            # Expected: r = (part0 + part1) + res_full; h_final = 10 * r + r = 11 * r.
            expected_h = 11.0 * (part0 + part1 + res_full)
            expected_logits = expected_h @ lm_w.T
            torch.testing.assert_close(
                out.next_token_logits, expected_logits, atol=1e-4, rtol=1e-4
            )
            assert torch.equal(
                out.next_token_ids, torch.argmax(expected_logits, dim=-1)
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_glm_moe_dsa_dp2_tp2_ep4_nextn_narrowing_gloo(tmp_path) -> None:
    """4-rank gloo DP2/attn_tp=2/EP4 NextN narrowing with 0-row rank and IDLE DP group."""
    mp.spawn(
        _gloo_dp2_tp2_ep4_nextn_worker,
        args=((tmp_path / "rv_dp2_tp2_ep4").as_uri(),),
        nprocs=_GLOO_WORLD,
        join=True,
    )


def _cpu_vocab_parallel_argmax_keys(
    logits: torch.Tensor, *, vocab_offset: int, out: torch.Tensor
) -> torch.Tensor:
    """CPU reference matching tokenspeed_kernel.ops.sampling.triton.vocab_parallel_argmax."""
    if logits.shape[0] == 0:
        return out
    vals, local_idx = logits.float().max(dim=-1)
    bits = vals.view(torch.int32)
    bits = torch.where(vals == 0.0, torch.zeros_like(bits), bits)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    ordered = torch.where(
        torch.isnan(vals), torch.full_like(ordered, 0x7FFFFFFF), ordered
    ).to(torch.int64)
    global_idx = local_idx.to(torch.int64) + vocab_offset
    out.copy_((ordered << 32) | (0xFFFFFFFF - global_idx))
    return out


def _cpu_argmax_key_index(keys: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    if keys.numel() == 0:
        return out
    out.copy_((0xFFFFFFFF - (keys & 0xFFFFFFFF)).to(out.dtype))
    return out


def _gloo_dp2_tp2_lmhead_tp4_dist_argmax_worker(rank: int, rendezvous: str) -> None:
    """4-rank gloo worker: DP2/attn_tp=2/lm_head_tp=4 (_row_replicas=2) with _dist_argmax_state active."""
    from tokenspeed.runtime.layers import logits_processor as lp_mod

    mapping = Mapping(
        rank=rank,
        world_size=_GLOO_WORLD,
        attn_dp_size=2,
        attn_tp_size=2,
        lm_head_tp_size=4,
        dense_tp_size=4,
        dense_dp_size=1,
        moe_tp_size=1,
        moe_ep_size=4,
        nprocs_per_node=_GLOO_WORLD,
    )
    _gloo_init(rank, rendezvous, mapping)
    try:
        # Exercise real non-vetoed distributed argmax path (not force_deterministic_rsag=True).
        global_server_args_dict["force_deterministic_rsag"] = False
        global_server_args_dict["numerics"] = "auto"
        orig_keys = lp_mod.vocab_parallel_argmax_keys
        orig_idx = lp_mod.argmax_key_index
        argmax_calls = 0

        def _counting_vocab_parallel_argmax_keys(*args, **kwargs):
            nonlocal argmax_calls
            argmax_calls += 1
            return _cpu_vocab_parallel_argmax_keys(*args, **kwargs)

        lp_mod.vocab_parallel_argmax_keys = _counting_vocab_parallel_argmax_keys
        lp_mod.argmax_key_index = _cpu_argmax_key_index
        try:
            hidden_dim = _GLOO_HIDDEN
            vocab_size = 64
            shard_v = vocab_size // _GLOO_WORLD
            gen = torch.Generator().manual_seed(202)
            full_w = torch.randn(vocab_size, hidden_dim, generator=gen) / (
                hidden_dim**0.5
            )
            dp0_h = torch.randn(2, hidden_dim, generator=gen)
            dp1_h = torch.randn(1, hidden_dim, generator=gen)

            is_dp0 = mapping.attn.dp_rank == 0
            own_h = dp0_h if is_dp0 else dp1_h
            own_bs = own_h.shape[0]
            # Step-0 verify narrowing: 2-token windows [4, 4, 2, 2] narrow to bs [2, 2, 1, 1].
            own_tokens = own_bs * 2
            ctx = ForwardContext(
                attn_backend=None,
                token_to_kv_pool=None,
                bs=own_bs,
                num_extends=0,
                input_num_tokens=own_tokens,
                forward_mode=ForwardMode.DECODE,
                output_layout=None,
                gather_ids=torch.arange(1, own_tokens, 2, dtype=torch.long),
                draft_narrowing=SimpleNamespace(),
                all_decode_or_idle=True,
                global_num_tokens=[4, 4, 2, 2],
                global_bs=[2, 2, 1, 1],
                query_shard=None,
            )

            draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
            nn.Module.__init__(draft)
            draft.mapping = mapping
            draft.lm_head = ParallelLMHead(
                vocab_size,
                hidden_dim,
                params_dtype=torch.float32,
                tp_rank=mapping.lm_head.tp_rank,
                tp_size=mapping.lm_head.tp_size,
                tp_group=mapping.lm_head.tp_group,
            )
            with torch.no_grad():
                draft.lm_head.weight.copy_(
                    full_w[rank * shard_v : (rank + 1) * shard_v]
                )
            draft.logits_processor = LogitsProcessor(
                SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_dim),
                skip_all_gather=True,
                do_argmax=True,
                tp_rank=mapping.lm_head.tp_rank,
                tp_size=mapping.lm_head.tp_size,
                tp_group=mapping.lm_head.tp_group,
                attn_tp_size=mapping.attn.tp_size,
                dp_lm_head_tp=True,
            )
            draft.logits_processor.prepare_communication(draft.lm_head)
            assert draft.logits_processor._row_replicas == 2
            assert draft.logits_processor._dist_argmax_state is not None

            draft.model = lambda _ids, _pos, _c, captured_hidden_states=None: (
                own_h,
                None,
            )
            out = draft.forward(
                ctx,
                torch.zeros(own_tokens, dtype=torch.long),
                torch.arange(own_tokens, dtype=torch.long),
            )
            expected_logits = own_h @ full_w.T
            expected_ids = torch.argmax(expected_logits, dim=-1)
            assert argmax_calls == 1
            assert tuple(out.next_token_ids.shape) == (own_bs,)
            assert torch.equal(out.next_token_ids, expected_ids)
            assert out.next_token_logits.shape[-1] == shard_v
            torch.testing.assert_close(
                out.next_token_logits,
                expected_logits[:, rank * shard_v : (rank + 1) * shard_v],
                atol=1e-4,
                rtol=1e-4,
            )

            # Padded-vocab fallback: vocab_size=50 pads to 64 (16/rank * 4 != 50),
            # so _dist_argmax_state is None and forward falls back to full-vocab
            # gathered logits [own_bs, 50] without invoking sharded argmax.
            pad_vocab_size = 50
            full_w_pad = full_w[:pad_vocab_size]
            draft_pad = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
            nn.Module.__init__(draft_pad)
            draft_pad.mapping = mapping
            draft_pad.lm_head = ParallelLMHead(
                pad_vocab_size,
                hidden_dim,
                params_dtype=torch.float32,
                tp_rank=mapping.lm_head.tp_rank,
                tp_size=mapping.lm_head.tp_size,
                tp_group=mapping.lm_head.tp_group,
            )
            pad_shard_v = draft_pad.lm_head.num_embeddings_per_partition
            with torch.no_grad():
                draft_pad.lm_head.weight.zero_()
                start = rank * pad_shard_v
                valid = max(0, min(pad_vocab_size - start, pad_shard_v))
                if valid > 0:
                    draft_pad.lm_head.weight[:valid].copy_(
                        full_w_pad[start : start + valid]
                    )
            draft_pad.logits_processor = LogitsProcessor(
                SimpleNamespace(vocab_size=pad_vocab_size, hidden_size=hidden_dim),
                skip_all_gather=True,
                do_argmax=True,
                tp_rank=mapping.lm_head.tp_rank,
                tp_size=mapping.lm_head.tp_size,
                tp_group=mapping.lm_head.tp_group,
                attn_tp_size=mapping.attn.tp_size,
                dp_lm_head_tp=True,
            )
            draft_pad.logits_processor.prepare_communication(draft_pad.lm_head)
            assert draft_pad.logits_processor._dist_argmax_eligible() is True
            assert draft_pad.logits_processor._row_replicas == 2
            assert draft_pad.logits_processor._dist_argmax_state is None
            # CPU gloo tensors use the standard all-gather path rather than CUDA multicast RSAG.
            draft_pad.logits_processor._all_gather_state = None

            draft_pad.model = lambda _ids, _pos, _c, captured_hidden_states=None: (
                own_h,
                None,
            )
            out_pad = draft_pad.forward(
                ctx,
                torch.zeros(own_tokens, dtype=torch.long),
                torch.arange(own_tokens, dtype=torch.long),
            )
            expected_pad_logits = own_h @ full_w_pad.T
            expected_pad_ids = torch.argmax(expected_pad_logits, dim=-1)
            assert argmax_calls == 1
            assert tuple(out_pad.next_token_logits.shape) == (own_bs, pad_vocab_size)
            assert tuple(out_pad.next_token_ids.shape) == (own_bs,)
            torch.testing.assert_close(
                out_pad.next_token_logits, expected_pad_logits, atol=1e-4, rtol=1e-4
            )
            assert torch.equal(out_pad.next_token_ids, expected_pad_ids)
            dist.barrier()
        finally:
            lp_mod.vocab_parallel_argmax_keys = orig_keys
            lp_mod.argmax_key_index = orig_idx
    finally:
        dist.destroy_process_group()


def test_glm_moe_dsa_dp2_tp2_lmhead_tp4_dist_argmax_gloo(tmp_path) -> None:
    """4-rank gloo DP2/attn_tp=2/lm_head_tp=4 (_row_replicas=2) with active _dist_argmax_state."""
    mp.spawn(
        _gloo_dp2_tp2_lmhead_tp4_dist_argmax_worker,
        args=((tmp_path / "rv_dp2_tp2_lmhead_tp4").as_uri(),),
        nprocs=_GLOO_WORLD,
        join=True,
    )


def test_qcp_short_history_group_skips_index_k_gather_rank_consistently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short QCP history groups (max_history_len <= topk) skip gather_history_index_k on all ranks."""
    from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
        DSABackend,
        DSAQueryShardMetadata,
        QueryShardHistoryGroup,
        balanced_group_rows,
    )

    # Confirm a mixed long+short batch splits into a long group and a short group.
    assert balanced_group_rows([1_048_500, 2_048], 1_048_576) == 1_048_500

    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.attn_mqa = SimpleNamespace(layer_id=0)
    attn.index_topk = 4
    attn.index_query_fp8 = False
    attn.index_query_mxfp4 = False
    attn.indexer_logits_dtype = torch.float32
    attn.indexer = SimpleNamespace(weights_softmax_scale=1.0)

    # Group 0: long request (history 10 > topk=4).
    # Group 1: two short requests of length 3 each (rows=6 > topk=4, but
    # max_history_len=3 <= topk=4 so every request in Group 1 fits in topk).
    gathered_groups: list[slice] = []
    topk_calls: list[int] = []

    def fake_prefill_topk(_q, _w, _slots, starts, ends, *_a, out, lens_out, **_kw):
        topk_calls.append(int(starts.numel()))
        out.fill_(1)
        lens_out.fill_(4)
        return out, lens_out

    monkeypatch.setattr(glm5, "dsa_prefill_topk", fake_prefill_topk)
    monkeypatch.setitem(global_server_args_dict, "numerics", "auto")
    monkeypatch.setitem(global_server_args_dict, "dsa_slot_order", "none")

    pool = SimpleNamespace(index_k_page_size=64, index_k_format="bf16")

    def _run_rank(*, group1_local_query: slice, num_local: int):
        gathered_groups.clear()
        topk_calls.clear()
        backend = DSABackend.__new__(DSABackend)
        backend._identity_workspace_slots_cell = [None]
        backend._workspace_memory_saver = None
        groups = (
            QueryShardHistoryGroup(
                requests=slice(0, 1),
                row_base=0,
                rows=10,
                local_query=slice(0, 2),
                gather=SimpleNamespace(),
                max_history_len=10,
            ),
            QueryShardHistoryGroup(
                requests=slice(1, 3),
                row_base=10,
                rows=6,
                local_query=group1_local_query,
                gather=SimpleNamespace(),
                max_history_len=3,
            ),
        )
        backend.query_shard_metadata = DSAQueryShardMetadata(
            plan=SimpleNamespace(), groups=groups
        )
        backend.gather_history_index_k = lambda _lid, _pool, g: (
            gathered_groups.append(g.requests)
            or (torch.zeros((g.rows, 4), dtype=torch.bfloat16), None)
        )
        ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool)
        indexer_output = SimpleNamespace(
            query=torch.zeros((num_local, 2, 4), dtype=torch.bfloat16),
            weights=torch.zeros((num_local, 2), dtype=torch.float32),
            query_proj=None,
        )
        row_starts = torch.tensor([0, 0, 10, 13][:num_local], dtype=torch.int32)
        row_ends = torch.tensor([6, 10, 13, 15][:num_local], dtype=torch.int32)
        cand_cpu = (row_ends - row_starts).to(torch.int32)
        return attn._compute_prefill_topk_indices_query_shard(
            indexer_output=indexer_output,
            ctx=ctx,
            seq_lens=torch.tensor([10, 3, 3], dtype=torch.int32),
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=cand_cpu,
            kv_seq_lens=torch.tensor([10, 3, 3], dtype=torch.int32),
            max_seq_len=10,
            num_prefill_tokens=num_local,
            topk=4,
            row_requests=torch.tensor([0, 0, 1, 2][:num_local], dtype=torch.int32),
        )

    # Rank with local queries in both Group 0 and Group 1: only Group 0 gathers.
    res = _run_rank(group1_local_query=slice(2, 4), num_local=4)
    assert gathered_groups == [slice(0, 1)]
    assert topk_calls == [2]
    assert torch.equal(
        res.workspace_indices[2:],
        torch.tensor([[10, 11, 12, -1], [13, 14, -1, -1]], dtype=torch.int32),
    )
    assert torch.equal(res.topk_lens[2:], torch.tensor([3, 2], dtype=torch.int32))

    # Peer rank with empty local_query in Group 1: also gathers ONLY Group 0
    # so collective participation remains 100% rank-consistent.
    res_empty = _run_rank(group1_local_query=slice(2, 2), num_local=2)
    assert gathered_groups == [slice(0, 1)]
    assert topk_calls == [2]
    assert res_empty.workspace_indices.shape == (2, 4)
