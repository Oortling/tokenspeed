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

"""Unit tests for GLM-MoE-DSA (GLM-5.3) NextN correctness fixes and DSA perf hooks."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution._draft_overlap import draft_overlap_ineligibility
from tokenspeed.runtime.execution.drafter.eagle import DraftOverlapModel, Eagle
from tokenspeed.runtime.execution.factory import _check_shared_head_layout
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan
from tokenspeed.runtime.layers import rotary_embedding, vocab_parallel_embedding
from tokenspeed.runtime.layers.attention.backends.base import SparseTopKShare
from tokenspeed.runtime.layers.attention.backends.paged.dsa import (
    HistoryPrefillGroup,
    HistoryPrefillPlan,
)
from tokenspeed.runtime.layers.attention.dsa.utils import workspace_indices_to_kv_slots
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.models import glm5, glm_moe_dsa_nextn
from tokenspeed.runtime.models.deepseek_nextn import DeepseekModelNextN
from tokenspeed.runtime.models.deepseek_v32_nextn import DeepseekV32ForCausalLMNextN
from tokenspeed.runtime.models.glm5 import GlmMoeDsaAttention, GlmMoeDsaForCausalLM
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


def _tiny_glm_config(
    *,
    rms_norm_eps: float = 1e-5,
    indexer_types: list[str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        rms_norm_eps=rms_norm_eps,
        index_topk=8,
        index_n_heads=2,
        index_head_dim=16,
        indexer_rope_interleave=False,
        indexer_types=indexer_types,
    )


def _make_attention(
    *,
    rms_norm_eps: float = 1e-5,
    q_lora_rank: int | None = 16,
    layer_id: int = 0,
    is_nextn: bool = False,
    alt_stream=None,
    indexer_types: list[str] | None = None,
    mapping: Mapping | None = None,
) -> GlmMoeDsaAttention:
    config = _tiny_glm_config(rms_norm_eps=rms_norm_eps, indexer_types=indexer_types)
    return GlmMoeDsaAttention(
        config=config,
        mapping=Mapping(rank=0, world_size=1) if mapping is None else mapping,
        hidden_size=32,
        num_heads=2,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=8,
        max_position_embeddings=64,
        layer_id=layer_id,
        alt_stream=alt_stream,
        is_nextn=is_nextn,
    )


def _make_nextn_model(hidden_size: int = 4) -> tuple[GlmMoeDsaModelNextN, dict]:
    """Build a CPU-runnable GlmMoeDsaModelNextN stub with call tracking."""
    model = GlmMoeDsaModelNextN.__new__(GlmMoeDsaModelNextN)
    nn.Module.__init__(model)

    calls: dict = {
        "embed_tokens": 0,
        "enorm": 0,
        "hnorm": 0,
        "eh_proj_inputs": [],
        "decoder_inputs": [],
        "final_norm": 0,
    }

    embed = nn.Embedding(8, hidden_size)
    with torch.no_grad():
        embed.weight.copy_(
            torch.arange(1, 8 * hidden_size + 1, dtype=torch.float32).reshape(
                8, hidden_size
            )
        )

    def tracked_embed(input_ids: torch.Tensor, *, query_shard=None) -> torch.Tensor:
        del query_shard
        calls["embed_tokens"] += 1
        return embed(input_ids)

    def tracked_enorm(x: torch.Tensor) -> torch.Tensor:
        calls["enorm"] += 1
        return x * 2.0

    def tracked_hnorm(x: torch.Tensor) -> torch.Tensor:
        calls["hnorm"] += 1
        return x * 3.0

    eh_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)
    with torch.no_grad():
        # Output equals first half (enorm) minus second half (hnorm) so any
        # zeroing of embed_tokens at pos == 0 is immediately visible.
        eh_proj.weight.zero_()
        eh_proj.weight[:, :hidden_size].copy_(torch.eye(hidden_size))
        eh_proj.weight[:, hidden_size:].copy_(-torch.eye(hidden_size))

    orig_eh_forward = eh_proj.forward

    def tracked_eh_proj(x: torch.Tensor) -> torch.Tensor:
        calls["eh_proj_inputs"].append(x.clone())
        return orig_eh_forward(x)

    eh_proj.forward = tracked_eh_proj

    class _FakeDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.comm_manager = SimpleNamespace(final_norm=self._final_norm)

        def _final_norm(self, hidden_states, residual, ctx, norm):
            del residual, ctx
            calls["final_norm"] += 1
            return norm(hidden_states), None

        def forward(self, positions, hidden_states, ctx, residual):
            calls["decoder_inputs"].append(
                (positions.clone(), hidden_states.clone(), ctx.forward_mode, residual)
            )
            return hidden_states + 1.0, hidden_states

    model.embed_tokens = tracked_embed
    model.enorm = tracked_enorm
    model.hnorm = tracked_hnorm
    model.eh_proj = eh_proj
    model.decoder = _FakeDecoder()
    model.shared_head = nn.Module()
    model.shared_head.norm = lambda x: x * 5.0
    return model, calls


def test_nextn_model_inherits_deepseek_forward_and_preserves_pos0_embedding() -> None:
    """GlmMoeDsaModelNextN forwards query_shard while matching DeepseekModelNextN (no pos==0 zeroing)."""
    assert issubclass(GlmMoeDsaModelNextN, DeepseekModelNextN)

    model, calls = _make_nextn_model(hidden_size=4)
    input_ids = torch.tensor([0, 3, 5], dtype=torch.long)
    positions = torch.tensor([0, 1, 0], dtype=torch.long)
    captured = torch.tensor(
        [
            [0.5, 1.0, 1.5, 2.0],
            [2.5, 3.0, 3.5, 4.0],
            [4.5, 5.0, 5.5, 6.0],
        ],
        dtype=torch.float32,
    )
    ctx = SimpleNamespace(forward_mode=ForwardMode.EXTEND, query_shard=None)

    output, extra = model(input_ids, positions, ctx, captured_hidden_states=captured)

    assert extra is None
    assert calls["embed_tokens"] == 1
    assert calls["enorm"] == 1
    assert calls["hnorm"] == 1
    assert calls["final_norm"] == 1

    expected_embed = torch.arange(1, 33, dtype=torch.float32).reshape(8, 4)[input_ids]
    expected_fused = torch.cat((expected_embed * 2.0, captured * 3.0), dim=-1)
    torch.testing.assert_close(calls["eh_proj_inputs"][0], expected_fused)
    # Explicitly confirm pos==0 rows (0 and 2) carried non-zero embeddings.
    assert torch.all(calls["eh_proj_inputs"][0][0, :4] > 0)
    assert torch.all(calls["eh_proj_inputs"][0][2, :4] > 0)

    expected_decoder_in = expected_embed * 2.0 - captured * 3.0
    torch.testing.assert_close(calls["decoder_inputs"][0][1], expected_decoder_in)
    torch.testing.assert_close(output, (expected_decoder_in + 1.0) * 5.0)


def test_nextn_model_idle_forward_feeds_empty_rows_and_skips_embed_and_final_norm() -> (
    None
):
    """DP-idle forwards feed an empty (0, 2*H) tensor to eh_proj and still enter decoder."""
    model, calls = _make_nextn_model(hidden_size=4)
    ctx = SimpleNamespace(forward_mode=ForwardMode.IDLE, query_shard=None)
    empty = torch.empty(0, dtype=torch.long)

    output, extra = model(empty, empty, ctx, captured_hidden_states=None)

    assert extra is None
    assert calls["embed_tokens"] == 0
    assert calls["enorm"] == 0
    assert calls["hnorm"] == 0
    assert calls["final_norm"] == 0
    assert len(calls["eh_proj_inputs"]) == 1
    assert calls["eh_proj_inputs"][0].shape == (0, 8)
    assert calls["eh_proj_inputs"][0].dtype == model.eh_proj.weight.dtype
    assert len(calls["decoder_inputs"]) == 1
    assert calls["decoder_inputs"][0][1].shape == (0, 4)
    assert output.shape == (0, 4)


def test_nextn_model_non_idle_requires_captured_hidden_states() -> None:
    model, _ = _make_nextn_model(hidden_size=4)
    ctx = SimpleNamespace(forward_mode=ForwardMode.DECODE, query_shard=None)
    with pytest.raises(ValueError, match="captured_hidden_states"):
        model(
            torch.tensor([1], dtype=torch.long),
            torch.tensor([1], dtype=torch.long),
            ctx,
            captured_hidden_states=None,
        )


@pytest.mark.parametrize("rms_norm_eps", [1e-5, 1e-6])
def test_glm_moe_dsa_attention_propagates_config_rms_norm_eps(
    rms_norm_eps: float,
) -> None:
    """q_a_layernorm, kv_a_layernorm, and fused_qk_layernorm inherit config.rms_norm_eps."""
    attn = _make_attention(rms_norm_eps=rms_norm_eps)

    assert attn.q_a_layernorm.variance_epsilon == rms_norm_eps
    assert attn.kv_a_layernorm.variance_epsilon == rms_norm_eps
    assert attn.fused_qk_layernorm.q_a_norm is attn.q_a_layernorm
    assert attn.fused_qk_layernorm.kv_a_norm is attn.kv_a_layernorm
    # Indexer LayerNorm keeps its architectural eps=1e-6 regardless of rms_norm_eps.
    assert attn.indexer.k_norm.variance_epsilon == 1e-6


def test_glm_moe_dsa_attention_requires_q_lora_rank() -> None:
    with pytest.raises(ValueError, match="GLM DSA requires q_lora_rank"):
        _make_attention(q_lora_rank=None)


# ---------------------------------------------------------------------------
# DSA runtime performance hooks & structural invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "is_nvidia",
        "indexer_types",
        "layer_id",
        "is_nextn",
        "pass_stream",
        "expect_stream",
    ),
    [
        (True, None, 0, False, True, True),
        (True, ["full", "shared"], 0, False, True, True),
        (True, ["full", "shared"], 1, False, True, False),
        (True, None, 0, True, True, True),
        (True, None, 0, False, False, False),
        (False, None, 0, False, True, False),
        (False, None, 0, True, True, False),
    ],
)
def test_decode_topk_fork_construction_gating(
    monkeypatch: pytest.MonkeyPatch,
    is_nvidia: bool,
    indexer_types: list[str] | None,
    layer_id: int,
    is_nextn: bool,
    pass_stream: bool,
    expect_stream: bool,
) -> None:
    """decode_topk_fork binds alt_stream only on NVIDIA layers that own an indexer."""
    monkeypatch.setattr(
        glm5, "current_platform", lambda: SimpleNamespace(is_nvidia=is_nvidia)
    )
    sentinel_stream = object()
    attn = _make_attention(
        layer_id=layer_id,
        is_nextn=is_nextn,
        alt_stream=sentinel_stream if pass_stream else None,
        indexer_types=indexer_types,
    )
    expected = sentinel_stream if expect_stream else None
    assert attn.decode_topk_fork.aux_stream is expected
    if indexer_types == ["full", "shared"] and layer_id == 1 and not is_nextn:
        assert attn.indexer is None


@pytest.mark.parametrize(
    (
        "skip_indexer_topk",
        "is_nextn",
        "num_extends",
        "bs",
        "decode_topk",
        "has_placement",
        "takes_owned",
        "expect_enable",
    ),
    [
        (False, False, 0, 4, None, False, False, True),
        (False, False, 1, 4, None, False, False, False),
        (False, False, 0, 0, None, False, False, False),
        (True, False, 0, 4, None, False, False, False),
        (True, True, 0, 4, None, False, False, True),
        (True, True, 0, 4, object(), False, False, False),
        (True, True, 1, 4, None, False, False, False),
        # KVP>1 (placement is not None): only fork when owned decode top-k is active.
        (False, False, 0, 4, None, True, False, False),
        (False, False, 0, 4, None, True, True, True),
        (True, True, 0, 4, None, True, True, False),
    ],
)
def test_forward_opens_decode_topk_fork_scope_with_exact_enable_condition(
    skip_indexer_topk: bool,
    is_nextn: bool,
    num_extends: int,
    bs: int,
    decode_topk: object | None,
    has_placement: bool,
    takes_owned: bool,
    expect_enable: bool,
) -> None:
    """GlmMoeDsaAttention.forward wraps forward_dsa_core in decode_topk_fork.scope."""
    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.has_head_tp = False
    attn.q_lora_rank = 4
    attn.kv_lora_rank = 4
    attn.qk_rope_head_dim = 2
    attn.skip_indexer_topk = skip_indexer_topk
    attn.is_nextn = is_nextn
    attn.owned_decode_topk = not is_nextn
    attn.attn_mqa = None

    scope_calls: list[bool] = []
    core_inside_scope: list[bool] = []
    in_scope = False

    class _RecorderFork:
        @contextmanager
        def scope(self, *, enable: bool):
            nonlocal in_scope
            scope_calls.append(enable)
            in_scope = True
            try:
                yield self
            finally:
                in_scope = False

    attn.decode_topk_fork = _RecorderFork()
    attn.fused_qkv_a_proj_with_mqa = lambda x, _s, _dt: torch.zeros(
        x.shape[0], 10, dtype=x.dtype
    )
    attn.fused_qk_layernorm = lambda *, input_q_a, input_kv_a, output_q_a: (
        output_q_a.copy_(input_q_a)
    )
    attn.o_proj = lambda x: (x, None)

    def fake_core(positions, hidden_states, q_norm, latent_cache, ctx, comm_manager):
        del positions, q_norm, latent_cache, ctx, comm_manager
        core_inside_scope.append(in_scope)
        return hidden_states

    attn.forward_dsa_core = fake_core

    share = SparseTopKShare(decode=decode_topk)
    placement_obj = object() if has_placement else None
    ctx = SimpleNamespace(
        num_extends=num_extends,
        bs=bs,
        draft_narrowing=None,
        query_shard=None,
        attn_backend=SimpleNamespace(
            sparse_topk=share,
            cache_placement=lambda _layer: placement_obj,
            takes_owned_decode_topk=lambda _layer: takes_owned,
        ),
    )
    comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)
    hidden = torch.ones((2, 8), dtype=torch.bfloat16)
    positions = torch.tensor([0, 1], dtype=torch.long)

    out = attn.forward(positions, hidden, ctx, comm)
    torch.testing.assert_close(out, hidden)
    assert scope_calls == [expect_enable]
    assert core_inside_scope == [True]


def test_forward_empty_batch_returns_before_fork_scope() -> None:
    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.has_head_tp = False
    entered = False

    class _FailFork:
        @contextmanager
        def scope(self, *, enable: bool):
            nonlocal entered
            entered = True
            yield self

    attn.decode_topk_fork = _FailFork()
    empty = torch.empty((0, 8), dtype=torch.bfloat16)
    out = attn.forward(
        torch.empty(0, dtype=torch.long),
        empty,
        SimpleNamespace(query_shard=None),
        SimpleNamespace(),
    )
    assert out is empty
    assert not entered


def test_prefill_topk_tp_split_enabled_and_handles_non_divisible_rows_and_int16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prefill_topk_tp_split is enabled, skips empty trailing ranks, and preserves unsigned int16."""
    attn = _make_attention()
    assert attn.prefill_topk_tp_split is True

    tp_size = 8
    num_rows = 385  # per_rank = 64 -> ranks 0..5 get 64, rank 6 gets 1, rank 7 gets 0.
    topk = 4
    # 45000 < 0xFFFF exercises unsigned int16 indices >= 32768 plus sentinel -1.
    kv_workspace_slots = torch.arange(45000, dtype=torch.int64)
    row_starts = torch.arange(num_rows, dtype=torch.int32)
    row_ends = torch.full((num_rows,), 45000, dtype=torch.int32)
    candidate_lens_cpu = torch.full((num_rows,), 45000, dtype=torch.int64)
    q = torch.zeros((num_rows, 2, 16), dtype=torch.bfloat16)
    weights = torch.zeros((num_rows, 2), dtype=torch.bfloat16)
    index_k_cache = torch.zeros((16, 16), dtype=torch.bfloat16)

    scored_slices: dict[int, list[int]] = {r: [] for r in range(tp_size)}
    current_rank = 0

    def fake_dsa_prefill_topk(
        query,
        _weights,
        _slots,
        starts,
        _ends,
        *,
        topk: int,
        out=None,
        lens_out=None,
        **_kwargs,
    ):
        rows = query.shape[0]
        scored_slices[current_rank].append(rows)
        ids = starts.to(torch.int32)
        vals = torch.stack(
            (ids, ids + 32768, ids + 40000, torch.full_like(ids, -1)), dim=1
        )[:, :topk]
        lens = (ids % 3) + 1
        if out is not None:
            out.copy_(vals)
            lens_out.copy_(lens)
            return out, lens_out
        return vals, lens

    monkeypatch.setattr(glm5, "dsa_prefill_topk", fake_dsa_prefill_topk)

    # Unsplit single-rank reference (tp_size=1): zero all-gather calls.
    gather_calls = 0

    def fail_gather(*_args, **_kwargs):
        nonlocal gather_calls
        gather_calls += 1
        raise AssertionError(
            "all_gather_single must not run when tp_size == 1 or num_rows < 384"
        )

    monkeypatch.setattr(glm5, "all_gather_single", fail_gather)
    attn.mapping = Mapping(rank=0, world_size=1, attn_tp_size=1)
    expected, expected_lens = attn._select_prefill_topk_rows(
        q=q,
        weights=weights,
        kv_workspace_slots=kv_workspace_slots,
        row_starts=row_starts,
        row_ends=row_ends,
        candidate_lens_cpu=candidate_lens_cpu,
        index_k_cache=index_k_cache,
        page_size=64,
        max_logits_bytes=1 << 20,
        topk=topk,
    )
    assert gather_calls == 0

    # Below 384 rows with TP=8: stays local without all-gather.
    attn.mapping = Mapping(rank=0, world_size=tp_size, attn_tp_size=tp_size)
    small_out, small_lens = attn._select_prefill_topk_rows(
        q=q[:383],
        weights=weights[:383],
        kv_workspace_slots=kv_workspace_slots,
        row_starts=row_starts[:383],
        row_ends=row_ends[:383],
        candidate_lens_cpu=candidate_lens_cpu[:383],
        index_k_cache=index_k_cache,
        page_size=64,
        max_logits_bytes=1 << 20,
        topk=topk,
    )
    assert small_out.shape == (383, topk)
    assert small_lens.shape == (383,)
    assert gather_calls == 0

    # TP=8 split over 385 rows: simulate all 8 ranks and assemble the all-gather.
    sent_indices: dict[int, torch.Tensor] = {}
    sent_lens: dict[int, torch.Tensor] = {}
    scored_slices = {r: [] for r in range(tp_size)}

    def sim_all_gather(output: torch.Tensor, inp: torch.Tensor, _group) -> None:
        assert inp.dtype in (torch.bfloat16, torch.int32)
        assert output.dtype == inp.dtype
        if inp.ndim == 2:
            sent_indices[current_rank] = inp.clone()
            if len(sent_indices) == tp_size:
                output.copy_(
                    torch.cat([sent_indices[r] for r in range(tp_size)], dim=0)
                )
        else:
            sent_lens[current_rank] = inp.clone()
            if len(sent_lens) == tp_size:
                output.copy_(torch.cat([sent_lens[r] for r in range(tp_size)], dim=0))

    monkeypatch.setattr(glm5, "all_gather_single", sim_all_gather)
    # Run ranks 7..1 first so rank 0 gathers every rank's contribution.
    for rank in reversed(range(tp_size)):
        current_rank = rank
        attn.mapping = Mapping(rank=rank, world_size=tp_size, attn_tp_size=tp_size)
        gathered, gathered_lens = attn._select_prefill_topk_rows(
            q=q,
            weights=weights,
            kv_workspace_slots=kv_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            candidate_lens_cpu=candidate_lens_cpu,
            index_k_cache=index_k_cache,
            page_size=64,
            max_logits_bytes=1 << 20,
            topk=topk,
        )

    assert scored_slices == {
        0: [64],
        1: [64],
        2: [64],
        3: [64],
        4: [64],
        5: [64],
        6: [1],
        7: [],  # Empty trailing rank skips scoring while still joining all-gather.
    }
    assert gathered.dtype == torch.int16
    assert gathered.shape == (num_rows, topk)
    assert gathered_lens.shape == (num_rows,)
    widened = workspace_indices_to_kv_slots(gathered, None)
    torch.testing.assert_close(widened, expected)
    torch.testing.assert_close(gathered_lens, expected_lens)


def test_history_prefill_cat_widens_mixed_int16_and_int32_unsigned() -> None:
    """Mixing a TP-split int16 history group with an unsplit int32 group preserves >=32768."""
    attn = _make_attention()
    plan = HistoryPrefillPlan(
        groups=(
            HistoryPrefillGroup(
                requests=slice(0, 1),
                query=slice(0, 2),
                fetch_pages=torch.empty(0, dtype=torch.int64),
            ),
            HistoryPrefillGroup(
                requests=slice(1, 2),
                query=slice(2, 4),
                fetch_pages=torch.empty(0, dtype=torch.int64),
            ),
        ),
        slots=torch.arange(45000, dtype=torch.int64),
        page_table=torch.zeros((2, 1), dtype=torch.int32),
        page_size=64,
    )
    backend = SimpleNamespace(
        gather_history_index_k_pages=lambda _lid, _pool, _g: torch.zeros(
            (4, 16), dtype=torch.bfloat16
        )
    )
    pool = SimpleNamespace(index_k_page_size=64, index_k_format="bf16")
    ctx = SimpleNamespace(attn_backend=backend, token_to_kv_pool=pool)

    group_results = [
        (
            torch.tensor([[100, 40000, -1], [32768, 65534, -1]], dtype=torch.int32).to(
                torch.int16
            ),
            torch.tensor([2, 2], dtype=torch.int32),
        ),
        (
            torch.tensor([[5, 42000, -1], [7, 8, 9]], dtype=torch.int32),
            torch.tensor([2, 3], dtype=torch.int32),
        ),
    ]
    call_idx = 0

    def fake_select(**_kwargs):
        nonlocal call_idx
        res = group_results[call_idx]
        call_idx += 1
        return res

    attn._select_prefill_topk_rows = fake_select
    indices, lens = attn._select_history_prefill_topk_rows(
        ctx,
        plan,
        q=torch.zeros((4, 2, 16), dtype=torch.bfloat16),
        weights=torch.zeros((4, 2), dtype=torch.bfloat16),
        row_starts=torch.zeros(4, dtype=torch.int32),
        row_ends=torch.full((4,), 45000, dtype=torch.int32),
        candidate_lens_cpu=torch.full((4,), 45000, dtype=torch.int64),
        max_logits_bytes=1 << 20,
        topk=3,
        query_proj=None,
    )

    assert indices.dtype == torch.int32
    torch.testing.assert_close(
        indices,
        torch.tensor(
            [[100, 40000, -1], [32768, 65534, -1], [5, 42000, -1], [7, 8, 9]],
            dtype=torch.int32,
        ),
    )
    torch.testing.assert_close(lens, torch.tensor([2, 2, 2, 3], dtype=torch.int32))


def test_owned_decode_topk_target_only_and_value_weight_skipped() -> None:
    """Target layers enable owned_decode_topk; NextN stays global; value_weight stays None."""
    target_attn = _make_attention(is_nextn=False)
    nextn_attn = _make_attention(is_nextn=True)

    assert target_attn.owned_decode_topk is True
    assert nextn_attn.owned_decode_topk is False
    assert target_attn.owned_decode_value_weight() is None
    assert nextn_attn.owned_decode_value_weight() is None


@pytest.mark.parametrize(
    "draft_cls", [GlmMoeDsaForCausalLMNextN, DeepseekV32ForCausalLMNextN]
)
def test_nextn_keeps_draft_overlap_disabled(
    draft_cls: type[GlmMoeDsaForCausalLMNextN],
) -> None:
    """GlmMoeDsaForCausalLMNextN (and V3.2 alias) keeps draft overlap disabled to avoid TP8 sync overhead."""
    assert draft_cls.compute_dsa_topk_first_step is True
    assert getattr(draft_cls, "supports_draft_overlap", False) is False

    draft_stub = draft_cls.__new__(draft_cls)
    nn.Module.__init__(draft_stub)
    assert not isinstance(draft_stub, DraftOverlapModel)

    drafter = Eagle.__new__(Eagle)
    drafter.draft_model_runner = SimpleNamespace(model=draft_stub)
    drafter.spec_num_steps = 3
    drafter.tree_spec = None
    drafter.draft_sampler = None
    drafter.draft_reads_token_history = False

    assert drafter.decode_overlap_ineligibility() is not None
    assert (
        draft_overlap_ineligibility(
            nvidia_decode_graphs=True,
            pp_size=1,
            dp_size=1,
            spec_algo="MTP",
            drafter=drafter,
            grammar_backend="none",
            shared_moe_row_masks=False,
            cache_layers=lambda: (set(range(78)), {78}),
            separate_metadata=True,
        )
        is not None
    )


# ---------------------------------------------------------------------------
# NextN set_embed_and_head layout reconciliation (TP>1 embed fix)
# ---------------------------------------------------------------------------


def _make_nextn_draft_for_embed_share(
    *,
    vocab_size: int = 154880,
    hidden_size: int = 8,
    tp_rank: int = 0,
    tp_size: int = 8,
) -> GlmMoeDsaForCausalLMNextN:
    """Build a lightweight CPU GlmMoeDsaForCausalLMNextN with real sharded embed & head."""
    tp_group = tuple(range(tp_size))
    draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size)
    draft.mapping = Mapping(rank=tp_rank, world_size=tp_size, attn_tp_size=tp_size)
    draft.model = nn.Module()
    draft.model.embed_tokens = VocabParallelEmbedding(
        vocab_size,
        hidden_size,
        params_dtype=torch.bfloat16,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=tp_group,
    )
    draft.lm_head = ParallelLMHead(
        vocab_size,
        hidden_size,
        params_dtype=torch.bfloat16,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=tp_group,
    )
    return draft


@pytest.mark.parametrize("tp_rank", [0, 1, 7])
def test_nextn_set_embed_and_head_rebuilds_replicated_embed_for_tp8_draft(
    monkeypatch: pytest.MonkeyPatch,
    tp_rank: int,
) -> None:
    """TP8 draft bound to replicated [154880, H] target embed rebuilds to tp_size=1 with exact lookup."""
    vocab_size, hidden_size, tp_size = 154880, 8, 8
    shard_rows = vocab_size // tp_size  # 19360
    draft = _make_nextn_draft_for_embed_share(
        vocab_size=vocab_size, hidden_size=hidden_size, tp_rank=tp_rank, tp_size=tp_size
    )
    assert draft.model.embed_tokens.tp_size == tp_size
    assert draft.model.embed_tokens.weight.shape == (shard_rows, hidden_size)

    # Distinct per-row values so id vs (id % 19360) is unambiguously distinguishable.
    row_vals = torch.arange(vocab_size, dtype=torch.float32).unsqueeze(1)
    col_vals = torch.arange(hidden_size, dtype=torch.float32).unsqueeze(0) * 0.01
    target_embed = nn.Parameter(
        (row_vals + col_vals).to(torch.bfloat16), requires_grad=False
    )
    target_head = nn.Parameter(
        torch.full((shard_rows, hidden_size), 3.0, dtype=torch.bfloat16),
        requires_grad=False,
    )

    draft.set_embed_and_head(target_embed, target_head)

    rebuilt = draft.model.embed_tokens
    assert rebuilt.tp_size == 1
    assert rebuilt.tp_rank == 0
    assert rebuilt.tp_group is None
    assert rebuilt.shard_indices.org_vocab_start_index == 0
    assert rebuilt.shard_indices.org_vocab_end_index == vocab_size
    assert rebuilt.weight is target_embed
    assert draft.lm_head.weight is target_head

    # Replicated embedding must run locally with zero TP or QCP collectives.
    for op_name in ("all_reduce", "token_all_gather_rows", "token_reduce_scatter"):
        monkeypatch.setattr(
            vocab_parallel_embedding,
            op_name,
            lambda *_a, _op=op_name, **_kw: (_ for _ in ()).throw(
                AssertionError(f"replicated embed_tokens must not invoke {_op}")
            ),
        )

    ids = torch.tensor(
        [0, shard_rows - 1, shard_rows, 42000, vocab_size - 1], dtype=torch.long
    )
    out = rebuilt(ids)
    torch.testing.assert_close(out, target_embed[ids])
    # Explicitly verify token_ids >= 19360 are NOT aliased to id % 19360.
    high_ids = ids[2:]
    assert not torch.equal(out[2:], target_embed[high_ids % shard_rows])

    # Also safe under QCP (query_shard passed) without triggering AG+RS.
    plan = QueryShardPlan.from_forward(
        total_tokens=ids.numel(),
        input_lengths=[ids.numel()],
        size=tp_size,
        rank=tp_rank,
        device="cpu",
    )
    local_ids = ids.index_select(0, plan.local_row_ids)
    torch.testing.assert_close(
        rebuilt(local_ids, query_shard=plan), target_embed[local_ids]
    )

    # Idempotent re-binding on the already-rebuilt module keeps the same module.
    draft.set_embed_and_head(target_embed, target_head)
    assert draft.model.embed_tokens is rebuilt
    assert draft.model.embed_tokens.weight is target_embed


def test_nextn_set_embed_and_head_keeps_matched_sharded_embed() -> None:
    """When target embed already matches the draft's TP-sharded shape, no rebuild occurs."""
    vocab_size, hidden_size, tp_size = 512, 8, 8
    draft = _make_nextn_draft_for_embed_share(
        vocab_size=vocab_size, hidden_size=hidden_size, tp_rank=3, tp_size=tp_size
    )
    orig_module = draft.model.embed_tokens
    sharded_embed = nn.Parameter(
        torch.ones((vocab_size // tp_size, hidden_size), dtype=torch.bfloat16),
        requires_grad=False,
    )
    sharded_head = nn.Parameter(
        torch.full((vocab_size // tp_size, hidden_size), 2.0, dtype=torch.bfloat16),
        requires_grad=False,
    )

    draft.set_embed_and_head(sharded_embed, sharded_head)

    assert draft.model.embed_tokens is orig_module
    assert draft.model.embed_tokens.tp_size == tp_size
    assert draft.model.embed_tokens.tp_rank == 3
    assert draft.model.embed_tokens.weight is sharded_embed
    assert draft.lm_head.weight is sharded_head


@pytest.mark.parametrize("bad_shape", [(128, 8), (512, 4), (1024, 8)])
def test_nextn_set_embed_and_head_rejects_unexpected_embed_shape_atomically(
    bad_shape: tuple[int, int],
) -> None:
    """Unexpected embed shapes raise ValueError without mutating embed_tokens or lm_head."""
    draft = _make_nextn_draft_for_embed_share(
        vocab_size=512, hidden_size=8, tp_rank=0, tp_size=8
    )
    orig_module = draft.model.embed_tokens
    orig_embed_weight = orig_module.weight
    orig_head_weight = draft.lm_head.weight
    bad_embed = nn.Parameter(
        torch.zeros(bad_shape, dtype=torch.bfloat16), requires_grad=False
    )
    new_head = nn.Parameter(
        torch.ones((64, 8), dtype=torch.bfloat16), requires_grad=False
    )

    with pytest.raises(ValueError, match="Cannot share target embed"):
        draft.set_embed_and_head(bad_embed, new_head)

    assert draft.model.embed_tokens is orig_module
    assert draft.model.embed_tokens.weight is orig_embed_weight
    assert draft.lm_head.weight is orig_head_weight


def test_nextn_set_embed_and_head_handles_none_arguments_and_v32_inheritance() -> None:
    """head=None leaves lm_head intact; embed=None raises ValueError; V3.2 inherits the override."""
    assert (
        DeepseekV32ForCausalLMNextN.set_embed_and_head
        is GlmMoeDsaForCausalLMNextN.set_embed_and_head
    )

    draft = _make_nextn_draft_for_embed_share(
        vocab_size=512, hidden_size=8, tp_rank=2, tp_size=8
    )
    orig_head_weight = draft.lm_head.weight
    replicated_embed = nn.Parameter(
        torch.ones((512, 8), dtype=torch.bfloat16), requires_grad=False
    )

    # head=None binds embed and leaves lm_head.weight untouched.
    draft.set_embed_and_head(replicated_embed, None)
    assert draft.model.embed_tokens.tp_size == 1
    assert draft.model.embed_tokens.weight is replicated_embed
    assert draft.lm_head.weight is orig_head_weight

    # embed=None fails loudly (NextN skips loading checkpoint embed_tokens) without mutating lm_head.
    new_head = nn.Parameter(
        torch.full((64, 8), 5.0, dtype=torch.bfloat16), requires_grad=False
    )
    with pytest.raises(ValueError, match="not a pipeline-capable draft"):
        draft.set_embed_and_head(None, new_head)
    assert draft.model.embed_tokens.weight is replicated_embed
    assert draft.lm_head.weight is orig_head_weight


@pytest.mark.parametrize("vocab_size", [512, 500])
@pytest.mark.parametrize(
    (
        "attn_dp_size",
        "attn_tp_size",
        "lm_head_tp_size",
        "expected_head_cls",
        "expected_dp_lm_head_tp",
    ),
    [
        (1, 8, None, ParallelLMHead, False),
        (8, 1, None, ReplicatedLinear, False),
        (8, 1, 8, ParallelLMHead, True),
        (4, 2, None, ReplicatedLinear, False),
        (4, 2, 2, ParallelLMHead, True),
        (4, 2, 8, ParallelLMHead, True),
        (2, 4, 1, ReplicatedLinear, False),
        (2, 4, 2, ParallelLMHead, True),
        (2, 4, 8, ParallelLMHead, True),
    ],
)
def test_nextn_lm_head_and_logits_processor_match_target_across_dp_and_lm_head_tp(
    monkeypatch: pytest.MonkeyPatch,
    vocab_size: int,
    attn_dp_size: int,
    attn_tp_size: int,
    lm_head_tp_size: int | None,
    expected_head_cls: type[nn.Module],
    expected_dp_lm_head_tp: bool,
) -> None:
    """NextN LM head and LogitsProcessor follow mapping.lm_head and pass _check_shared_head_layout."""
    hidden_size = 8
    cfg = SimpleNamespace(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        tie_word_embeddings=False,
        index_share_for_mtp_iteration=False,
    )

    class _LightweightNextNModel(nn.Module):
        def __init__(self, config, mapping: Mapping, quant_config=None) -> None:
            super().__init__()
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.bfloat16,
                tp_rank=mapping.attn.tp_rank,
                tp_size=mapping.attn.tp_size,
                tp_group=mapping.attn.tp_group,
            )

    monkeypatch.setattr(
        glm_moe_dsa_nextn, "GlmMoeDsaModelNextN", _LightweightNextNModel
    )
    monkeypatch.setitem(global_server_args_dict, "logprob_order", "torch")

    for rank in (0, 3):
        mapping = Mapping(
            rank=rank,
            world_size=8,
            attn_tp_size=attn_tp_size,
            attn_dp_size=attn_dp_size,
            lm_head_tp_size=lm_head_tp_size,
            dense_tp_size=8 if attn_dp_size > 1 else attn_tp_size,
            dense_dp_size=1,
            moe_tp_size=1,
            moe_ep_size=8,
            nprocs_per_node=8,
        )
        target = GlmMoeDsaForCausalLM.__new__(GlmMoeDsaForCausalLM)
        nn.Module.__init__(target)
        target.config = cfg
        target.mapping = mapping
        target.lm_head = target.resolve_lm_head(cfg, quant_config=None, prefix="")
        target.logits_processor = target.resolve_logits_processor(cfg)

        for draft_cls in (GlmMoeDsaForCausalLMNextN, DeepseekV32ForCausalLMNextN):
            draft = draft_cls(cfg, mapping=mapping, quant_config=None)

            assert type(target.lm_head) is expected_head_cls
            assert type(draft.lm_head) is expected_head_cls
            assert draft.lm_head.weight.shape == target.lm_head.weight.shape

            lp = draft.logits_processor
            assert lp.do_argmax is True
            assert lp.skip_all_gather is mapping.attn.has_dp
            assert lp.tp_rank == mapping.lm_head.tp_rank
            assert lp.tp_size == mapping.lm_head.tp_size
            assert lp.tp_group == mapping.lm_head.tp_group
            assert lp.attn_tp_size == mapping.attn.tp_size
            assert lp.dp_lm_head_tp is expected_dp_lm_head_tp

            _check_shared_head_layout(target, draft)

            target_embed = VocabParallelEmbedding(
                vocab_size, hidden_size, params_dtype=torch.bfloat16
            ).weight
            draft.set_embed_and_head(target_embed, target.lm_head.weight)
            assert draft.model.embed_tokens.tp_size == 1
            assert draft.model.embed_tokens.weight is target_embed
            assert draft.lm_head.weight is target.lm_head.weight


@pytest.mark.parametrize("owned_path", [True, False])
def test_decode_topk_fork_records_cross_stream_tensors_only_outside_capture(
    monkeypatch: pytest.MonkeyPatch,
    owned_path: bool,
) -> None:
    """Cross-stream tensors register with record_stream when eager, skipped on capture."""
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.models import glm5 as glm5_mod
    from tokenspeed.runtime.models.glm5 import GlmDsaDecodeTopK, GlmDsaIndexerOutput

    aux_stream = object()
    main_stream = object()
    recorded: list[tuple[int, object]] = []
    monkeypatch.setattr(
        torch.Tensor,
        "record_stream",
        lambda self, stream: recorded.append((id(self), stream)),
    )

    attn = GlmMoeDsaAttention.__new__(GlmMoeDsaAttention)
    nn.Module.__init__(attn)
    attn.has_head_tp = False
    attn.index_topk = 4
    attn.indexer_logits_dtype = torch.float32
    attn.owned_decode_topk = owned_path
    attn.skip_indexer_topk = False
    attn.is_nextn = False
    attn.num_local_heads = 2
    attn.v_head_dim = 4
    attn.kv_lora_rank = 4
    attn.qk_nope_head_dim = 4
    attn.qk_rope_head_dim = 2
    attn.qk_head_dim = 6
    attn.attn_mqa = SimpleNamespace(layer_id=0)

    class _MockFork:
        def __init__(self, active: bool) -> None:
            self._active = active
            self.aux_stream = aux_stream
            self._current = main_stream

        @contextmanager
        def branch_after_main(self):
            yield

        def join(self):
            pass

    attn.decode_topk_fork = _MockFork(active=True)

    # Check _should_record_fork_streams gating on capturing/active/is_cuda.
    fake_cuda = SimpleNamespace(is_cuda=True, device=torch.device("cpu"))
    monkeypatch.setattr(glm5_mod, "is_current_stream_capturing", lambda _d: False)
    assert attn._should_record_fork_streams(fake_cuda) is True
    monkeypatch.setattr(glm5_mod, "is_current_stream_capturing", lambda _d: True)
    assert attn._should_record_fork_streams(fake_cuda) is False
    monkeypatch.setattr(glm5_mod, "is_current_stream_capturing", lambda _d: False)
    assert attn._should_record_fork_streams(torch.zeros(1)) is False
    attn.decode_topk_fork._active = False
    assert attn._should_record_fork_streams(fake_cuda) is False
    attn.decode_topk_fork._active = True

    idx_q = torch.zeros((1, 2, 4), dtype=torch.bfloat16)
    idx_k = torch.zeros((1, 4), dtype=torch.bfloat16)
    idx_w = torch.zeros((1, 2), dtype=torch.float32)

    class _MockIndexer:
        weights_softmax_scale = 1.0

        def __call__(self, h, qn, pos):
            del h, qn, pos
            return GlmDsaIndexerOutput(query=idx_q, key=idx_k, weights=idx_w)

    q_proj_out = torch.zeros((1, 12), dtype=torch.bfloat16)
    decode_q_out = torch.zeros((1, 2, 6), dtype=torch.bfloat16)
    rider_out = torch.zeros((1, 24), dtype=torch.uint8)
    topk_idx_out = torch.zeros((1, 4), dtype=torch.int32)
    topk_lens_out = torch.ones((1,), dtype=torch.int32)

    placement = object() if owned_path else None
    attn.indexer = _MockIndexer()
    attn.q_b_proj = lambda _qn: (q_proj_out, None)
    attn.forward_absorb_qkv_proj = lambda *a, **kw: decode_q_out
    attn.forward_absorb_attn_v_proj = lambda *a, **kw: None
    attn._compute_decode_topk_indices = lambda *a, **kw: GlmDsaDecodeTopK(
        topk_indices=topk_idx_out,
        topk_lens=topk_lens_out,
        dcp_index=None,
        owned_placement=placement,
    )
    monkeypatch.setattr(
        glm5_mod, "resolve_write_slots", lambda locs, _p, _s: (locs, None)
    )

    locs = torch.tensor([0], dtype=torch.int64)
    backend = SimpleNamespace(
        sparse_topk=SparseTopKShare(),
        forward_decode_metadata=None,
        cache_placement=lambda _layer: placement,
        takes_owned_decode_topk=lambda _layer: owned_path,
        dcp_decode_query_rider=lambda _layer, _q: rider_out if owned_path else None,
        write_locations=lambda _layer, _mode: locs,
    )
    pool = SimpleNamespace(set_index_k_buffer=lambda *a, **kw: None)
    ctx = ForwardContext(
        attn_backend=backend,
        token_to_kv_pool=pool,
        bs=1,
        num_extends=0,
        input_num_tokens=1,
        forward_mode=ForwardMode.DECODE,
        output_layout=None,
    )
    comm = SimpleNamespace(pre_attn_comm=lambda x, _ctx: x)
    positions = torch.tensor([0], dtype=torch.long)
    hidden = torch.zeros((1, 8), dtype=torch.bfloat16)
    q_norm = torch.zeros((1, 4), dtype=torch.bfloat16)
    latent = torch.zeros((1, 6), dtype=torch.bfloat16)

    # Eager (non-capturing): all cross-stream tensors recorded on the peer stream.
    monkeypatch.setattr(attn, "_should_record_fork_streams", lambda _t: True)
    attn.forward_dsa_core(positions, hidden, q_norm, latent, ctx, comm)
    if owned_path:
        for t in (q_proj_out, q_norm, latent, positions, locs):
            assert (id(t), aux_stream) in recorded
        for t in (decode_q_out, rider_out):
            assert (id(t), main_stream) in recorded
    else:
        for t in (idx_q, idx_w):
            assert (id(t), aux_stream) in recorded
        for t in (topk_idx_out, topk_lens_out):
            assert (id(t), main_stream) in recorded

    # Capturing: zero record_stream calls.
    recorded.clear()
    monkeypatch.setattr(attn, "_should_record_fork_streams", lambda _t: False)
    backend.sparse_topk = SparseTopKShare()
    attn.forward_dsa_core(positions, hidden, q_norm, latent, ctx, comm)
    assert recorded == []


def test_nextn_set_embed_and_head_rejects_mismatched_head_shape_atomically() -> None:
    """Mismatched head shape raises ValueError before mutating embed_tokens."""
    draft = GlmMoeDsaForCausalLMNextN.__new__(GlmMoeDsaForCausalLMNextN)
    nn.Module.__init__(draft)
    draft.model = nn.Module()
    orig_embed = VocabParallelEmbedding(
        512, 8, params_dtype=torch.bfloat16, tp_rank=0, tp_size=4, tp_group=[0, 1, 2, 3]
    )
    orig_embed_weight = orig_embed.weight
    draft.model.embed_tokens = orig_embed
    draft.lm_head = ParallelLMHead(
        512, 8, params_dtype=torch.bfloat16, tp_rank=0, tp_size=4, tp_group=[0, 1, 2, 3]
    )
    orig_head_weight = draft.lm_head.weight

    replicated_embed = nn.Parameter(
        torch.ones((512, 8), dtype=torch.bfloat16), requires_grad=False
    )
    wrong_head = nn.Parameter(
        torch.ones((512, 8), dtype=torch.bfloat16), requires_grad=False
    )
    with pytest.raises(ValueError, match="Cannot share target lm_head of shape"):
        draft.set_embed_and_head(replicated_embed, wrong_head)

    # Atomic: neither embed_tokens nor lm_head was mutated on failure.
    assert draft.model.embed_tokens is orig_embed
    assert draft.model.embed_tokens.weight is orig_embed_weight
    assert draft.lm_head.weight is orig_head_weight
