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
        "expect_enable",
    ),
    [
        (False, False, 0, 4, None, True),
        (False, False, 1, 4, None, False),
        (False, False, 0, 0, None, False),
        (True, False, 0, 4, None, False),
        (True, True, 0, 4, None, True),
        (True, True, 0, 4, object(), False),
        (True, True, 1, 4, None, False),
    ],
)
def test_forward_opens_decode_topk_fork_scope_with_exact_enable_condition(
    skip_indexer_topk: bool,
    is_nextn: bool,
    num_extends: int,
    bs: int,
    decode_topk: object | None,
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
    ctx = SimpleNamespace(
        num_extends=num_extends,
        bs=bs,
        draft_narrowing=None,
        query_shard=None,
        attn_backend=SimpleNamespace(sparse_topk=share),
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

