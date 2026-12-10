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

"""Unit tests for GLM-MoE-DSA (GLM-5.3) DeepEP all-to-all EP wiring."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, suite="runtime-1gpu")

from tokenspeed_kernel.ops.moe._deep_gemm.ue8m0 import deep_gemm_requires_ue8m0
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.execution.query_shard import QueryShardPlan, scatter_count
from tokenspeed.runtime.layers.moe import utils as moe_utils
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput, TopKOutputFormat
from tokenspeed.runtime.layers.moe.utils import All2AllBackend, DeepEPMode, MoeBackend
from tokenspeed.runtime.models import deepseek_v3, glm5
from tokenspeed.runtime.models.deepseek_v3 import DeepseekV3MLP, DeepseekV3MoE
from tokenspeed.runtime.models.glm5 import (
    GlmMoeDsaDecoderLayer,
    GlmMoeDsaMoE,
    _glm_moe_uses_deepep,
)
from tokenspeed.runtime.utils.env import global_server_args_dict


class _FakeFp8BlockQuantConfig:
    """Minimal block-FP8 QuantizationConfig stand-in for CPU unit tests."""

    def __init__(
        self,
        *,
        weight_block_size: list[int] | None = (128, 128),
        moe_dtype: str = "fp8",
        ignored_layers: list[str] | None = None,
        exclude_modules: list[str] | None = None,
    ) -> None:
        self.weight_block_size = (
            list(weight_block_size) if weight_block_size is not None else None
        )
        self._moe_dtype = moe_dtype
        self.ignored_layers = list(ignored_layers or [])
        self.exclude_modules = list(exclude_modules or [])

    def get_moe_quant_config(self, prefix: str = ""):
        return self

    def moe_weight_dtype(self, prefix: str = "") -> str:
        return self._moe_dtype


def _tiny_glm_config(
    *,
    num_hidden_layers: int = 5,
    first_k_dense_replace: int = 3,
    n_routed_experts: int = 16,
    n_shared_experts: int | None = 1,
    num_experts_per_tok: int = 4,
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
        n_routed_experts=n_routed_experts,
        n_shared_experts=n_shared_experts,
        num_experts_per_tok=num_experts_per_tok,
        n_group=1,
        topk_group=1,
        routed_scaling_factor=2.5,
        topk_method="noaux_tc",
        scoring_func="sigmoid",
        norm_topk_prob=True,
        first_k_dense_replace=first_k_dense_replace,
        moe_layer_freq=1,
        index_topk=4,
        index_n_heads=2,
        index_head_dim=16,
        indexer_rope_interleave=False,
        indexer_types=None,
    )


class _StubMLP(nn.Module):
    """Records tp/replication kwargs and produces deterministic shared output."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        mapping: Mapping,
        quant_config=None,
        prefix: str = "",
        is_shared_expert: bool = False,
        *,
        batch_invariant: bool,
        replicate_weights: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.prefix = prefix
        self.is_shared_expert = is_shared_expert
        self.replicate_weights = replicate_weights
        if replicate_weights:
            self.tp_rank, self.tp_size, self.tp_group = 0, 1, None
        elif is_shared_expert:
            self.tp_rank = mapping.moe.tp_ep_rank
            self.tp_size = mapping.moe.tp_ep_size
            self.tp_group = mapping.moe.tp_ep_group
        else:
            self.tp_rank = mapping.dense.tp_rank
            self.tp_size = mapping.dense.tp_size
            self.tp_group = mapping.dense.tp_group
        self.calls: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(x.shape[0])
        return x * 0.25 + 1.0


class _StubMoELayer(nn.Module):
    """Records MoELayer init & forward calls, invoking overlap_fn in-place."""

    def __init__(
        self,
        *,
        top_k: int,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        quant_config,
        layer_index: int,
        prefix: str = "",
        tp_rank: int | None = None,
        tp_size: int | None = None,
        ep_rank: int | None = None,
        ep_size: int | None = None,
        routing_mode: str | None = None,
        routing_config: dict | None = None,
        a2a_backend: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.prefix = prefix
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.a2a_backend = a2a_backend
        self.plan = {
            "a2a_backend": a2a_backend or "none",
            "supports_all_to_all_ep": a2a_backend == "deepep",
            "apply_kernel_name": (
                "deep_gemm_deepep_fp8_moe_apply"
                if a2a_backend == "deepep"
                else "stub_standard_moe_apply"
            ),
        }
        self.calls: list[dict] = []

    @property
    def supports_all_to_all_ep(self) -> bool:
        return self.plan["supports_all_to_all_ep"]

    @property
    def supports_deferred_cuda_finalize(self) -> bool:
        return False

    @property
    def topk_output_format(self) -> TopKOutputFormat:
        return TopKOutputFormat.STANDARD

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: StandardTopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool = True,
        low_latency: bool | None = None,
        overlap_fn=None,
        **kwargs,
    ) -> torch.Tensor:
        event_log: list[str] = ["experts_enter"]
        if overlap_fn is not None:
            overlap_fn()
            event_log.append("overlap_done")
        self.calls.append(
            {
                "num_tokens": hidden_states.shape[0],
                "topk_rows": topk_output.topk_ids.shape[0],
                "num_global_tokens": num_global_tokens,
                "max_num_tokens_per_gpu": max_num_tokens_per_gpu,
                "low_latency": low_latency,
                "had_overlap_fn": overlap_fn is not None,
                "events": event_log,
            }
        )
        return hidden_states * 2.0


class _StubTopK(nn.Module):
    def __init__(self, *, top_k: int, output_format: TopKOutputFormat, **kwargs):
        super().__init__()
        self.top_k = top_k
        self.output_format = output_format
        self.calls: list[int] = []
        self.empty_calls: int = 0

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> StandardTopKOutput:
        m = hidden_states.shape[0]
        self.calls.append(m)
        return StandardTopKOutput(
            topk_weights=torch.ones((m, self.top_k), dtype=torch.float32),
            topk_ids=torch.zeros((m, self.top_k), dtype=torch.int32),
            router_logits=router_logits,
        )

    def empty_topk_output(
        self,
        device: torch.device,
        *,
        hidden_states: torch.Tensor | None = None,
        router_logits: torch.Tensor | None = None,
    ) -> StandardTopKOutput:
        self.empty_calls += 1
        return StandardTopKOutput(
            topk_weights=torch.empty(
                (0, self.top_k), dtype=torch.float32, device=device
            ),
            topk_ids=torch.empty((0, self.top_k), dtype=torch.int32, device=device),
            router_logits=router_logits,
        )


class _StubGate(nn.Module):
    def __init__(self, config, prefix: str = "") -> None:
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros((config.n_routed_experts, config.hidden_size))
        )
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype=torch.float32)
        )
        self.calls: list[int] = []

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        self.calls.append(hidden_states.shape[0])
        return torch.zeros(
            (hidden_states.shape[0], self.weight.shape[0]), dtype=torch.float32
        )


def _set_moe_globals(
    monkeypatch: pytest.MonkeyPatch,
    *,
    all2all: All2AllBackend,
    moe: MoeBackend,
    deepep_mode: DeepEPMode = DeepEPMode.NORMAL,
    enable_allreduce_fusion: bool = False,
) -> None:
    monkeypatch.setattr(moe_utils, "ALL2ALL_BACKEND", all2all)
    monkeypatch.setattr(moe_utils, "MOE_BACKEND", moe)
    monkeypatch.setattr(moe_utils, "DEEPEP_MODE", deepep_mode)
    monkeypatch.setitem(
        global_server_args_dict, "enable_allreduce_fusion", enable_allreduce_fusion
    )
    monkeypatch.setitem(global_server_args_dict, "comm_fusion_max_num_tokens", 1024)
    monkeypatch.setitem(global_server_args_dict, "layer_boundary_norm", "fused")
    monkeypatch.setitem(global_server_args_dict, "moe_combine_order", "rank")
    monkeypatch.setitem(global_server_args_dict, "tp_batch_invariant", "none")


def _patch_glm_moe_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(glm5, "MoEGate", _StubGate)
    monkeypatch.setattr(glm5, "DeepseekV3MLP", _StubMLP)
    monkeypatch.setattr(deepseek_v3, "DeepseekV3MLP", _StubMLP)
    monkeypatch.setattr(glm5, "MoELayer", _StubMoELayer)
    monkeypatch.setattr(glm5, "TopK", _StubTopK)
    monkeypatch.setattr(
        GlmMoeDsaDecoderLayer,
        "resolve_norm",
        lambda self: nn.Identity(),
    )
    monkeypatch.setattr(
        GlmMoeDsaDecoderLayer,
        "resolve_attn",
        lambda self, prefix: nn.Identity(),
    )


def _fake_ctx(
    *,
    forward_mode: ForwardMode = ForwardMode.EXTEND,
    input_num_tokens: int = 0,
    query_shard: QueryShardPlan | None = None,
    global_num_tokens: list[int] | None = None,
    collective_num_tokens: int | None = None,
    collective_global_num_tokens: list[int] | None = None,
    all_decode_or_idle: bool = False,
) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=forward_mode,
        input_num_tokens=input_num_tokens,
        query_shard=query_shard,
        global_num_tokens=global_num_tokens,
        collective_num_tokens=collective_num_tokens,
        collective_global_num_tokens=collective_global_num_tokens,
        all_decode_or_idle=all_decode_or_idle,
    )


def test_glm_moe_uses_deepep_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    fp8_block = _FakeFp8BlockQuantConfig(weight_block_size=[128, 128])
    fp8_per_tensor = _FakeFp8BlockQuantConfig(weight_block_size=None)
    fp8_ignored = _FakeFp8BlockQuantConfig(
        weight_block_size=[128, 128], ignored_layers=["model.layers.3.mlp"]
    )
    nvfp4 = _FakeFp8BlockQuantConfig(weight_block_size=None, moe_dtype="nvfp4")

    _set_moe_globals(monkeypatch, all2all=All2AllBackend.NONE, moe=MoeBackend.DEEP_GEMM)
    assert not _glm_moe_uses_deepep(fp8_block, "model.layers.3.mlp")

    _set_moe_globals(
        monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.DEEP_GEMM
    )
    assert _glm_moe_uses_deepep(fp8_block, "model.layers.3.mlp")
    assert not _glm_moe_uses_deepep(None, "model.layers.78.mlp")
    assert not _glm_moe_uses_deepep(fp8_per_tensor, "model.layers.3.mlp")
    assert not _glm_moe_uses_deepep(fp8_ignored, "model.layers.3.mlp")
    assert not _glm_moe_uses_deepep(nvfp4, "model.layers.3.mlp")

    _set_moe_globals(monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.AUTO)
    assert _glm_moe_uses_deepep(fp8_block, "model.layers.3.mlp")

    _set_moe_globals(monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.TRITON)
    assert not _glm_moe_uses_deepep(fp8_block, "model.layers.78.mlp")

    _set_moe_globals(
        monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.FLASHINFER_CUTLASS
    )
    assert not _glm_moe_uses_deepep(fp8_block, "model.layers.3.mlp")


def test_glm_moe_deepep_validates_parallel_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.DEEP_GEMM
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()

    bad_tp = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=8,
        moe_ep_size=1,
        nprocs_per_node=8,
    )
    with pytest.raises(ValueError, match="MoE TP=1 and EP>1"):
        GlmMoeDsaMoE(cfg, bad_tp, quant_config=fp8_block, layer_index=3, prefix="mlp")

    bad_ep1 = Mapping(
        rank=0,
        world_size=1,
        attn_tp_size=1,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=1,
        nprocs_per_node=1,
    )
    with pytest.raises(ValueError, match="MoE TP=1 and EP>1"):
        GlmMoeDsaMoE(cfg, bad_ep1, quant_config=fp8_block, layer_index=3, prefix="mlp")


def test_glm_moe_deepep_replicates_shared_experts_and_overlaps_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.NORMAL,
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()
    mapping = Mapping(
        rank=3,
        world_size=8,
        attn_tp_size=8,
        attn_qcp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )

    moe = GlmMoeDsaMoE(
        cfg, mapping, quant_config=fp8_block, layer_index=3, prefix="model.layers.3.mlp"
    )
    assert isinstance(moe, DeepseekV3MoE)
    assert moe.use_deepep is True
    assert moe.finalize_add_shared is False
    assert moe.experts.a2a_backend == "deepep"
    assert moe.shared_experts.replicate_weights is True
    assert (
        moe.shared_experts.tp_size,
        moe.shared_experts.tp_rank,
        moe.shared_experts.tp_group,
    ) == (
        1,
        0,
        None,
    )

    x = torch.arange(5 * cfg.hidden_size, dtype=torch.bfloat16).reshape(
        5, cfg.hidden_size
    )
    with pytest.raises(RuntimeError, match="requires forward_deepep"):
        moe(x, num_global_tokens=40, max_num_tokens_per_gpu=5)
    ctx = _fake_ctx(forward_mode=ForwardMode.EXTEND, input_num_tokens=40)
    out = moe.forward_deepep(x, num_global_tokens=40, max_num_tokens_per_gpu=5, ctx=ctx)

    assert len(moe.experts.calls) == 1
    call = moe.experts.calls[0]
    assert call["num_tokens"] == 5
    assert call["low_latency"] is False
    assert call["had_overlap_fn"] is True
    assert call["events"] == ["experts_enter", "overlap_done"]
    assert moe.shared_experts.calls == [5]
    # routed (x * 2.0) + shared (x * 0.25 + 1.0)
    torch.testing.assert_close(out, x * 2.0 + (x * 0.25 + 1.0))

    # Empty local rows must skip shared_experts and still join the EP collective.
    empty = torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16)
    empty_out = moe.forward_deepep(
        empty, num_global_tokens=40, max_num_tokens_per_gpu=8, ctx=ctx
    )
    assert empty_out.shape == (0, cfg.hidden_size)
    assert moe.shared_experts.calls == [5]  # unchanged
    assert moe.topk.empty_calls == 1
    assert moe.experts.calls[-1]["num_tokens"] == 0
    assert moe.experts.calls[-1]["had_overlap_fn"] is False


def test_glm_decoder_layer_qcp8_sharded_extend_bypasses_agrs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.NORMAL,
        enable_allreduce_fusion=True,
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()
    mapping = Mapping(
        rank=2,
        world_size=8,
        attn_tp_size=8,
        attn_qcp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )

    dense_layer = GlmMoeDsaDecoderLayer(
        cfg, 2, mapping=mapping, quant_config=fp8_block, prefix="model.layers.2"
    )
    moe_layer = GlmMoeDsaDecoderLayer(
        cfg, 3, mapping=mapping, quant_config=fp8_block, prefix="model.layers.3"
    )
    assert dense_layer.comm_manager.moe_all_to_all_ep is True
    assert moe_layer.comm_manager.moe_all_to_all_ep is True
    assert dense_layer.comm_manager.should_fuse(16) is False
    assert moe_layer.comm_manager.should_fuse(16) is False

    # Fail loudly if any host-side MoE all-gather / reduce-scatter / slice / gather runs.
    for method in (
        "pre_mlp_comm",
        "post_mlp_fused",
        "slice_scattered_rows",
        "gather_scattered_rows",
    ):
        monkeypatch.setattr(
            moe_layer.comm_manager,
            method,
            lambda *a, _m=method, **kw: pytest.fail(f"{_m} must not be called"),
        )

    plan = QueryShardPlan.from_forward(
        total_tokens=40, input_lengths=[10, 14, 16], rank=2, size=8, device="cpu"
    )
    ctx = _fake_ctx(
        forward_mode=ForwardMode.EXTEND,
        input_num_tokens=plan.local_rows,
        query_shard=plan,
    )
    x = torch.randn((plan.local_rows, cfg.hidden_size), dtype=torch.bfloat16)
    out = moe_layer.forward_mlp(
        x,
        residual=torch.zeros_like(x),
        ctx=ctx,
        num_global_tokens=sum(plan.row_counts),
        max_num_tokens_per_gpu=max(plan.row_counts),
    )
    assert moe_layer.mlp.experts.calls[0]["num_tokens"] == plan.local_rows
    assert moe_layer.mlp.shared_experts.calls == [plan.local_rows]
    torch.testing.assert_close(out, x * 2.0 + (x * 0.25 + 1.0))


@pytest.mark.parametrize("use_qcp", [False, True])
@pytest.mark.parametrize("m_full", [12, 3])
def test_glm_decoder_layer_replicated_rows_slice_gather_and_veto_fusion(
    monkeypatch: pytest.MonkeyPatch,
    use_qcp: bool,
    m_full: int,
) -> None:
    """Covers pure TP8/EP8 and QCP8 unsharded forwards (warmup / decode / MTP steps)."""
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.NORMAL,
        enable_allreduce_fusion=True,
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()
    full_x = torch.arange(m_full * cfg.hidden_size, dtype=torch.bfloat16).reshape(
        m_full, cfg.hidden_size
    )
    expected_full = full_x * 2.0 + (full_x * 0.25 + 1.0)
    expected_counts = scatter_count(m_full, 8)
    per_rank_outputs: list[torch.Tensor] = []

    for rank in range(8):
        mapping = Mapping(
            rank=rank,
            world_size=8,
            attn_tp_size=8,
            attn_qcp_size=8 if use_qcp else 1,
            dense_tp_size=8,
            moe_tp_size=1,
            moe_ep_size=8,
            nprocs_per_node=8,
        )
        dense_layer = GlmMoeDsaDecoderLayer(
            cfg, 2, mapping=mapping, quant_config=fp8_block, prefix="model.layers.2"
        )
        moe_layer = GlmMoeDsaDecoderLayer(
            cfg, 3, mapping=mapping, quant_config=fp8_block, prefix="model.layers.3"
        )
        # Critical: both dense layer 2 and MoE layer 3 must agree on no fusion so
        # dense->MoE does not drop an all-reduce and MoE->MoE / final_norm never
        # double-sums DeepEP's complete output on non-QCP TP8/EP8.
        assert dense_layer.comm_manager.should_fuse(m_full) is False
        assert moe_layer.comm_manager.should_fuse(m_full) is False

        # Stub gather_scattered_rows to verify the slice passed to DeepEP without NCCL.
        gathered_chunks: list[torch.Tensor] = []

        def _capture_gather(t: torch.Tensor, ctx_arg):
            assert t.shape[0] == expected_counts[rank]
            gathered_chunks.append(t)
            return t

        monkeypatch.setattr(
            moe_layer.comm_manager, "gather_scattered_rows", _capture_gather
        )
        ctx = _fake_ctx(
            forward_mode=ForwardMode.DECODE,
            input_num_tokens=m_full,
            query_shard=None,
        )
        local_out = moe_layer.forward_mlp(
            full_x,
            residual=torch.zeros_like(full_x),
            ctx=ctx,
            num_global_tokens=m_full,
            max_num_tokens_per_gpu=max(expected_counts),
        )
        assert moe_layer.mlp.experts.calls[0]["num_tokens"] == expected_counts[rank]
        if expected_counts[rank] == 0:
            assert moe_layer.mlp.shared_experts.calls == []
        else:
            assert moe_layer.mlp.shared_experts.calls == [expected_counts[rank]]
        per_rank_outputs.append(local_out)

    # Concatenating all 8 ranks' disjoint DeepEP outputs reproduces every row once.
    reconstructed = torch.cat(per_rank_outputs, dim=0)
    torch.testing.assert_close(reconstructed, expected_full)


def test_glm_decoder_layer_dp8_and_dp4_tp2_direct_disjoint_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.AUTO,
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()

    # DP8 / TP1 / EP8: active rank and idle 0-row rank both bypass slice/gather.
    dp8 = Mapping(
        rank=5,
        world_size=8,
        attn_tp_size=1,
        attn_dp_size=8,
        dense_tp_size=1,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    layer_dp8 = GlmMoeDsaDecoderLayer(
        cfg, 3, mapping=dp8, quant_config=fp8_block, prefix="model.layers.3"
    )
    for method in (
        "slice_scattered_rows",
        "gather_scattered_rows",
        "pre_mlp_comm",
        "post_mlp_fused",
    ):
        monkeypatch.setattr(
            layer_dp8.comm_manager,
            method,
            lambda *a, _m=method, **kw: pytest.fail(f"{_m} must not be called"),
        )
    ctx_idle = _fake_ctx(
        forward_mode=ForwardMode.IDLE,
        input_num_tokens=0,
        global_num_tokens=[4, 4, 4, 4, 4, 0, 4, 4],
        all_decode_or_idle=True,
    )
    out_idle = layer_dp8.forward_mlp(
        torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16),
        residual=None,
        ctx=ctx_idle,
        num_global_tokens=28,
        max_num_tokens_per_gpu=4,
    )
    assert out_idle.shape == (0, cfg.hidden_size)
    assert layer_dp8.mlp.experts.calls[-1]["num_tokens"] == 0
    assert layer_dp8.mlp.experts.calls[-1]["low_latency"] is True
    assert layer_dp8.mlp.shared_experts.calls == []

    # DP4 / TP2 / EP8: RSAG already scattered rows in post_attn_comm -> direct DeepEP.
    dp4_tp2 = Mapping(
        rank=3,
        world_size=8,
        attn_tp_size=2,
        attn_dp_size=4,
        dense_tp_size=2,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    layer_dp4_tp2 = GlmMoeDsaDecoderLayer(
        cfg, 3, mapping=dp4_tp2, quant_config=fp8_block, prefix="model.layers.3"
    )
    assert layer_dp4_tp2.comm_manager.use_all_reduce(is_moe=True) is False
    assert layer_dp4_tp2.comm_manager.needs_final_all_gather() is True
    for method in (
        "slice_scattered_rows",
        "gather_scattered_rows",
        "pre_mlp_comm",
        "post_mlp_fused",
    ):
        monkeypatch.setattr(
            layer_dp4_tp2.comm_manager,
            method,
            lambda *a, _m=method, **kw: pytest.fail(f"{_m} must not be called"),
        )
    x_dp4 = torch.randn((3, cfg.hidden_size), dtype=torch.bfloat16)
    ctx_ext = _fake_ctx(
        forward_mode=ForwardMode.EXTEND,
        input_num_tokens=6,
        global_num_tokens=[6, 6, 6, 6, 6, 6, 6, 6],
        all_decode_or_idle=False,
    )
    out_dp4 = layer_dp4_tp2.forward_mlp(
        x_dp4,
        residual=torch.zeros_like(x_dp4),
        ctx=ctx_ext,
        num_global_tokens=24,
        max_num_tokens_per_gpu=3,
    )
    assert layer_dp4_tp2.mlp.experts.calls[-1]["num_tokens"] == 3
    assert layer_dp4_tp2.mlp.experts.calls[-1]["low_latency"] is False
    torch.testing.assert_close(out_dp4, x_dp4 * 2.0 + (x_dp4 * 0.25 + 1.0))


def test_glm_nextn_deepep_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        attn_qcp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )

    # Case A: FP8 NextN layer 78 under QCP8 narrowing with 0 local sampled rows.
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.NORMAL,
    )
    nextn_fp8 = GlmMoeDsaDecoderLayer(
        cfg,
        0,
        mapping=mapping,
        quant_config=fp8_block,
        is_nextn=True,
        prefix="model.layers.78",
    )
    assert nextn_fp8._moe_uses_deepep is True
    assert nextn_fp8.mlp.experts.a2a_backend == "deepep"
    assert nextn_fp8.mlp.shared_experts.replicate_weights is True

    # Single 16-token request: zigzag assigns its last token (segment 2N-1) to
    # rank 0, so rank 1 has 0 local sampled rows.
    mapping_r1 = Mapping(
        rank=1,
        world_size=8,
        attn_tp_size=8,
        attn_qcp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    nextn_fp8_r1 = GlmMoeDsaDecoderLayer(
        cfg,
        0,
        mapping=mapping_r1,
        quant_config=fp8_block,
        is_nextn=True,
        prefix="model.layers.78",
    )
    plan = QueryShardPlan.from_forward(
        total_tokens=16, input_lengths=[16], rank=1, size=8, device="cpu"
    )
    assert plan.local_sampled_rows == 0
    ctx = _fake_ctx(
        forward_mode=ForwardMode.EXTEND,
        input_num_tokens=plan.local_rows,
        query_shard=plan,
        collective_num_tokens=1,
    )
    out = nextn_fp8_r1.forward_mlp(
        torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16),
        residual=torch.empty((0, cfg.hidden_size), dtype=torch.bfloat16),
        ctx=ctx,
        num_global_tokens=1,
        max_num_tokens_per_gpu=1,
    )
    assert out.shape == (0, cfg.hidden_size)
    assert nextn_fp8_r1.mlp.shared_experts.calls == []
    assert nextn_fp8_r1.mlp.experts.calls[0]["num_tokens"] == 0

    # Case B: Unquantized NextN (e.g. NVFP4 checkpoint draft) opts out cleanly.
    nextn_bf16 = GlmMoeDsaDecoderLayer(
        cfg,
        0,
        mapping=mapping,
        quant_config=None,
        is_nextn=True,
        prefix="model.layers.78",
    )
    assert nextn_bf16._moe_uses_deepep is False
    assert nextn_bf16.mlp.experts.a2a_backend == "none"
    assert nextn_bf16.mlp.shared_experts.replicate_weights is False
    assert nextn_bf16.mlp.shared_experts.tp_size == 8
    assert nextn_bf16.comm_manager.moe_all_to_all_ep is False

    # Case C: FP8 NextN with --draft-moe-backend triton opts out cleanly.
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.TRITON,
        deepep_mode=DeepEPMode.NORMAL,
    )
    nextn_triton = GlmMoeDsaDecoderLayer(
        cfg,
        0,
        mapping=mapping,
        quant_config=fp8_block,
        is_nextn=True,
        prefix="model.layers.78",
    )
    assert nextn_triton._moe_uses_deepep is False
    assert nextn_triton.mlp.experts.a2a_backend == "none"
    assert nextn_triton.mlp.shared_experts.replicate_weights is False


def test_glm_non_deepep_default_path_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.NONE,
        moe=MoeBackend.FLASHINFER_CUTLASS,
        enable_allreduce_fusion=True,
    )
    cfg = _tiny_glm_config()
    fp8_block = _FakeFp8BlockQuantConfig()
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    layer = GlmMoeDsaDecoderLayer(
        cfg, 3, mapping=mapping, quant_config=fp8_block, prefix="model.layers.3"
    )
    assert layer._moe_uses_deepep is False
    assert layer.mlp.use_deepep is False
    assert layer.mlp.experts.a2a_backend is None
    assert layer.mlp.shared_experts.replicate_weights is False
    assert layer.mlp.shared_experts.tp_size == 8
    assert layer.comm_manager.moe_all_to_all_ep is False
    assert layer.comm_manager.should_fuse(16) is True

    called: list[str] = []
    monkeypatch.setattr(
        layer.comm_manager,
        "pre_mlp_comm",
        lambda x, ctx: (called.append("pre_mlp_comm"), x)[1],
    )
    monkeypatch.setattr(
        layer.comm_manager,
        "post_mlp_fused",
        lambda x, r, ctx: (called.append("post_mlp_fused"), (x, r))[1],
    )
    x = torch.randn((4, cfg.hidden_size), dtype=torch.bfloat16)
    ctx = _fake_ctx(forward_mode=ForwardMode.DECODE, input_num_tokens=4)
    out = layer.forward_mlp(
        x,
        residual=torch.zeros_like(x),
        ctx=ctx,
        num_global_tokens=4,
        max_num_tokens_per_gpu=4,
    )
    assert called == ["pre_mlp_comm", "post_mlp_fused"]
    torch.testing.assert_close(out, x * 2.0 + (x * 0.25 + 1.0))


def _make_platform(major: int, minor: int) -> PlatformInfo:
    return PlatformInfo(
        vendor="nvidia",
        arch_version=ArchVersion(major, minor),
        device_name=f"NVIDIA-SM{major}{minor}",
        device_count=8,
        total_memory=141 * (1024**3),
        memory_bandwidth=4800.0,
        sm_count=78,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=228 * 1024,
    )


def test_sm90_deepgemm_deepep_requires_zero_weight_requantization() -> None:
    prev = Platform._instance
    try:
        Platform.override(_make_platform(9, 0))
        assert deep_gemm_requires_ue8m0() is False
        Platform.override(_make_platform(10, 0))
        assert deep_gemm_requires_ue8m0() is True
    finally:
        Platform._instance = prev


def test_deepseek_v3_mlp_replicate_weights_shapes_and_loader() -> None:
    """Replicated shared_experts keeps full checkpoint dimensions & parameter names."""
    mapping = Mapping(
        rank=3,
        world_size=8,
        attn_tp_size=8,
        attn_qcp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    hidden_size, intermediate_size = 32, 64
    sharded = DeepseekV3MLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="silu",
        mapping=mapping,
        quant_config=None,
        prefix="model.layers.3.mlp.shared_experts",
        is_shared_expert=True,
        batch_invariant=False,
        replicate_weights=False,
    )
    replicated = DeepseekV3MLP(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        hidden_act="silu",
        mapping=mapping,
        quant_config=None,
        prefix="model.layers.3.mlp.shared_experts",
        is_shared_expert=True,
        batch_invariant=False,
        replicate_weights=True,
    )

    assert set(dict(replicated.named_parameters())) == set(
        dict(sharded.named_parameters())
    )
    assert sharded.gate_up_proj.weight.shape == (
        2 * (intermediate_size // 8),
        hidden_size,
    )
    assert sharded.down_proj.weight.shape == (hidden_size, intermediate_size // 8)
    assert replicated.gate_up_proj.weight.shape == (2 * intermediate_size, hidden_size)
    assert replicated.down_proj.weight.shape == (hidden_size, intermediate_size)

    # Checkpoint weight loaders copy full gate/up/down tensors identically on rank 3.
    w_gate = torch.randn(
        (intermediate_size, hidden_size), dtype=replicated.gate_up_proj.weight.dtype
    )
    w_up = torch.randn(
        (intermediate_size, hidden_size), dtype=replicated.gate_up_proj.weight.dtype
    )
    w_down = torch.randn(
        (hidden_size, intermediate_size), dtype=replicated.down_proj.weight.dtype
    )
    replicated.gate_up_proj.weight.weight_loader(
        replicated.gate_up_proj.weight, w_gate, 0
    )
    replicated.gate_up_proj.weight.weight_loader(
        replicated.gate_up_proj.weight, w_up, 1
    )
    replicated.down_proj.weight.weight_loader(replicated.down_proj.weight, w_down)
    torch.testing.assert_close(
        replicated.gate_up_proj.weight[:intermediate_size], w_gate
    )
    torch.testing.assert_close(replicated.gate_up_proj.weight[intermediate_size:], w_up)
    torch.testing.assert_close(replicated.down_proj.weight, w_down)


def test_comm_manager_default_moe_all_to_all_ep_preserves_fusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.NONE,
        moe=MoeBackend.AUTO,
        enable_allreduce_fusion=True,
    )
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    cm_default = CommManager(
        mapping=mapping,
        layer_id=3,
        is_moe=True,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
    )
    cm_a2a = CommManager(
        mapping=mapping,
        layer_id=3,
        is_moe=True,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
        moe_all_to_all_ep=True,
    )
    assert cm_default.should_fuse(16) is True
    assert cm_a2a.should_fuse(16) is False


def test_glm_heterogeneous_ignored_layer_keeps_boundary_fusion_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If layer 3 is ignored (non-DeepEP) while layer 4 uses DeepEP, all layers veto fusion."""
    _patch_glm_moe_stubs(monkeypatch)
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        enable_allreduce_fusion=True,
    )
    cfg = _tiny_glm_config(num_hidden_layers=5, first_k_dense_replace=3)
    fp8_partial = _FakeFp8BlockQuantConfig(
        weight_block_size=[128, 128], ignored_layers=["model.layers.3.mlp"]
    )
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    layer2 = GlmMoeDsaDecoderLayer(
        cfg, 2, mapping=mapping, quant_config=fp8_partial, prefix="model.layers.2"
    )
    layer3 = GlmMoeDsaDecoderLayer(
        cfg, 3, mapping=mapping, quant_config=fp8_partial, prefix="model.layers.3"
    )
    layer4 = GlmMoeDsaDecoderLayer(
        cfg, 4, mapping=mapping, quant_config=fp8_partial, prefix="model.layers.4"
    )
    assert layer3._moe_uses_deepep is False
    assert layer4._moe_uses_deepep is True
    assert layer2.comm_manager.should_fuse(16) is False
    assert layer3.comm_manager.should_fuse(16) is False
    assert layer4.comm_manager.should_fuse(16) is False


def test_glm_moe_deepep_fails_fast_on_target_mismatch_and_warns_on_allowed_opt_out(
    monkeypatch: pytest.MonkeyPatch,
    caplog,
) -> None:
    """Target DeepEP misconfigs fail fast; ignored target layers & NextN opt out with warning."""
    import logging

    from tokenspeed.runtime.models import glm5 as glm5_mod

    _patch_glm_moe_stubs(monkeypatch)
    monkeypatch.setattr(glm5_mod, "_WARNED_DEEPEP_OPT_OUT", set())
    cfg = _tiny_glm_config()
    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    fp8_block = _FakeFp8BlockQuantConfig(weight_block_size=[128, 128])
    fp8_per_tensor = _FakeFp8BlockQuantConfig(weight_block_size=None)
    fp8_ignored = _FakeFp8BlockQuantConfig(
        weight_block_size=[128, 128], ignored_layers=["model.layers.3.mlp"]
    )

    # 1. Target layer with explicit incompatible --moe-backend fails fast.
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.FLASHINFER_CUTLASS,
    )
    with pytest.raises(ValueError, match="requires --moe-backend deep_gemm or auto"):
        GlmMoeDsaMoE(
            cfg,
            mapping,
            quant_config=fp8_block,
            layer_index=3,
            prefix="model.layers.3.mlp",
        )

    # 2. Target layer with non-block-FP8 (BF16 or per-tensor FP8) fails fast.
    _set_moe_globals(
        monkeypatch, all2all=All2AllBackend.DEEPEP, moe=MoeBackend.DEEP_GEMM
    )
    with pytest.raises(ValueError, match="requires 128x128 block-scale FP8"):
        GlmMoeDsaMoE(
            cfg, mapping, quant_config=None, layer_index=3, prefix="model.layers.3.mlp"
        )
    with pytest.raises(ValueError, match="requires 128x128 block-scale FP8"):
        GlmMoeDsaMoE(
            cfg,
            mapping,
            quant_config=fp8_per_tensor,
            layer_index=3,
            prefix="model.layers.3.mlp",
        )

    # 3. Target layer in ignored_layers opts out cleanly with a one-time warning.
    with caplog.at_level(logging.WARNING, logger="tokenspeed.runtime.models.glm5"):
        ignored = GlmMoeDsaMoE(
            cfg,
            mapping,
            quant_config=fp8_ignored,
            layer_index=3,
            prefix="model.layers.3.mlp",
        )
        assert ignored.use_deepep is False
        assert ignored.experts.a2a_backend == "none"
        # Calling again should not emit a duplicate warning.
        GlmMoeDsaMoE(
            cfg,
            mapping,
            quant_config=fp8_ignored,
            layer_index=3,
            prefix="model.layers.3.mlp",
        )
        # NextN draft opt-out emits one warning under its own key.
        draft = GlmMoeDsaMoE(
            cfg,
            mapping,
            quant_config=None,
            layer_index=0,
            prefix="model.layers.78.mlp",
            is_nextn=True,
        )
        assert draft.use_deepep is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert sum("ignored_layers" in m for m in warnings) == 1
    assert sum("NextN draft MoE" in m for m in warnings) == 1


def test_autotune_cache_key_differentiates_all2all_backend() -> None:
    """_autotune_cache_key includes all2all_backend so DeepEP and host-EP tactics never collide."""
    from tokenspeed.runtime.execution.model_executor import _autotune_cache_key

    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    model_cfg = SimpleNamespace(
        model_path="glm-5.3",
        revision=None,
        hf_config=SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"]),
        quantization="fp8",
    )

    def _args(a2a: str) -> SimpleNamespace:
        return SimpleNamespace(
            numerics="auto",
            mapping=mapping,
            disaggregation_mode="prefill",
            dtype="bfloat16",
            moe_backend="deep_gemm",
            all2all_backend=a2a,
            attention_backend="dsa",
            speculative_algorithm=None,
            speculative_num_draft_tokens=None,
        )

    key_none = _autotune_cache_key(_args("none"), model_cfg)
    key_deepep = _autotune_cache_key(_args("deepep"), model_cfg)
    assert key_none is not None and key_deepep is not None
    assert key_none["all2all_backend"] == "none"
    assert key_deepep["all2all_backend"] == "deepep"
    assert key_none != key_deepep


def test_deepep_opt_out_relaxes_deep_gemm_moe_backend_to_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepEP opt-out layers relax FP8-only deep_gemm to auto so unquantized
    NextN and ignored_layers plan cleanly, while explicit non-DeepEP draft
    backends (e.g. triton) stay preserved."""
    from tokenspeed.runtime.layers.moe import expert as moe_expert_mod
    from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend

    mapping = Mapping(
        rank=0,
        world_size=8,
        attn_tp_size=8,
        dense_tp_size=8,
        moe_tp_size=1,
        moe_ep_size=8,
        nprocs_per_node=8,
    )
    captured_kwargs: list[dict] = []

    class _StubExperts(nn.Module):
        topk_output_format = None
        supports_all_to_all_ep = True
        plan = {"apply_kernel_name": "stub"}

        def __init__(self, *args, **kwargs):
            super().__init__()
            captured_kwargs.append(kwargs)

    monkeypatch.setattr(glm5, "MoELayer", _StubExperts)
    monkeypatch.setattr(glm5, "TopK", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(glm5, "DeepseekV3MLP", lambda *a, **kw: nn.Module())
    monkeypatch.setattr(glm5, "get_all2all_backend", lambda: All2AllBackend.DEEPEP)
    monkeypatch.setattr(glm5, "get_moe_backend", lambda: MoeBackend.DEEP_GEMM)

    cfg = _tiny_glm_config(n_routed_experts=16, num_experts_per_tok=4)
    # 1. BF16 NextN draft opts out under --all2all-backend deepep --moe-backend deep_gemm.
    draft_moe = GlmMoeDsaMoE(
        config=cfg,
        mapping=mapping,
        quant_config=None,
        layer_index=0,
        prefix="model.layers.78.mlp",
        is_nextn=True,
    )
    assert draft_moe.use_deepep is False
    assert captured_kwargs[-1]["a2a_backend"] == "none"
    assert captured_kwargs[-1]["moe_backend"] == "auto"

    # 2. Target layer excluded by quantization ignored_layers also relaxes deep_gemm -> auto.
    ignored_qcfg = SimpleNamespace(
        ignored_layers=["model.layers.3.mlp"],
        exclude_modules=None,
        get_moe_quant_config=lambda _prefix: None,
    )
    target_ignored = GlmMoeDsaMoE(
        config=cfg,
        mapping=mapping,
        quant_config=ignored_qcfg,
        layer_index=3,
        prefix="model.layers.3.mlp",
        is_nextn=False,
    )
    assert target_ignored.use_deepep is False
    assert captured_kwargs[-1]["a2a_backend"] == "none"
    assert captured_kwargs[-1]["moe_backend"] == "auto"

    # 3. Explicit --draft-moe-backend triton is preserved (moe_backend=None uses global triton).
    monkeypatch.setattr(glm5, "get_moe_backend", lambda: MoeBackend.TRITON)
    draft_triton = GlmMoeDsaMoE(
        config=cfg,
        mapping=mapping,
        quant_config=None,
        layer_index=0,
        prefix="model.layers.78.mlp",
        is_nextn=True,
    )
    assert draft_triton.use_deepep is False
    assert captured_kwargs[-1]["a2a_backend"] == "none"
    assert captured_kwargs[-1]["moe_backend"] is None

    # 4. Real MoELayer.__init__ forwards moe_backend="auto" -> solution=None
    # even when global --moe-backend is deep_gemm.
    planned_solutions: list[str | None] = []

    def fake_plan(*args, **kwargs):
        planned_solutions.append(kwargs.get("solution"))
        return {
            "solution": "triton",
            "support_routing": False,
            "supports_precomputed_topk": True,
            "topk_weights_dtype": torch.float32,
            "supports_deferred_finalize": False,
            "deferred_finalize_is_slot_sum": False,
            "deferred_output_is_token_order": False,
            "supports_deferred_out": False,
            "supports_prequantized_input": False,
            "sorted_route_rows": frozenset(),
            "sorted_route_block_size": None,
            "supports_all_to_all_ep": False,
            "supports_peer_weights": False,
            "apply_kernel_name": "triton_unquant",
        }

    monkeypatch.setattr(
        moe_expert_mod, "get_all2all_backend", lambda: All2AllBackend.DEEPEP
    )
    monkeypatch.setattr(moe_expert_mod, "get_moe_backend", lambda: MoeBackend.DEEP_GEMM)
    monkeypatch.setattr(moe_expert_mod, "kernel_moe_plan", fake_plan)
    monkeypatch.setattr(moe_expert_mod, "create_layer_weights", lambda *a, **kw: None)
    monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
    monkeypatch.setitem(global_server_args_dict, "moe_combine_order", "rank")
    monkeypatch.setitem(global_server_args_dict, "moe_cutlass_fused_finalize", False)

    moe_expert_mod.MoELayer(
        top_k=4,
        num_experts=16,
        hidden_size=32,
        intermediate_size=32,
        quant_config=None,
        layer_index=0,
        prefix="model.layers.78.mlp",
        tp_rank=0,
        tp_size=1,
        ep_rank=0,
        ep_size=8,
        a2a_backend="none",
        moe_backend="auto",
        input_dtype=torch.bfloat16,
    )
    assert planned_solutions == [None]


def test_flashinfer_cutlass_sm90_moe_backend_wiring_and_bitwise_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--moe-backend flashinfer_cutlass_sm90 parses cleanly, routes MoELayer to
    flashinfer_cutlass_sm90_fp8_moe_apply on SM90, leaves flashinfer_cutlass on
    the upstream kernel, and is rejected under --numerics rl-bitwise."""
    import argparse

    from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo
    from tokenspeed_kernel.selection import NoKernelFoundError

    from tokenspeed.runtime.layers.attention.dcp.cache import (
        _FUSED_HISTORY_SAFE_MOE_BACKENDS,
        _FUSED_HISTORY_SAFE_MOE_SOLUTIONS,
    )
    from tokenspeed.runtime.layers.moe import expert as moe_expert_mod
    from tokenspeed.runtime.layers.moe.utils import All2AllBackend, MoeBackend
    from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
    from tokenspeed.runtime.utils.server_args import ServerArgs

    # 1. Enum member, predicates, CLI parsing, and DCP fused-history safe set.
    backend = MoeBackend("flashinfer_cutlass_sm90")
    assert backend is MoeBackend.FLASHINFER_CUTLASS_SM90
    assert backend.is_flashinfer_cutlass_sm90() is True
    assert backend.is_flashinfer_cutlass() is False
    assert "flashinfer_cutlass_sm90" in _FUSED_HISTORY_SAFE_MOE_BACKENDS
    assert "flashinfer_cutlass_sm90" in _FUSED_HISTORY_SAFE_MOE_SOLUTIONS

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--model",
            "m",
            "--moe-backend",
            "flashinfer_cutlass_sm90",
            "--draft-moe-backend",
            "flashinfer_cutlass_sm90",
        ]
    )
    assert parsed.moe_backend == "flashinfer_cutlass_sm90"
    assert parsed.draft_moe_backend == "flashinfer_cutlass_sm90"

    # 2. Real MoELayer + real kernel_moe_plan on Hopper SM90.
    sm90 = PlatformInfo(
        vendor="nvidia",
        arch_version=ArchVersion(9, 0),
        device_name="NVIDIA H100 80GB HBM3",
        device_count=1,
        total_memory=80 * 1024**3,
        memory_bandwidth=3350.0,
        sm_count=132,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=232448,
    )
    prev_platform = Platform._instance
    Platform.override(sm90)
    try:
        fp8_cfg = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        monkeypatch.setattr(
            moe_expert_mod, "get_all2all_backend", lambda: All2AllBackend.NONE
        )
        monkeypatch.setattr(
            moe_expert_mod, "create_layer_weights", lambda *a, **kw: None
        )
        monkeypatch.setitem(global_server_args_dict, "ep_num_redundant_experts", 0)
        monkeypatch.setitem(global_server_args_dict, "moe_combine_order", "rank")
        monkeypatch.setitem(
            global_server_args_dict, "moe_cutlass_fused_finalize", False
        )
        monkeypatch.setitem(global_server_args_dict, "numerics", "auto")

        # Explicit flashinfer_cutlass_sm90 selects the SM90 BF16 kernel.
        monkeypatch.setattr(
            moe_expert_mod,
            "get_moe_backend",
            lambda: MoeBackend.FLASHINFER_CUTLASS_SM90,
        )
        sm90_layer = moe_expert_mod.MoELayer(
            top_k=8,
            num_experts=64,
            hidden_size=512,
            intermediate_size=256,
            quant_config=fp8_cfg,
            layer_index=3,
            prefix="model.layers.3.mlp",
            tp_rank=0,
            tp_size=1,
            ep_rank=0,
            ep_size=8,
            input_dtype=torch.bfloat16,
        )
        assert (
            sm90_layer.plan["apply_kernel_name"]
            == "flashinfer_cutlass_sm90_fp8_moe_apply"
        )

        # Standard flashinfer_cutlass stays on the upstream kernel.
        monkeypatch.setattr(
            moe_expert_mod,
            "get_moe_backend",
            lambda: MoeBackend.FLASHINFER_CUTLASS,
        )
        upstream_layer = moe_expert_mod.MoELayer(
            top_k=8,
            num_experts=64,
            hidden_size=512,
            intermediate_size=256,
            quant_config=fp8_cfg,
            layer_index=3,
            prefix="model.layers.3.mlp",
            tp_rank=0,
            tp_size=1,
            ep_rank=0,
            ep_size=8,
            input_dtype=torch.bfloat16,
        )
        assert (
            upstream_layer.plan["apply_kernel_name"]
            == "flashinfer_cutlass_fp8_moe_apply"
        )

        # Under --numerics rl-bitwise, flashinfer_cutlass_sm90 is rejected
        # because it does not declare batch_invariant.
        monkeypatch.setitem(global_server_args_dict, "numerics", "rl-bitwise")
        monkeypatch.setattr(
            moe_expert_mod,
            "get_moe_backend",
            lambda: MoeBackend.FLASHINFER_CUTLASS_SM90,
        )
        with pytest.raises(NoKernelFoundError):
            moe_expert_mod.MoELayer(
                top_k=8,
                num_experts=64,
                hidden_size=512,
                intermediate_size=256,
                quant_config=fp8_cfg,
                layer_index=3,
                prefix="model.layers.3.mlp",
                tp_rank=0,
                tp_size=1,
                ep_rank=0,
                ep_size=8,
                input_dtype=torch.bfloat16,
            )
    finally:
        Platform._instance = prev_platform


def test_glm_moe_deepep_auto_falls_back_to_normal_when_peer_exceeds_ll_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DP8 all-decode forward falls back to normal legs when any rank exceeds LL capacity."""
    _set_moe_globals(
        monkeypatch,
        all2all=All2AllBackend.DEEPEP,
        moe=MoeBackend.DEEP_GEMM,
        deepep_mode=DeepEPMode.AUTO,
    )
    _patch_glm_moe_stubs(monkeypatch)
    monkeypatch.setitem(
        global_server_args_dict, "low_latency_max_num_tokens_per_gpu", 16
    )

    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8
    )
    moe = GlmMoeDsaMoE(
        config=_tiny_glm_config(),
        mapping=mapping,
        quant_config=_FakeFp8BlockQuantConfig(),
        layer_index=3,
        prefix="model.layers.3.mlp",
    )
    # Local rank only has 2 tokens, while a peer rank has 17 (> capacity 16).
    x = torch.randn((2, 32), dtype=torch.bfloat16)
    ctx = _fake_ctx(forward_mode=ForwardMode.DECODE, all_decode_or_idle=True)

    moe.forward_deepep(x, num_global_tokens=30, max_num_tokens_per_gpu=16, ctx=ctx)
    assert moe.experts.calls[-1]["low_latency"] is True

    moe.forward_deepep(x, num_global_tokens=31, max_num_tokens_per_gpu=17, ctx=ctx)
    assert moe.experts.calls[-1]["low_latency"] is False
