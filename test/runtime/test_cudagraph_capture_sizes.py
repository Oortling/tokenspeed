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


"""The decode graph ladder ``--cudagraph-capture-sizes`` builds, and the graph a
batch pads to."""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import pytest  # noqa: E402

from tokenspeed.runtime.execution.forward_step import (  # noqa: E402
    get_batch_sizes_to_capture,
)
from tokenspeed.runtime.execution.model_executor import (  # noqa: E402
    ModelExecutorConfig,
)


def _config(
    sizes: list[int] | None,
    *,
    max_num_seqs: int,
    max_capture: int,
    disable_padding: bool = False,
):
    return ModelExecutorConfig(
        max_req_pool_size=max_num_seqs + 1,
        output_length=1,
        enforce_eager=False,
        prefix_granularity=128,
        max_num_seqs=max_num_seqs,
        chunked_prefill_size=4096,
        input_vocab_size=32,
        vocab_size=32,
        context_len=4096,
        physical_context_len=4096,
        device="cpu",
        gpu_id=0,
        global_rank=0,
        cudagraph_capture_sizes=sizes,
        disable_cuda_graph_padding=disable_padding,
        spec_topk=1,
        max_cudagraph_capture_size=max_capture,
        model_is_mrope=False,
        autotune_cache_key=None,
        prefill_only=False,
        full_vocab_top_k=0,
        full_vocab_top_k_solution=None,
        input_logprob_chunk_tokens=1024,
        decode_only_attention=False,
        prefill_graph_capture_batch_sizes=None,
        enable_speculative_sampling=False,
        enable_dp_local_cuda_graph=False,
        query_shard_size=1,
        query_shard_rank=0,
        prefill_graph_max_tokens=256,
        enable_memory_saver=False,
        acl_graph_memory_policy="discard",
    )


@pytest.mark.parametrize(
    "sizes,max_num_seqs,max_capture,ladder",
    [
        # Given out of order, with a repeat: the ladder still ascends.
        ([8, 4, 16, 4, 1], 64, 64, [1, 4, 8, 16]),
        # Above max_num_seqs: the cap and the size below it join the ladder.
        ([64, 8, 2], 32, 64, [2, 8, 31, 32]),
        # The capture cap drops the larger sizes.
        ([32, 1, 16, 8], 64, 16, [1, 8, 16]),
    ],
)
def test_the_ladder_ascends_whatever_order_the_sizes_come_in(
    sizes, max_num_seqs, max_capture, ladder
) -> None:
    config = _config(sizes, max_num_seqs=max_num_seqs, max_capture=max_capture)
    assert get_batch_sizes_to_capture(config) == ladder


@pytest.mark.parametrize(
    "disable_padding,max_capture,top",
    [
        # Padded: every 16 past the default's 160, ending on the cap.
        (False, 200, [152, 160, 176, 192, 200]),
        (False, 256, [160, 176, 192, 208, 224, 240, 256]),
        # Unpadded: every 32, like the default's own top.
        (True, 256, [128, 160, 192, 224, 256]),
        # At the default cap the default ladder is unchanged.
        (False, 160, [144, 152, 160]),
    ],
)
def test_the_default_ladder_reaches_a_capture_cap_above_160(
    disable_padding, max_capture, top
) -> None:
    config = _config(
        None,
        max_num_seqs=256,
        max_capture=max_capture,
        disable_padding=disable_padding,
    )
    assert get_batch_sizes_to_capture(config)[-len(top) :] == top


def test_deepep_low_latency_cap_prunes_capture_ladder_for_dp8_and_mtp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DeepEP auto/low_latency ladders exclude any bs whose per-GPU dispatch exceeds capacity."""
    from types import SimpleNamespace

    from tokenspeed.runtime.distributed.comm_manager import CommManager
    from tokenspeed.runtime.distributed.mapping import Mapping
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
    from tokenspeed.runtime.execution.forward_step import (
        DecodeLadderArgs,
        ForwardStepRunner,
        deepep_low_latency_max_capture_bs,
        resolve_deepep_low_latency_capture_capacity,
    )
    from tokenspeed.runtime.execution.output_layout import ForwardOutputLayout
    from tokenspeed.runtime.layers.moe import utils as moe_utils
    from tokenspeed.runtime.layers.moe.utils import DeepEPMode, use_deepep_low_latency
    from tokenspeed.runtime.utils.env import global_server_args_dict

    # Non-DeepEP and explicit DeepEP normal do not apply a low-latency cap.
    assert resolve_deepep_low_latency_capture_capacity("none", "auto", 16) is None
    assert resolve_deepep_low_latency_capture_capacity("deepep", "normal", 16) is None
    assert resolve_deepep_low_latency_capture_capacity("deepep", "auto", 16) == 16
    assert (
        resolve_deepep_low_latency_capture_capacity("deepep", "low_latency", 16) == 16
    )

    # DP8, attn TP1, EP8, single-token decode, max_num_seqs=160, capacity=16,
    # max_cudagraph_capture_size=160 -> [1, 2, 4, 8, 16] (drops 19 and 20).
    dp8_cfg = _config(None, max_num_seqs=160, max_capture=160)
    dp8_cfg.data_parallel_size = 8
    dp8_cfg.attention_tp_size = 1
    dp8_cfg.world_size = 8
    dp8_cfg.deepep_low_latency_max_num_tokens_per_gpu = 16
    ladder = get_batch_sizes_to_capture(dp8_cfg)
    assert ladder == [1, 2, 4, 8, 16]

    # Every bucket in the captured ladder stays on low-latency during capture.
    monkeypatch.setattr(moe_utils, "get_deepep_mode", lambda: DeepEPMode.AUTO)
    monkeypatch.setitem(
        global_server_args_dict, "low_latency_max_num_tokens_per_gpu", 16
    )
    mapping = Mapping(
        rank=0, world_size=8, attn_tp_size=1, attn_dp_size=8, moe_ep_size=8
    )
    comm = CommManager(
        mapping=mapping,
        layer_id=0,
        is_moe=True,
        prev_is_moe=False,
        dense_batch_invariant=False,
        query_sharded=False,
        moe_all_to_all_ep=True,
    )
    for bs in ladder:
        capture_ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=bs,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, bs, 1),
            input_num_tokens=bs,
            forward_mode=ForwardMode.DECODE,
            global_num_tokens=[bs] * 8,
            all_decode_or_idle=True,
        )
        _, max_per_gpu = comm.get_num_tokens(capture_ctx)
        assert max_per_gpu <= 16
        assert use_deepep_low_latency(capture_ctx, 8, max_per_gpu) is True

    # Runtime _can_use_graph: when ANY peer DP rank exceeds capacity (e.g. 17),
    # EVERY rank uniformly falls back to eager.
    runner = ForwardStepRunner.__new__(ForwardStepRunner)
    runner.disable = False
    runner.dp_size = 8
    runner.disable_padding = False
    runner.dp_local_graph = False
    runner.capture_bs = ladder
    runner.max_capture_bs = max(ladder)
    runner.graphs = {("default", bs) for bs in ladder}
    runner.max_tokens_per_req = 1

    ok_global = [16, 4, 2, 0, 8, 1, 16, 3]
    over_global = [17, 4, 2, 0, 8, 1, 16, 3]
    for local_bs in ok_global:
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=local_bs,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, local_bs, 1),
            input_num_tokens=local_bs,
            forward_mode=ForwardMode.DECODE,
            global_num_tokens=ok_global,
            all_decode_or_idle=True,
        )
        assert runner.can_run(local_bs, ctx) is True
        assert runner.padded_bs(local_bs, ctx) == 16
    for local_bs in over_global:
        ctx = ForwardContext(
            attn_backend=None,
            token_to_kv_pool=None,
            bs=local_bs,
            num_extends=0,
            output_layout=ForwardOutputLayout(0, 0, local_bs, 1),
            input_num_tokens=local_bs,
            forward_mode=ForwardMode.DECODE,
            global_num_tokens=over_global,
            all_decode_or_idle=True,
        )
        assert runner.can_run(local_bs, ctx) is False

    # MTP6 (max_tokens_per_req=6): TP1 capacity 16 -> bs <= 2; TP4 capacity 16 -> bs <= 10.
    assert (
        deepep_low_latency_max_capture_bs(16, attention_tp_size=1, max_tokens_per_req=6)
        == 2
    )
    assert (
        deepep_low_latency_max_capture_bs(16, attention_tp_size=4, max_tokens_per_req=6)
        == 10
    )
    mtp_tp1 = _config(None, max_num_seqs=64, max_capture=64)
    mtp_tp1.spec_algo = "MTP"
    mtp_tp1.spec_num_tokens = 6
    mtp_tp1.attention_tp_size = 1
    mtp_tp1.deepep_low_latency_max_num_tokens_per_gpu = 16
    assert get_batch_sizes_to_capture(mtp_tp1) == [1, 2]

    mtp_tp4 = DecodeLadderArgs(
        cudagraph_capture_sizes=None,
        max_num_seqs=64,
        data_parallel_size=1,
        disable_cuda_graph_padding=True,
        max_cudagraph_capture_size=64,
        attention_tp_size=4,
        max_tokens_per_req=6,
        deepep_low_latency_max_num_tokens_per_gpu=16,
    )
    assert get_batch_sizes_to_capture(mtp_tp4) == list(range(1, 11))

    # Capacity smaller than a single MTP sequence (capacity=4, width=6, TP1):
    # ladder is empty (no max([]) crash) and runner stays cleanly in eager mode.
    tiny_cfg = _config(None, max_num_seqs=64, max_capture=64)
    tiny_cfg.spec_algo = "MTP"
    tiny_cfg.spec_num_tokens = 6
    tiny_cfg.attention_tp_size = 1
    tiny_cfg.deepep_low_latency_max_num_tokens_per_gpu = 4
    assert get_batch_sizes_to_capture(tiny_cfg) == []

    # Verify empty ladder leaves ForwardStepRunner cleanly disabled / eager.
    empty_runner = ForwardStepRunner.__new__(ForwardStepRunner)
    empty_runner.capture_bs = get_batch_sizes_to_capture(tiny_cfg)
    empty_runner.max_capture_bs = max(empty_runner.capture_bs, default=0)
    empty_runner.disable = not empty_runner.capture_bs
    empty_runner.dp_size = 1
    empty_runner.disable_padding = False
    empty_runner.dp_local_graph = False
    empty_runner.max_tokens_per_req = 6
    assert empty_runner.max_capture_bs == 0
    assert empty_runner.disable is True
    assert empty_runner.capture_plan == {}
    assert (
        empty_runner.can_run(
            1,
            SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                all_decode_or_idle=True,
                global_num_tokens=None,
            ),
        )
        is False
    )
