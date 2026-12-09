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

"""Host-side unit tests for async DeepEP normal-mode dispatch/combine overlap."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from tokenspeed_kernel.ops.communication import deep_ep as comm_deep_ep
from tokenspeed_kernel.ops.moe import deep_ep as moe_deep_ep


class _FakeEvent:
    def __init__(self, name: str, trace: list[str]) -> None:
        self.name = name
        self._trace = trace
        self.waited = 0

    def current_stream_wait(self) -> None:
        self.waited += 1
        self._trace.append(f"wait:{self.name}")


class _FakeCudaTensor(torch.Tensor):
    """Lightweight CPU-backed Tensor subclass mimicking CUDA ``record_stream``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, recorded: list[tuple[str, object]], tag: str):
        t = torch.Tensor._make_subclass(cls, data, require_grad=False)
        t._recorded = recorded
        t._tag = tag
        return t

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def record_stream(self, stream) -> None:  # type: ignore[override]
        self._recorded.append((self._tag, stream))


def _make_config() -> SimpleNamespace:
    return SimpleNamespace(
        group=SimpleNamespace(size=lambda: 8),
        hidden_size=256,
        num_experts=16,
        world_size=8,
        top_k=2,
        params_dtype=torch.bfloat16,
        low_latency_max_num_tokens_per_gpu=64,
    )


def test_normal_dispatcher_async_finish_captures_before_overlap_and_records_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trace: list[str] = []
    recorded_streams: list[tuple[str, object]] = []
    layout_kwargs: dict[str, object] = {}
    dispatch_kwargs: dict[str, object] = {}
    combine_kwargs: dict[str, object] = {}
    captured_events: list[_FakeEvent] = []

    class _FakeBufferClass:
        @staticmethod
        def capture() -> _FakeEvent:
            ev = _FakeEvent(f"capture_{len(captured_events)}", trace)
            captured_events.append(ev)
            trace.append(f"capture:{ev.name}")
            return ev

    recv_x = _FakeCudaTensor(
        torch.zeros((4, 256), dtype=torch.float8_e4m3fn), recorded_streams, "recv_x"
    )
    recv_scales = _FakeCudaTensor(
        torch.ones((4, 2), dtype=torch.float32), recorded_streams, "recv_scales"
    )
    recv_topk_idx = _FakeCudaTensor(
        torch.zeros((4, 2), dtype=torch.int64), recorded_streams, "recv_topk_idx"
    )
    recv_topk_weights = _FakeCudaTensor(
        torch.ones((4, 2), dtype=torch.float32), recorded_streams, "recv_topk_weights"
    )
    combined_x = _FakeCudaTensor(
        torch.zeros((3, 256), dtype=torch.bfloat16), recorded_streams, "combined_x"
    )
    fake_handle = ("handle_token",)
    layout_ev = _FakeEvent("layout_ev", trace)
    dispatch_ev = _FakeEvent("dispatch_ev", trace)
    combine_ev = _FakeEvent("combine_ev", trace)

    class _FakeBufferInstance:
        def get_dispatch_layout(self, topk_idx, num_experts, **kwargs):
            del topk_idx, num_experts
            layout_kwargs.update(kwargs)
            trace.append("get_dispatch_layout")
            return (None, None, None, None, layout_ev)

        def dispatch(self, x, **kwargs):
            del x
            dispatch_kwargs.update(kwargs)
            trace.append("dispatch")
            return (
                (recv_x, recv_scales),
                recv_topk_idx,
                recv_topk_weights,
                [2, 2],
                fake_handle,
                dispatch_ev,
            )

        def combine(self, **kwargs):
            combine_kwargs.update(kwargs)
            trace.append("combine")
            return combined_x, None, combine_ev

    fake_stream = object()
    monkeypatch.setattr(comm_deep_ep, "Buffer", _FakeBufferClass)
    monkeypatch.setattr(
        comm_deep_ep,
        "quantize_fp8",
        lambda x, **kw: (
            trace.append("quantize_fp8")
            or (
                torch.zeros_like(x, dtype=torch.float8_e4m3fn),
                torch.ones((x.shape[0], 2), dtype=torch.float32),
            )
        ),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device=None: fake_stream)

    dispatcher = comm_deep_ep.DeepEPDispatcher(
        _make_config(),
        deepep_mode=comm_deep_ep.DeepEPMode.normal,
        async_finish=True,
        use_fp8=True,
        ue8m0_scales=False,
    )
    impl = dispatcher._get_impl(False)
    monkeypatch.setattr(impl, "_get_buffer", _FakeBufferInstance)

    x = torch.zeros((3, 256), dtype=torch.bfloat16)
    topk_ids = torch.zeros((3, 2), dtype=torch.int64)
    topk_weights = torch.ones((3, 2), dtype=torch.float32)

    dispatcher.dispatch_a(x, topk_ids, topk_weights, low_latency=False)
    # Shared expert work queued between dispatch_a and dispatch_b must sit after
    # Buffer.capture() and before get_dispatch_layout/dispatch.
    trace.append("overlap_fn")
    out = dispatcher.dispatch_b()

    assert out[0] == (recv_x, recv_scales)
    assert out[1] is recv_topk_idx
    assert out[2] is recv_topk_weights
    assert out[4] == [2, 2]
    assert impl.handle == fake_handle

    assert layout_kwargs["previous_event"] is captured_events[0]
    assert layout_kwargs["async_finish"] is True
    assert layout_kwargs["allocate_on_comm_stream"] is True

    assert dispatch_kwargs["previous_event"] is layout_ev
    assert dispatch_kwargs["async_finish"] is True
    assert dispatch_kwargs["allocate_on_comm_stream"] is True
    assert dispatch_ev.waited == 1

    # Dispatch comm-stream outputs must be registered on the compute stream.
    assert recorded_streams == [
        ("recv_x", fake_stream),
        ("recv_scales", fake_stream),
        ("recv_topk_idx", fake_stream),
        ("recv_topk_weights", fake_stream),
    ]

    # Combine leg: capture before combine, async finish + wait + record_stream.
    combine_in = torch.zeros((4, 256), dtype=torch.bfloat16)
    dispatcher.combine_a(
        combine_in, recv_topk_idx, recv_topk_weights, low_latency=False
    )
    combined = dispatcher.combine_b()
    assert combined is combined_x
    assert impl.handle is None
    assert combine_kwargs["handle"] == fake_handle
    assert combine_kwargs["previous_event"] is captured_events[1]
    assert combine_kwargs["async_finish"] is True
    assert combine_kwargs["allocate_on_comm_stream"] is True
    assert combine_ev.waited == 1
    assert recorded_streams[-1] == ("combined_x", fake_stream)

    assert trace == [
        "quantize_fp8",
        "capture:capture_0",
        "overlap_fn",
        "get_dispatch_layout",
        "dispatch",
        "wait:dispatch_ev",
        "capture:capture_1",
        "combine",
        "wait:combine_ev",
    ]


def test_normal_dispatcher_sync_mode_skips_capture_and_stream_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, dict[str, object]] = {}

    class _FailOnCapture:
        @staticmethod
        def capture():
            raise AssertionError("Buffer.capture must not run when async_finish=False")

    class _SyncBuffer:
        def get_dispatch_layout(self, topk_idx, num_experts, **kwargs):
            del topk_idx, num_experts
            calls["layout"] = kwargs
            return (None, None, None, None, None)

        def dispatch(self, x, **kwargs):
            del x
            calls["dispatch"] = kwargs
            return (
                torch.zeros((2, 256), dtype=torch.bfloat16),
                torch.zeros((2, 2), dtype=torch.int64),
                torch.ones((2, 2), dtype=torch.float32),
                [1, 1],
                "h",
                None,
            )

        def combine(self, **kwargs):
            calls["combine"] = kwargs
            return torch.zeros((2, 256), dtype=torch.bfloat16), None, None

    monkeypatch.setattr(comm_deep_ep, "Buffer", _FailOnCapture)
    dispatcher = comm_deep_ep.DeepEPDispatcher(
        _make_config(),
        deepep_mode=comm_deep_ep.DeepEPMode.normal,
        async_finish=False,
        use_fp8=False,
    )
    impl = dispatcher._get_impl(False)
    monkeypatch.setattr(impl, "_get_buffer", _SyncBuffer)

    x = torch.zeros((2, 256), dtype=torch.bfloat16)
    ids = torch.zeros((2, 2), dtype=torch.int64)
    w = torch.ones((2, 2), dtype=torch.float32)
    dispatcher.dispatch_a(x, ids, w, low_latency=False)
    dispatcher.dispatch_b()
    dispatcher.combine_a(x, ids, w, low_latency=False)
    dispatcher.combine_b()

    for stage in ("layout", "dispatch", "combine"):
        assert calls[stage]["previous_event"] is None
        assert calls[stage]["async_finish"] is False
        assert calls[stage]["allocate_on_comm_stream"] is False


def test_record_current_stream_skips_during_capture_and_ignores_cpu_or_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[str, object]] = []
    fake_stream = object()
    t_a = _FakeCudaTensor(torch.zeros(4), recorded, "a")
    t_b = _FakeCudaTensor(torch.zeros(4), recorded, "b")
    cpu_t = torch.zeros(4)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device=None: fake_stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    comm_deep_ep._record_current_stream((t_a, t_b), cpu_t, None)
    assert recorded == []

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    comm_deep_ep._record_current_stream((t_a, t_b), cpu_t, None)
    assert recorded == [("a", fake_stream), ("b", fake_stream)]


def test_deep_gemm_fp8_dispatcher_enables_async_finish_while_marlin_stays_sync() -> (
    None
):
    if not hasattr(moe_deep_ep, "_deep_gemm_fp8_get_dispatcher"):
        pytest.skip("requires Hopper+ with deep_ep and deep_gemm")

    group = SimpleNamespace(size=lambda: 8)
    weights = SimpleNamespace(top_k=2, num_experts=16, ep_size=8)
    x = torch.zeros((4, 256), dtype=torch.bfloat16)

    dg_plan = {"process_group": group, "deepep_mode": "normal"}
    dg_dispatcher = moe_deep_ep._deep_gemm_fp8_get_dispatcher(dg_plan, weights, x)
    assert dg_dispatcher._get_impl(False).async_finish is True

    marlin_plan = {"process_group": group, "deepep_mode": "normal"}
    marlin_dispatcher = moe_deep_ep._marlin_mxfp4_get_dispatcher(
        marlin_plan, weights, x
    )
    assert marlin_dispatcher._get_impl(False).async_finish is False


def test_deep_gemm_fp8_apply_normal_orders_capture_overlap_dispatch_wait_scatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not hasattr(moe_deep_ep, "_deep_gemm_fp8_apply_normal"):
        pytest.skip("requires Hopper+ with deep_ep and deep_gemm")

    trace: list[str] = []
    captured: list[_FakeEvent] = []
    layout_kwargs: dict[str, object] = {}
    dispatch_kwargs: dict[str, object] = {}

    class _FakeBufferClass:
        @staticmethod
        def capture() -> _FakeEvent:
            ev = _FakeEvent(f"cap_{len(captured)}", trace)
            captured.append(ev)
            trace.append(f"capture:{ev.name}")
            return ev

    layout_ev = _FakeEvent("layout", trace)
    dispatch_ev = _FakeEvent("dispatch", trace)
    combine_ev = _FakeEvent("combine", trace)
    combined_out = torch.zeros((2, 256), dtype=torch.bfloat16)

    class _FakeBufferInstance:
        def get_dispatch_layout(self, topk_idx, num_experts, **kwargs):
            del topk_idx, num_experts
            layout_kwargs.update(kwargs)
            trace.append("get_dispatch_layout")
            return (None, None, None, None, layout_ev)

        def dispatch(self, x, **kwargs):
            del x
            dispatch_kwargs.update(kwargs)
            trace.append("dispatch")
            return (
                (
                    torch.zeros((0, 256), dtype=torch.float8_e4m3fn),
                    torch.zeros((0, 2), dtype=torch.float32),
                ),
                torch.zeros((0, 2), dtype=torch.int64),
                torch.zeros((0, 2), dtype=torch.float32),
                [0, 0],
                "h",
                dispatch_ev,
            )

        def combine(self, **kwargs):
            del kwargs
            trace.append("combine")
            return combined_out, None, combine_ev

    monkeypatch.setattr(comm_deep_ep, "Buffer", _FakeBufferClass)
    monkeypatch.setattr(
        comm_deep_ep,
        "quantize_fp8",
        lambda x, **kw: (
            torch.zeros_like(x, dtype=torch.float8_e4m3fn),
            torch.ones((x.shape[0], 2), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(moe_deep_ep, "_configure_deep_gemm_pdl", lambda _pdl: None)
    monkeypatch.setattr(moe_deep_ep, "deep_gemm_requires_ue8m0", lambda: False)
    monkeypatch.setattr(
        moe_deep_ep,
        "deepep_scatter",
        lambda *a, **kw: (
            trace.append("deepep_scatter")
            or (
                torch.zeros((0, 256), dtype=torch.float8_e4m3fn),
                torch.zeros((0, 2), dtype=torch.float32),
                torch.zeros((0,), dtype=torch.int32),
                torch.zeros((0, 2), dtype=torch.int32),
            )
        ),
    )

    plan = {"process_group": SimpleNamespace(size=lambda: 8), "deepep_mode": "normal"}
    weights = SimpleNamespace(top_k=2, num_experts=16, ep_size=8)
    x = torch.zeros((2, 256), dtype=torch.bfloat16)
    dispatcher = moe_deep_ep._deep_gemm_fp8_get_dispatcher(plan, weights, x)
    monkeypatch.setattr(dispatcher._get_impl(False), "_get_buffer", _FakeBufferInstance)

    out = moe_deep_ep._deep_gemm_fp8_apply_normal(
        dispatcher,
        x,
        weights,
        torch.ones((2, 2), dtype=torch.float32),
        torch.zeros((2, 2), dtype=torch.int64),
        enable_pdl=False,
        overlap_fn=lambda: trace.append("shared_experts"),
    )

    assert out is combined_out
    assert layout_kwargs["previous_event"] is captured[0]
    assert layout_kwargs["async_finish"] is True
    assert dispatch_kwargs["previous_event"] is layout_ev
    assert dispatch_kwargs["async_finish"] is True
    assert trace == [
        "capture:cap_0",
        "shared_experts",
        "get_dispatch_layout",
        "dispatch",
        "wait:dispatch",
        "deepep_scatter",
        "capture:cap_1",
        "combine",
        "wait:combine",
    ]
