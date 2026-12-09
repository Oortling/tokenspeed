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

"""Block-FP8 dense linear activation quantization routing and non-contiguous inputs."""

from __future__ import annotations

from test.ci_system.ci_register import register_cuda_ci
from types import SimpleNamespace

import pytest
import torch

from tokenspeed.runtime.layers.dense import fp8 as fp8_dense
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config

register_cuda_ci(est_time=5, suite="runtime-1gpu")


def _make_block_fp8_method_and_layer(
    *,
    out_features: int = 128,
    in_features: int = 128,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[Fp8LinearMethod, SimpleNamespace]:
    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8LinearMethod(config)
    layer = SimpleNamespace(
        weight=torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
        weight_scale_inv=torch.ones(
            (out_features // 128, in_features // 128), dtype=scale_dtype
        ),
    )
    return method, layer


@pytest.mark.parametrize(
    ("scale_layout", "expected_override", "expected_pdl"),
    [
        ("mn_major_tma", "trtllm_quantize_fp8_mn_major_tma", False),
        ("mn_major", "trtllm_quantize_fp8_mn_major", False),
        ("k_major", None, True),
    ],
)
def test_fp8_linear_apply_block_routes_scale_layout_and_preserves_2d_row_strided_view(
    monkeypatch: pytest.MonkeyPatch,
    scale_layout: str,
    expected_override: str | None,
    expected_pdl: bool,
) -> None:
    """Fp8LinearMethod._apply_block routes quantize_fp8 override from
    mm_activation_scale_layout without copying 2D row-strided inputs."""
    method, layer = _make_block_fp8_method_and_layer()
    captured_quant: list[dict] = []
    captured_mm: list[dict] = []

    monkeypatch.setattr(fp8_dense, "pdl_enabled", lambda: True)
    monkeypatch.setattr(
        fp8_dense, "mm_activation_scale_layout", lambda *a, **kw: scale_layout
    )

    def fake_quantize(x, **kw):
        captured_quant.append({"x": x, **kw})
        return (
            torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
            torch.ones((x.shape[0], 1), dtype=torch.float32),
        )

    def fake_mm(a, b, **kw):
        captured_mm.append({"a": a, "b": b, **kw})
        return torch.ones((a.shape[0], b.shape[0]), dtype=kw["out_dtype"])

    monkeypatch.setattr(fp8_dense, "quantize_fp8", fake_quantize)
    monkeypatch.setattr(fp8_dense, "mm", fake_mm)

    # 1. Contiguous BF16 input.
    x_contig = torch.randn((4, 128), dtype=torch.bfloat16)
    out = method._apply_block(layer, x_contig, None, None, None, None)
    assert out.shape == (4, 128)
    assert out.dtype == torch.bfloat16
    assert captured_quant[-1]["override"] == expected_override
    assert captured_quant[-1]["enable_pdl"] is expected_pdl
    assert captured_quant[-1]["scale_encoding"] == "float32"
    assert captured_quant[-1]["x"].data_ptr() == x_contig.data_ptr()

    # 2. 2D row-strided non-contiguous view (stride(0) > shape(1), stride(1) == 1)
    # must reach quantize_fp8 zero-copy without an eager .contiguous() copy.
    backing = torch.randn((8, 128), dtype=torch.bfloat16)
    x_strided = backing[::2, :]
    assert not x_strided.is_contiguous()
    out_strided = method._apply_block(layer, x_strided, None, None, None, None)
    assert out_strided.shape == (4, 128)
    assert captured_quant[-1]["x"].data_ptr() == x_strided.data_ptr()
    assert not captured_quant[-1]["x"].is_contiguous()
    assert captured_quant[-1]["override"] == expected_override

    # 3. 3D non-contiguous view is materialized cleanly by reshape(-1, K)
    # and the output preserves the leading 3D dimensions.
    x_3d = torch.randn((3, 2, 128), dtype=torch.bfloat16).transpose(0, 1)
    assert not x_3d.is_contiguous()
    out_3d = method._apply_block(layer, x_3d, None, None, None, None)
    assert out_3d.shape == (2, 3, 128)
    assert captured_quant[-1]["x"].shape == (6, 128)
    assert captured_mm[-1]["a"].shape == (6, 128)


@pytest.mark.parametrize(
    ("x_dtype", "scale_dtype", "expected_encoding"),
    [
        (torch.float16, torch.float32, "float32"),
        (torch.bfloat16, torch.uint8, "ue8m0"),
        (torch.bfloat16, torch.int32, "packed_ue8m0"),
    ],
)
def test_fp8_linear_apply_block_skips_layout_query_for_non_bf16_or_ue8m0(
    monkeypatch: pytest.MonkeyPatch,
    x_dtype: torch.dtype,
    scale_dtype: torch.dtype,
    expected_encoding: str,
) -> None:
    """Non-BF16 activations or UE8M0/packed_ue8m0 weight scales bypass
    mm_activation_scale_layout and keep 2D row-strided views zero-copy."""
    method, layer = _make_block_fp8_method_and_layer(scale_dtype=scale_dtype)
    layout_calls: list[int] = []
    captured_quant: list[dict] = []

    monkeypatch.setattr(fp8_dense, "pdl_enabled", lambda: True)
    monkeypatch.setattr(
        fp8_dense,
        "mm_activation_scale_layout",
        lambda *a, **kw: (layout_calls.append(1), "mn_major_tma")[1],
    )
    monkeypatch.setattr(
        fp8_dense,
        "quantize_fp8",
        lambda x, **kw: (
            captured_quant.append({"x": x, **kw}),
            (
                torch.zeros(x.shape, dtype=torch.float8_e4m3fn),
                torch.ones((x.shape[0], 1), dtype=scale_dtype),
            ),
        )[1],
    )
    monkeypatch.setattr(
        fp8_dense,
        "mm",
        lambda a, b, **kw: torch.zeros((a.shape[0], b.shape[0]), dtype=kw["out_dtype"]),
    )

    x_strided = torch.randn((8, 128), dtype=x_dtype)[::2, :]
    assert not x_strided.is_contiguous()
    out = method._apply_block(layer, x_strided, None, None, None, None)
    assert out.shape == (4, 128)
    assert out.dtype == x_dtype
    assert layout_calls == []
    assert captured_quant[0]["override"] is None
    assert captured_quant[0]["enable_pdl"] is True
    assert captured_quant[0]["scale_encoding"] == expected_encoding
    assert captured_quant[0]["x"].data_ptr() == x_strided.data_ptr()
