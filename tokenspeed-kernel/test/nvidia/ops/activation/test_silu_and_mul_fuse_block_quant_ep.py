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

"""Tests for EP masked fused SiLU+Mul + 1x128 FP8 block quantization."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from tokenspeed_kernel.numerics.torch.quantization import dequantize_fp8_groups
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cuda import (
    activation as cuda_activation,
    silu_and_mul_fuse_block_quant,
)

_BLOCK = 128
_FP8_E4M3_MAX = 448.0


def _col_major_scale_3d(
    num_experts: int, max_tokens: int, num_blocks: int, fill_value: float = 0.0
) -> torch.Tensor:
    return (
        torch.full(
            (num_experts, num_blocks, max_tokens),
            fill_value,
            device="cuda",
            dtype=torch.float32,
        )
        .contiguous()
        .permute(0, 2, 1)
    )


def _reference_silu_mul_block_quant(
    gate_up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 reference for SiLU(gate) * up and 1x128 block FP8 scales."""
    d = gate_up.shape[-1] // 2
    gate = gate_up[..., :d].float()
    up = gate_up[..., d:].float()
    activated = torch.nn.functional.silu(gate) * up
    blocks = activated.reshape(*activated.shape[:-1], d // _BLOCK, _BLOCK)
    absmax = blocks.abs().amax(dim=-1).clamp(min=1e-10)
    scales = absmax / _FP8_E4M3_MAX
    quantized = (
        (blocks / scales.unsqueeze(-1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .reshape_as(activated)
    )
    return activated, quantized, scales


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("num_tokens_per_expert", "num_tokens_hint"),
    [
        # Multi-token rows (m >= 2) alongside zero and single-token experts.
        ([0, 1, 2, 7, 16, 0], 16),
        # Grid-stride wrap: num_tokens_hint < max(num_tokens_per_expert).
        ([0, 5, 19, 3, 12, 1], 4),
        # Single-CTA y-stride across many rows.
        ([9, 0, 4, 15], 1),
    ],
)
def test_ep_masked_silu_block_quant_matches_reference_and_preserves_masked_tail(
    dtype: torch.dtype,
    num_tokens_per_expert: list[int],
    num_tokens_hint: int,
) -> None:
    torch.manual_seed(17)
    num_experts = len(num_tokens_per_expert)
    max_tokens = max(num_tokens_per_expert) + 3
    hidden_size = 512
    num_blocks = hidden_size // _BLOCK

    gate_up = torch.randn(
        (num_experts, max_tokens, 2 * hidden_size),
        device="cuda",
        dtype=dtype,
    )
    # Give every active row distinct scale magnitudes so any cross-row CTA race
    # corrupts either the FP8 values or the column-major block scales.
    row_gain = (
        torch.arange(1, max_tokens + 1, device="cuda", dtype=torch.float32)
        .view(1, max_tokens, 1)
        .to(dtype)
        * 0.25
    )
    gate_up = gate_up * row_gain

    out_sentinel = torch.tensor(3.0, device="cuda", dtype=torch.float8_e4m3fn)
    scale_sentinel = -123.5
    out = torch.full(
        (num_experts, max_tokens, hidden_size),
        out_sentinel.item(),
        device="cuda",
        dtype=torch.float8_e4m3fn,
    )
    scale_out = _col_major_scale_3d(
        num_experts, max_tokens, num_blocks, fill_value=scale_sentinel
    )
    counts = torch.tensor(num_tokens_per_expert, device="cuda", dtype=torch.int32)

    enable_pdl = current_platform().is_hopper_plus
    res_out, res_scale = silu_and_mul_fuse_block_quant(
        gate_up,
        scale_out,
        out,
        enable_pdl=enable_pdl,
        num_tokens_per_expert=counts,
        num_tokens_hint=num_tokens_hint,
        num_experts=num_experts,
    )
    assert res_out is out
    assert res_scale is scale_out

    ref_act, _, ref_scales = _reference_silu_mul_block_quant(gate_up)
    for e, m in enumerate(num_tokens_per_expert):
        if m > 0:
            active_out = out[e, :m]
            active_scale = scale_out[e, :m]
            torch.testing.assert_close(
                active_scale,
                ref_scales[e, :m],
                rtol=2e-3,
                atol=1e-5,
            )
            deq = dequantize_fp8_groups(active_out, active_scale, _BLOCK)
            torch.testing.assert_close(
                deq,
                ref_act[e, :m],
                rtol=8e-2,
                atol=8e-2 * ref_act[e, :m].abs().max().clamp(min=1.0),
            )
            # Active rows must match the 2D non-EP kernel bitwise.
            flat_out = torch.empty(
                (m, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
            )
            flat_scale = (
                torch.zeros((num_blocks, m), device="cuda", dtype=torch.float32)
                .contiguous()
                .t()
            )
            silu_and_mul_fuse_block_quant(
                gate_up[e, :m].contiguous(),
                flat_scale,
                flat_out,
                enable_pdl=enable_pdl,
            )
            assert torch.equal(active_out.view(torch.uint8), flat_out.view(torch.uint8))
            assert torch.equal(active_scale, flat_scale)

        # Masked tail rows (and all rows of zero-token experts) must remain untouched.
        tail_out = out[e, m:]
        tail_scale = scale_out[e, m:]
        assert torch.all(tail_out.view(torch.uint8) == out_sentinel.view(torch.uint8))
        assert torch.all(tail_scale == scale_sentinel)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ep_masked_silu_block_quant_single_row_and_zero_work_edges() -> None:
    torch.manual_seed(29)
    hidden_size = 256
    num_blocks = hidden_size // _BLOCK

    # max_tokens == 1 column-major layout (stride(2) == stride(1) == 1).
    num_experts = 4
    gate_up = torch.randn(
        (num_experts, 1, 2 * hidden_size), device="cuda", dtype=torch.bfloat16
    )
    out = torch.empty(
        (num_experts, 1, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    scale_out = _col_major_scale_3d(num_experts, 1, num_blocks, fill_value=-7.0)
    counts = torch.tensor([1, 0, 1, 0], device="cuda", dtype=torch.int32)
    silu_and_mul_fuse_block_quant(
        gate_up,
        scale_out,
        out,
        enable_pdl=False,
        num_tokens_per_expert=counts,
        num_tokens_hint=1,
        num_experts=num_experts,
    )
    ref_act, _, ref_scales = _reference_silu_mul_block_quant(gate_up)
    for e in (0, 2):
        torch.testing.assert_close(
            scale_out[e, :1], ref_scales[e, :1], rtol=2e-3, atol=1e-5
        )
        deq = dequantize_fp8_groups(out[e, :1], scale_out[e, :1], _BLOCK)
        torch.testing.assert_close(
            deq,
            ref_act[e, :1],
            rtol=8e-2,
            atol=8e-2 * ref_act[e, :1].abs().max().clamp(min=1.0),
        )
    for e in (1, 3):
        assert torch.all(scale_out[e] == -7.0)

    # All-zero expert counts keep all buffers untouched.
    zero_counts = torch.zeros((num_experts,), device="cuda", dtype=torch.int32)
    scale_zero = _col_major_scale_3d(num_experts, 4, num_blocks, fill_value=-9.0)
    out_zero = torch.empty(
        (num_experts, 4, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    silu_and_mul_fuse_block_quant(
        torch.randn(
            (num_experts, 4, 2 * hidden_size), device="cuda", dtype=torch.bfloat16
        ),
        scale_zero,
        out_zero,
        enable_pdl=False,
        num_tokens_per_expert=zero_counts,
        num_tokens_hint=4,
        num_experts=num_experts,
    )
    assert torch.all(scale_zero == -9.0)

    # Zero-capacity input (recv_m == 0, num_tokens_hint == 0) returns cleanly.
    empty_in = torch.empty(
        (num_experts, 0, 2 * hidden_size), device="cuda", dtype=torch.bfloat16
    )
    empty_out = torch.empty(
        (num_experts, 0, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    empty_scale = _col_major_scale_3d(num_experts, 0, num_blocks)
    silu_and_mul_fuse_block_quant(
        empty_in,
        empty_scale,
        empty_out,
        enable_pdl=False,
        num_tokens_per_expert=zero_counts,
        num_tokens_hint=0,
        num_experts=num_experts,
    )

    # Zero-row 2D non-EP input returns cleanly without launching an empty grid.
    empty_2d_in = torch.empty((0, 2 * hidden_size), device="cuda", dtype=torch.bfloat16)
    empty_2d_out = torch.empty(
        (0, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    empty_2d_scale = torch.zeros(
        (num_blocks, 0), device="cuda", dtype=torch.float32
    ).t()
    silu_and_mul_fuse_block_quant(
        empty_2d_in, empty_2d_scale, empty_2d_out, enable_pdl=False
    )

    # Zero experts returns cleanly.
    zero_exp_in = torch.empty(
        (0, 4, 2 * hidden_size), device="cuda", dtype=torch.bfloat16
    )
    zero_exp_out = torch.empty(
        (0, 4, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    zero_exp_scale = _col_major_scale_3d(0, 4, num_blocks)
    silu_and_mul_fuse_block_quant(
        zero_exp_in,
        zero_exp_scale,
        zero_exp_out,
        enable_pdl=False,
        num_tokens_per_expert=torch.empty((0,), device="cuda", dtype=torch.int32),
        num_tokens_hint=4,
        num_experts=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ep_masked_silu_block_quant_is_deterministic_across_repeats() -> None:
    torch.manual_seed(43)
    num_experts, max_tokens, hidden_size = 8, 32, 1024
    num_blocks = hidden_size // _BLOCK
    gate_up = torch.randn(
        (num_experts, max_tokens, 2 * hidden_size), device="cuda", dtype=torch.bfloat16
    )
    counts = torch.tensor(
        [32, 17, 0, 29, 2, 31, 8, 13], device="cuda", dtype=torch.int32
    )

    ref_out = torch.zeros(
        (num_experts, max_tokens, hidden_size), device="cuda", dtype=torch.float8_e4m3fn
    )
    ref_scale = _col_major_scale_3d(num_experts, max_tokens, num_blocks)
    silu_and_mul_fuse_block_quant(
        gate_up,
        ref_scale,
        ref_out,
        enable_pdl=False,
        num_tokens_per_expert=counts,
        num_tokens_hint=8,
        num_experts=num_experts,
    )

    for _ in range(5):
        out = torch.zeros_like(ref_out)
        scale = _col_major_scale_3d(num_experts, max_tokens, num_blocks)
        silu_and_mul_fuse_block_quant(
            gate_up,
            scale,
            out,
            enable_pdl=False,
            num_tokens_per_expert=counts,
            num_tokens_hint=8,
            num_experts=num_experts,
        )
        assert torch.equal(out.view(torch.uint8), ref_out.view(torch.uint8))
        assert torch.equal(scale, ref_scale)


def test_load_silu_fuse_block_quant_module_enforces_abi_version(
    tmp_path: Path,
) -> None:
    fake_pkg_dir = tmp_path / "cuda"
    so_path = (
        fake_pkg_dir / "objs" / "silu_fuse_block_quant" / "silu_fuse_block_quant.so"
    )
    so_path.parent.mkdir(parents=True, exist_ok=True)
    fake_activation_file = fake_pkg_dir / "activation.py"

    loaded_mods: list[object] = []
    fake_tvm_ffi = types.ModuleType("tvm_ffi")

    def fake_load_module(path: str):
        assert path == str(so_path)
        return loaded_mods[-1]

    fake_tvm_ffi.load_module = fake_load_module  # type: ignore[attr-defined]

    cuda_activation._load_silu_fuse_block_quant_module.cache_clear()
    try:
        with (
            mock.patch.dict(sys.modules, {"tvm_ffi": fake_tvm_ffi}),
            mock.patch.object(cuda_activation, "__file__", str(fake_activation_file)),
        ):
            # Missing .so raises a clear build instruction.
            with pytest.raises(RuntimeError, match="not found"):
                cuda_activation._load_silu_fuse_block_quant_module()

            so_path.write_bytes(b"placeholder")

            # Stale v1 .so missing silu_and_mul_fused_block_quant_abi_version fails fast.
            loaded_mods.append(
                SimpleNamespace(silu_and_mul_fused_block_quant_ep=lambda *a: None)
            )
            with pytest.raises(RuntimeError, match="Rebuild tokenspeed_kernel") as exc:
                cuda_activation._load_silu_fuse_block_quant_module()
            assert str(so_path) in str(exc.value)
            assert "missing silu_and_mul_fused_block_quant_abi_version" in str(
                exc.value
            )

            # Older explicit ABI version (v1 < v2) also fails fast and is not cached.
            loaded_mods.append(
                SimpleNamespace(silu_and_mul_fused_block_quant_abi_version=lambda: 1)
            )
            with pytest.raises(RuntimeError, match="Rebuild tokenspeed_kernel") as exc:
                cuda_activation._load_silu_fuse_block_quant_module()
            assert str(so_path) in str(exc.value)
            assert "found ABI v1" in str(exc.value)

            # Current ABI version (v2) succeeds and is cached.
            v2_mod = SimpleNamespace(
                silu_and_mul_fused_block_quant_abi_version=lambda: (
                    cuda_activation._SILU_FUSE_BLOCK_QUANT_MIN_ABI_VERSION
                )
            )
            loaded_mods.append(v2_mod)
            assert cuda_activation._load_silu_fuse_block_quant_module() is v2_mod
            # Cached return does not reload even if loaded_mods changes.
            loaded_mods.append(SimpleNamespace())
            assert cuda_activation._load_silu_fuse_block_quant_module() is v2_mod

            # Future ABI version (v3 >= v2) is also accepted cleanly.
            cuda_activation._load_silu_fuse_block_quant_module.cache_clear()
            v3_mod = SimpleNamespace(
                silu_and_mul_fused_block_quant_abi_version=lambda: (
                    cuda_activation._SILU_FUSE_BLOCK_QUANT_MIN_ABI_VERSION + 1
                )
            )
            loaded_mods.append(v3_mod)
            assert cuda_activation._load_silu_fuse_block_quant_module() is v3_mod
    finally:
        cuda_activation._load_silu_fuse_block_quant_module.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_silu_fuse_block_quant_loaded_module_exposes_supported_abi_version() -> None:
    mod = cuda_activation._load_silu_fuse_block_quant_module()
    abi = mod.silu_and_mul_fused_block_quant_abi_version()
    assert isinstance(abi, int) and not isinstance(abi, bool)
    assert abi >= cuda_activation._SILU_FUSE_BLOCK_QUANT_MIN_ABI_VERSION
