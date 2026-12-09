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

"""Unit tests for Hopper DeepGEMM block_fp8_mm direct scale dispatch and TMA scales."""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.platform import (
    ArchVersion,
    Platform,
    PlatformInfo,
    current_platform,
)
from tokenspeed_kernel.thirdparty.cuda import trtllm_fp8_quant
from tokenspeed_kernel.thirdparty.deepgemm import block_fp8_mm


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True


def _make_platform(vendor: str, major: int, minor: int) -> PlatformInfo:
    return PlatformInfo(
        vendor=vendor,
        arch_version=ArchVersion(major, minor),
        device_name=f"Test-{vendor}-{major}.{minor}",
        device_count=1,
        total_memory=141 * 1024**3,
        memory_bandwidth=4800.0,
        sm_count=78,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=232448,
    )


class TestHopperDeepGEMMBlockFP8(unittest.TestCase):
    def test_hopper_fp32_scales_skip_redundant_python_transform_calls(self) -> None:
        fake_dg = types.ModuleType("deep_gemm")
        fake_dg.transform_sf_into_required_layout = mock.MagicMock(
            side_effect=AssertionError(
                "block_fp8_mm should not call transform_sf_into_required_layout in Python"
            )
        )
        fake_dg.fp8_gemm_nt = mock.MagicMock()
        fake_dg.set_pdl = mock.MagicMock()

        a = torch.zeros((16, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
        b = torch.zeros((128, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
        a_scale = torch.ones((16, 2), dtype=torch.float32)
        b_scale = torch.ones((1, 2), dtype=torch.float32)
        out = torch.empty((16, 128), dtype=torch.bfloat16)

        with mock.patch.dict(sys.modules, {"deep_gemm": fake_dg}):
            ret = block_fp8_mm(a, b, a_scale, b_scale, out, enable_pdl=True)

        self.assertIs(ret, out)
        fake_dg.transform_sf_into_required_layout.assert_not_called()
        fake_dg.set_pdl.assert_not_called()
        fake_dg.fp8_gemm_nt.assert_called_once()
        args, kwargs = fake_dg.fp8_gemm_nt.call_args
        self.assertIs(args[0][0], a)
        self.assertIs(args[0][1], a_scale)
        self.assertIs(args[1][0], b)
        self.assertIs(args[1][1], b_scale)
        self.assertIs(args[2], out)
        self.assertEqual(kwargs, {"recipe": (1, 128, 128), "disable_ue8m0_cast": True})

    def test_blackwell_packed_int32_scales_dispatch_unchanged(self) -> None:
        fake_dg = types.ModuleType("deep_gemm")
        fake_dg.transform_sf_into_required_layout = mock.MagicMock()
        fake_dg.fp8_gemm_nt = mock.MagicMock()
        fake_dg.set_pdl = mock.MagicMock()

        a = torch.zeros((16, 512), dtype=torch.uint8).view(torch.float8_e4m3fn)
        b = torch.zeros((128, 512), dtype=torch.uint8).view(torch.float8_e4m3fn)
        a_scale = torch.ones((16, 1), dtype=torch.int32)
        b_scale = torch.ones((128, 1), dtype=torch.int32)
        out = torch.empty((16, 128), dtype=torch.bfloat16)

        with mock.patch.dict(sys.modules, {"deep_gemm": fake_dg}):
            ret = block_fp8_mm(a, b, a_scale, b_scale, out, enable_pdl=True)

        self.assertIs(ret, out)
        fake_dg.transform_sf_into_required_layout.assert_not_called()
        fake_dg.set_pdl.assert_called_once_with(True)
        fake_dg.fp8_gemm_nt.assert_called_once_with(
            (a, a_scale),
            (b, b_scale),
            out,
            recipe_a=(1, 128),
            recipe_b=(1, 128),
        )

    def test_prepare_deepgemm_fp8_weight_noop_on_hopper(self) -> None:
        saved = Platform._instance
        try:
            if saved is not None or torch.cuda.is_available():
                from tokenspeed_kernel.ops.gemm.deepgemm import (
                    prepare_deepgemm_fp8_weight,
                )

                Platform.override(_make_platform("nvidia", 9, 0))
            else:
                Platform.override(_make_platform("nvidia", 9, 0))
                from tokenspeed_kernel.ops.gemm.deepgemm import (
                    prepare_deepgemm_fp8_weight,
                )

            w = torch.zeros((128, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
            s = torch.ones((1, 2), dtype=torch.float32)
            out_w, out_s = prepare_deepgemm_fp8_weight(w, s)
            self.assertIs(out_w, w)
            self.assertIs(out_s, s)
        finally:
            Platform._instance = saved

    def test_fp8_quantize_1x128_tma_aligned_strides_and_validation(self) -> None:
        calls: list[tuple[tuple[int, ...], tuple[int, ...], bool, int, int]] = []
        fake_mod = types.SimpleNamespace(
            fp8_quantize_1x128=lambda values, scales, x, use_ue8m0, gs, rs: calls.append(
                (tuple(values.shape), tuple(scales.shape), use_ue8m0, gs, rs)
            )
        )
        with self.assertRaisesRegex(ValueError, "tma_aligned requires mn_major=True"):
            trtllm_fp8_quant.fp8_quantize_1x128(
                torch.zeros((4, 128), dtype=torch.bfloat16).as_subclass(
                    _FakeCudaTensor
                ),
                False,
                mn_major=False,
                tma_aligned=True,
            )

        with mock.patch.object(
            trtllm_fp8_quant, "_load_trtllm_fp8_quant_module", return_value=fake_mod
        ):
            for m in (0, 1, 2, 3, 4, 5, 17, 24, 30, 48):
                for n in (128, 256, 2048):
                    x = torch.zeros((m, n), dtype=torch.bfloat16).as_subclass(
                        _FakeCudaTensor
                    )
                    m_padded = (m + 3) // 4 * 4
                    groups = n // 128

                    calls.clear()
                    vals_tma, scales_tma = trtllm_fp8_quant.fp8_quantize_1x128(
                        x, False, mn_major=True, tma_aligned=True
                    )
                    self.assertEqual(tuple(vals_tma.shape), (m, n))
                    self.assertEqual(tuple(scales_tma.shape), (m, groups))
                    self.assertEqual(
                        calls,
                        [((m_padded, n), (groups, m_padded), False, m_padded, 1)],
                    )
                    if m > 0:
                        self.assertEqual(scales_tma.stride(), (1, m_padded))
                        # Exact stride invariant checked by DeepGEMM's
                        # get_mn_major_tma_aligned_tensor (smxx_layout.hpp).
                        u = scales_tma.unsqueeze(0)
                        self.assertEqual(u.stride(1), 1)
                        self.assertEqual(u.stride(2), m_padded)

                    # Dense MN-major (default tma_aligned=False) stays contiguous in transpose.
                    calls.clear()
                    vals_mn, scales_mn = trtllm_fp8_quant.fp8_quantize_1x128(
                        x, False, mn_major=True
                    )
                    self.assertEqual(tuple(vals_mn.shape), (m, n))
                    self.assertEqual(tuple(scales_mn.shape), (m, groups))
                    self.assertTrue(scales_mn.t().is_contiguous())
                    self.assertEqual(
                        calls,
                        [((m_padded, n), (groups, m), False, m, 1)],
                    )

    def test_mm_activation_scale_layout_hopper_deepgemm_vs_fallback(self) -> None:
        saved = Platform._instance
        try:
            Platform.override(_make_platform("nvidia", 9, 0))
            from tokenspeed_kernel.ops.gemm import mm_activation_scale_layout
            from tokenspeed_kernel.ops.gemm import deepgemm as _dg_mod  # noqa: F401
            from tokenspeed_kernel.ops.gemm import triton as _tr_mod  # noqa: F401
            from tokenspeed_kernel.registry import KernelRegistry
            from tokenspeed_kernel.selection import select_kernel
            from tokenspeed_kernel.signature import ScaleFormat, format_signatures

            x = torch.zeros((24, 256), dtype=torch.bfloat16)
            b = torch.zeros((128, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
            sb = torch.ones((1, 2), dtype=torch.float32)

            self.assertEqual(
                mm_activation_scale_layout(
                    x, b, B_scales=sb, block_size=[128, 128], solution="deepgemm"
                ),
                "mn_major_tma",
            )
            # Auto / Triton selection on Hopper must remain K-major.
            self.assertEqual(
                mm_activation_scale_layout(
                    x, b, B_scales=sb, block_size=[128, 128], solution="triton"
                ),
                "k_major",
            )
            self.assertEqual(
                mm_activation_scale_layout(x, b, B_scales=sb, block_size=[128, 128]),
                "k_major",
            )

            # DeepGEMM Hopper registration must STILL accept K-major A_scales callers.
            spec = KernelRegistry.get().get_by_name("deepgemm_mm_fp8_blockscale")
            self.assertIsNotNone(spec)
            self.assertIn("mn_major_tma_scales", spec.features)
            self.assertNotIn("a_scales_layout", spec.traits)
            sig = next(
                iter(
                    format_signatures(
                        ("a", "b"),
                        "mxfp8",
                        {torch.float8_e4m3fn},
                        scale=ScaleFormat(
                            storage_dtype=torch.float32,
                            granularity="block",
                            block_shape=(128, 128),
                        ),
                    )
                )
            )
            picked = select_kernel(
                "gemm",
                "mm",
                sig,
                traits={
                    "m": 24,
                    "n": 128,
                    "k": 256,
                    "a_contiguous": True,
                    "b_contiguous": True,
                    "out_contiguous": True,
                    "out_dtype": torch.bfloat16,
                    "block_scale_layout": "canonical",
                    "b_scales_contiguous": True,
                    "a_scales_layout": "k_major",
                },
                solution="deepgemm",
            )
            self.assertEqual(picked.name, "deepgemm_mm_fp8_blockscale")

            # Blackwell packed DeepGEMM must NOT advertise mn_major_tma_scales.
            spec_packed = KernelRegistry.get().get_by_name(
                "deepgemm_mm_fp8_blockscale_packed"
            )
            self.assertIsNotNone(spec_packed)
            self.assertNotIn("mn_major_tma_scales", spec_packed.features)
        finally:
            Platform._instance = saved

    def test_trtllm_quantize_fp8_mn_major_tma_registered_and_isolated(self) -> None:
        saved = Platform._instance
        try:
            Platform.override(_make_platform("nvidia", 9, 0))
            from tokenspeed_kernel.ops.quantization import trtllm as _trtllm_quant
            from tokenspeed_kernel.registry import KernelRegistry
            from tokenspeed_kernel.selection import select_kernel
            from tokenspeed_kernel.signature import (
                dense_tensor_format,
                format_signature,
            )

            spec = KernelRegistry.get().get_by_name("trtllm_quantize_fp8_mn_major_tma")
            if spec is None and not _trtllm_quant._IS_NVIDIA:
                self.skipTest("trtllm quantization kernels only register on NVIDIA")
            self.assertIsNotNone(spec)
            self.assertIn("mn_major_tma_scales", spec.features)
            self.assertEqual(spec.traits["scale_layout"], frozenset({"mn_major_tma"}))

            sig = format_signature(x=dense_tensor_format(torch.bfloat16))
            traits = {
                "granularity": "token_group_128",
                "scale_encoding": "float32",
            }
            # Default trtllm solution selection stays on contiguous trtllm_quantize_fp8_with_scale.
            default_picked = select_kernel(
                "quantization", "fp8_with_scale", sig, traits=traits, solution="trtllm"
            )
            self.assertEqual(default_picked.name, "trtllm_quantize_fp8_with_scale")

            # Explicit override selects TMA-aligned MN-major kernel.
            tma_picked = select_kernel(
                "quantization",
                "fp8_with_scale",
                sig,
                traits=traits,
                override="trtllm_quantize_fp8_mn_major_tma",
            )
            self.assertEqual(tma_picked.name, "trtllm_quantize_fp8_mn_major_tma")

            # Existing dense MN-major override stays untouched.
            mn_picked = select_kernel(
                "quantization",
                "fp8_with_scale",
                sig,
                traits=traits,
                override="trtllm_quantize_fp8_mn_major",
            )
            self.assertEqual(mn_picked.name, "trtllm_quantize_fp8_mn_major")
        finally:
            Platform._instance = saved

    def test_trtllm_quantize_fp8_normalizes_noncontiguous_inputs(self) -> None:
        saved = Platform._instance
        try:
            Platform.override(_make_platform("nvidia", 9, 0))
            from tokenspeed_kernel.ops.quantization import quantize_fp8
            from tokenspeed_kernel.ops.quantization import trtllm as trtllm_quant

            if not trtllm_quant._IS_NVIDIA:
                self.skipTest("trtllm quantization kernels only register on NVIDIA")

            x_2d_nc = torch.arange(24 * 512, dtype=torch.bfloat16).reshape(24, 512)[
                :, :256
            ]
            self.assertFalse(x_2d_nc.is_contiguous())
            base_shifted = torch.arange(24 * 256 + 1, dtype=torch.bfloat16)
            x_2b_shifted = base_shifted[1:].view(24, 256)
            self.assertTrue(x_2b_shifted.is_contiguous())
            self.assertEqual(x_2b_shifted.data_ptr() % 4, 2)
            x_3d_nc = (
                torch.arange(4 * 6 * 256, dtype=torch.bfloat16)
                .reshape(4, 6, 256)
                .transpose(0, 1)
            )
            self.assertFalse(x_3d_nc.is_contiguous())

            seen_group: list[torch.Tensor] = []

            def fake_1x128(x, use_ue8m0, *, mn_major=False, tma_aligned=False):
                self.assertTrue(x.is_contiguous())
                self.assertEqual(x.data_ptr() % 4, 0)
                seen_group.append(x)
                m, n = x.shape
                return (
                    torch.zeros((m, n), dtype=torch.uint8).view(torch.float8_e4m3fn),
                    torch.ones((m, n // 128), dtype=torch.float32),
                )

            seen_tok: list[torch.Tensor] = []

            def fake_per_tok(x):
                self.assertTrue(x.is_contiguous())
                seen_tok.append(x)
                return (
                    torch.zeros(x.shape, dtype=torch.uint8).view(torch.float8_e4m3fn),
                    torch.ones((*x.shape[:-1], 1), dtype=x.dtype),
                )

            with (
                mock.patch.object(
                    trtllm_quant, "fp8_quantize_1x128", side_effect=fake_1x128
                ),
                mock.patch.object(
                    trtllm_quant, "quantize_e4m3_activation", side_effect=fake_per_tok
                ),
            ):
                for inp in (x_2d_nc, x_2b_shifted):
                    seen_group.clear()
                    for kw in (
                        {"solution": "trtllm"},
                        {"override": "trtllm_quantize_fp8_mn_major"},
                        {"override": "trtllm_quantize_fp8_mn_major_tma"},
                    ):
                        quantize_fp8(
                            inp,
                            granularity="token_group",
                            group_size=128,
                            scale_encoding="float32",
                            enable_pdl=False,
                            **kw,
                        )
                    self.assertEqual(len(seen_group), 3)
                    for seen in seen_group:
                        self.assertTrue(torch.equal(seen, inp))

                # Direct per-token TRT-LLM quant also normalizes non-contiguous 3D input.
                q_tok, s_tok = quantize_fp8(
                    x_3d_nc,
                    granularity="token",
                    scale_encoding="float32",
                    enable_pdl=False,
                    solution="trtllm",
                )
                self.assertEqual(len(seen_tok), 1)
                self.assertTrue(torch.equal(seen_tok[0], x_3d_nc))
                self.assertEqual(tuple(q_tok.shape), tuple(x_3d_nc.shape))
                self.assertEqual(tuple(s_tok.shape), (6, 4, 1))
        finally:
            Platform._instance = saved

    def test_trtllm_quantize_fp8_mn_major_tma_requires_sm89(self) -> None:
        saved = Platform._instance
        try:
            Platform.override(_make_platform("nvidia", 9, 0))
            from tokenspeed_kernel.ops.quantization import trtllm as trtllm_quant
            from tokenspeed_kernel.registry import KernelRegistry

            if not trtllm_quant._IS_NVIDIA:
                self.skipTest("trtllm quantization kernels require NVIDIA platform")
            spec = KernelRegistry.get().get_by_name("trtllm_quantize_fp8_mn_major_tma")
            self.assertIsNotNone(spec)
            self.assertEqual(spec.capability.min_arch_version, ArchVersion(8, 9))
            self.assertFalse(
                spec.capability.satisfied_by(_make_platform("nvidia", 8, 0))
            )
            self.assertTrue(
                spec.capability.satisfied_by(_make_platform("nvidia", 8, 9))
            )
            self.assertTrue(
                spec.capability.satisfied_by(_make_platform("nvidia", 9, 0))
            )
            self.assertTrue(
                spec.capability.satisfied_by(_make_platform("nvidia", 10, 0))
            )
        finally:
            Platform._instance = saved

    def test_online_quantize_mxfp8_uses_tma_scales_for_hopper_deepgemm(self) -> None:
        saved = Platform._instance
        try:
            Platform.override(_make_platform("nvidia", 9, 0))
            import tokenspeed_kernel.ops.gemm as gemm_mod

            fake_q = torch.zeros((24, 256), dtype=torch.uint8).view(torch.float8_e4m3fn)
            fake_s = torch.ones((2, 24), dtype=torch.float32).t()
            x_bf16 = torch.randn((24, 256), dtype=torch.bfloat16)
            x_fp16 = torch.randn((24, 256), dtype=torch.float16)

            with (
                mock.patch.object(
                    gemm_mod,
                    "_reads_mn_major_tma_scales",
                    side_effect=lambda name: name == "deepgemm_mm_fp8_blockscale",
                ),
                mock.patch.object(
                    gemm_mod, "quantize_fp8", return_value=(fake_q, fake_s)
                ) as q_mock,
            ):
                gemm_mod._online_quantize_mxfp8(
                    x_bf16,
                    [128, 128],
                    "float32",
                    enable_pdl=True,
                    kernel_name="deepgemm_mm_fp8_blockscale",
                )
                q_mock.assert_called_once_with(
                    x_bf16,
                    granularity="token_group",
                    group_size=128,
                    scale_encoding="float32",
                    enable_pdl=False,
                    override="trtllm_quantize_fp8_mn_major_tma",
                )

                # FP16 inputs and non-TMA kernels keep the portable Triton quantizer.
                q_mock.reset_mock()
                gemm_mod._online_quantize_mxfp8(
                    x_fp16,
                    [128, 128],
                    "float32",
                    enable_pdl=True,
                    kernel_name="deepgemm_mm_fp8_blockscale",
                )
                q_mock.assert_called_once_with(
                    x_fp16,
                    granularity="token_group",
                    group_size=128,
                    scale_encoding="float32",
                    enable_pdl=True,
                    solution="triton",
                )

                q_mock.reset_mock()
                gemm_mod._online_quantize_mxfp8(
                    x_bf16,
                    [128, 128],
                    "float32",
                    enable_pdl=True,
                    kernel_name="triton_mm_fp8_blockscale",
                )
                q_mock.assert_called_once_with(
                    x_bf16,
                    granularity="token_group",
                    group_size=128,
                    scale_encoding="float32",
                    enable_pdl=True,
                    solution="triton",
                )
        finally:
            Platform._instance = saved

    def test_hopper_gpu_tma_scales_bitwise_exact_and_zero_transpose_fp32(self) -> None:
        if not (
            torch.cuda.is_available()
            and has_optional_package("deep_gemm")
            and current_platform().is_nvidia
            and current_platform().is_hopper
        ):
            self.skipTest(
                "SM90 Hopper GPU with deep_gemm required for live DeepGEMM TMA scale check"
            )

        from tokenspeed_kernel.ops.gemm import mm, mm_activation_scale_layout
        from tokenspeed_kernel.ops.quantization import quantize_fp8

        torch.manual_seed(2026)
        n, k = 1024, 2048
        b = (torch.randn(n, k, device="cuda") * 0.02).to(torch.float8_e4m3fn)
        sb = (
            torch.rand(n // 128, k // 128, device="cuda", dtype=torch.float32) * 0.02
            + 1e-3
        )

        for m in (1, 2, 3, 4, 5, 17, 24, 30, 48, 257):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            self.assertEqual(
                mm_activation_scale_layout(
                    x, b, B_scales=sb, block_size=[128, 128], solution="deepgemm"
                ),
                "mn_major_tma",
            )
            a_k, sa_k = quantize_fp8(
                x, granularity="token_group", group_size=128, scale_encoding="float32"
            )
            a_tma, sa_tma = quantize_fp8(
                x,
                granularity="token_group",
                group_size=128,
                scale_encoding="float32",
                override="trtllm_quantize_fp8_mn_major_tma",
            )
            m_padded = (m + 3) // 4 * 4
            self.assertEqual(sa_tma.stride(), (1, m_padded))
            self.assertTrue(torch.equal(a_tma.view(torch.uint8), a_k.view(torch.uint8)))
            self.assertTrue(torch.equal(sa_tma, sa_k))

            out_k = mm(
                a_k,
                b,
                A_scales=sa_k,
                B_scales=sb,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution="deepgemm",
            )
            out_tma = mm(
                a_tma,
                b,
                A_scales=sa_tma,
                B_scales=sb,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution="deepgemm",
            )
            self.assertTrue(torch.equal(out_tma, out_k))

            # Online BF16 mm(solution="deepgemm") matches prequantized TMA output bit-for-bit.
            out_online = mm(
                x,
                b,
                B_scales=sb,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution="deepgemm",
            )
            self.assertTrue(torch.equal(out_online, out_tma))

        # Verify zero DeepGEMM transpose_fp32 kernel launches on TMA-aligned scales.
        x_prof = torch.randn(24, k, device="cuda", dtype=torch.bfloat16)
        a_tma, sa_tma = quantize_fp8(
            x_prof,
            granularity="token_group",
            group_size=128,
            scale_encoding="float32",
            override="trtllm_quantize_fp8_mn_major_tma",
        )
        # Warmup once before profiling.
        mm(
            a_tma,
            b,
            A_scales=sa_tma,
            B_scales=sb,
            out_dtype=torch.bfloat16,
            quant="mxfp8",
            block_size=[128, 128],
            solution="deepgemm",
        )
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            mm(
                a_tma,
                b,
                A_scales=sa_tma,
                B_scales=sb,
                out_dtype=torch.bfloat16,
                quant="mxfp8",
                block_size=[128, 128],
                solution="deepgemm",
            )
            torch.cuda.synchronize()
        transpose_events = [
            e.key for e in prof.key_averages() if "transpose_fp32" in e.key
        ]
        self.assertEqual(
            transpose_events,
            [],
            f"Unexpected transpose_fp32 launches with TMA-aligned scales: {transpose_events}",
        )


if __name__ == "__main__":
    unittest.main()
