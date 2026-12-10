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

"""Unit tests for explicit SM90 FlashInfer CUTLASS FP8 MoE backend."""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from tokenspeed_kernel.platform import ArchVersion, Platform, PlatformInfo
from tokenspeed_kernel.registry import KernelRegistry, Priority
from tokenspeed_kernel.selection import NoKernelFoundError, select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature


def _is_live_sm90() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        if torch.cuda.get_device_capability() != (9, 0):
            return False
        import flashinfer  # noqa: F401
    except Exception:
        return False
    return getattr(flashinfer, "__version__", None) == "0.7.6"


def _make_platform(
    vendor: str, major: int, minor: int, device_name: str = "TestGPU"
) -> PlatformInfo:
    return PlatformInfo(
        vendor=vendor,
        arch_version=ArchVersion(major, minor),
        device_name=device_name,
        device_count=1,
        total_memory=141 * 1024**3,
        memory_bandwidth=4800.0,
        sm_count=78,
        max_threads_per_sm=2048,
        max_shared_memory_per_sm=232448,
    )


def _install_flashinfer_stubs() -> tuple[object, set[str]]:
    """Install a meta-path stub for flashinfer.* on CPU-only hosts."""
    import importlib.abc
    import importlib.machinery

    class _StubModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            if name == "ActivationType":
                return SimpleNamespace(
                    Swiglu="Swiglu",
                    SwigluBias="SwigluBias",
                    Relu2="Relu2",
                    Silu="Silu",
                    Geglu="Geglu",
                )
            if name == "is_cute_dsl_available":
                return lambda: False
            if name == "device_support_pdl":
                return lambda *a, **kw: False
            if "quantize" in name or "scale" in name or "shuffle" in name:

                def _pdl_stub(*args, enable_pdl: bool = False, **kwargs):
                    return mock.MagicMock()

                return _pdl_stub
            return mock.MagicMock(name=f"{self.__name__}.{name}")

    class _FlashInferStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "flashinfer" or fullname.startswith("flashinfer."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            mod = _StubModule(spec.name)
            mod.__path__ = []
            return mod

        def exec_module(self, module):
            pass

    pre_existing = set(sys.modules)
    finder = _FlashInferStubFinder()
    sys.meta_path.insert(0, finder)
    return finder, pre_existing


def _make_mock_weights(
    *,
    num_local_experts: int = 32,
    hidden_size: int = 128,
    inter_size: int = 128,
    ep_size: int = 8,
    ep_rank: int = 0,
    tp_size: int = 1,
    tp_rank: int = 0,
    top_k: int = 8,
) -> torch.nn.Module:
    w = torch.nn.Module()
    w.w13_weight = torch.nn.Parameter(
        torch.zeros(
            (num_local_experts, 2 * inter_size, hidden_size), dtype=torch.uint8
        ).view(torch.float8_e4m3fn),
        requires_grad=False,
    )
    w.w2_weight = torch.nn.Parameter(
        torch.zeros(
            (num_local_experts, hidden_size, inter_size), dtype=torch.uint8
        ).view(torch.float8_e4m3fn),
        requires_grad=False,
    )
    w.w13_weight_scale_inv = torch.nn.Parameter(
        torch.ones(
            (num_local_experts, 2 * inter_size // 128, hidden_size // 128),
            dtype=torch.float32,
        ),
        requires_grad=False,
    )
    w.w2_weight_scale_inv = torch.nn.Parameter(
        torch.ones(
            (num_local_experts, hidden_size // 128, inter_size // 128),
            dtype=torch.float32,
        ),
        requires_grad=False,
    )
    w.ep_size = ep_size
    w.ep_rank = ep_rank
    w.tp_size = tp_size
    w.tp_rank = tp_rank
    w.top_k = top_k
    return w


class TestFlashInferCutlassSM90MoE(unittest.TestCase):
    _stub_finder: object | None = None
    _pre_existing_modules: set[str] | None = None
    _saved_platform: PlatformInfo | None = None
    _saved_registry: KernelRegistry | None = None
    _replaced_registry: bool = False
    _fi_moe = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._saved_platform = Platform._instance
        cls._saved_registry = KernelRegistry._instance
        cls._replaced_registry = False
        if "tokenspeed_kernel.ops.moe.flashinfer" in sys.modules:
            cls._fi_moe = sys.modules["tokenspeed_kernel.ops.moe.flashinfer"]
            return
        try:
            import flashinfer as _  # noqa: F401
        except Exception:
            cls._stub_finder, cls._pre_existing_modules = _install_flashinfer_stubs()
        if Platform._instance is None and not torch.cuda.is_available():
            Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
            if cls._stub_finder is not None:
                KernelRegistry._instance = KernelRegistry()
                cls._replaced_registry = True
        import tokenspeed_kernel.ops.moe.flashinfer as fi_moe

        cls._fi_moe = fi_moe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._stub_finder is not None:
            if cls._stub_finder in sys.meta_path:
                sys.meta_path.remove(cls._stub_finder)
            assert cls._pre_existing_modules is not None
            for mod_name in list(sys.modules):
                if mod_name not in cls._pre_existing_modules:
                    sys.modules.pop(mod_name, None)
        Platform._instance = cls._saved_platform
        if cls._replaced_registry:
            KernelRegistry._instance = cls._saved_registry

    def setUp(self) -> None:
        self._orig_platform = Platform._instance
        self._orig_cache = self._fi_moe._sm90_fp8_moe_callable
        self._fi_moe._sm90_fp8_moe_callable = self._fi_moe._SM90_FP8_MOE_UNSET
        self._orig_warmed = set(self._fi_moe._sm90_fp8_moe_warmed_buckets)
        self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()

    def tearDown(self) -> None:
        Platform._instance = self._orig_platform
        self._fi_moe._sm90_fp8_moe_callable = self._orig_cache
        self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()
        self._fi_moe._sm90_fp8_moe_warmed_buckets.update(self._orig_warmed)

    def test_expected_m_decode_and_prefill_regimes(self) -> None:
        fn = self._fi_moe._sm90_fp8_moe_expected_m
        # 32 local experts x 8 EP = 256 global experts, top_k=8.
        # Decode batches with raw expected_m=1..12 snap to bucket 16
        # (SwapAB block_n=16 cubin, strictly < 32 and < 64).
        decode_cases = [6, 12, 24, 48, 96, 144, 192, 240, 288, 384, 512]
        for num_tokens in decode_cases:
            got = fn(num_tokens=num_tokens, top_k=8, num_local_experts=32, ep_size=8)
            self.assertIs(type(got), int)
            self.assertEqual(got, 16)
            self.assertLess(got, 32)
            # EP=1 with all 256 local experts must match EP=8 with 32 local experts.
            self.assertEqual(
                fn(num_tokens=num_tokens, top_k=8, num_local_experts=256, ep_size=1),
                16,
            )

        # Intermediate SwapAB buckets preserve <32 (H100 / fused SwiGLU), ==32
        # (H20 8-stage bn=32), and <64 (H20 SwapAB).
        self.assertEqual(
            fn(num_tokens=600, top_k=8, num_local_experts=32, ep_size=8), 31
        )
        self.assertEqual(
            fn(num_tokens=992, top_k=8, num_local_experts=32, ep_size=8), 31
        )
        self.assertEqual(
            fn(num_tokens=1024, top_k=8, num_local_experts=32, ep_size=8), 32
        )
        self.assertEqual(
            fn(num_tokens=1056, top_k=8, num_local_experts=32, ep_size=8), 48
        )
        self.assertEqual(
            fn(num_tokens=1536, top_k=8, num_local_experts=32, ep_size=8), 48
        )
        self.assertEqual(
            fn(num_tokens=1600, top_k=8, num_local_experts=32, ep_size=8), 63
        )
        self.assertEqual(
            fn(num_tokens=2016, top_k=8, num_local_experts=32, ep_size=8), 63
        )
        # Non-SwapAB bm=64 boundary (raw_m == 64) and bm=128 (128..1024).
        self.assertEqual(
            fn(num_tokens=2048, top_k=8, num_local_experts=32, ep_size=8), 64
        )
        self.assertEqual(
            fn(num_tokens=3840, top_k=8, num_local_experts=32, ep_size=8), 128
        )
        self.assertEqual(
            fn(num_tokens=8192, top_k=8, num_local_experts=32, ep_size=8), 256
        )
        self.assertEqual(
            fn(num_tokens=16384, top_k=8, num_local_experts=32, ep_size=8), 512
        )
        for large_tokens in (32768, 1 << 40):
            self.assertEqual(
                fn(
                    num_tokens=large_tokens,
                    top_k=8,
                    num_local_experts=32,
                    ep_size=8,
                ),
                1024,
            )
        # Redundant experts (36 local x 8 = 288 physical) & floor at bucket 16.
        self.assertEqual(
            fn(num_tokens=192, top_k=8, num_local_experts=36, ep_size=8), 16
        )
        self.assertEqual(fn(num_tokens=1, top_k=0, num_local_experts=32, ep_size=8), 16)
        # Total distinct outputs across wide token range equals bucket set.
        observed = {
            fn(num_tokens=m, top_k=8, num_local_experts=32, ep_size=8)
            for m in (*range(1, 4097), 8192, 16384, 32768)
        }
        self.assertEqual(observed, set(self._fi_moe._SM90_FP8_MOE_EXPECTED_M_BUCKETS))

    def test_registry_separates_upstream_and_explicit_sm90_solutions(self) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )
        Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
        registry = KernelRegistry.get()
        registry.clear_cache()

        upstream_spec = registry.get_by_name("flashinfer_cutlass_fp8_moe_apply")
        sm90_spec = registry.get_by_name("flashinfer_cutlass_sm90_fp8_moe_apply")
        self.assertIsNotNone(upstream_spec)
        self.assertIsNotNone(sm90_spec)
        self.assertEqual(upstream_spec.solution, "flashinfer_cutlass")
        self.assertEqual(upstream_spec.priority, Priority.PERFORMANT)
        self.assertIs(
            upstream_spec.weight_preprocessor,
            self._fi_moe.flashinfer_cutlass_fp8_moe_weights,
        )
        self.assertIsNone(
            getattr(
                self._fi_moe.flashinfer_cutlass_fp8_moe_apply,
                "_tokenspeed_warmup",
                None,
            )
        )

        self.assertEqual(sm90_spec.solution, "flashinfer_cutlass_sm90")
        self.assertEqual(sm90_spec.priority, Priority.REFERENCE)
        self.assertIs(
            sm90_spec.weight_preprocessor,
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_weights,
        )
        self.assertIsNotNone(
            getattr(
                self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply,
                "_tokenspeed_warmup",
                None,
            )
        )

        traits = {
            "weight_dtype": "fp8",
            "activation": "silu",
            "routing_mode": "precomputed_topk",
            "supports_deferred_finalize": False,
            "supports_ep": True,
            "supports_all_to_all_ep": False,
            "ispp_alignment": 1,
            "internal_activation_dtype": "input",
            "fp8_scale_block_shape": (128, 128),
            "supports_bias": False,
        }
        bf16_sig = format_signature(x=dense_tensor_format(torch.bfloat16))
        fp16_sig = format_signature(x=dense_tensor_format(torch.float16))

        # Auto selection and solution="flashinfer_cutlass" stay on upstream.
        self.assertEqual(
            select_kernel("moe", "apply", bf16_sig, traits=traits).name,
            "flashinfer_cutlass_fp8_moe_apply",
        )
        self.assertEqual(
            select_kernel(
                "moe", "apply", bf16_sig, traits=traits, solution="flashinfer_cutlass"
            ).name,
            "flashinfer_cutlass_fp8_moe_apply",
        )
        # Explicit solution="flashinfer_cutlass_sm90" selects the SM90 kernel for BF16 only.
        self.assertEqual(
            select_kernel(
                "moe",
                "apply",
                bf16_sig,
                traits=traits,
                solution="flashinfer_cutlass_sm90",
            ).name,
            "flashinfer_cutlass_sm90_fp8_moe_apply",
        )
        with self.assertRaises(NoKernelFoundError):
            select_kernel(
                "moe",
                "apply",
                fp16_sig,
                traits=traits,
                solution="flashinfer_cutlass_sm90",
            )
        # Non-SM90 platforms never admit flashinfer_cutlass_sm90.
        for plat in (
            _make_platform("nvidia", 10, 0, "NVIDIA B200"),
            _make_platform("nvidia", 8, 9, "NVIDIA L20"),
            _make_platform("nvidia", 8, 0, "NVIDIA A100"),
            _make_platform("amd", 9, 5, "AMD MI350X"),
        ):
            self.assertFalse(sm90_spec.capability.satisfied_by(plat))

    def test_get_sm90_fp8_moe_dispatches_and_caches_on_sm90(self) -> None:
        Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
        sentinel = mock.MagicMock(name="sm90_opt_moe")
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(self._fi_moe, "prepare_cuda_toolkit_env") as prep_env,
            mock.patch(
                "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe", return_value=sentinel
            ) as prep_moe,
        ):
            os.environ.pop("TRTLLM_DG_ENABLED", None)
            first = self._fi_moe._get_sm90_fp8_moe()
            second = self._fi_moe._get_sm90_fp8_moe()
            self.assertIs(first, sentinel)
            self.assertIs(second, sentinel)
            prep_env.assert_called_once()
            prep_moe.assert_called_once_with(mode="optimized")
            # Once cached, graph capture still returns the cached callable.
            with mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ):
                self.assertIs(self._fi_moe._get_sm90_fp8_moe(), sentinel)

    def test_get_sm90_fp8_moe_raises_explicitly_on_non_sm90_platforms(self) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import (
            SM90MoEUnavailableError,
        )

        for plat, cap in (
            (_make_platform("nvidia", 10, 0, "B200"), (10, 0)),
            (_make_platform("nvidia", 8, 0, "A100"), (8, 0)),
            (_make_platform("amd", 9, 5, "MI350"), (9, 0)),
        ):
            self._fi_moe._sm90_fp8_moe_callable = self._fi_moe._SM90_FP8_MOE_UNSET
            Platform.override(plat)
            with (
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=cap
                ),
                mock.patch(
                    "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe"
                ) as prep_moe,
            ):
                with self.assertRaises(SM90MoEUnavailableError):
                    self._fi_moe._get_sm90_fp8_moe()
                prep_moe.assert_not_called()

    def test_get_sm90_fp8_moe_fails_explicitly_on_unavailable_or_build_error(
        self,
    ) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import (
            SM90MoEUnavailableError,
        )

        Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
        # Deterministic incompatibilities raise SM90MoEUnavailableError without silent fallback.
        for exc in (
            SM90MoEUnavailableError("FlashInfer 0.8.0 unsupported"),
            ImportError("no flashinfer"),
            ValueError("not hopper"),
        ):
            self._fi_moe._sm90_fp8_moe_callable = self._fi_moe._SM90_FP8_MOE_UNSET
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ),
                mock.patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                mock.patch.object(self._fi_moe, "prepare_cuda_toolkit_env"),
                mock.patch(
                    "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe", side_effect=exc
                ) as prep_moe,
            ):
                os.environ.pop("TRTLLM_DG_ENABLED", None)
                with self.assertRaises(SM90MoEUnavailableError):
                    self._fi_moe._get_sm90_fp8_moe()
                prep_moe.assert_called_once()

        # Build failures propagate directly rather than falling back silently.
        for exc in (
            RuntimeError("ninja build failed"),
            OSError("nvcc temporary error"),
            subprocess.CalledProcessError(1, "nvcc"),
        ):
            self._fi_moe._sm90_fp8_moe_callable = self._fi_moe._SM90_FP8_MOE_UNSET
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(9, 0)
                ),
                mock.patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                ),
                mock.patch.object(self._fi_moe, "prepare_cuda_toolkit_env"),
                mock.patch(
                    "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe",
                    side_effect=exc,
                ),
            ):
                os.environ.pop("TRTLLM_DG_ENABLED", None)
                with self.assertRaises(type(exc)):
                    self._fi_moe._get_sm90_fp8_moe()

    def test_missing_nvcc_and_unwritable_cache_raise_unavailable_error(self) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer import sm90_moe

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_flashinfer = types.ModuleType("flashinfer")
            fake_flashinfer.__version__ = "0.7.6"
            fake_flashinfer.__file__ = str(root / "flashinfer/__init__.py")
            fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
            fake_core = types.ModuleType("flashinfer.fused_moe.core")
            fake_jit = types.ModuleType("flashinfer.jit")
            fake_env = types.ModuleType("flashinfer.jit.env")
            fake_env.FLASHINFER_CSRC_DIR = root / "csrc"
            fake_env.FLASHINFER_GEN_SRC_DIR = root / "gen_src"
            fake_cpp_ext = types.ModuleType("flashinfer.jit.cpp_ext")
            fake_cpp_ext.is_cuda_version_at_least = lambda v: True
            fake_flashinfer.fused_moe = fake_fused_moe
            fake_fused_moe.core = fake_core
            fake_flashinfer.jit = fake_jit
            fake_jit.env = fake_env
            fake_jit.cpp_ext = fake_cpp_ext

            sm90_moe._private_entrypoint.cache_clear()
            try:
                with (
                    mock.patch.dict(
                        sys.modules,
                        {
                            "flashinfer": fake_flashinfer,
                            "flashinfer.fused_moe": fake_fused_moe,
                            "flashinfer.fused_moe.core": fake_core,
                            "flashinfer.jit": fake_jit,
                            "flashinfer.jit.env": fake_env,
                            "flashinfer.jit.cpp_ext": fake_cpp_ext,
                        },
                    ),
                    mock.patch.dict(os.environ, {}, clear=False),
                    mock.patch.object(sm90_moe, "_nvcc_available", return_value=False),
                ):
                    os.environ.pop("FLASHINFER_DISABLE_JIT", None)
                    with self.assertRaises(sm90_moe.SM90MoEUnavailableError):
                        sm90_moe._private_entrypoint(True, -1, -1)
            finally:
                sm90_moe._private_entrypoint.cache_clear()

            # Read-only / permission errors on cache creation become SM90MoEUnavailableError.
            for err in (
                PermissionError(errno.EACCES, "Permission denied"),
                OSError(errno.EROFS, "Read-only file system"),
            ):
                with mock.patch.object(Path, "mkdir", side_effect=err):
                    with self.assertRaises(sm90_moe.SM90MoEUnavailableError):
                        sm90_moe._cutlass_instantiations_lock(root / "ro_cache")

    def test_private_entrypoint_acquires_cutlass_lock_before_codegen_and_build(
        self,
    ) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer import sm90_moe

        events: list[str] = []
        lock_paths: list[Path] = []

        class _RecordingLock:
            def __init__(self, path: Path) -> None:
                self._path = path

            def __enter__(self):
                lock_paths.append(self._path)
                events.append("lock_enter")
                return self

            def __exit__(self, *args):
                events.append("lock_exit")
                return False

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gen_src = root / "gen_src"
            csrc = root / "csrc"
            src_dir = root / "patched"
            core_path = src_dir / "flashinfer/fused_moe/core.py"
            core_path.parent.mkdir(parents=True, exist_ok=True)
            core_path.write_text(
                "def _validate_cutlass_moe_expected_m(x): return x\n"
                "def get_cutlass_fused_moe_module(backend, use_fast_build=False, "
                "enable_sm90_moe_optimizations=False):\n"
                '    _ = (()) + (("sm90_grouped_optimized",) if enable_sm90_moe_optimizations else ())\n'
                "    spec = gen_cutlass_fused_moe_sm90_module("
                "use_fast_build, enable_sm90_moe_optimizations=enable_sm90_moe_optimizations)\n"
                "    return spec.build_and_load()\n"
                "def cutlass_fused_moe(*, enable_sm90_moe_optimizations=False, **kwargs):\n"
                "    if enable_sm90_moe_optimizations:\n"
                "        return get_cutlass_fused_moe_module('90', enable_sm90_moe_optimizations=True)\n"
                "    return get_cutlass_fused_moe_module('90')\n"
            )

            class _FakeSpec:
                def build_and_load(self):
                    events.append("build_and_load")
                    return "built_module"

            def fake_private_spec(*args, **kwargs):
                events.append("codegen")
                return _FakeSpec()

            fake_flashinfer = types.ModuleType("flashinfer")
            fake_flashinfer.__version__ = "0.7.6"
            fake_flashinfer.__file__ = str(root / "flashinfer/__init__.py")
            fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
            fake_core = types.ModuleType("flashinfer.fused_moe.core")
            fake_core.register_custom_op = lambda *a, **kw: None
            fake_core.register_fake_op = lambda *a, **kw: None
            fake_jit = types.ModuleType("flashinfer.jit")
            fake_env = types.ModuleType("flashinfer.jit.env")
            fake_env.FLASHINFER_CSRC_DIR = csrc
            fake_env.FLASHINFER_GEN_SRC_DIR = gen_src
            fake_cpp_ext = types.ModuleType("flashinfer.jit.cpp_ext")
            fake_cpp_ext.is_cuda_version_at_least = lambda v: True
            fake_flashinfer.fused_moe = fake_fused_moe
            fake_fused_moe.core = fake_core
            fake_flashinfer.jit = fake_jit
            fake_jit.env = fake_env
            fake_jit.cpp_ext = fake_cpp_ext

            sm90_moe._private_entrypoint.cache_clear()
            try:
                with (
                    mock.patch.dict(
                        sys.modules,
                        {
                            "flashinfer": fake_flashinfer,
                            "flashinfer.fused_moe": fake_fused_moe,
                            "flashinfer.fused_moe.core": fake_core,
                            "flashinfer.jit": fake_jit,
                            "flashinfer.jit.env": fake_env,
                            "flashinfer.jit.cpp_ext": fake_cpp_ext,
                        },
                    ),
                    mock.patch.dict(os.environ, {}, clear=False),
                    mock.patch.object(sm90_moe, "_nvcc_available", return_value=True),
                    mock.patch.object(
                        sm90_moe,
                        "_source_tree",
                        return_value=(src_dir, "tokenspeed_sm90_moe_test"),
                    ),
                    mock.patch.object(
                        sm90_moe, "_private_spec", side_effect=fake_private_spec
                    ),
                    mock.patch.object(
                        sm90_moe,
                        "_cutlass_instantiations_lock",
                        side_effect=lambda d: _RecordingLock(
                            d / "cutlass_instantiations_90.lock"
                        ),
                    ),
                ):
                    os.environ.pop("FLASHINFER_DISABLE_JIT", None)
                    entry = sm90_moe._private_entrypoint(True, -1, -1)
                    self.assertEqual(
                        events, ["lock_enter", "codegen", "build_and_load", "lock_exit"]
                    )
                    self.assertEqual(
                        lock_paths, [gen_src / "cutlass_instantiations_90.lock"]
                    )
                    # Subsequent runtime call hits in-memory cache without re-locking.
                    self.assertEqual(
                        entry(enable_sm90_moe_optimizations=True), "built_module"
                    )
                    self.assertEqual(len(events), 4)

                    # mode='expected_m' (optimized=False) calls get_cutlass_fused_moe_module('90')
                    # without kwargs; normalized cache key must also hit without re-locking.
                    events.clear()
                    entry_exp = sm90_moe._private_entrypoint(False, -1, -1)
                    self.assertEqual(
                        events, ["lock_enter", "codegen", "build_and_load", "lock_exit"]
                    )
                    self.assertEqual(
                        entry_exp(enable_sm90_moe_optimizations=False), "built_module"
                    )
                    self.assertEqual(len(events), 4)
            finally:
                sm90_moe._private_entrypoint.cache_clear()

    def test_get_sm90_fp8_moe_respects_trtllm_dg_disabled_and_capture_guard(
        self,
    ) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import (
            SM90MoEUnavailableError,
        )

        Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
        sentinel = mock.MagicMock(name="sm90_opt_moe")
        for falsy_val in ("0", "false", "False", "no", "OFF", " 0 "):
            with (
                mock.patch.dict(os.environ, {"TRTLLM_DG_ENABLED": falsy_val}),
                mock.patch(
                    "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe",
                    return_value=sentinel,
                ) as prep_moe,
            ):
                with self.assertRaises(SM90MoEUnavailableError):
                    self._fi_moe._get_sm90_fp8_moe()
                prep_moe.assert_not_called()
                # Must not poison cache when TRTLLM_DG_ENABLED is later enabled.
                self.assertIs(
                    self._fi_moe._sm90_fp8_moe_callable,
                    self._fi_moe._SM90_FP8_MOE_UNSET,
                )

        # Cold miss during CUDA graph capture raises without poisoning cache.
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
            mock.patch(
                "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe", return_value=sentinel
            ) as prep_moe,
        ):
            os.environ.pop("TRTLLM_DG_ENABLED", None)
            with self.assertRaises(SM90MoEUnavailableError):
                self._fi_moe._get_sm90_fp8_moe()
            prep_moe.assert_not_called()
            self.assertIs(
                self._fi_moe._sm90_fp8_moe_callable, self._fi_moe._SM90_FP8_MOE_UNSET
            )

    def test_get_sm90_fp8_moe_binds_cuda_device_context(self) -> None:
        from tokenspeed_kernel.thirdparty.flashinfer.sm90_moe import (
            SM90MoEUnavailableError,
        )

        Platform.override(_make_platform("nvidia", 9, 0, "NVIDIA SM90"))
        events: list[tuple[str, object]] = []
        sentinel = mock.MagicMock(name="sm90_opt_moe_dev1")

        class _DeviceCtx:
            def __init__(self, dev):
                self._dev = dev

            def __enter__(self):
                events.append(("enter", self._dev))
                return self

            def __exit__(self, *args):
                events.append(("exit", self._dev))
                return False

        def fake_capturing():
            events.append(("capturing", None))
            return False

        def fake_prepare(**kwargs):
            events.append(("prepare", kwargs))
            return sentinel

        target = torch.device("cuda", 1)
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(
                torch.cuda, "device", side_effect=lambda d: _DeviceCtx(d)
            ) as dev_ctx,
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", side_effect=fake_capturing
            ),
            mock.patch.object(self._fi_moe, "prepare_cuda_toolkit_env"),
            mock.patch(
                "tokenspeed_kernel.ops.moe.prepare_sm90_fp8_moe",
                side_effect=fake_prepare,
            ),
        ):
            os.environ.pop("TRTLLM_DG_ENABLED", None)
            self.assertIs(self._fi_moe._get_sm90_fp8_moe(target), sentinel)
            dev_ctx.assert_called_once_with(target)
            self.assertEqual(
                events,
                [
                    ("enter", target),
                    ("capturing", None),
                    ("prepare", {"mode": "optimized"}),
                    ("exit", target),
                ],
            )

        # CPU / None device does not invoke torch.cuda.device().
        self._fi_moe._sm90_fp8_moe_callable = self._fi_moe._SM90_FP8_MOE_UNSET
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            mock.patch.object(torch.cuda, "device") as dev_ctx,
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ),
        ):
            os.environ.pop("TRTLLM_DG_ENABLED", None)
            with self.assertRaises(SM90MoEUnavailableError):
                self._fi_moe._get_sm90_fp8_moe(torch.device("cpu"))
            dev_ctx.assert_not_called()

    def test_upstream_vs_explicit_sm90_apply_dispatch_and_dtype_guard(self) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )

        w = _make_mock_weights(num_local_experts=32, ep_size=8, ep_rank=3, top_k=8)
        empty_x = torch.empty((0, 128), dtype=torch.bfloat16)
        with (
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe") as get_moe,
            mock.patch.object(self._fi_moe, "cutlass_fused_moe") as upstream_moe,
        ):
            out_up = self._fi_moe.flashinfer_cutlass_fp8_moe_apply(
                {}, empty_x, w, torch.empty((0, 256), dtype=torch.bfloat16)
            )
            out_sm90 = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {}, empty_x, w, torch.empty((0, 256), dtype=torch.bfloat16)
            )
            self.assertEqual(tuple(out_up.shape), (0, 128))
            self.assertEqual(tuple(out_sm90.shape), (0, 128))
            get_moe.assert_not_called()
            upstream_moe.assert_not_called()

        # FP16 activations are rejected by flashinfer_cutlass_sm90_fp8_moe_apply
        # while flashinfer_cutlass_fp8_moe_apply serves FP16 via upstream directly.
        x_fp16 = torch.randn((16, 128), dtype=torch.float16)
        topk_ids_16 = torch.zeros((16, 8), dtype=torch.int32)
        topk_weights_16 = torch.full((16, 8), 0.125, dtype=torch.float32)
        router_16 = torch.zeros((16, 256), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "bfloat16"):
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {},
                x_fp16,
                w,
                router_16,
                topk_weights=topk_weights_16,
                topk_ids=topk_ids_16,
            )

        upstream_calls: list[dict] = []

        def fake_upstream(**kwargs):
            upstream_calls.append(kwargs)
            return [kwargs["output"]]

        with (
            mock.patch.object(
                self._fi_moe,
                "_get_sm90_fp8_moe",
                side_effect=AssertionError(
                    "upstream path must never call _get_sm90_fp8_moe"
                ),
            ),
            mock.patch.object(
                self._fi_moe, "cutlass_fused_moe", side_effect=fake_upstream
            ),
        ):
            res_fp16 = self._fi_moe.flashinfer_cutlass_fp8_moe_apply(
                {},
                x_fp16,
                w,
                router_16,
                topk_weights=topk_weights_16,
                topk_ids=topk_ids_16,
            )
            self.assertEqual(res_fp16.dtype, torch.float16)
            self.assertEqual(len(upstream_calls), 1)
            self.assertNotIn("expected_m", upstream_calls[0])

        # Non-empty BF16 batch (M=192): flashinfer_cutlass_sm90 passes expected_m=16,
        # while flashinfer_cutlass calls upstream cutlass_fused_moe without expected_m.
        x = torch.randn((192, 128), dtype=torch.bfloat16)
        topk_ids = torch.zeros((192, 8), dtype=torch.int32)
        topk_weights = torch.full((192, 8), 0.125, dtype=torch.float32)
        router_logits = torch.zeros((192, 256), dtype=torch.float32)

        opt_calls: list[dict] = []

        def fake_opt(**kwargs):
            opt_calls.append(kwargs)
            return [kwargs["output"]]

        with (
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt),
            mock.patch.object(self._fi_moe, "cutlass_fused_moe") as upstream_moe,
        ):
            res = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {},
                x,
                w,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            )
            self.assertEqual(tuple(res.shape), (192, 128))
            upstream_moe.assert_not_called()
            self.assertEqual(len(opt_calls), 1)
            self.assertEqual(opt_calls[0]["expected_m"], 16)
            self.assertIs(type(opt_calls[0]["expected_m"]), int)
            self.assertEqual(opt_calls[0]["ep_size"], 8)
            self.assertEqual(opt_calls[0]["ep_rank"], 3)
            self.assertTrue(opt_calls[0]["use_deepseek_fp8_block_scale"])
            self.assertEqual(opt_calls[0]["profile_ids"], [-1, -1])

        upstream_calls.clear()
        with (
            mock.patch.object(
                self._fi_moe,
                "_get_sm90_fp8_moe",
                side_effect=AssertionError(
                    "upstream path must never call _get_sm90_fp8_moe"
                ),
            ),
            mock.patch.object(
                self._fi_moe, "cutlass_fused_moe", side_effect=fake_upstream
            ),
        ):
            res = self._fi_moe.flashinfer_cutlass_fp8_moe_apply(
                {},
                x,
                w,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            )
            self.assertEqual(tuple(res.shape), (192, 128))
            self.assertEqual(len(upstream_calls), 1)
            self.assertNotIn("expected_m", upstream_calls[0])

        # SwigluBias path: still forwards expected_m on flashinfer_cutlass_sm90.
        w.swiglu_limit_t = torch.nn.Parameter(
            torch.full((32,), 7.0, dtype=torch.float32), requires_grad=False
        )
        opt_calls.clear()
        with mock.patch.object(
            self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt
        ):
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {},
                x,
                w,
                router_logits,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
            )
            self.assertEqual(len(opt_calls), 1)
            self.assertEqual(opt_calls[0]["expected_m"], 16)
            self.assertEqual(
                opt_calls[0]["activation_type"], self._fi_moe.ActivationType.SwigluBias
            )
            self.assertIs(opt_calls[0]["swiglu_limit"], w.swiglu_limit_t)
            self.assertEqual(opt_calls[0]["profile_ids"], [-1, -1])

    def test_weight_preprocessor_sm90_prepare_on_cpu_vs_cuda(self) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_weights"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_weights requires NVIDIA platform"
            )
        # Upstream preprocessor never triggers private SM90 JIT initialization.
        w_up = _make_mock_weights(num_local_experts=2, hidden_size=128, inter_size=128)
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe") as get_moe,
        ):
            self._fi_moe.flashinfer_cutlass_fp8_moe_weights({}, w_up)
            get_moe.assert_not_called()

        # Explicit SM90 preprocessor skips CPU weights and prepares once on CUDA.
        w = _make_mock_weights(num_local_experts=2, hidden_size=128, inter_size=128)
        with mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe") as get_moe:
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_weights({}, w)
            get_moe.assert_not_called()

        w_cuda = _make_mock_weights(
            num_local_experts=2, hidden_size=128, inter_size=128
        )
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe") as get_moe,
        ):
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_weights({}, w_cuda)
            get_moe.assert_called_once_with(w_cuda.w13_weight.device)

    def test_tokenspeed_warmup_prewarms_reachable_buckets_and_unique_expert_ids(
        self,
    ) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )
        warmup_fn = getattr(
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply,
            "_tokenspeed_warmup",
            None,
        )
        self.assertIsNotNone(warmup_fn)

        w = _make_mock_weights(num_local_experts=32, ep_size=8, ep_rank=2, top_k=8)
        warmed: list[tuple[int, int, bool, object]] = []

        def fake_opt(**kwargs):
            rows = int(kwargs["input"].shape[0])
            warmed.append(
                (
                    kwargs["expected_m"],
                    rows,
                    kwargs["enable_pdl"],
                    kwargs.get("profile_ids"),
                )
            )
            ids = kwargs["token_selected_experts"]
            ep_rank = kwargs["ep_rank"]
            self.assertEqual(tuple(ids.shape), (rows, 8))
            self.assertTrue(((ids >= ep_rank * 32) & (ids < (ep_rank + 1) * 32)).all())
            return [kwargs["output"]]

        # CPU weights are skipped cleanly.
        with mock.patch.object(
            self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt
        ):
            warmup_fn({"warmup_max_num_tokens": 8192}, w)
        self.assertEqual(warmed, [])

        # CUDA-resident weights warm all reachable buckets once, inheriting pdl_enabled().
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt),
            mock.patch.object(self._fi_moe, "pdl_enabled", return_value=True),
        ):
            # Decode-only budget (max_num_tokens=256 -> bucket 16 only).
            warmup_fn({"warmup_max_num_tokens": 256}, w)
            self.assertEqual(warmed, [(16, 1, True, [-1, -1])])
            # Prefill budget warms remaining buckets (31, 32, 48, 63, 64, 128, 256).
            warmup_fn({"warmup_max_num_tokens": 8192}, w)
            self.assertEqual(
                [b for b, _, _, _ in warmed], [16, 31, 32, 48, 63, 64, 128, 256]
            )
            self.assertTrue(all(pdl for _, _, pdl, _ in warmed))
            self.assertTrue(all(pids == [-1, -1] for _, _, _, pids in warmed))
            # Repeat call on another layer with identical shape is a no-op.
            warmup_fn({"warmup_max_num_tokens": 8192}, w)
            self.assertEqual(len(warmed), 8)

        # High-EP configuration where num_local_experts < top_k must still produce
        # distinct global expert IDs per warmup row.
        self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()
        seen_ids: list[torch.Tensor] = []

        def capture_ids(**kwargs):
            seen_ids.append(kwargs["token_selected_experts"].clone())
            return [kwargs["output"]]

        w_high_ep = _make_mock_weights(
            num_local_experts=4, ep_size=8, ep_rank=2, top_k=8
        )
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                self._fi_moe, "_get_sm90_fp8_moe", return_value=capture_ids
            ),
            mock.patch.object(self._fi_moe, "pdl_enabled", return_value=False),
        ):
            warmup_fn({"warmup_max_num_tokens": 16}, w_high_ep)
        self.assertGreaterEqual(len(seen_ids), 1)
        row_ids = seen_ids[0][0].tolist()
        self.assertEqual(len(set(row_ids)), 8)
        self.assertTrue(all(0 <= eid < 32 for eid in row_ids))

        # is_warming_up() inside flashinfer_cutlass_sm90_fp8_moe_apply triggers
        # full-bucket warmup automatically when moe_warmup is not called explicitly.
        self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()
        warmed.clear()
        x = torch.randn((16, 128), dtype=torch.bfloat16)
        topk_ids = torch.full((16, 8), 2 * 32, dtype=torch.int32)
        topk_weights = torch.full((16, 8), 0.125, dtype=torch.float32)
        router_logits = torch.zeros((16, 256), dtype=torch.float32)
        from tokenspeed_kernel.ops.tuning import kernel_warmup

        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt),
            mock.patch.object(
                self._fi_moe, "get_autotune_max_num_tokens", return_value=8192
            ),
        ):
            with kernel_warmup(enabled=True):
                self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    enable_pdl=True,
                )
        # 8 warmup bucket calls + 1 actual apply call, all passing profile_ids=[-1, -1].
        self.assertEqual(
            [b for b, r, _, _ in warmed if r == 1],
            [16, 31, 32, 48, 63, 64, 128, 256],
        )
        self.assertTrue(all(pids == [-1, -1] for _, r, _, pids in warmed if r == 1))
        self.assertEqual(warmed[-1], (16, 16, True, [-1, -1]))

        # Fused SwiGLU shape (H=512, I=1024) warms both M=1 (fused) and M=257 (unfused)
        # for buckets < 32 when max_tokens > 256.
        self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()
        warmed.clear()
        w_fused = _make_mock_weights(
            num_local_experts=32, hidden_size=512, inter_size=1024, ep_size=8, top_k=8
        )
        with (
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_opt),
            mock.patch.object(self._fi_moe, "pdl_enabled", return_value=True),
        ):
            warmup_fn({"warmup_max_num_tokens": 1024}, w_fused)
        self.assertEqual(
            [(b, r) for b, r, _, _ in warmed],
            [(16, 1), (16, 257), (31, 1), (31, 257), (32, 1)],
        )
        self.assertTrue(all(pids == [-1, -1] for _, _, _, pids in warmed))

    def test_warmup_bypasses_autotuner_choose_one_under_tune_mode(self) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )
        import contextlib
        import tokenspeed_kernel.ops.tuning as tuning_mod

        warmup_fn = (
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply._tokenspeed_warmup
        )
        choose_calls: list[str] = []

        class _FakeAutoTuner:
            _inst = None

            def __init__(self) -> None:
                self.is_tuning_mode = False
                self._blocklist = SimpleNamespace(_invalid={})

            @classmethod
            def get(cls):
                if cls._inst is None:
                    cls._inst = cls()
                return cls._inst

            def choose_one(self, custom_op, *args, **kwargs):
                choose_calls.append(custom_op)
                return (0, -1)

            def search_cache(self, *args, **kwargs):
                return (False, 0, -1, None)

        @contextlib.contextmanager
        def _fake_autotune(tune_mode, **kwargs):
            tuner = _FakeAutoTuner.get()
            prev = tuner.is_tuning_mode
            tuner.is_tuning_mode = bool(tune_mode)
            try:
                yield
            finally:
                tuner.is_tuning_mode = prev

        fake_autotuner_mod = SimpleNamespace(
            AutoTuner=_FakeAutoTuner,
            autotune=_fake_autotune,
        )
        seen_calls: list[tuple[int, object]] = []

        def fake_flashinfer_moe(**kwargs):
            profile_ids = kwargs.get("profile_ids")
            seen_calls.append((int(kwargs["input"].shape[0]), profile_ids))
            if profile_ids is None:
                tuner = _FakeAutoTuner.get()
                tuner.choose_one("trtllm::fused_moe::gemm1", [], None, [])
                tuner.choose_one("trtllm::fused_moe::gemm2", [], None, [])
            else:
                self.assertEqual(len(profile_ids), 2)
            return [kwargs["output"]]

        w = _make_mock_weights(num_local_experts=32, ep_size=8, ep_rank=0, top_k=8)
        with (
            mock.patch.object(tuning_mod, "_autotuner", fake_autotuner_mod),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(
                self._fi_moe, "_get_sm90_fp8_moe", return_value=fake_flashinfer_moe
            ),
            mock.patch.object(
                self._fi_moe, "get_autotune_max_num_tokens", return_value=8192
            ),
        ):
            with (
                tuning_mod.kernel_warmup(enabled=True),
                tuning_mod.autotune(tune_mode=True, tuning_buckets=None, round_up=None),
            ):
                self.assertTrue(_FakeAutoTuner.get().is_tuning_mode)
                # Direct warmup over 8 buckets must invoke AutoTuner.choose_one 0 times.
                warmup_fn({"warmup_max_num_tokens": 8192}, w)
                self.assertEqual(len(seen_calls), 8)
                self.assertEqual(choose_calls, [])
                self.assertTrue(all(pids == [-1, -1] for _, pids in seen_calls))

                # Apply under kernel_warmup(enabled=True) + autotune(tune_mode=True)
                # passes profile_ids=[-1, -1] for both the 8 warmup calls and the
                # real apply call, invoking AutoTuner.choose_one 0 times.
                self._fi_moe._sm90_fp8_moe_warmed_buckets.clear()
                seen_calls.clear()
                choose_calls.clear()
                x = torch.randn((16, 128), dtype=torch.bfloat16)
                topk_ids = torch.zeros((16, 8), dtype=torch.int32)
                topk_weights = torch.full((16, 8), 0.125, dtype=torch.float32)
                router_logits = torch.zeros((16, 256), dtype=torch.float32)
                self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
                self.assertEqual(len(seen_calls), 9)
                self.assertTrue(all(pids == [-1, -1] for _, pids in seen_calls))
                self.assertEqual(seen_calls[-1], (16, [-1, -1]))
                self.assertEqual(choose_calls, [])

            # Steady-state eager apply under autotune(tune_mode=False) also
            # passes profile_ids=[-1, -1] and calls AutoTuner.choose_one 0 times.
            seen_calls.clear()
            choose_calls.clear()
            with tuning_mod.autotune(
                tune_mode=False, tuning_buckets=None, round_up=None
            ):
                self.assertFalse(_FakeAutoTuner.get().is_tuning_mode)
                self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            self.assertEqual(seen_calls, [(16, [-1, -1])])
            self.assertEqual(choose_calls, [])

    @unittest.skipUnless(
        _is_live_sm90(),
        "Requires live SM90 Hopper GPU with FlashInfer 0.7.6 installed",
    )
    def test_live_sm90_gpu_weights_apply_empty_and_cudagraph_parity(self) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )
        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 2
        gen = torch.Generator(device="cuda").manual_seed(2026)

        w = torch.nn.Module()
        w.w13_weight = torch.nn.Parameter(
            (
                torch.randn(
                    (num_experts, 2 * inter_size, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 8.0
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        w.w2_weight = torch.nn.Parameter(
            (
                torch.randn(
                    (num_experts, hidden_size, inter_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 8.0
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        w.w13_weight_scale_inv = torch.nn.Parameter(
            torch.exp2(
                torch.randint(
                    -8,
                    -3,
                    (num_experts, 2 * inter_size // 128, hidden_size // 128),
                    device="cuda",
                    generator=gen,
                ).float()
            ),
            requires_grad=False,
        )
        w.w2_weight_scale_inv = torch.nn.Parameter(
            torch.exp2(
                torch.randint(
                    -8,
                    -3,
                    (num_experts, hidden_size // 128, inter_size // 128),
                    device="cuda",
                    generator=gen,
                ).float()
            ),
            requires_grad=False,
        )
        w.ep_size = 1
        w.ep_rank = 0
        w.tp_size = 1
        w.tp_rank = 0
        w.top_k = top_k

        self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_weights({}, w)
        self.assertIsNotNone(self._fi_moe._get_sm90_fp8_moe(w.w13_weight.device))
        self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply._tokenspeed_warmup(
            {"warmup_max_num_tokens": 128}, w
        )

        # M=0 empty CUDA input returns empty [0, hidden_size] cleanly.
        empty_x = torch.empty((0, hidden_size), device="cuda", dtype=torch.bfloat16)
        empty_out = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
            {},
            empty_x,
            w,
            torch.empty((0, num_experts), device="cuda", dtype=torch.bfloat16),
        )
        self.assertEqual(tuple(empty_out.shape), (0, hidden_size))
        self.assertEqual(empty_out.dtype, torch.bfloat16)

        # Eager parity vs upstream flashinfer_cutlass + CUDA Graph capture/replay.
        m = 32
        x = (
            torch.randn(
                (m, hidden_size), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.1
        )
        topk_ids = (
            torch.arange(m * top_k, device="cuda", dtype=torch.int32).view(m, top_k)
            % num_experts
        )
        topk_weights = torch.softmax(
            torch.randn((m, top_k), device="cuda", dtype=torch.float32, generator=gen),
            dim=-1,
        )
        router_logits = torch.zeros(
            (m, num_experts), device="cuda", dtype=torch.float32
        )

        opt_out = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
            {}, x, w, router_logits, topk_weights=topk_weights, topk_ids=topk_ids
        )
        ref_out = self._fi_moe.flashinfer_cutlass_fp8_moe_apply(
            {}, x, w, router_logits, topk_weights=topk_weights, topk_ids=topk_ids
        )
        torch.testing.assert_close(opt_out, ref_out, atol=0, rtol=0)

        # Capture & replay in a real CUDA graph, mutating inputs & routes in place.
        for _ in range(3):
            self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {}, x, w, router_logits, topk_weights=topk_weights, topk_ids=topk_ids
            )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                {}, x, w, router_logits, topk_weights=topk_weights, topk_ids=topk_ids
            )
        x.copy_(
            torch.randn(
                (m, hidden_size), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.1
        )
        topk_ids.copy_((topk_ids + 3) % num_experts)
        graph.replay()
        eager_after = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
            {}, x, w, router_logits, topk_weights=topk_weights, topk_ids=topk_ids
        )
        torch.testing.assert_close(graph_out, eager_after, atol=0, rtol=0)

    @unittest.skipUnless(
        _is_live_sm90(),
        "Requires live SM90 Hopper GPU with FlashInfer 0.7.6 installed",
    )
    def test_live_sm90_gpu_apply_bypasses_autotuner_and_matches_omitted_profile_ids(
        self,
    ) -> None:
        if not hasattr(self._fi_moe, "flashinfer_cutlass_sm90_fp8_moe_apply"):
            self.skipTest(
                "flashinfer_cutlass_sm90_fp8_moe_apply requires NVIDIA platform"
            )
        from flashinfer.autotuner import AutoTuner
        import tokenspeed_kernel.ops.tuning as tuning_mod

        num_experts, hidden_size, inter_size, top_k = 8, 256, 256, 2
        gen = torch.Generator(device="cuda").manual_seed(2027)

        w = torch.nn.Module()
        w.w13_weight = torch.nn.Parameter(
            (
                torch.randn(
                    (num_experts, 2 * inter_size, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 8.0
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        w.w2_weight = torch.nn.Parameter(
            (
                torch.randn(
                    (num_experts, hidden_size, inter_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 8.0
            ).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        w.w13_weight_scale_inv = torch.nn.Parameter(
            torch.exp2(
                torch.randint(
                    -8,
                    -3,
                    (num_experts, 2 * inter_size // 128, hidden_size // 128),
                    device="cuda",
                    generator=gen,
                ).float()
            ),
            requires_grad=False,
        )
        w.w2_weight_scale_inv = torch.nn.Parameter(
            torch.exp2(
                torch.randint(
                    -8,
                    -3,
                    (num_experts, hidden_size // 128, inter_size // 128),
                    device="cuda",
                    generator=gen,
                ).float()
            ),
            requires_grad=False,
        )
        w.ep_size = 1
        w.ep_rank = 0
        w.tp_size = 1
        w.tp_rank = 0
        w.top_k = top_k

        self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_weights({}, w)
        self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply._tokenspeed_warmup(
            {"warmup_max_num_tokens": 64}, w
        )

        m = 16
        x = (
            torch.randn(
                (m, hidden_size), device="cuda", dtype=torch.bfloat16, generator=gen
            )
            * 0.1
        )
        topk_ids = (
            torch.arange(m * top_k, device="cuda", dtype=torch.int32).view(m, top_k)
            % num_experts
        )
        topk_weights = torch.softmax(
            torch.randn((m, top_k), device="cuda", dtype=torch.float32, generator=gen),
            dim=-1,
        )
        router_logits = torch.zeros(
            (m, num_experts), device="cuda", dtype=torch.float32
        )

        choose_calls: list[str] = []
        orig_choose_one = AutoTuner.choose_one

        def spy_choose_one(tuner_self, custom_op, *args, **kwargs):
            choose_calls.append(custom_op)
            return orig_choose_one(tuner_self, custom_op, *args, **kwargs)

        with mock.patch.object(AutoTuner, "choose_one", new=spy_choose_one):
            with tuning_mod.autotune(
                tune_mode=True, tuning_buckets=None, round_up=None
            ):
                out_tune = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            self.assertEqual(choose_calls, [])

            with tuning_mod.autotune(
                tune_mode=False, tuning_buckets=None, round_up=None
            ):
                out_eager = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            self.assertEqual(choose_calls, [])

            # CUDA Graph capture + replay must also succeed cleanly with 0 choose_one calls.
            for _ in range(2):
                self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = self._fi_moe.flashinfer_cutlass_sm90_fp8_moe_apply(
                    {},
                    x,
                    w,
                    router_logits,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                )
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(choose_calls, [])

        # Bitwise parity vs calling the same SM90 kernel with profile_ids omitted.
        moe_fn = self._fi_moe._get_sm90_fp8_moe(x.device)
        expected_m = self._fi_moe._sm90_fp8_moe_expected_m(
            num_tokens=m, top_k=top_k, num_local_experts=num_experts, ep_size=1
        )
        out_omitted = torch.empty_like(x)
        with tuning_mod.autotune(tune_mode=False, tuning_buckets=None, round_up=None):
            moe_fn(
                output=out_omitted,
                input=x,
                token_selected_experts=topk_ids.to(torch.int),
                token_final_scales=topk_weights,
                fc1_expert_weights=w.w13_weight,
                fc2_expert_weights=w.w2_weight,
                output_dtype=x.dtype,
                input_sf=None,
                quant_scales=[w.w13_weight_scale_inv, w.w2_weight_scale_inv],
                ep_size=1,
                ep_rank=0,
                tp_size=1,
                tp_rank=0,
                tune_max_num_tokens=self._fi_moe.get_autotune_max_num_tokens(),
                activation_type=self._fi_moe.ActivationType.Swiglu,
                swiglu_alpha=None,
                swiglu_beta=None,
                swiglu_limit=None,
                use_deepseek_fp8_block_scale=True,
                enable_pdl=False,
                expected_m=expected_m,
            )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_tune, out_omitted))
        self.assertTrue(torch.equal(out_eager, out_omitted))
        self.assertTrue(torch.equal(graph_out, out_omitted))


if __name__ == "__main__":
    unittest.main()
