# SPDX-License-Identifier: Apache-2.0
"""CPU and sm_86 CUDA tests for Qwen4Exp sm_86 fused HC down+SiLU and low-latency GEMMs."""

from __future__ import annotations

import unittest
from unittest.mock import patch

try:
    import torch
    import vllm.envs as envs
    from vllm.model_executor.layers.linear import (
        LinearBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as llg
    from vllm.models.qwen4_exp.nvidia.ops import hc_down_silu_sm86 as hc86
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu
    from vllm.platforms.interface import DeviceCapability
except ModuleNotFoundError:
    torch = None


def _is_sm86() -> bool:
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (8, 6)
    )


class _DummyCap:
    def __init__(self, major: int, minor: int) -> None:
        self.major = major
        self.minor = minor

    def to_int(self) -> int:
        return self.major * 10 + self.minor


@unittest.skipIf(torch is None, "torch/vllm not installed in host Python")
class Qwen4ExpSm86KernelTests(unittest.TestCase):
    """CPU dispatch/inertness checks plus sm_86 parity, graph, and zero-JIT tests."""

    def test_non_sm86_and_switches_inert(self) -> None:
        for cap in (None, _DummyCap(8, 0), _DummyCap(8, 9), _DummyCap(9, 0)):
            with patch.object(hc86.current_platform, "get_device_capability", return_value=cap):
                with patch.object(hc86.current_platform, "is_cuda", return_value=True):
                    self.assertFalse(hc86.is_hc_down_silu_sm86_supported(320, 4, 10240))
                    self.assertEqual(hc86.warm_hc_down_silu_sm86(), 0)
            with patch.object(llg.current_platform, "get_device_capability", return_value=cap):
                with patch.object(llg.current_platform, "is_cuda", return_value=True):
                    self.assertEqual(llg.warm_sm86_low_latency_gemm(), 0)

        with patch.object(hc86.current_platform, "get_device_capability", return_value=_DummyCap(8, 6)):
            with patch.object(hc86.current_platform, "is_cuda", return_value=True):
                with patch.object(envs, "VLLM_QWEN4_EXP_SM86_HC_FUSED", False, create=True):
                    self.assertFalse(hc86.is_hc_down_silu_sm86_supported(320, 4, 10240))
                with patch.object(envs, "VLLM_QWEN4_EXP_SM86_HC_FUSED", True, create=True):
                    self.assertTrue(hc86.is_hc_down_silu_sm86_supported(320, 4, 10240))
                    # Only verified Flash-Next HC shapes are enabled (excludes Qwen4-35B 256/4/8192).
                    self.assertFalse(hc86.is_hc_down_silu_sm86_supported(256, 4, 8192))
                    self.assertFalse(hc86.is_hc_down_silu_sm86_supported(320, 4, 320))

        # Non-sm86 (or disabled) leaves LinearBase.quant_method untouched.
        class _DummyLinear(LinearBase):
            def __init__(self, n: int, k: int) -> None:
                nn_mod = torch.nn.Module
                nn_mod.__init__(self)
                self.weight = torch.nn.Parameter(
                    torch.empty((n, k), dtype=torch.bfloat16), requires_grad=False
                )
                self.quant_method = UnquantizedLinearMethod()

            def forward(self, x):  # pragma: no cover - signature placeholder
                return self.quant_method.apply(self, x, None)

        mod = torch.nn.Module()
        mod.ba = _DummyLinear(48, 2560)
        with patch.object(llg.current_platform, "get_device_capability", return_value=_DummyCap(8, 0)):
            with patch.object(llg.current_platform, "is_cuda", return_value=True):
                llg.enable_qwen4_exp_low_latency_gemm(mod, torch.bfloat16)
        self.assertIs(type(mod.ba.quant_method), UnquantizedLinearMethod)

        with patch.object(llg.current_platform, "get_device_capability", return_value=_DummyCap(8, 6)):
            with patch.object(llg.current_platform, "is_cuda", return_value=True):
                with patch.object(envs, "VLLM_QWEN4_EXP_SM86_LOW_LATENCY_GEMM", False, create=True):
                    llg.enable_qwen4_exp_low_latency_gemm(mod, torch.bfloat16)
        self.assertIs(type(mod.ba.quant_method), UnquantizedLinearMethod)

    def test_sm_count_tiered_dispatch_tables(self) -> None:
        self.assertEqual(hc86.max_fused_m_for_sm_count(68), 64)
        self.assertEqual(hc86.max_fused_m_for_sm_count(82), 32)
        self.assertIsNotNone(hc86.select_hc_down_silu_sm86_config(64, 68))
        self.assertIsNone(hc86.select_hc_down_silu_sm86_config(48, 82))
        self.assertIsNone(hc86.select_hc_down_silu_sm86_config(80, 68))

        # Shared vs SM-count-specific GEMM plans
        self.assertIsNone(llg.select_sm86_triton_spec(48, 2560, 1, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(48, 2560, 2, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(24, 2560, 4, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(7296, 2560, 4, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(2560, 3072, 1, 82))
        self.assertIsNone(llg.select_sm86_triton_spec(10240, 320, 4, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(10240, 320, 4, 68))
        self.assertIsNone(llg.select_sm86_triton_spec(4224, 2560, 4, 82))
        self.assertIsNotNone(llg.select_sm86_triton_spec(4224, 2560, 4, 68))

    def test_sm86_low_latency_gemm_preserves_plain_draft_head(self) -> None:
        class _DummyLinear(LinearBase):
            def __init__(self, n: int, k: int) -> None:
                torch.nn.Module.__init__(self)
                self.weight = torch.nn.Parameter(
                    torch.empty((n, k), dtype=torch.bfloat16, device="meta"),
                    requires_grad=False,
                )
                self.quant_method = UnquantizedLinearMethod()

            def forward(self, x):  # pragma: no cover - signature placeholder
                return self.quant_method.apply(self, x, None)

        class _DummyHead(ParallelLMHead):
            def __init__(self, n: int, k: int) -> None:
                torch.nn.Module.__init__(self)
                self.weight = torch.nn.Parameter(
                    torch.empty((n, k), dtype=torch.bfloat16, device="meta"),
                    requires_grad=False,
                )
                self.quant_method = UnquantizedEmbeddingMethod()

        class Qwen4ExpMTP(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ba = _DummyLinear(48, 2560)
                self.lm_head = _DummyHead(124160, 2560)

        class Qwen4ExpForConditionalGeneration(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ba = _DummyLinear(48, 2560)
                self.lm_head = _DummyHead(124160, 2560)

        saved_shapes = set(llg._SM86_ACTIVE_SHAPES)
        try:
            with (
                patch.object(
                    llg.current_platform,
                    "get_device_capability",
                    return_value=_DummyCap(8, 6),
                ),
                patch.object(llg.current_platform, "is_cuda", return_value=True),
                patch.object(llg, "_get_sm_count", return_value=68),
                patch.object(envs, "VLLM_QWEN4_EXP_SM86_LOW_LATENCY_GEMM", True, create=True),
            ):
                with (
                    patch.object(envs, "VLLM_MERLIN_DRAFT_HEAD_KERNEL", True, create=True),
                    patch.object(envs, "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", False, create=True),
                ):
                    mtp = Qwen4ExpMTP()
                    target = Qwen4ExpForConditionalGeneration()
                    llg.enable_qwen4_exp_low_latency_gemm(mtp, torch.bfloat16)
                    llg.enable_qwen4_exp_low_latency_gemm(target, torch.bfloat16)
                    self.assertIs(type(mtp.ba.quant_method), llg.Qwen4ExpSm86LowLatencyLinearMethod)
                    self.assertIs(type(target.ba.quant_method), llg.Qwen4ExpSm86LowLatencyLinearMethod)
                    self.assertIs(type(mtp.lm_head.quant_method), UnquantizedEmbeddingMethod)
                    self.assertIs(type(target.lm_head.quant_method), UnquantizedEmbeddingMethod)

                with (
                    patch.object(envs, "VLLM_MERLIN_DRAFT_HEAD_KERNEL", False, create=True),
                    patch.object(envs, "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", True, create=True),
                ):
                    mtp_4c = Qwen4ExpMTP()
                    target_4c = Qwen4ExpForConditionalGeneration()
                    llg.enable_qwen4_exp_low_latency_gemm(mtp_4c, torch.bfloat16)
                    llg.enable_qwen4_exp_low_latency_gemm(target_4c, torch.bfloat16)
                    self.assertIs(type(mtp_4c.ba.quant_method), llg.Qwen4ExpSm86LowLatencyLinearMethod)
                    self.assertIs(type(target_4c.ba.quant_method), llg.Qwen4ExpSm86LowLatencyLinearMethod)
                    self.assertIs(type(mtp_4c.lm_head.quant_method), UnquantizedEmbeddingMethod)
                    self.assertIs(type(target_4c.lm_head.quant_method), UnquantizedEmbeddingMethod)

                with (
                    patch.object(envs, "VLLM_MERLIN_DRAFT_HEAD_KERNEL", False, create=True),
                    patch.object(envs, "VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD", False, create=True),
                ):
                    mtp_plain = Qwen4ExpMTP()
                    target_plain = Qwen4ExpForConditionalGeneration()
                    llg.enable_qwen4_exp_low_latency_gemm(mtp_plain, torch.bfloat16)
                    llg.enable_qwen4_exp_low_latency_gemm(target_plain, torch.bfloat16)
                    self.assertIs(
                        type(mtp_plain.lm_head.quant_method),
                        llg.Qwen4ExpSm86LowLatencyEmbeddingMethod,
                    )
                    self.assertIs(
                        type(target_plain.lm_head.quant_method),
                        llg.Qwen4ExpSm86LowLatencyEmbeddingMethod,
                    )
        finally:
            llg._SM86_ACTIVE_SHAPES.clear()
            llg._SM86_ACTIVE_SHAPES.update(saved_shapes)

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_sm86_hc_down_silu_parity_graph_and_compile(self) -> None:
        torch.manual_seed(11)
        rank, hc, k, pad_n = 320, 4, 10240, 336
        w = torch.randn((pad_n, k), device="cuda", dtype=torch.bfloat16) * 0.02

        for sm_count, test_ms in (
            (82, (1, 2, 3, 4, 8, 16, 24, 32, 48)),
            (68, (1, 4, 16, 24, 48, 64, 80)),
        ):
            with patch.object(hc86, "_get_sm_count", return_value=sm_count):
                for m in test_ms:
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
                    down = torch.nn.functional.linear(x, w)
                    ref_lr = hc_silu(down[:, :rank].contiguous(), hc)
                    ref_inj = down[:, rank : rank + hc]
                    lr, inj = hc86.hc_down_silu_sm86(x, w, rank, hc)
                    torch.cuda.synchronize()
                    self.assertTrue(torch.isfinite(lr).all())
                    self.assertTrue(torch.isfinite(inj).all())
                    self.assertLessEqual(
                        float((lr.float() - ref_lr.float()).abs().max().item()),
                        0.05,
                        msg=f"hc lowrank sm={sm_count} M={m}",
                    )
                    self.assertLessEqual(
                        float((inj.float() - ref_inj.float()).abs().max().item()),
                        0.05,
                        msg=f"hc inj sm={sm_count} M={m}",
                    )

        # VLLM_BATCH_INVARIANT=1 fallback matches stock linear+hc_silu cleanly
        x4 = torch.randn((4, k), device="cuda", dtype=torch.bfloat16) * 0.25
        with patch.object(envs, "VLLM_BATCH_INVARIANT", True, create=True):
            lr_bi, inj_bi = hc86.hc_down_silu_sm86(x4, w, rank, hc)
        down4 = torch.nn.functional.linear(x4, w)
        self.assertTrue(torch.equal(lr_bi, hc_silu(down4[:, :rank].contiguous(), hc)))
        self.assertTrue(torch.equal(inj_bi, down4[:, rank : rank + hc]))

        # CUDA graph capture + replay & fullgraph torch.compile
        g = torch.cuda.CUDAGraph()
        for _ in range(2):
            hc86.hc_down_silu_sm86(x4, w, rank, hc)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            glr, ginj = hc86.hc_down_silu_sm86(x4, w, rank, hc)
        g.replay()
        torch.cuda.synchronize()
        self.assertLessEqual(float((glr.float() - hc_silu(down4[:, :rank].contiguous(), hc).float()).abs().max().item()), 0.05)
        self.assertLessEqual(float((ginj.float() - down4[:, rank : rank + hc].float()).abs().max().item()), 0.05)

        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled_hc(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return hc86.hc_down_silu_sm86(inp, w, rank, hc)

        for m in (1, 4, 24, 80):
            xm = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
            clr, cinj = _compiled_hc(xm)
            self.assertEqual(clr.shape, (m, rank))
            self.assertEqual(cinj.shape, (m, hc))

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_sm86_low_latency_gemm_parity_and_graph(self) -> None:
        torch.manual_seed(17)
        for sm_count in (82, 68):
            plans = llg.get_sm86_triton_plans(sm_count)
            with patch.object(llg, "_get_sm_count", return_value=sm_count):
                for (n, k), specs in plans.items():
                    w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02
                    test_ms = sorted({s.min_m for s in specs} | {min(s.max_m, s.min_m + 3) for s in specs} | {s.max_m for s in specs})
                    for m in test_ms:
                        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
                        ref = torch.nn.functional.linear(x, w)
                        out = torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x, w)
                        torch.cuda.synchronize()
                        err = float((out.float() - ref.float()).abs().max().item())
                        self.assertLessEqual(err, 0.05, msg=f"gemm sm={sm_count} ({n},{k}) M={m} err={err}")
                    del w

        # CUDA graph capture + replay on Split-K (48, 2560) and single-launch (7296, 2560)
        for (n, k), m in (((48, 2560), 4), ((7296, 2560), 4)):
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
            ref = torch.nn.functional.linear(x, w)
            for _ in range(2):
                torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x, w)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                gout = torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x, w)
            g.replay()
            torch.cuda.synchronize()
            self.assertLessEqual(float((gout.float() - ref.float()).abs().max().item()), 0.05)

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_zero_runtime_triton_compiles_for_unseen_m(self) -> None:
        from vllm.merlin.triton_preload import _compiled_kernels

        dev_idx = torch.cuda.current_device()
        hc86._REGISTERED_SHAPES.clear()
        hc86.register_hc_down_silu_sm86_shape(320, 4, 10240)
        self.assertGreater(hc86.warm_hc_down_silu_sm86(dev_idx), 0)

        llg._SM86_ACTIVE_SHAPES.clear()
        for shape in llg.get_sm86_triton_plans(hc86._get_sm_count(dev_idx)):
            llg.register_sm86_low_latency_gemm_shape(*shape)
        self.assertGreater(llg.warm_sm86_low_latency_gemm(dev_idx), 0)

        fns = (
            hc86._hc_down_silu_dot_kernel,
            hc86._hc_reduce_silu_split_kernel,
            llg._sm86_splitk_dot_kernel,
            llg._sm86_splitk_reduce_kernel,
        )
        before = [len(_compiled_kernels(fn, dev_idx)) for fn in fns]
        self.assertTrue(all(cnt > 0 for cnt in before))
        for fn in fns:
            for ck in _compiled_kernels(fn, dev_idx):
                self.assertIsNotNone(getattr(ck, "module", None))

        # Run unseen batch sizes M=5, 7, 13, 19, 27 -> 0 new Triton compiles.
        w_hc = torch.randn((336, 10240), device="cuda", dtype=torch.bfloat16) * 0.02
        for m in (5, 7, 13, 19, 27):
            x_hc = torch.randn((m, 10240), device="cuda", dtype=torch.bfloat16) * 0.25
            hc86.hc_down_silu_sm86(x_hc, w_hc, 320, 4)
        for (n, k) in ((48, 2560), (24, 2560), (7296, 2560), (2560, 3072)):
            w_g = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.02
            for m in (5, 7, 13, 19, 27):
                x_g = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.25
                torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x_g, w_g)
        torch.cuda.synchronize()

        after = [len(_compiled_kernels(fn, dev_idx)) for fn in fns]
        self.assertEqual(before, after, msg=f"Unexpected Triton compiles on unseen M: {before} -> {after}")

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_warm_sm86_low_latency_gemm_zero_vram_overhead(self) -> None:
        dev_idx = torch.cuda.current_device()
        saved_shapes = set(llg._SM86_ACTIVE_SHAPES)
        try:
            llg._SM86_ACTIVE_SHAPES.clear()
            llg.register_sm86_low_latency_gemm_shape(124160, 2560)
            torch.cuda.synchronize(dev_idx)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev_idx)
            before_alloc = torch.cuda.memory_allocated(dev_idx)
            with patch.object(llg, "_get_sm_count", return_value=68):
                warmed = llg.warm_sm86_low_latency_gemm(dev_idx)
            torch.cuda.synchronize(dev_idx)
            peak_delta = torch.cuda.max_memory_allocated(dev_idx) - before_alloc
            self.assertGreater(warmed, 0)
            self.assertLess(
                peak_delta,
                16 * 1024 * 1024,
                msg=f"Expected tiny warmup peak <16 MiB, got {peak_delta / 1048576:.2f} MiB",
            )
        finally:
            llg._SM86_ACTIVE_SHAPES.clear()
            llg._SM86_ACTIVE_SHAPES.update(saved_shapes)
            torch.cuda.empty_cache()

    @unittest.skipUnless(_is_sm86(), "Requires sm_86 GPU")
    def test_warm_sm86_low_latency_gemm_cache_key_parity(self) -> None:
        from vllm.merlin.triton_preload import _compiled_kernels

        dev_idx = torch.cuda.current_device()
        saved_shapes = set(llg._SM86_ACTIVE_SHAPES)
        try:
            fns = (llg._sm86_splitk_dot_kernel, llg._sm86_splitk_reduce_kernel)
            for fn in fns:
                cache = getattr(fn, "cache", None)
                if cache is not None:
                    cache.clear()
            llg._SM86_ACTIVE_SHAPES.clear()
            llg.register_sm86_low_latency_gemm_shape(7296, 2560)
            llg.register_sm86_low_latency_gemm_shape(2560, 3072)
            self.assertGreater(llg.warm_sm86_low_latency_gemm(dev_idx), 0)

            before = [len(_compiled_kernels(fn, dev_idx)) for fn in fns]
            self.assertTrue(all(cnt > 0 for cnt in before))

            with torch.inference_mode():
                for n, k in ((7296, 2560), (2560, 3072)):
                    w = torch.randn((n, k), device=dev_idx, dtype=torch.bfloat16) * 0.02
                    x = torch.randn((4, k), device=dev_idx, dtype=torch.bfloat16) * 0.25
                    torch.ops.vllm.qwen4_exp_sm86_low_latency_gemm(x, w)
                    del w, x
            torch.cuda.synchronize(dev_idx)

            after = [len(_compiled_kernels(fn, dev_idx)) for fn in fns]
            self.assertEqual(
                before,
                after,
                msg=f"Tiny-tensor warmup did not match real tensor cache keys: {before} -> {after}",
            )
        finally:
            llg._SM86_ACTIVE_SHAPES.clear()
            llg._SM86_ACTIVE_SHAPES.update(saved_shapes)
            torch.cuda.empty_cache()
