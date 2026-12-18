# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MERLIN_HY4_SKINNY_GEMM CuTe DSL SM86 dispatch."""

from __future__ import annotations

import os
import types
import unittest
from unittest import mock

try:
    import torch
    import vllm.distributed as vllm_dist
    import vllm.envs as vllm_envs
    import vllm.merlin.envs as merlin_envs
    from vllm.merlin import hy4_bf16_gemm as bf16_gemm
    from vllm.merlin import hy4_skinny_gemm as skinny
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import cuda_unquantized_gemm
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
except ModuleNotFoundError:
    torch = None
    vllm_dist = None
    vllm_envs = None
    merlin_envs = None
    bf16_gemm = None
    skinny = None
    UnquantizedLinearMethod = None
    cuda_unquantized_gemm = None
    ParallelLMHead = None
    UnquantizedEmbeddingMethod = None


@unittest.skipIf(
    torch is None or skinny is None or bf16_gemm is None,
    "torch/vllm not installed in host Python",
)
class Hy4SkinnyGemmTests(unittest.TestCase):
    """Tests for MERLIN_HY4_SKINNY_GEMM env registration, plans, and hooks."""

    def test_env_default_off_and_compile_factor(self) -> None:
        self.assertIn("MERLIN_HY4_SKINNY_GEMM", merlin_envs.MERLIN_ENV)
        self.assertIn("MERLIN_HY4_SKINNY_GEMM", merlin_envs.MERLIN_IGNORED)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_SKINNY_GEMM", None)
            self.assertFalse(merlin_envs.read_registered("MERLIN_HY4_SKINNY_GEMM"))
            factors: dict[str, object] = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertNotIn("MERLIN_HY4_SKINNY_GEMM", factors)
        with mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False):
            self.assertTrue(merlin_envs.read_registered("MERLIN_HY4_SKINNY_GEMM"))
            factors = {}
            merlin_envs.add_merlin_compile_factors(factors)
            self.assertIs(factors.get("MERLIN_HY4_SKINNY_GEMM"), True)

    def test_skinny_plan_invariants(self) -> None:
        self.assertIn((30208, 3072), skinny.HY4_SM86_SKINNY_PLANS)
        self.assertIn((60416, 3072), skinny.HY4_SM86_SKINNY_PLANS)
        for (n, k), m_map in skinny.HY4_SM86_SKINNY_PLANS.items():
            self.assertGreater(n, 0)
            self.assertGreater(k, 0)
            self.assertTrue(m_map)
            for m, cfg in m_map.items():
                self.assertEqual(cfg.static_k, k)
                self.assertEqual(cfg.num_rows, m)
                self.assertGreater(cfg.block_size, 0)
                self.assertGreater(cfg.outputs_per_block, 0)
                self.assertGreater(cfg.vector_width, 0)

    def test_hy4_skinny_enabled_gates(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
        ):
            os.environ.pop("MERLIN_HY4_SKINNY_GEMM", None)
            self.assertFalse(skinny.hy4_skinny_enabled())

        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", True),
        ):
            self.assertFalse(skinny.hy4_skinny_enabled())

        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(
                skinny.current_platform, "get_device_capability", return_value=(8, 0)
            ),
        ):
            self.assertFalse(skinny.hy4_skinny_enabled())

        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(
                skinny.current_platform, "get_device_capability", return_value=(8, 6)
            ),
            mock.patch.object(
                skinny.shape_dynamic_skinny_gemm, "is_available", return_value=True
            ),
        ):
            self.assertTrue(skinny.hy4_skinny_enabled())

    def test_install_wraps_skinny_without_requiring_bf16_gemm(self) -> None:
        weight = torch.empty((1536, 3072), dtype=torch.bfloat16)
        method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
        method._gemm_impl = cuda_unquantized_gemm
        layer = types.SimpleNamespace(
            prefix="model.layers.0.mlp.routed_expert_down_proj",
            quant_method=method,
            weight=weight,
        )
        owner = types.SimpleNamespace(
            modules=lambda: [layer],
            mla_attn=types.SimpleNamespace(),
        )

        # Off: no-op.
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MERLIN_HY4_BF16_GEMM", None)
            os.environ.pop("MERLIN_HY4_SKINNY_GEMM", None)
            bf16_gemm.install(owner)
        self.assertIs(method._gemm_impl, cuda_unquantized_gemm)

        # Skinny on, BF16_GEMM off: still wraps and preserves stock callable.
        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(
                skinny.current_platform, "get_device_capability", return_value=(8, 6)
            ),
            mock.patch.object(
                skinny.shape_dynamic_skinny_gemm, "is_available", return_value=True
            ),
            mock.patch.object(skinny, "request_warmup_for_weight") as warm_mock,
            mock.patch.object(vllm_dist, "get_tensor_model_parallel_world_size", return_value=4),
        ):
            os.environ.pop("MERLIN_HY4_BF16_GEMM", None)
            bf16_gemm.install(owner)

        self.assertIsNot(method._gemm_impl, cuda_unquantized_gemm)
        self.assertIs(method._gemm_impl._hy4_bf16_gemm_wrapped, cuda_unquantized_gemm)
        self.assertFalse(hasattr(owner.mla_attn, "_hy4_bf16_gemm"))
        warm_mock.assert_called_once_with(weight)

    def test_install_lm_head_replaces_quant_method_when_enabled(self) -> None:
        lm_head = mock.MagicMock(spec=ParallelLMHead)
        orig_method = UnquantizedEmbeddingMethod.__new__(UnquantizedEmbeddingMethod)
        lm_head.quant_method = orig_method
        lm_head.weight = torch.empty((30208, 3072), dtype=torch.bfloat16)
        module = types.SimpleNamespace(modules=lambda: [lm_head])

        with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
        ):
            os.environ.pop("MERLIN_HY4_SKINNY_GEMM", None)
            skinny.install_lm_head(module)
        self.assertIs(lm_head.quant_method, orig_method)

        with (
            mock.patch.dict(os.environ, {"MERLIN_HY4_SKINNY_GEMM": "1"}, clear=False),
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(
                skinny.current_platform, "get_device_capability", return_value=(8, 6)
            ),
            mock.patch.object(
                skinny.shape_dynamic_skinny_gemm, "is_available", return_value=True
            ),
            mock.patch.object(skinny, "request_warmup_for_weight") as warm_mock,
        ):
            skinny.install_lm_head(module)
        self.assertIsInstance(lm_head.quant_method, skinny.Hy4Sm86SkinnyEmbeddingMethod)
        warm_mock.assert_called_once_with(lm_head.weight)
