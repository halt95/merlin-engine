# SPDX-License-Identifier: Apache-2.0
"""Unit and sm_86 CUDA parity tests for vllm.merlin.hy4_bf16_gemm."""

from __future__ import annotations

import types
import unittest
from unittest import mock

try:
    import torch
    import vllm.envs as vllm_envs
    from vllm.merlin import hy4_bf16_gemm as gemm
except ModuleNotFoundError:
    torch = None
    vllm_envs = None
    gemm = None


def _is_sm86() -> bool:
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (8, 6)
    )


@unittest.skipIf(torch is None or gemm is None, "torch/vllm not installed in host Python")
class Hy4Bf16GemmTests(unittest.TestCase):
    """Tests for ``vllm.merlin.hy4_bf16_gemm`` gating, routes, and sm_86 parity."""

    def test_inert_reason_allows_sm86_regardless_of_tp_and_rejects_other_arches(self) -> None:
        with (
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
        ):
            self.assertIsNone(gemm.inert_reason())

        for cap in ((8, 0), (8, 9), (9, 0)):
            with (
                mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=cap),
            ):
                reason = gemm.inert_reason()
                self.assertIsNotNone(reason)
                self.assertIn("not sm_86", reason)

        with mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", True):
            reason = gemm.inert_reason()
            self.assertIsNotNone(reason)
            self.assertIn("batch-invariant", reason)

    def test_route_table_invariants_and_rejected_shapes(self) -> None:
        for (m, n, k), splits in gemm.LINEAR_ROUTES.items():
            if splits is not None:
                self.assertTrue(1 <= m <= 16, f"unexpected M={m} in {(m, n, k)}")
                self.assertIsInstance(splits, int)
                self.assertGreater(splits, 0)

        for (h, m, n, k), splits in gemm.BMM_ROUTES.items():
            if splits is not None:
                self.assertTrue(1 <= m <= 16, f"unexpected M={m} in {(h, m, n, k)}")
                self.assertIsInstance(splits, int)
                self.assertGreater(splits, 0)

        # Historically rejected #bar / #slower shapes must stay stock (None).
        for m in (4, 6, 8, 12, 16):
            self.assertIsNone(gemm.LINEAR_ROUTES[(m, 3072, 1536)])
            self.assertIsNone(gemm.LINEAR_ROUTES[(m, 3072, 768)])
            self.assertIsNone(gemm.LINEAR_ROUTES[(m, 1024, 3072)])
            self.assertIsNone(gemm.LINEAR_ROUTES[(m, 2048, 1024)])
            self.assertIsNone(gemm.BMM_ROUTES[(16, m, 256, 512)])
            self.assertIsNone(gemm.BMM_ROUTES[(32, m, 256, 512)])
        self.assertIsNone(gemm.LINEAR_ROUTES[(6, 1536, 3072)])

        # Expected active TP4 routes.
        for m in (4, 6, 8, 12, 16):
            self.assertIsNotNone(gemm.LINEAR_ROUTES[(m, 768, 3072)])
            self.assertIsNotNone(gemm.LINEAR_ROUTES[(m, 3072, 384)])
            self.assertIsNotNone(gemm.LINEAR_ROUTES[(m, 576, 3072)])
            self.assertIsNotNone(gemm.LINEAR_ROUTES[(m, 128, 3072)])
            self.assertIsNotNone(gemm.LINEAR_ROUTES[(m, 16, 3072)])
            self.assertEqual(gemm.BMM_ROUTES[(16, m, 512, 192)], 1)
            self.assertEqual(gemm.BMM_ROUTES[(32, m, 512, 192)], 1)

    def test_linear_split_guards_non_contiguous_bias_and_unrouted(self) -> None:
        with mock.patch.object(gemm, "_bf16_cuda", return_value=True):
            x = torch.empty((4, 3072), dtype=torch.bfloat16)
            w = torch.empty((576, 3072), dtype=torch.bfloat16)
            self.assertEqual(gemm.linear_split(x, w), gemm.LINEAR_ROUTES[(4, 576, 3072)])
            self.assertIsNone(
                gemm.linear_split(x, w, bias=torch.empty((576,), dtype=torch.bfloat16))
            )
            self.assertIsNone(gemm.linear_split(x, w.t().contiguous().t()))
            self.assertIsNone(
                gemm.linear_split(
                    torch.empty((5, 3072), dtype=torch.bfloat16),
                    w,
                )
            )

    @unittest.skipUnless(_is_sm86(), "CUDA sm_86 GPU required for BF16 GEMM parity")
    def test_active_routes_cuda_parity_vs_fp32_reference(self) -> None:
        torch.manual_seed(7)
        device = torch.device("cuda")

        for (m, n, k), splits in gemm.LINEAR_ROUTES.items():
            if splits is None:
                continue
            x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * (k ** -0.25)
            w = torch.randn((n, k), dtype=torch.bfloat16, device=device) * (k ** -0.25)
            ref = torch.matmul(x.float(), w.float().t())
            stock = torch.nn.functional.linear(x, w)
            cand = gemm.linear(x, w, splits)
            self.assertTrue(torch.isfinite(cand).all(), f"non-finite linear {(m, n, k)}")
            stock_err = (stock.float() - ref).abs().max().item()
            cand_err = (cand.float() - ref).abs().max().item()
            self.assertLessEqual(
                cand_err,
                max(2.0 * stock_err, 1e-2),
                f"linear parity exceeded for {(m, n, k)} splits={splits}: {cand_err} vs {stock_err}",
            )

        for (h, m, n, k), splits in gemm.BMM_ROUTES.items():
            if splits is None:
                continue
            x = torch.randn((h, m, k), dtype=torch.bfloat16, device=device) * (k ** -0.25)
            w = torch.randn((h, k, n), dtype=torch.bfloat16, device=device) * (k ** -0.25)
            ref = torch.bmm(x.float(), w.float())
            stock = torch.bmm(x, w)
            cand = torch.empty((h, m, n), dtype=torch.bfloat16, device=device)
            gemm.bmm(x, w, out=cand, enabled=True)
            self.assertTrue(torch.isfinite(cand).all(), f"non-finite bmm {(h, m, n, k)}")
            stock_err = (stock.float() - ref).abs().max().item()
            cand_err = (cand.float() - ref).abs().max().item()
            self.assertLessEqual(
                cand_err,
                max(2.0 * stock_err, 1e-2),
                f"bmm parity exceeded for {(h, m, n, k)} splits={splits}: {cand_err} vs {stock_err}",
            )
