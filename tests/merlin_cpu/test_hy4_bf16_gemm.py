# SPDX-License-Identifier: Apache-2.0
"""Unit and sm_86 CUDA parity tests for TP4-scoped vllm.merlin.hy4_bf16_gemm."""

from __future__ import annotations

import sys
import types
import unittest
from unittest import mock

try:
    import torch
    import vllm.distributed as vllm_dist
    import vllm.envs as vllm_envs
    import vllm.merlin.envs as merlin_envs
    import vllm.merlin.stock_gemm as stock_gemm
    from vllm.merlin import hy4_bf16_gemm as gemm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import cuda_unquantized_gemm
except ModuleNotFoundError:
    torch = None
    vllm_dist = None
    vllm_envs = None
    merlin_envs = None
    stock_gemm = None
    gemm = None
    UnquantizedLinearMethod = None
    cuda_unquantized_gemm = None


def _is_sm86() -> bool:
    return (
        torch is not None
        and torch.cuda.is_available()
        and torch.version.hip is None
        and torch.cuda.get_device_capability() == (8, 6)
    )


@unittest.skipIf(torch is None or gemm is None, "torch/vllm not installed in host Python")
class Hy4Bf16GemmTests(unittest.TestCase):
    """Tests for ``vllm.merlin.hy4_bf16_gemm`` TP2/TP4 scoping and sm_86 parity."""

    def test_inert_reason_allows_tp2_and_tp4_only_on_sm86(self) -> None:
        for tp in (2, 4):
            with (
                mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
                mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
                mock.patch.object(vllm_dist, "get_tensor_model_parallel_world_size", return_value=tp),
            ):
                self.assertIsNone(gemm.inert_reason())

        with (
            mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            mock.patch.object(vllm_dist, "get_tensor_model_parallel_world_size", return_value=8),
        ):
            reason = gemm.inert_reason()
            self.assertIsNotNone(reason)
            self.assertIn("not 2 or 4", reason)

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

    def test_tp2_tables_preserve_stock_and_tp4_routes_invariants(self) -> None:
        lin2, bmm2 = gemm.routes_for_tp(2)
        self.assertIs(lin2, gemm.LINEAR_ROUTES)
        self.assertIs(bmm2, gemm.BMM_ROUTES)
        self.assertEqual(gemm.routed_rows(2), (7, 4))

        lin4, bmm4 = gemm.routes_for_tp(4)
        for (m, n, k), splits in lin4.items():
            if splits is not None:
                self.assertTrue(1 <= m <= 32, f"unexpected M={m} in {(m, n, k)}")
                self.assertIsInstance(splits, int)
                self.assertGreater(splits, 0)

        for (h, m, n, k), splits in bmm4.items():
            if splits is not None:
                self.assertTrue(1 <= m <= 32, f"unexpected M={m} in {(h, m, n, k)}")
                self.assertIsInstance(splits, int)
                self.assertGreater(splits, 0)

        # Historically rejected #bar / #slower shapes must stay stock (None).
        for m in (4, 6, 8, 12, 16, 24, 32):
            self.assertIsNone(lin4[(m, 3072, 1536)])
            self.assertIsNone(lin4[(m, 2048, 1024)])
            self.assertIsNone(bmm4[(16, m, 256, 512)])
        for m in (4, 6, 8, 12, 16):
            self.assertIsNone(lin4[(m, 1024, 3072)])
        for m in (24, 32):
            self.assertIsNone(lin4[(m, 3072, 384)])
        self.assertIsNone(lin4[(6, 1536, 3072)])
        self.assertIsNone(lin4[(32, 1536, 3072)])

        # Expected active TP4 / TP4+DCP2 / BM=32 routes.
        for m in (4, 6, 8, 12, 16, 24, 32):
            self.assertIsNotNone(lin4[(m, 768, 3072)])
            self.assertIsNotNone(lin4[(m, 576, 3072)])
            self.assertIsNotNone(lin4[(m, 128, 3072)])
            self.assertIsNotNone(lin4[(m, 16, 3072)])
            self.assertEqual(bmm4[(8, m, 512, 192)], 1)
            self.assertEqual(bmm4[(8, m, 256, 512)], 4)
            self.assertEqual(bmm4[(16, m, 512, 192)], 1)
        for m in (4, 6, 8, 12, 16):
            self.assertIsNotNone(lin4[(m, 3072, 384)])
        for m in (24, 32):
            self.assertEqual(lin4[(m, 1024, 3072)], 12)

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

    def test_install_wraps_cuda_unquantized_gemm_and_scopes_tp4_routes(self) -> None:
        method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
        method._gemm_impl = cuda_unquantized_gemm
        layer = types.SimpleNamespace(
            prefix="model.layers.0.self_attn.kv_a_proj_with_mqa",
            quant_method=method,
            weight=torch.empty((576, 3072), dtype=torch.bfloat16),
        )
        owner = types.SimpleNamespace(
            modules=lambda: [layer],
            mla_attn=types.SimpleNamespace(),
        )
        fake_kernels = types.ModuleType("vllm.merlin.hy4_bf16_gemm_kernels")
        with (
            mock.patch.dict(sys.modules, {"vllm.merlin.hy4_bf16_gemm_kernels": fake_kernels}),
            mock.patch.object(merlin_envs, "read_registered", return_value=True),
            mock.patch.object(gemm, "inert_reason", return_value=None),
            mock.patch.object(vllm_dist, "get_tensor_model_parallel_world_size", return_value=4),
            mock.patch.object(stock_gemm, "is_stock_unquantized_gemm", return_value=True) as mock_is_stock,
            mock.patch.object(gemm, "_ACTIVE_LINEAR_ROUTES", gemm.LINEAR_ROUTES),
            mock.patch.object(gemm, "_ACTIVE_BMM_ROUTES", gemm.BMM_ROUTES),
            mock.patch.object(gemm, "_LOGGED", True),
        ):
            gemm.install(owner)
            self.assertIs(gemm._ACTIVE_LINEAR_ROUTES, gemm.TP4_LINEAR_ROUTES)
            self.assertIs(gemm._ACTIVE_BMM_ROUTES, gemm.TP4_BMM_ROUTES)
            self.assertTrue(owner.mla_attn._hy4_bf16_gemm)
            self.assertIs(getattr(method._gemm_impl, "_hy4_bf16_gemm_wrapped", None), cuda_unquantized_gemm)
            mock_is_stock.assert_called_once_with(cuda_unquantized_gemm, layer.weight)

            with mock.patch.object(gemm, "_bf16_cuda", return_value=True):
                x24 = torch.empty((24, 3072), dtype=torch.bfloat16)
                w_qa = torch.empty((1024, 3072), dtype=torch.bfloat16)
                with mock.patch.object(gemm, "linear", return_value="tp4_routed") as mock_lin:
                    self.assertEqual(method._gemm_impl(layer, x24, w_qa, None), "tp4_routed")
                    mock_lin.assert_called_once_with(x24, w_qa, 12)

    def test_bmm_transpose_gate_preserves_stock_and_opt_in_dispatch(self) -> None:
        torch.manual_seed(11)
        x = torch.randn((8, 4, 512), dtype=torch.bfloat16)
        w = torch.randn((8, 512, 128), dtype=torch.bfloat16)
        gate = torch.randn((4, 8 * 128), dtype=torch.bfloat16)
        ref = torch.bmm(x, w).transpose(0, 1).reshape(4, 8 * 128) * gate.sigmoid()
        stock_out = gemm.bmm_transpose_gate(x, w, gate, enabled=False, fuse_gate=False)
        self.assertTrue(torch.allclose(stock_out, ref, atol=1e-2, rtol=1e-2))

        with (
            mock.patch.object(gemm, "_ACTIVE_BMM_ROUTES", gemm.TP4_BMM_ROUTES),
            mock.patch.object(gemm, "bmm", wraps=gemm.bmm) as mock_bmm,
        ):
            opt_out = gemm.bmm_transpose_gate(x, w, gate, enabled=True, fuse_gate=False)
            self.assertEqual(mock_bmm.call_count, 1)
            self.assertTrue(opt_out.shape == (4, 8 * 128))

    @unittest.skipUnless(_is_sm86(), "CUDA sm_86 GPU required for BF16 GEMM parity")
    def test_active_routes_cuda_parity_vs_fp32_reference(self) -> None:
        torch.manual_seed(7)
        device = torch.device("cuda")

        for lin_tbl in (gemm.LINEAR_ROUTES, gemm.TP4_LINEAR_ROUTES):
            for (m, n, k), splits in lin_tbl.items():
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

        for bmm_tbl in (gemm.BMM_ROUTES, gemm.TP4_BMM_ROUTES):
            for (h, m, n, k), splits in bmm_tbl.items():
                if splits is None:
                    continue
                x = torch.randn((h, m, k), dtype=torch.bfloat16, device=device) * (k ** -0.25)
                w = torch.randn((h, k, n), dtype=torch.bfloat16, device=device) * (k ** -0.25)
                ref = torch.bmm(x.float(), w.float())
                stock = torch.bmm(x, w)
                cand = torch.empty((h, m, n), dtype=torch.bfloat16, device=device)
                gemm.bmm(x, w, out=cand, bmm_routes=bmm_tbl, enabled=True)
                self.assertTrue(torch.isfinite(cand).all(), f"non-finite bmm {(h, m, n, k)}")
                stock_err = (stock.float() - ref).abs().max().item()
                cand_err = (cand.float() - ref).abs().max().item()
                self.assertLessEqual(
                    cand_err,
                    max(2.0 * stock_err, 1e-2),
                    f"bmm parity exceeded for {(h, m, n, k)} splits={splits}: {cand_err} vs {stock_err}",
                )
