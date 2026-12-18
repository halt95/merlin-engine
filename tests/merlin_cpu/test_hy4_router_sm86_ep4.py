# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SM86 gate GEMV tuning and EP=4 router/down overlap."""

from __future__ import annotations

import types
import unittest
from unittest import mock

try:
    import torch
    import vllm.envs as vllm_envs
    from vllm.merlin import hy4_fused_router_kernel as router_kernel
    from vllm.merlin import hy4_router_overlap as overlap
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import default_unquantized_gemm
except ModuleNotFoundError:
    torch = None
    vllm_envs = None
    router_kernel = None
    overlap = None
    UnquantizedLinearMethod = None
    default_unquantized_gemm = None


@unittest.skipIf(
    torch is None or router_kernel is None or overlap is None,
    "torch/vllm not installed in host Python",
)
class Hy4RouterSm86Ep4Tests(unittest.TestCase):
    """Verify _select_gate_cfg SM86 tiers and EP=2/EP=4 overlap gating."""

    def test_select_gate_cfg_tiers(self) -> None:
        expected = {
            1: (1, 1024, 8),
            2: (2, 1024, 4),
            3: (4, 1024, 4),
            4: (4, 1024, 4),
            5: (8, 512, 4),
            6: (8, 512, 4),
            8: (8, 512, 4),
            9: (16, 256, 4),
            16: (8, 512, 8),
            24: (8, 512, 4),
            32: (16, 256, 4),
            64: (16, 256, 4),
        }
        for rows, cfg in expected.items():
            bm, bk, warps = router_kernel._select_gate_cfg(rows)
            self.assertEqual((bm, bk, warps), cfg, f"rows={rows}")
            self.assertEqual(3072 % bk, 0, f"bk={bk} must divide 3072")

    def _make_owner(self, ep_size: int) -> object:
        method = UnquantizedLinearMethod.__new__(UnquantizedLinearMethod)
        method._gemm_impl = default_unquantized_gemm
        weight = mock.MagicMock()
        weight.is_cuda = True
        weight.dtype = torch.bfloat16
        weight.shape = (1536, 3072)
        weight.device = "cuda:0"
        down = types.SimpleNamespace(quant_method=method, weight=weight)
        moe_config = types.SimpleNamespace(
            tp_size=1,
            ep_size=ep_size,
            dp_size=1,
            pcp_size=1,
            is_sequence_parallel=False,
        )
        experts = types.SimpleNamespace(moe_config=moe_config, enable_dbo=False)
        return types.SimpleNamespace(routed_expert_down_proj=down, experts=experts)

    def test_stand_down_reason_allows_ep2_and_ep4_only(self) -> None:
        for ep_size in (2, 4):
            owner = self._make_owner(ep_size)
            with (
                mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
                mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(8, 6)
                ),
            ):
                self.assertIsNone(
                    overlap.stand_down_reason(owner), f"ep_size={ep_size}"
                )

        for ep_size in (1, 8):
            owner = self._make_owner(ep_size)
            with (
                mock.patch.object(vllm_envs, "VLLM_BATCH_INVARIANT", False),
                mock.patch.object(torch, "version", types.SimpleNamespace(hip=None)),
                mock.patch.object(
                    torch.cuda, "get_device_capability", return_value=(8, 6)
                ),
            ):
                reason = overlap.stand_down_reason(owner)
                self.assertIsNotNone(reason, f"ep_size={ep_size}")
                self.assertIn("ep={2,4}", reason)
