# SPDX-License-Identifier: Apache-2.0
"""CPU/GPU unit tests for widened Hy4 attention_gate TP widths."""

from __future__ import annotations

import unittest

try:
    import torch
    from vllm.merlin import hy4_residual_fusion as rf
except ModuleNotFoundError:
    torch = None
    rf = None


@unittest.skipIf(torch is None or rf is None, "torch/vllm not installed in host Python")
class Hy4ResidualFusionTests(unittest.TestCase):
    """Tests for ``vllm.merlin.hy4_residual_fusion``."""

    def test_attention_gate_supports_tp1_tp2_tp4_tp8_widths(self) -> None:
        if not torch.cuda.is_available():
            self.assertEqual(
                rf._attention_reason(
                    torch.empty((4, 2048), dtype=torch.bfloat16),
                    torch.empty((4, 2048), dtype=torch.bfloat16),
                ),
                "not_cuda_or_noncontiguous",
            )
            self.assertEqual(
                rf._attention_reason(
                    torch.empty((4, 1536), dtype=torch.bfloat16),
                    torch.empty((4, 1536), dtype=torch.bfloat16),
                ),
                "width",
            )
            return

        dev = torch.device("cuda")
        for width in (1024, 2048, 4096, 8192):
            for m in (1, 4, 17, 32, 64):
                out = torch.empty((m, width), dtype=torch.bfloat16, device=dev)
                gate = torch.empty((m, width), dtype=torch.bfloat16, device=dev)
                self.assertTrue(
                    rf.attention_supported(out, gate),
                    f"expected width={width}, M={m} to be supported",
                )


if __name__ == "__main__":
    unittest.main()
