# SPDX-License-Identifier: Apache-2.0
"""Unit tests for EP4 Marlin W4A16 MoE config parsing, selection, and isolation."""

from __future__ import annotations

import unittest

try:
    from vllm.merlin import marlin_moe_cfg as cfg_mod
except ModuleNotFoundError:
    cfg_mod = None


HY4_EP4_CFG = (
    "m=1,e=128,topk=16,k=1536,n=1536,g=64x128x2,ack=bitwise;"
    "m=1024-,e=128,topk=16,k=1536,n=1536,bm=48,g=64x128x2,ack=bitwise"
)


@unittest.skipIf(cfg_mod is None, "vllm.merlin.marlin_moe_cfg unavailable")
class MarlinEp4CfgTests(unittest.TestCase):
    """Verify qualified EP4 Marlin MoE rules match Hy4 EP4 and leave EP2/other models untouched."""

    def test_ep4_rules_parse_and_select_expected_shapes(self) -> None:
        rules = cfg_mod.parse_rules(HY4_EP4_CFG)
        self.assertEqual(len(rules), 2)
        self.assertEqual(rules[0].m_lo, 1)
        self.assertEqual(rules[0].m_hi, 1)
        self.assertEqual(rules[1].m_lo, 1024)
        self.assertIsNone(rules[1].m_hi)

        d_dec = cfg_mod.select_override(
            M=1, topk=16, E=128, K=1536, N=1536, w13_shards=2,
            baseline_bm=8, rules=rules,
        )
        self.assertIsNotNone(d_dec)
        self.assertEqual(d_dec.block_size_m, 8)
        self.assertEqual((d_dec.gemm1.thread_k, d_dec.gemm1.thread_n, d_dec.gemm1.blocks_per_sm), (64, 128, 2))
        self.assertEqual(d_dec.gemm2, d_dec.gemm1)

        for m_pf in (1024, 2048):
            d_pf = cfg_mod.select_override(
                M=m_pf, topk=16, E=128, K=1536, N=1536, w13_shards=2,
                baseline_bm=64, rules=rules,
            )
            self.assertIsNotNone(d_pf)
            self.assertEqual(d_pf.block_size_m, 48)
            self.assertEqual((d_pf.gemm1.thread_k, d_pf.gemm1.thread_n, d_pf.gemm1.blocks_per_sm), (64, 128, 2))
            self.assertEqual(d_pf.gemm2, d_pf.gemm1)

        # Intermediate decode/prefill sizes keep native heuristics.
        for m_mid, bm in ((2, 8), (4, 8), (128, 16), (512, 64)):
            self.assertIsNone(
                cfg_mod.select_override(
                    M=m_mid, topk=16, E=128, K=1536, N=1536, w13_shards=2,
                    baseline_bm=bm, rules=rules,
                )
            )

    def test_ep2_ep8_and_non_hy4_shapes_are_untouched(self) -> None:
        rules = cfg_mod.parse_rules(HY4_EP4_CFG)
        other_shapes = (
            (256, 16, 1536, 1536),  # 4-card EP2
            (64, 16, 1536, 1536),   # EP8
            (128, 8, 4096, 1024),   # non-Hy4 MoE
            (256, 8, 4096, 1024),
        )
        for e, topk, k, n in other_shapes:
            for m_est, bm in ((1, 8), (1024, 64)):
                self.assertIsNone(
                    cfg_mod.select_override(
                        M=m_est, topk=topk, E=e, K=k, N=n, w13_shards=2,
                        baseline_bm=bm, rules=rules,
                    )
                )


if __name__ == "__main__":
    unittest.main()
