# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
from __future__ import annotations

import unittest

try:
    from vllm.merlin import marlin_moe_cfg as cfg_mod
except ModuleNotFoundError:
    cfg_mod = None


@unittest.skipIf(cfg_mod is None, "vllm.merlin.marlin_moe_cfg unavailable")
class MarlinMoeCfgBitsTests(unittest.TestCase):
    def test_bits_filter_scopes_rules_by_weight_width(self) -> None:
        cfg_str = (
            "m=256-524,e=128,topk=8,k=2048,n=512,bits=4,bm=16,g=64x128x3,ack=bitwise;"
            "m=256-524,e=128,topk=8,k=2048,n=512,bits=8,bm=16,g=128x64x2,ack=bitwise;"
            "m=1024-,e=128,topk=8,k=2048,n=512,bm=32,g1=64x256x1,g2=64x128x2,ack=bitwise"
        )
        rules = cfg_mod.parse_rules(cfg_str)
        self.assertEqual((rules[0].bits, rules[1].bits, rules[2].bits), (4, 8, None))

        d4 = cfg_mod.select_override(
            M=524, topk=8, E=128, K=2048, N=512, w13_shards=2,
            baseline_bm=32, num_bits=4, rules=rules,
        )
        self.assertIsNotNone(d4)
        self.assertEqual((d4.gemm1.thread_k, d4.gemm1.thread_n, d4.gemm1.blocks_per_sm), (64, 128, 3))

        d8 = cfg_mod.select_override(
            M=524, topk=8, E=128, K=2048, N=512, w13_shards=2,
            baseline_bm=32, num_bits=8, rules=rules,
        )
        self.assertIsNotNone(d8)
        self.assertEqual((d8.gemm1.thread_k, d8.gemm1.thread_n, d8.gemm1.blocks_per_sm), (128, 64, 2))

        bits4_only = cfg_mod.parse_rules(
            "m=256-524,e=128,topk=8,k=2048,n=512,bits=4,bm=16,g=64x128x3,ack=bitwise"
        )
        self.assertIsNone(
            cfg_mod.select_override(
                M=524, topk=8, E=128, K=2048, N=512, w13_shards=2,
                baseline_bm=32, num_bits=8, rules=bits4_only,
            )
        )
        self.assertIsNone(
            cfg_mod.select_override(
                M=524, topk=8, E=128, K=2048, N=512, w13_shards=2,
                baseline_bm=32, num_bits=None, rules=bits4_only,
            )
        )

        for nb in (4, 8, None):
            d_unfiltered = cfg_mod.select_override(
                M=1024, topk=8, E=128, K=2048, N=512, w13_shards=2,
                baseline_bm=64, num_bits=nb, rules=rules,
            )
            self.assertIsNotNone(d_unfiltered)
            self.assertEqual(d_unfiltered.block_size_m, 32)

        for bad in ("2", "16"):
            with self.assertRaises(ValueError):
                cfg_mod.parse_rules(f"m=1,bits={bad},bm=16,ack=bitwise")


if __name__ == "__main__":
    unittest.main()
