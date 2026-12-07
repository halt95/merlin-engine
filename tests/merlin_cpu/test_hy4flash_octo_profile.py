# SPDX-License-Identifier: Apache-2.0
"""Registry validation and launch-plan tests for the promoted hy4flash-octo-3090 profile."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_TOOLS_MERLIN = Path(__file__).resolve().parents[2] / "tools" / "merlin"
if str(_TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(_TOOLS_MERLIN))

import launch  # noqa: E402
import preflight  # noqa: E402
import registry  # noqa: E402


_REPO_ROOT = Path(__file__).resolve().parents[2]
_OCTO_BENCH_CARD = "models/hy4flash/benchmarks/2026-12-06-octo-3090/BENCH-CARD.md"
_OCTO_PHASE5_BENCH_CARD = "models/hy4flash/benchmarks/2026-12-07-octo-3090-phase5/BENCH-CARD.md"


class Hy4FlashOctoProfileTests(unittest.TestCase):
    """Ensure hy4flash-octo-3090 validates cleanly and leaves non-octo rows untouched."""

    def test_registries_validate_cleanly(self) -> None:
        for name in ("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini"):
            with self.subTest(registry=name):
                self.assertEqual(registry.validate_registry(registry.load_registry(name)), [])

    def test_octo_defaults_apply_and_allow_opt_outs_without_touching_quad(self) -> None:
        reg = registry.load_registry("hy4flash")
        by_id = {p["id"]: p for p in reg["profiles"]}
        octo = by_id["hy4flash-octo-3090"]
        quad = by_id["hy4flash-quad-3090"]
        ada = by_id["hy4flash-4x48g-tp2pp2-sm89"]

        self.assertEqual(octo["status"], "testing")
        self.assertEqual(octo["match"].get("testing_gpu_names"), ["RTX 3090$", "RTX 3090 Ti$"])
        self.assertEqual(octo["serve"]["kv_cache_memory"], 8_200_000_000)
        self.assertEqual(octo["capacity"]["estimate"], False)
        self.assertEqual(octo["capacity"]["kv_blocks"], 32552)
        self.assertEqual(octo["capacity"]["pool_tokens"], 3147661)
        self.assertEqual(octo["capacity"]["fit_131k"], 17)
        self.assertEqual(octo["capacity"]["fit_262k"], 10)
        self.assertEqual(octo["capacity"]["fit_1m"], 3)

        self.assertEqual(quad["serve"]["kv_cache_memory"], 1_600_000_000)
        for p_other in (quad, ada):
            self.assertNotIn("MERLIN_HY4_SPARSE_PREFILL", p_other.get("env", {}))
            self.assertNotIn("MERLIN_MARLIN_MOE_CFG", p_other.get("env", {}))
            self.assertNotIn("MERLIN_HY4_TARGET_ARGMAX", p_other.get("env", {}))
            self.assertNotIn("MERLIN_HY4_PREFILL_ATTN", p_other.get("env", {}))

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            (ckpt / "config.json").write_text(
                json.dumps({"text_config": {"engram_fp8_embedding": True}}),
                encoding="utf-8",
            )
            plan = launch.build(
                "hy4flash", "hy4flash-octo-3090", td,
                {"GPUS": "0,1,3,4,5,6,7,8"}, [],
            )
            self.assertEqual(plan.env.get("AUTO_TOPO"), "1")
            self.assertEqual(plan.env.get("VLLM_MERLIN_PP_DECODE_BALANCE"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_TARGET_ARGMAX"), "1")
            self.assertEqual(plan.env.get("MERLIN_LATENT_IPC"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_PAIR_REDUCE"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_FUSE_IHC"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_FUSED_ROUTER"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_INDEXER_FAST2"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_INDEXER_TILED_SCORER"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_INDEXER_RADIX_SELECT"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_PREFILL_ATTN"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_PREFILL_WORKSPACE"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_SPARSE_DECODE"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_SPARSE_DECODE_P_MODE"), "input")
            self.assertEqual(plan.env.get("MERLIN_HY4_SPARSE_SPLIT_32"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_SPARSE_PREFILL"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_BF16_GEMM"), "1")
            self.assertEqual(plan.env.get("MERLIN_HY4_GATE_FP32"), "0")
            self.assertIn("m=1,e=128", plan.env.get("MERLIN_MARLIN_MOE_CFG", ""))
            # Multi-GPU AUTO_TOPO plan wiring comes from PR 1 (tools/merlin/topo_order.py).
            if (_TOOLS_MERLIN / "topo_order.py").is_file():
                self.assertTrue(plan.topo.get("on"))

            plan_opt_out = launch.build(
                "hy4flash", "hy4flash-octo-3090", td,
                {
                    "GPUS": "0,1,3,4,5,6,7,8",
                    "AUTO_TOPO": "0",
                    "MERLIN_HY4_TARGET_ARGMAX": "0",
                    "MERLIN_HY4_PREFILL_ATTN": "0",
                    "MERLIN_HY4_SPARSE_PREFILL": "0",
                    "MERLIN_HY4_INDEXER_RADIX_SELECT": "0",
                    "MERLIN_MARLIN_MOE_CFG": "",
                },
                [],
            )
            self.assertEqual(plan_opt_out.env.get("AUTO_TOPO"), "0")
            self.assertEqual(plan_opt_out.env.get("MERLIN_HY4_TARGET_ARGMAX"), "0")
            self.assertEqual(plan_opt_out.env.get("MERLIN_HY4_PREFILL_ATTN"), "0")
            self.assertEqual(plan_opt_out.env.get("MERLIN_HY4_SPARSE_PREFILL"), "0")
            self.assertEqual(plan_opt_out.env.get("MERLIN_HY4_INDEXER_RADIX_SELECT"), "0")
            self.assertNotIn("MERLIN_MARLIN_MOE_CFG", plan_opt_out.env)
            self.assertEqual(plan_opt_out.topo, {})

    def test_octo_bench_card_and_preflight_simulation(self) -> None:
        reg = registry.load_registry("hy4flash")
        by_id = {p["id"]: p for p in reg["profiles"]}
        octo = by_id["hy4flash-octo-3090"]

        for card_rel in (_OCTO_BENCH_CARD, _OCTO_PHASE5_BENCH_CARD):
            bench_card = _REPO_ROOT / card_rel
            self.assertTrue(bench_card.is_file(), f"missing bench card: {bench_card}")
            self.assertTrue(any(card_rel in entry for entry in octo.get("evidence", [])))

        for spec in ("8x3090:ram=256", "7x3090+1x3090ti:ram=256"):
            with self.subTest(spec=spec):
                rep = preflight.evaluate(preflight.simulate(spec), reg, model="hy4flash")
                self.assertEqual(rep.exit_code, 0)
                self.assertEqual(rep.profile_id, "hy4flash-octo-3090")
                self.assertEqual(rep.status, "testing")
                self.assertIsNotNone(rep.capacity)
                self.assertIs(rep.capacity["estimate"], False)
                self.assertEqual(rep.capacity["pool_tokens"], 3147661)

        rep_quad = preflight.evaluate(preflight.simulate("4x3090:ram=256"), reg, model="hy4flash")
        self.assertEqual(rep_quad.exit_code, 0)
        self.assertEqual(rep_quad.profile_id, "hy4flash-quad-3090")
        self.assertEqual(rep_quad.status, "testing")

        rep_a5000 = preflight.evaluate(preflight.simulate("8xa5000:ram=256"), reg, model="hy4flash")
        self.assertEqual(rep_a5000.exit_code, 0)
        self.assertEqual(rep_a5000.profile_id, "hy4flash-octo-3090")
        self.assertEqual(rep_a5000.status, "untested")
        self.assertTrue(any(f.code == "testing-hw" for f in rep_a5000.findings))


if __name__ == "__main__":
    unittest.main()
