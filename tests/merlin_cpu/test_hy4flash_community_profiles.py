"""CPU tests for Hy4-Flash community validation profile updates (Tier 1)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_MERLIN = REPO_ROOT / "tools" / "merlin"
if str(TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(TOOLS_MERLIN))

import preflight as P  # noqa: E402
import registry as R  # noqa: E402


EXPECTED_CARDS = {
    "hy4flash-quad-3090-nop2p": "models/hy4flash/benchmarks/2026-12-06-quad-3090-nop2p/BENCH-CARD.md",
    "hy4flash-quad-3090-seats16": "models/hy4flash/benchmarks/2026-12-06-quad-3090-seats16/BENCH-CARD.md",
    "hy4flash-quad-3090-1m": "models/hy4flash/benchmarks/2026-12-06-quad-3090-1m/BENCH-CARD.md",
    "hy4flash-4x48g-tp2pp2-sm89": "models/hy4flash/benchmarks/2026-12-06-4x48g-tp2pp2-sm89/BENCH-CARD.md",
    "hy4flash-8x48g-tp4pp2-sm89": "models/hy4flash/benchmarks/2026-12-06-8x48g-tp4pp2-sm89/BENCH-CARD.md",
}


class Hy4FlashCommunityProfilesTests(unittest.TestCase):
    """Validate Tier 1 community-tested Hy4-Flash profile metadata and preflight behavior."""

    def test_all_registries_validate_cleanly(self) -> None:
        for model in ("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini"):
            with self.subTest(model=model):
                reg = R.load_registry(model)
                self.assertEqual(R.validate_registry(reg), [])

    def test_profile_states_pins_cards_and_disjoint_siblings(self) -> None:
        reg = json.loads((TOOLS_MERLIN / "profiles" / "hy4flash.json").read_text(encoding="utf-8"))
        by_id = {p["id"]: p for p in reg["profiles"]}

        # Keep PR #24 targets (octo) and default quad untouched.
        self.assertEqual(by_id["hy4flash-octo-3090"]["status"], "untested")
        self.assertEqual(by_id["hy4flash-octo-3090"]["serve"]["kv_cache_memory"], 10800000000)
        self.assertEqual(by_id["hy4flash-quad-3090"]["status"], "testing")
        self.assertEqual(by_id["hy4flash-quad-3090"]["serve"]["kv_cache_memory"], 1600000000)

        # Bench cards exist on disk and are cited in profile evidence.
        for pid, rel_path in EXPECTED_CARDS.items():
            with self.subTest(profile=pid):
                self.assertTrue((REPO_ROOT / rel_path).is_file(), f"missing {rel_path}")
                ev_text = "\n".join(by_id[pid].get("evidence") or [])
                self.assertIn(rel_path, ev_text)

        # nop2p promoted cleanly on RTX A5000$.
        nop2p = by_id["hy4flash-quad-3090-nop2p"]
        self.assertEqual(nop2p["status"], "testing")
        self.assertEqual(nop2p["match"]["testing_gpu_names"], ["RTX A5000$"])
        self.assertFalse(nop2p["capacity"]["estimate"])
        self.assertEqual(nop2p["capacity"]["pool_tokens"], 609398)

        # seats16 breached the 524 MiB safety floor (417 MiB) and stays untested.
        seats16 = by_id["hy4flash-quad-3090-seats16"]
        self.assertEqual(seats16["status"], "untested")
        self.assertNotIn("testing_gpu_names", seats16["match"])
        self.assertTrue(seats16["capacity"]["estimate"])

        # 1m promoted on RTX A5000$ with on-the-fly RoPE freeing ~256 MiB.
        row_1m = by_id["hy4flash-quad-3090-1m"]
        self.assertEqual(row_1m["status"], "testing")
        self.assertEqual(row_1m["match"]["testing_gpu_names"], ["RTX A5000$"])
        self.assertEqual(row_1m["env"].get("MERLIN_HY4_ROPE_ON_THE_FLY"), "1")
        self.assertFalse(row_1m["capacity"]["estimate"])
        self.assertEqual(row_1m["capacity"]["pool_tokens"], 1057477)

        # L40S ECC-on 48 GB sm_89 rows lowered to safe 18.0 GB / 28.0 GB pins.
        sm89_4 = by_id["hy4flash-4x48g-tp2pp2-sm89"]
        self.assertEqual(sm89_4["status"], "testing")
        self.assertEqual(sm89_4["match"]["testing_gpu_names"], ["L40S$"])
        self.assertEqual(sm89_4["serve"]["kv_cache_memory"], 18000000000)
        self.assertFalse(sm89_4["capacity"]["estimate"])
        self.assertEqual(sm89_4["capacity"]["kv_blocks"], 71455)
        self.assertEqual(sm89_4["capacity"]["pool_tokens"], 6909442)
        self.assertEqual(sm89_4["capacity"]["fit_1m"], 6)

        sm89_8 = by_id["hy4flash-8x48g-tp4pp2-sm89"]
        self.assertEqual(sm89_8["status"], "testing")
        self.assertEqual(sm89_8["match"]["testing_gpu_names"], ["L40S$"])
        self.assertEqual(sm89_8["serve"]["kv_cache_memory"], 28000000000)
        self.assertFalse(sm89_8["capacity"]["estimate"])
        self.assertEqual(sm89_8["capacity"]["kv_blocks"], 111153)
        self.assertEqual(sm89_8["capacity"]["pool_tokens"], 10748097)
        self.assertEqual(sm89_8["capacity"]["fit_1m"], 10)

    def test_preflight_simulation_matches_and_downgrades_untested_hw(self) -> None:
        hy = R.load_registry("hy4flash")
        cases = [
            ("4xa5000:nop2p:ram=256", "hy4flash-quad-3090-nop2p", "hy4flash-quad-3090-nop2p", "testing", False),
            ("4x3090:nop2p:ram=256", "hy4flash-quad-3090-nop2p", "hy4flash-quad-3090-nop2p", "untested", True),
            ("4xa5000:ram=256", "hy4flash-quad-3090-1m", "hy4flash-quad-3090-1m", "testing", False),
            ("4x3090:ram=256", "hy4flash-quad-3090-1m", "hy4flash-quad-3090-1m", "untested", True),
            ("4xa5000:ram=256", "hy4flash-quad-3090-seats16", "hy4flash-quad-3090-seats16", "untested", False),
            ("4xl40s:ram=256", None, "hy4flash-4x48g-tp2pp2-sm89", "testing", False),
            ("4x4090-48g:ram=256", None, "hy4flash-4x48g-tp2pp2-sm89", "untested", True),
            ("8xl40s:ram=512", None, "hy4flash-8x48g-tp4pp2-sm89", "testing", False),
            ("8x6000ada:ram=512", None, "hy4flash-8x48g-tp4pp2-sm89", "untested", True),
        ]
        for spec, req_prof, exp_id, exp_status, expect_hw_warn in cases:
            with self.subTest(spec=spec, requested=req_prof):
                rep = P.evaluate(P.simulate(spec), hy, model="hy4flash", want_profile=req_prof)
                self.assertEqual(rep.exit_code, 0)
                self.assertEqual(rep.profile_id, exp_id)
                self.assertEqual(rep.status, exp_status)
                codes = {f.code for f in rep.findings}
                if expect_hw_warn:
                    self.assertIn("testing-hw", codes)
                else:
                    self.assertNotIn("testing-hw", codes)


if __name__ == "__main__":
    unittest.main()
