# SPDX-License-Identifier: Apache-2.0
"""Registry and preflight coverage for Qwen4-35B-A3B 20 GB sm_86 profiles."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MERLIN_DIR = REPO_ROOT / "tools" / "merlin"
for p in (str(REPO_ROOT), str(MERLIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import preflight  # noqa: E402
import registry  # noqa: E402


EXPECTED_20G_PROFILES = {
    "fn-qwen4-35b-quad-20g-sm86": {
        "cards": 4,
        "chunk": 4096,
        "mtp_pin": 12005146624,
        "mtp_blocks": 848,
        "mtp_pool": 3389862,
        "d2_pin": 11405146624,
        "d2_blocks": 906,
        "d2_pool": 3554162,
        "fit_262k": 11,
        "card_path": "models/qwen4-35b-a3b/benchmarks/2026-12-07-quad-3080-20g/BENCH-CARD.md",
    },
    "fn-qwen4-35b-2x20g-sm86": {
        "cards": 2,
        "chunk": 2048,
        "mtp_pin": 5494538240,
        "mtp_blocks": 211,
        "mtp_pool": 786432,
        "d2_pin": 5242880000,
        "d2_blocks": 222,
        "d2_pool": 793614,
        "fit_262k": 3,
        "card_path": "models/qwen4-35b-a3b/benchmarks/2026-12-07-2x-3080-20g/BENCH-CARD.md",
    },
}


class Qwen420GBSm86ProfileTests(unittest.TestCase):
    """Validate promoted 2x and 4x 20 GB sm_86 Qwen4 rows and preflight routing."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = registry.load_registry("flash-next")
        cls.by_id = {p["id"]: p for p in cls.reg["profiles"]}

    def test_all_registries_validate_cleanly(self) -> None:
        for model in ("flash-next", "27b", "svl", "ornith", "inkling2-mini", "hy4flash"):
            self.assertEqual(registry.validate_registry(registry.load_registry(model)), [])

    def test_promoted_20g_rows_match_measured_bf16_dflash2_contracts(self) -> None:
        for pid, exp in EXPECTED_20G_PROFILES.items():
            row = self.by_id[pid]
            self.assertEqual(row["status"], registry.LABEL_TESTING)
            self.assertEqual(row["match"]["arch"], ["sm_86"])
            self.assertEqual(row["match"]["cards"], exp["cards"])
            self.assertEqual(row["match"]["vram_gib"], 20)
            self.assertEqual(row["match"]["testing_gpu_names"], ["RTX 3080$"])
            self.assertEqual(row["match"]["status_p2p_modes"], ["on"])
            self.assertEqual(row["interconnect"]["default"], "on")
            self.assertEqual(row["warm"], 1)

            forbidden_key = "draft" + "_head"
            srv = row["serve"]
            self.assertNotIn(forbidden_key, srv)
            self.assertEqual(srv["default_spec"], "dflash2")
            self.assertEqual(srv["kv_cache_memory"], exp["mtp_pin"])

            d2 = srv["qwen4_dflash2"]
            self.assertEqual(d2["draft"], "RadixArk/Qwen4-35B-A3B-Dflash2")
            self.assertEqual(d2["num_speculative_tokens"], 7)
            self.assertEqual(d2["chunk"], exp["chunk"])
            self.assertEqual(d2["kv_cache_memory"], exp["d2_pin"])
            self.assertEqual(d2["kv_blocks"], exp["d2_blocks"])
            self.assertEqual(d2["pool_tokens"], exp["d2_pool"])
            self.assertEqual(d2["fit_262k"], exp["fit_262k"])
            self.assertEqual(d2["status"], registry.LABEL_TESTED)

            cap = row["capacity"]
            self.assertIs(cap["estimate"], False)
            self.assertEqual(cap["kv_blocks"], exp["mtp_blocks"])
            self.assertEqual(cap["pool_tokens"], exp["mtp_pool"])

            self.assertEqual(row["env"]["MERLIN_SAMPLED_VERIFY_EXACT_MASK"], "1")
            self.assertIn(exp["card_path"], row["evidence"][0])
            self.assertTrue((REPO_ROOT / exp["card_path"]).is_file())
            self.assertNotIn(forbidden_key, json.dumps(row).lower())

    def test_preflight_scopes_testing_status_to_p2p_rtx_3080(self) -> None:
        cases = [
            ("4x3080-20g", "fn-qwen4-35b-quad-20g-sm86", registry.LABEL_TESTING, "on"),
            ("4x3080-20g:nop2p", "fn-qwen4-35b-quad-20g-sm86", registry.LABEL_UNTESTED, "off"),
            ("4xa4500", "fn-qwen4-35b-quad-20g-sm86", registry.LABEL_UNTESTED, "on"),
            ("2x3080-20g", "fn-qwen4-35b-2x20g-sm86", registry.LABEL_TESTING, "on"),
            ("2x3080-20g:nop2p", "fn-qwen4-35b-2x20g-sm86", registry.LABEL_UNTESTED, "off"),
            ("2xa4500", "fn-qwen4-35b-2x20g-sm86", registry.LABEL_UNTESTED, "on"),
        ]
        for spec, want_id, want_status, want_p2p in cases:
            inv = preflight.simulate(spec)
            rep = preflight.evaluate(inv, self.reg, model="flash-next", checkpoint="qwen4-35b-a3b")
            self.assertEqual(rep.profile_id, want_id, msg=spec)
            self.assertEqual(rep.status, want_status, msg=spec)
            self.assertEqual(rep.p2p_mode, want_p2p, msg=spec)
            self.assertEqual(rep.exit_code, 0, msg=spec)


if __name__ == "__main__":
    unittest.main()
