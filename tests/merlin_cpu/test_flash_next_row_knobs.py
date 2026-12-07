# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Flash-Next per-row MERLIN_ words and caller opt-out."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TOOLS_MERLIN = Path(__file__).resolve().parents[2] / "tools" / "merlin"
if str(_TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(_TOOLS_MERLIN))

import launch  # noqa: E402
import registry  # noqa: E402


class FlashNextRowKnobsTests(unittest.TestCase):
    """Verify Flash-Next MERLIN_ row knob validation and caller opt-out."""

    def test_registries_validate_cleanly(self) -> None:
        for name in ("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini"):
            with self.subTest(registry=name):
                self.assertEqual(registry.validate_registry(registry.load_registry(name)), [])

    def test_rejects_invalid_row_merlin_knobs(self) -> None:
        base_reg = registry.load_registry("flash-next")

        def _validate_mutated(mutate) -> list[str]:
            reg = copy.deepcopy(base_reg)
            row = next(p for p in reg["profiles"] if p["id"] == "fn-qwen4-35b-quad-20g-sm86")
            mutate(row)
            return registry.validate_registry(reg)

        for flag in registry.ROW_FN_MERLIN_WORDS:
            with self.subTest(flag=flag):
                errs = _validate_mutated(lambda r, f=flag: r["env"].__setitem__(f, "2"))
                self.assertTrue(any(flag in e for e in errs), errs)

        errs = _validate_mutated(lambda r: r["env"].__setitem__("MERLIN_UNKNOWN_FLAG", "1"))
        self.assertTrue(any("MERLIN_UNKNOWN_FLAG" in e for e in errs), errs)

    def test_row_merlin_defaults_and_caller_opt_out(self) -> None:
        base_reg = copy.deepcopy(registry.load_registry("flash-next"))
        row = next(p for p in base_reg["profiles"] if p["id"] == "fn-qwen4-35b-2x20g-sm86")
        row["env"] = {
            "MERLIN_SAMPLED_VERIFY_EXACT_MASK": "1",
            "MERLIN_PREFILL_JIT_WARMUP": "1",
        }
        self.assertEqual(registry.validate_registry(base_reg), [])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prof_dir = root / "profiles"
            prof_dir.mkdir()
            (prof_dir / "flash-next.json").write_text(json.dumps(base_reg), encoding="utf-8")

            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "text_config": {
                            "num_hidden_layers": 40,
                            "num_experts": 256,
                            "num_experts_per_tok": 8,
                            "hidden_size": 2048,
                            "mtp_num_hidden_layers": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(registry, "PROFILES_DIR", prof_dir):
                plan = launch.build(
                    "flash-next",
                    "fn-qwen4-35b-2x20g-sm86",
                    str(ckpt),
                    {"GPUS": "0,1", "SPEC": "mtp"},
                    [],
                    checkpoint="qwen4-35b-a3b",
                )
                self.assertEqual(plan.env.get("MERLIN_SAMPLED_VERIFY_EXACT_MASK"), "1")
                self.assertEqual(plan.env.get("MERLIN_PREFILL_JIT_WARMUP"), "1")

                plan_opt_out = launch.build(
                    "flash-next",
                    "fn-qwen4-35b-2x20g-sm86",
                    str(ckpt),
                    {
                        "GPUS": "0,1",
                        "SPEC": "mtp",
                        "MERLIN_PREFILL_JIT_WARMUP": "0",
                    },
                    [],
                    checkpoint="qwen4-35b-a3b",
                )
                self.assertEqual(plan_opt_out.env.get("MERLIN_PREFILL_JIT_WARMUP"), "0")
                self.assertEqual(plan_opt_out.env.get("MERLIN_SAMPLED_VERIFY_EXACT_MASK"), "1")


if __name__ == "__main__":
    unittest.main()
