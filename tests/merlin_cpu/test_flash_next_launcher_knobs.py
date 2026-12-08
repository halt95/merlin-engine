# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Flash-Next GPUS/AUTO_TOPO and launcher speed knobs."""

from __future__ import annotations

import contextlib
import copy
import io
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


class FlashNextLauncherKnobsTests(unittest.TestCase):
    """Verify Flash-Next registry validation and launcher GPUS/AUTO_TOPO/env handling."""

    def test_registries_validate_cleanly(self) -> None:
        for name in ("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini"):
            with self.subTest(registry=name):
                self.assertEqual(registry.validate_registry(registry.load_registry(name)), [])

    def test_rejects_invalid_row_knobs(self) -> None:
        base_reg = registry.load_registry("flash-next")

        def _validate_mutated(mutate) -> list[str]:
            reg = copy.deepcopy(base_reg)
            row = next(p for p in reg["profiles"] if p["id"] == "fn-quad-20g-sm86")
            mutate(row)
            return registry.validate_registry(reg)

        for flag in registry.ROW_FN_SPEED:
            with self.subTest(flag=flag):
                errs = _validate_mutated(lambda r, f=flag: r["env"].__setitem__(f, "2"))
                self.assertTrue(any(flag in e for e in errs), errs)

        errs = _validate_mutated(lambda r: r["env"].__setitem__("MERLIN_UNKNOWN_FLAG", "1"))
        self.assertTrue(any("MERLIN_UNKNOWN_FLAG" in e for e in errs), errs)

        for cold_k in ("MERLIN_COLD_STAGE", "MERLIN_COLD_EXPERTS_ADAPTIVE"):
            with self.subTest(orphan_cold_flag=cold_k):
                reg = copy.deepcopy(base_reg)
                quad_row = next(p for p in reg["profiles"] if p["id"] == "fn-quad-3090")
                quad_row["env"][cold_k] = "1"
                errs = registry.validate_registry(reg)
                self.assertTrue(any(cold_k in e and "MERLIN_COLD_EXPERTS" in e for e in errs), errs)

    def test_fn_speed_knobs_and_gpus_auto_topo(self) -> None:
        base_reg = copy.deepcopy(registry.load_registry("flash-next"))
        row_20g = next(p for p in base_reg["profiles"] if p["id"] == "fn-quad-20g-sm86")
        row_20g["env"]["AUTO_TOPO"] = "1"
        row_20g["env"]["VLLM_MERLIN_PP_DECODE_BALANCE"] = "1"
        row_20g["env"]["MERLIN_COLD_STAGE"] = "1"
        row_20g["env"]["MERLIN_COLD_EXPERTS_ADAPTIVE"] = "1"
        row_20g["env"]["MERLIN_PREFILL_JIT_WARMUP"] = "1"
        row_20g["env"]["VLLM_QWEN4_EXP_MTP_REPLICATED_FC"] = "1"
        row_20g["env"]["MERLIN_QWEN4_EXP_TARGET_ARGMAX"] = "1"

        row_3090 = next(p for p in base_reg["profiles"] if p["id"] == "fn-quad-3090")
        row_3090["env"]["AUTO_TOPO"] = "1"
        self.assertEqual(registry.validate_registry(base_reg), [])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prof_dir = root / "profiles"
            prof_dir.mkdir()
            (prof_dir / "flash-next.json").write_text(json.dumps(base_reg), encoding="utf-8")

            ckpt = root / "ckpt"
            ckpt.mkdir()
            (ckpt / "config.json").write_text(
                json.dumps({
                    "text_config": {
                        "num_hidden_layers": 48,
                        "num_experts": 512,
                        "num_experts_per_tok": 10,
                        "mtp_num_hidden_layers": 1,
                    }
                }),
                encoding="utf-8",
            )

            real_ce_mod = launch._cold_experts_plan_module(registry.REPO_ROOT)
            with (
                mock.patch.object(registry, "PROFILES_DIR", prof_dir),
                mock.patch.object(launch.R, "PROFILES_DIR", prof_dir),
                mock.patch.object(real_ce_mod, "check_checkpoint", return_value="ok"),
                mock.patch.object(launch, "_cold_experts_plan_module", return_value=real_ce_mod),
            ):
                plan_20g = launch.build(
                    "flash-next",
                    "fn-quad-20g-sm86",
                    str(ckpt),
                    {"AUTO_TOPO": "0"},
                    [],
                )
                self.assertEqual(plan_20g.env["VLLM_MERLIN_PP_DECODE_BALANCE"], "1")
                self.assertEqual(plan_20g.env["MERLIN_COLD_STAGE"], "1")
                self.assertEqual(plan_20g.env["MERLIN_COLD_EXPERTS_ADAPTIVE"], "1")
                self.assertEqual(plan_20g.env["MERLIN_PREFILL_JIT_WARMUP"], "1")
                self.assertEqual(plan_20g.env["VLLM_QWEN4_EXP_MTP_REPLICATED_FC"], "1")
                self.assertEqual(plan_20g.env["MERLIN_QWEN4_EXP_TARGET_ARGMAX"], "1")
                self.assertFalse(plan_20g.topo["on"])

                plan_20g_no_ce = launch.build(
                    "flash-next",
                    "fn-quad-20g-sm86",
                    str(ckpt),
                    {"MERLIN_COLD_EXPERTS": "0"},
                    [],
                )
                self.assertNotIn("MERLIN_COLD_STAGE", plan_20g_no_ce.env)
                self.assertNotIn("MERLIN_COLD_EXPERTS_ADAPTIVE", plan_20g_no_ce.env)

                with self.assertRaises(launch.LaunchError):
                    launch.build(
                        "flash-next",
                        "fn-quad-20g-sm86",
                        str(ckpt),
                        {"MERLIN_QWEN4_EXP_TARGET_ARGMAX": "2"},
                        [],
                    )

                plan_3090 = launch.build(
                    "flash-next",
                    "fn-quad-3090",
                    str(ckpt),
                    {"GPUS": "0,1,7,8"},
                    [],
                )
                self.assertEqual(plan_3090.env["CUDA_VISIBLE_DEVICES"], "0,1,7,8")
                self.assertEqual(plan_3090.env["AUTO_TOPO"], "1")
                self.assertTrue(plan_3090.topo["on"])
                self.assertEqual(plan_3090.env.get("VLLM_MERLIN_FOUR_CARD_DRAFT_HEAD"), "1")
                self.assertEqual(plan_3090.env.get("VLLM_MERLIN_DRAFT_HEAD_KERNEL"), "1")
                spec_idx = plan_3090.args.index("--speculative-config") + 1
                self.assertEqual(
                    json.loads(plan_3090.args[spec_idx]),
                    {"method": "mtp", "num_speculative_tokens": 3, "draft_sample_method": "probabilistic"},
                )

                seen_sel_env: dict[str, str] = {}

                class _FakeProc:
                    pid = 99999

                    def wait(self, timeout=None) -> int:
                        return 1

                def _fake_popen(cmd, env=None, start_new_session=True):
                    seen_sel_env.update(env or {})
                    return _FakeProc()

                with (
                    mock.patch.object(launch.subprocess, "Popen", side_effect=_fake_popen),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    launch._topology(plan_3090)
                self.assertEqual(seen_sel_env.get("CUDA_VISIBLE_DEVICES"), "0,1,7,8")
                self.assertEqual(plan_3090.env.get("TOPO_CALLER_CUDA_VISIBLE_DEVICES"), "0,1,7,8")
                self.assertEqual(plan_3090.env.get("TOPO_CALLER_SET_CUDA_VISIBLE_DEVICES"), "1")

                with self.assertRaises(launch.LaunchError):
                    launch.build(
                        "flash-next",
                        "fn-quad-3090",
                        str(ckpt),
                        {"GPUS": "0,1,7,8", "CUDA_VISIBLE_DEVICES": "0,1,2,3"},
                        [],
                    )
                with self.assertRaises(launch.LaunchError):
                    launch.build(
                        "flash-next",
                        "fn-quad-3090",
                        str(ckpt),
                        {"GPUS": "0,1,1,3"},
                        [],
                    )


if __name__ == "__main__":
    unittest.main()
