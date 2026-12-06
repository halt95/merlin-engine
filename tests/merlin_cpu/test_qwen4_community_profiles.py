# SPDX-License-Identifier: Apache-2.0
"""CPU validation, preflight & launch-plan tests for PR 5b sm_89 / sm_80 Qwen4-35B community profiles."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_MERLIN = _REPO_ROOT / "tools" / "merlin"
if str(_TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(_TOOLS_MERLIN))

import launch  # noqa: E402
import preflight  # noqa: E402
import registry  # noqa: E402

_TARGET_ROWS = (
    ("fn-qwen4-35b-1x48g-sm89", "0", "on", "8"),
    ("fn-qwen4-35b-4x48g-tp2pp2-sm89", "0,1,2,3", "off", "32"),
    ("fn-qwen4-35b-sm80-40g-x1", "0", "on", "8"),
)

_PROMOTED_SPECS = {
    "fn-qwen4-35b-1x48g-sm89": {
        "testing_gpu_names": ["L40S$"],
        "status_p2p_modes": None,
        "kv_bytes": 20984102912,
        "pin_gib": 19.54,
        "pin_vram_gib": 44,
        "kv_blocks": 428,
        "pool_tokens": 1708938,
        "fit_262k": 6,
        "fit_131k": 10,
        "fit_1m": 1,
        "card": "models/qwen4-35b-a3b/benchmarks/2026-12-06-1x-l40s-48g/BENCH-CARD.md",
    },
    "fn-qwen4-35b-4x48g-tp2pp2-sm89": {
        "testing_gpu_names": ["L40S$"],
        "status_p2p_modes": ["on"],
        "kv_bytes": 38117834752,
        "pin_gib": 35.5,
        "pin_vram_gib": 44,
        "kv_blocks": 2692,
        "pool_tokens": 10769916,
        "fit_262k": 37,
        "fit_131k": 68,
        "fit_1m": 10,
        "card": "models/qwen4-35b-a3b/benchmarks/2026-12-06-4x-l40s-48g/BENCH-CARD.md",
    },
    "fn-qwen4-35b-sm80-40g-x1": {
        "testing_gpu_names": ["A100-PCIE-40GB$"],
        "status_p2p_modes": None,
        "kv_bytes": 15346958336,
        "pin_gib": 14.29,
        "pin_vram_gib": None,
        "kv_blocks": 313,
        "pool_tokens": 1248685,
        "fit_262k": 4,
        "fit_131k": 7,
        "fit_1m": 1,
        "card": "models/qwen4-35b-a3b/benchmarks/2026-12-06-1x-a100-40g/BENCH-CARD.md",
    },
}


class Qwen4CommunityProfilesTests(unittest.TestCase):
    """Ensure promoted sm_89 and sm_80 community rows validate, render, and leave siblings untouched."""

    def _make_qwen4_ckpt(self, root: Path) -> Path:
        ckpt = root / "ckpt"
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 40,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "mtp_num_hidden_layers": 1,
            },
        }), encoding="utf-8")
        return ckpt

    def test_community_rows_cards_matrix_and_untouched_siblings(self) -> None:
        reg = registry.load_registry("flash-next")
        self.assertEqual(registry.validate_registry(reg), [])
        by_id = {p["id"]: p for p in reg["profiles"]}
        matrix_md = (_REPO_ROOT / "docs" / "merlin" / "hardware-matrix.md").read_text(encoding="utf-8")
        rendered = preflight.render_matrix(reg).splitlines()

        for pid, spec in _PROMOTED_SPECS.items():
            with self.subTest(profile=pid):
                row = by_id[pid]
                self.assertEqual(row["warm"], 0)
                self.assertEqual(row["status"], "testing")
                self.assertEqual(row["match"].get("testing_gpu_names"), spec["testing_gpu_names"])
                self.assertEqual(row["match"].get("status_p2p_modes"), spec["status_p2p_modes"])
                self.assertFalse(row["capacity"]["estimate"])
                self.assertEqual(row["serve"]["max_num_batched_tokens"], 2048)
                self.assertEqual(row["serve"]["kv_cache_memory"], spec["kv_bytes"])
                self.assertEqual(row["serve"].get("pin_vram_gib"), spec["pin_vram_gib"])
                self.assertEqual(row["serve"]["draft_head"], "int4")
                self.assertNotIn("mtp_k", row["serve"])
                self.assertEqual(row["capacity"]["pin_gib"], spec["pin_gib"])
                self.assertEqual(row["capacity"]["kv_blocks"], spec["kv_blocks"])
                self.assertEqual(row["capacity"]["pool_tokens"], spec["pool_tokens"])
                self.assertEqual(row["capacity"]["fit_262k"], spec["fit_262k"])
                self.assertEqual(row["capacity"]["fit_131k"], spec["fit_131k"])
                self.assertEqual(row["capacity"]["fit_1m"], spec["fit_1m"])
                self.assertEqual(
                    row["env"],
                    {
                        "MERLIN_PREFILL_JIT_WARMUP": "1",
                        "VLLM_MERLIN_DRAFT_MOE_QUANT": "int4",
                    },
                )
                self.assertTrue((_REPO_ROOT / spec["card"]).is_file(), f"missing {spec['card']}")
                self.assertIn(spec["card"], row["evidence"][0])
                expected_line = next(ln for ln in rendered if f"| `{pid}` |" in ln)
                self.assertIn(expected_line, matrix_md)

        for sib_id in (
            "fn-qwen4-35b-quad-3090",
            "fn-qwen4-35b-2x3090",
            "fn-qwen4-35b-quad-20g-sm89",
            "fn-quad-20g-sm86",
        ):
            sib = by_id[sib_id]
            self.assertNotIn("draft_head", sib["serve"])
            self.assertNotIn("VLLM_MERLIN_DRAFT_MOE_QUANT", sib.get("env") or {})
            self.assertNotIn("MERLIN_PREFILL_JIT_WARMUP", sib.get("env") or {})

    def test_preflight_testing_status_p2p_and_pin_guard(self) -> None:
        reg = registry.load_registry("flash-next")
        by_id = {p["id"]: p for p in reg["profiles"]}

        # 1 x A100-PCIE-40GB -> testing; CMP 170HX 40GB -> untested (testing-hw)
        rep_a100 = preflight.evaluate(
            preflight.simulate("1xa100-40g:ram=128"), reg, "flash-next",
            want_profile="fn-qwen4-35b-sm80-40g-x1",
        )
        self.assertEqual(rep_a100.status, "testing")
        self.assertFalse(any(f.code == "testing-hw" for f in rep_a100.findings))

        rep_cmp = preflight.evaluate(
            preflight.simulate("1x170hx-40g:ram=128"), reg, "flash-next",
            want_profile="fn-qwen4-35b-sm80-40g-x1",
        )
        self.assertEqual(rep_cmp.status, "untested")
        self.assertTrue(any(f.code == "testing-hw" for f in rep_cmp.findings))

        # 1 x L40S -> testing (and pin_vram_gib=44 preserves full pin on 46,068 MiB ECC-on L40S)
        rep_1l40s = preflight.evaluate(
            preflight.simulate("1xl40s:ram=128"), reg, "flash-next",
            want_profile="fn-qwen4-35b-1x48g-sm89",
        )
        self.assertEqual(rep_1l40s.status, "testing")
        self.assertIsNone(preflight.kv_bytes_for_vram(by_id["fn-qwen4-35b-1x48g-sm89"], 46068 / 1024, 48))

        rep_1ada = preflight.evaluate(
            preflight.simulate("1x6000ada:ram=128"), reg, "flash-next",
            want_profile="fn-qwen4-35b-1x48g-sm89",
        )
        self.assertEqual(rep_1ada.status, "untested")
        self.assertTrue(any(f.code == "testing-hw" for f in rep_1ada.findings))

        # 4 x L40S P2P=on -> testing; P2P=off -> untested (status-p2p); 6000 Ada P2P=on -> untested (testing-hw)
        rep_4l40s_on = preflight.evaluate(
            preflight.simulate("4xl40s:p2p:ram=256"), reg, "flash-next",
            want_profile="fn-qwen4-35b-4x48g-tp2pp2-sm89", p2p="on",
        )
        self.assertEqual(rep_4l40s_on.status, "testing")
        self.assertEqual(rep_4l40s_on.p2p_mode, "on")
        self.assertIsNone(preflight.kv_bytes_for_vram(by_id["fn-qwen4-35b-4x48g-tp2pp2-sm89"], 46068 / 1024, 48))

        rep_4l40s_off = preflight.evaluate(
            preflight.simulate("4xl40s:nop2p:ram=256"), reg, "flash-next",
            want_profile="fn-qwen4-35b-4x48g-tp2pp2-sm89",
        )
        self.assertEqual(rep_4l40s_off.status, "untested")
        self.assertEqual(rep_4l40s_off.p2p_mode, "off")
        self.assertTrue(any(f.code == "status-p2p" for f in rep_4l40s_off.findings))

        rep_4ada_on = preflight.evaluate(
            preflight.simulate("4x6000ada:p2p:ram=256"), reg, "flash-next",
            want_profile="fn-qwen4-35b-4x48g-tp2pp2-sm89", p2p="on",
        )
        self.assertEqual(rep_4ada_on.status, "untested")
        self.assertTrue(any(f.code == "testing-hw" for f in rep_4ada_on.findings))

    def test_launch_plans_and_opt_outs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = self._make_qwen4_ckpt(root)

            for pid, gpus, p2p_mode, seqs_default in _TARGET_ROWS:
                with self.subTest(profile=pid):
                    plan = launch.build(
                        "flash-next", pid, str(ckpt),
                        {"GPUS": gpus, "P2P": p2p_mode}, [], checkpoint="qwen4-35b-a3b",
                    )
                    expected_batched = str(2048 + int(seqs_default) * 4)
                    self.assertEqual(
                        plan.args[plan.args.index("--max-num-batched-tokens") + 1],
                        expected_batched,
                    )
                    self.assertEqual(
                        plan.args[plan.args.index("--kv-cache-memory-bytes") + 1],
                        str(_PROMOTED_SPECS[pid]["kv_bytes"]),
                    )
                    self.assertEqual(
                        plan.args[plan.args.index("--speculative-config") + 1],
                        '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic","draft_lm_head_quant":"int4"}',
                    )
                    self.assertEqual(plan.env.get("MERLIN_PREFILL_JIT_WARMUP"), "1")
                    self.assertEqual(plan.env.get("VLLM_MERLIN_DRAFT_MOE_QUANT"), "int4")

                    plan_seqs8 = launch.build(
                        "flash-next", pid, str(ckpt),
                        {
                            "GPUS": gpus,
                            "P2P": p2p_mode,
                            "SEQS": "8",
                            "DRAFT_HEAD": "bf16",
                            "MERLIN_PREFILL_JIT_WARMUP": "0",
                            "VLLM_MERLIN_DRAFT_MOE_QUANT": "",
                        },
                        [], checkpoint="qwen4-35b-a3b",
                    )
                    self.assertEqual(
                        plan_seqs8.args[plan_seqs8.args.index("--max-num-batched-tokens") + 1],
                        "2080",
                    )
                    self.assertEqual(
                        plan_seqs8.args[plan_seqs8.args.index("--speculative-config") + 1],
                        '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}',
                    )
                    self.assertEqual(plan_seqs8.env.get("MERLIN_PREFILL_JIT_WARMUP"), "0")
                    self.assertNotIn("VLLM_MERLIN_DRAFT_MOE_QUANT", plan_seqs8.env)

                    plan_none = launch.build(
                        "flash-next", pid, str(ckpt),
                        {
                            "GPUS": gpus,
                            "P2P": p2p_mode,
                            "SPEC": "none",
                        },
                        [], checkpoint="qwen4-35b-a3b",
                    )
                    self.assertNotIn("VLLM_MERLIN_DRAFT_MOE_QUANT", plan_none.env)
                    self.assertNotIn("--speculative-config", plan_none.args)


if __name__ == "__main__":
    unittest.main()
