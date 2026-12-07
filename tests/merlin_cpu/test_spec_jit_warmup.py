# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for mixed spec+prefill JIT schedules, DFlash kernel attrs, and QSA logits env overrides."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_TOOLS_MERLIN = _REPO / "tools" / "merlin"
if str(_TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(_TOOLS_MERLIN))

import launch  # noqa: E402

_SERVING_JIT_SPEC = importlib.util.spec_from_file_location(
    "serving_jit_cpu", _REPO / "vllm" / "merlin" / "serving_jit.py"
)
assert _SERVING_JIT_SPEC is not None and _SERVING_JIT_SPEC.loader is not None
_serving_jit = importlib.util.module_from_spec(_SERVING_JIT_SPEC)
_SERVING_JIT_SPEC.loader.exec_module(_serving_jit)


def _find_triton_do_not_specialize(path: Path, fn_name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize":
                            val = ast.literal_eval(kw.value)
                            return list(val)
    raise AssertionError(f"do_not_specialize not found on {fn_name} in {path}")


class SpecJitWarmupTests(unittest.TestCase):
    """Verify mixed spec+prefill warmup schedules, DFlash kernel attrs, and QSA logits overrides."""

    def test_mixed_spec_prefill_schedules(self) -> None:
        for token_limit, batch_limit, query_limit in ((2048, 8, 6), (1056, 8, 3)):
            with self.subTest(token_limit=token_limit, query_limit=query_limit):
                rows_list = list(_serving_jit.schedules(token_limit, batch_limit, query_limit))
                self.assertTrue(rows_list)
                for rows in rows_list:
                    self.assertLessEqual(sum(rows), token_limit)
                    self.assertLessEqual(len(rows), batch_limit)

                has_spec_prefill = any(
                    any(1 < r <= query_limit for r in rows) and any(r > query_limit for r in rows)
                    for rows in rows_list
                )
                has_decode_spec_prefill = any(
                    (1 in rows) and (query_limit in rows) and any(r > query_limit for r in rows)
                    for rows in rows_list
                )
                self.assertTrue(has_spec_prefill)
                self.assertTrue(has_decode_spec_prefill)

    def test_dflash_prepare_inputs_do_not_specialize_max_num_tokens(self) -> None:
        spec_path = _REPO / "vllm" / "v1" / "worker" / "gpu" / "spec_decode" / "dflash" / "speculator.py"
        attrs = _find_triton_do_not_specialize(spec_path, "_prepare_dflash_inputs_kernel")
        self.assertIn("max_num_tokens", attrs)

    def test_rejection_sampler_do_not_specialize_num_logits(self) -> None:
        spec_dir = _REPO / "vllm" / "v1" / "worker" / "gpu" / "spec_decode"
        for rel, fn_name in (
            ("rejection_sampler.py", "_gather_draft_sampled_kernel"),
            ("rejection_sampler_utils.py", "_compute_local_logits_stats_kernel"),
            ("rejection_sampler_utils.py", "_compute_local_residual_mass_kernel"),
        ):
            attrs = _find_triton_do_not_specialize(spec_dir / rel, fn_name)
            self.assertIn("num_logits", attrs)

    def test_qsa_logits_env_honors_caller_override_on_qwen4_2card(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            (ckpt / "config.json").write_text(
                json.dumps({"text_config": {"num_hidden_layers": 40}}),
                encoding="utf-8",
            )
            plan_default = launch.build(
                "flash-next",
                "fn-qwen4-35b-2x3090",
                td,
                {"GPUS": "0,1", "SPEC": "mtp"},
                [],
            )
            self.assertEqual(plan_default.env.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"), "256")
            self.assertEqual(plan_default.env.get("VLLM_E2_QSA_LOGITS_GRANULE_MB"), "256")

            plan_override = launch.build(
                "flash-next",
                "fn-qwen4-35b-2x3090",
                td,
                {
                    "GPUS": "0,1",
                    "SPEC": "mtp",
                    "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "64",
                    "VLLM_E2_QSA_LOGITS_GRANULE_MB": "64",
                },
                [],
            )
            self.assertEqual(plan_override.env.get("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"), "64")
            self.assertEqual(plan_override.env.get("VLLM_E2_QSA_LOGITS_GRANULE_MB"), "64")


if __name__ == "__main__":
    unittest.main()
