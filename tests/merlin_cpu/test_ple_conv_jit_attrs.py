# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Qwen4Exp PLE short-conv Triton kernel specialization flags."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _do_not_specialize_attrs(path: Path, fn_name: str) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "do_not_specialize":
                            return list(ast.literal_eval(kw.value))
    raise AssertionError(f"do_not_specialize not found on {fn_name} in {path}")


class PleConvJitAttrsTests(unittest.TestCase):
    """Verify PLE short-conv kernels avoid runtime recompilation on state_idx_stride."""

    def test_ple_conv_kernels_do_not_specialize_state_idx_stride(self) -> None:
        ple_path = _REPO / "vllm" / "models" / "qwen4_exp" / "common" / "ops" / "ple.py"
        conv_attrs = _do_not_specialize_attrs(ple_path, "_ple_conv_kernel")
        wb_attrs = _do_not_specialize_attrs(ple_path, "_ple_conv_writeback_kernel")
        self.assertEqual(
            conv_attrs,
            ["num_reqs", "bs_iters", "has_token_map", "state_idx_stride"],
        )
        self.assertEqual(wb_attrs, ["has_token_map", "state_idx_stride"])


if __name__ == "__main__":
    unittest.main()
