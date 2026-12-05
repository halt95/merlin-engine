# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for fused_moe override_config cleanup."""

from __future__ import annotations

import unittest

try:
    from vllm.model_executor.layers import fused_moe
except ModuleNotFoundError:
    fused_moe = None  # type: ignore[assignment]


class FusedMoeOverrideConfigTests(unittest.TestCase):
    @unittest.skipIf(fused_moe is None, "vllm fused_moe package unavailable")
    def test_override_config_restores_on_normal_and_exception(self) -> None:
        self.assertIsNone(fused_moe.get_config())

        outer_cfg = {"BLOCK_SIZE_M": 16}
        inner_cfg = {"BLOCK_SIZE_M": 32}
        with fused_moe.override_config(outer_cfg):
            self.assertIs(fused_moe.get_config(), outer_cfg)
            with self.assertRaises(RuntimeError), fused_moe.override_config(inner_cfg):
                self.assertIs(fused_moe.get_config(), inner_cfg)
                raise RuntimeError("boom")
            self.assertIs(fused_moe.get_config(), outer_cfg)

        self.assertIsNone(fused_moe.get_config())


if __name__ == "__main__":
    unittest.main()
