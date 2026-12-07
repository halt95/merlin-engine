# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for RTX 3080 BF16 fused_moe configs."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "vllm" / "model_executor" / "layers" / "fused_moe" / "configs"
_RTX3080_CONFIG_FILES = (
    "E=128,N=512,device_name=NVIDIA_GeForce_RTX_3080.json",
    "E=64,N=512,device_name=NVIDIA_GeForce_RTX_3080.json",
)
_REQUIRED_BUCKETS = (
    "1", "2", "4", "8", "16", "24", "32", "48", "64",
    "96", "128", "256", "512", "1024", "1536", "2048", "3072", "4096",
)
_REQUIRED_FIELDS = (
    "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps", "num_stages",
)


class Rtx3080MoeConfigTests(unittest.TestCase):
    def test_rtx3080_configs_valid_and_within_sm86_smem(self) -> None:
        for fname in _RTX3080_CONFIG_FILES:
            path = _CONFIG_DIR / fname
            self.assertTrue(path.is_file(), f"Missing config file: {path}")
            data = json.loads(path.read_text(encoding="utf-8"))
            for bucket in _REQUIRED_BUCKETS:
                self.assertIn(bucket, data, f"{fname} missing bucket {bucket}")
                entry = data[bucket]
                for field in _REQUIRED_FIELDS:
                    self.assertIn(field, entry, f"{fname}[{bucket}] missing {field}")
                    self.assertIsInstance(entry[field], int)
                    self.assertGreater(entry[field], 0)
                bm, bn, bk = entry["BLOCK_SIZE_M"], entry["BLOCK_SIZE_N"], entry["BLOCK_SIZE_K"]
                smem_bytes = (bm * bk + bk * bn) * 2 * entry["num_stages"]
                self.assertLessEqual(smem_bytes, 98304, f"{fname}[{bucket}] smem {smem_bytes}")


if __name__ == "__main__":
    unittest.main()
