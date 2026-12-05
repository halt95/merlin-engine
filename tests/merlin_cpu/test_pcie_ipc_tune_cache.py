# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for PCIe IPC tune-cache hardware and PCIe-bus keying."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_tune_cache():
    try:
        from vllm.merlin import pcie_ipc_tune_cache

        return pcie_ipc_tune_cache
    except ModuleNotFoundError:
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)
        vllm_pkg = types.ModuleType("vllm")
        vllm_pkg.__path__ = []
        logger_mod = types.ModuleType("vllm.logger")
        logger_mod.init_logger = logging.getLogger
        sys.modules["vllm"] = vllm_pkg
        sys.modules["vllm.logger"] = logger_mod
        mod_path = REPO_ROOT / "vllm" / "merlin" / "pcie_ipc_tune_cache.py"
        spec = importlib.util.spec_from_file_location("pcie_ipc_tune_cache_cpu", mod_path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


tc = _load_tune_cache()


def _flashinfer_style_check(current_meta: dict[str, str]):
    """Mirror FlashInfer ``_classify_metadata_mismatches``: extra keys ignored."""

    def collect() -> dict[str, str]:
        return dict(current_meta)

    def classify(saved: dict, current: dict):
        hard = {}
        soft = {}
        for k, cur in current.items():
            val = saved.get(k)
            if val in (cur, "*"):
                continue
            if val in (None, "", "unknown"):
                soft[k] = (val, cur)
            else:
                hard[k] = (val, cur)
        return hard, soft

    return collect, classify


class PcieIpcTuneCacheTests(unittest.TestCase):
    """Tests for ``vllm.merlin.pcie_ipc_tune_cache``."""

    def test_homogeneous_bus_id_differences_do_not_mark_group_mixed_or_change_digest(self) -> None:
        base_identities = [
            {"name": "RTX 3090", "cc": "8.6", "sms": 82, "pci_bus_id": f"0000:{b:02x}:00"}
            for b in (1, 2, 3, 4)
        ]
        reordered = list(reversed(base_identities))
        self.assertFalse(tc.is_mixed(base_identities))
        self.assertEqual(tc.group_digest(base_identities), tc.group_digest(reordered))
        self.assertEqual(
            tc.cache_path_for(Path("/tmp/ipc.json"), base_identities),
            Path("/tmp/ipc.json"),
        )

        mixed_identities = [*base_identities[:3], {"name": "RTX 3090 Ti", "cc": "8.6", "sms": 84, "pci_bus_id": "0000:c1:00"}]
        self.assertTrue(tc.is_mixed(mixed_identities))
        mixed_path = tc.cache_path_for(Path("/tmp/ipc.json"), mixed_identities)
        self.assertTrue(mixed_path.name.startswith("ipc_mixed-"))

    def test_prepare_and_finish_pin_and_reject_changed_bus_id_order(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "pcie_ipc.json"
            order_a = [
                {"name": "RTX 3090", "cc": "8.6", "sms": 82, "pci_bus_id": b}
                for b in ("0000:01:00", "0000:02:00", "0000:c1:00", "0000:c2:00")
            ]
            order_b = [
                {"name": "RTX 3090", "cc": "8.6", "sms": 82, "pci_bus_id": b}
                for b in ("0000:41:00", "0000:42:00", "0000:43:00", "0000:44:00")
            ]
            check = _flashinfer_style_check({"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"})

            path_a, action_a, mixed_a = tc.prepare(
                base,
                rank=0,
                identity=order_a[0],
                gather=lambda x: list(order_a) if isinstance(x, dict) else [x],
                barrier=lambda: None,
                check=check,
            )
            self.assertEqual(path_a, base)
            self.assertEqual(action_a, tc.TUNE)
            self.assertFalse(mixed_a)

            # Simulate rank 0 tuning writing the FlashInfer JSON file.
            path_a.write_text(
                json.dumps({"_metadata": {"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"}, "shape": "cfg"}),
                encoding="utf-8",
            )
            tc.finish(path_a, rank=0, mixed=mixed_a, barrier=lambda: None)

            saved = json.loads(path_a.read_text(encoding="utf-8"))
            self.assertEqual(saved["_metadata"]["gpu"], "RTX 3090")
            self.assertEqual(
                saved["_metadata"][tc.GROUP_BUS_IDS_KEY],
                ["0000:01:00", "0000:02:00", "0000:c1:00", "0000:c2:00"],
            )

            # Same bus ID order reloads cleanly even under FlashInfer's metadata checker.
            _, action_reload, _ = tc.prepare(
                base,
                rank=0,
                identity=order_a[0],
                gather=lambda x: list(order_a) if isinstance(x, dict) else [x],
                barrier=lambda: None,
                check=check,
            )
            self.assertEqual(action_reload, tc.LOAD)

            # Changed bus ID order discards stale homogeneous cache and moves it aside.
            _, action_reordered, _ = tc.prepare(
                base,
                rank=0,
                identity=order_b[0],
                gather=lambda x: list(order_b) if isinstance(x, dict) else [x],
                barrier=lambda: None,
                check=check,
            )
            self.assertEqual(action_reordered, tc.DISCARD)
            self.assertFalse(path_a.exists())
            self.assertTrue(path_a.with_name(path_a.name + ".rejected").is_file())

    def test_pinned_table_stamps_bus_ids_and_rejects_reordered_slots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "pcie_ipc_pinned.json"
            order_a = [
                {"name": "RTX 3090", "cc": "8.6", "sms": 82, "pci_bus_id": b}
                for b in ("0000:01:00", "0000:02:00", "0000:c1:00", "0000:c2:00")
            ]
            order_b = list(reversed(order_a))
            check = _flashinfer_style_check({"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"})
            table = {
                "lane": "test-lane",
                "fingerprint": {
                    "world_size": 4,
                    "ranks": [0, 1, 2, 3],
                    "hidden_dim": 3072,
                    "extra_widths": [],
                    "dtype": "bfloat16",
                    "capture_sizes": [1, 2, 4],
                    "sm": "8.6",
                    "topology": "ring",
                    "metadata": {"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"},
                },
                "tune_file": {
                    "_metadata": {"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"},
                    "shape": "pinned",
                },
            }
            pin = tc.PinRequest(
                fields=tc.tune_key_fields(
                    world_size=4,
                    ranks=[0, 1, 2, 3],
                    hidden_dim=3072,
                    extra_widths=[],
                    dtype="bfloat16",
                    capture_sizes=[1, 2, 4],
                ),
                mode=tc.MODE_PINNED,
                topology=lambda: "ring",
                metadata=lambda: {"gpu": "RTX 3090", "flashinfer": "0.7.2.post1"},
                tables=(table,),
            )

            def make_gather(order):
                def _gather(x):
                    if isinstance(x, dict) and "pci_bus_id" in x:
                        return list(order)
                    return [x] * 4 if not isinstance(x, dict) else [dict(x) for _ in range(4)]

                return _gather

            _, action, _ = tc.prepare(
                base,
                rank=0,
                identity=order_a[0],
                gather=make_gather(order_a),
                barrier=lambda: None,
                check=check,
                pin=pin,
            )
            self.assertEqual(action, tc.LOAD)
            saved = json.loads(base.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["_metadata"][tc.GROUP_BUS_IDS_KEY],
                [x["pci_bus_id"] for x in order_a],
            )
            # Local verdict alone rejects stale bus order when pin is re-evaluated or skipped.
            self.assertEqual(
                tc.local_verdict(
                    base,
                    check=check,
                    expected_bus_ids=[x["pci_bus_id"] for x in order_b],
                ),
                tc.REJECT,
            )


if __name__ == "__main__":
    unittest.main()
