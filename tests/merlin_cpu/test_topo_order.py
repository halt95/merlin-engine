# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for generic multi-GPU topology ordering and launcher integration."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS_MERLIN = Path(__file__).resolve().parents[2] / "tools" / "merlin"
if str(TOOLS_MERLIN) not in sys.path:
    sys.path.insert(0, str(TOOLS_MERLIN))

import launch  # noqa: E402
import preflight  # noqa: E402
import topo_order  # noqa: E402


def _make_dual_socket_links(
    socket0: tuple[int, ...],
    socket1: tuple[int, ...],
    *,
    intra: str = "PHB",
    inter: str = "SYS",
    fast_pairs: tuple[tuple[int, int, str], ...] = (),
) -> list[tuple[int, int, str]]:
    """Build symmetric topology links between two PCIe root complexes."""
    links: list[tuple[int, int, str]] = []
    pair_map: dict[tuple[int, int], str] = {}
    for a, b, kind in fast_pairs:
        pair_map[(min(a, b), max(a, b))] = kind
    all_gpus = (*socket0, *socket1)
    s0 = set(socket0)
    for idx, a in enumerate(all_gpus):
        for b in all_gpus[idx + 1 :]:
            key = (min(a, b), max(a, b))
            if key in pair_map:
                kind = pair_map[key]
            elif (a in s0) == (b in s0):
                kind = intra
            else:
                kind = inter
            links.append((a, b, kind))
            links.append((b, a, kind))
    return links


def _format_topo_matrix(gpus: list[int], links: list[tuple[int, int, str]]) -> str:
    """Render an ``nvidia-smi topo -m`` table parseable by ``parse_topo_matrix``."""
    link_map = {(a, b): k for a, b, k in links}
    header = "\t" + "\t".join(f"GPU{g}" for g in gpus) + "\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID"
    rows = [header]
    half = max(len(gpus) // 2, 1)
    for idx, a in enumerate(gpus):
        numa = "0" if idx < half else "1"
        cells = []
        for b in gpus:
            cells.append("X" if a == b else link_map.get((a, b), "SYS"))
        rows.append(f"GPU{a}\t" + "\t".join(cells) + f"\t0-15\t{numa}\tN/A")
    return "\n".join(rows) + "\n"


class TopoOrderTests(unittest.TestCase):
    """Tests for exact and greedy TP x PP (x DCP) GPU ordering."""

    def test_dual_socket_8gpu_phb_sys_reorders_and_prefers_faster_sku_on_heavy_stage(self) -> None:
        links = _make_dual_socket_links((0, 1, 7, 8), (3, 4, 5, 6))
        gpu_perf = {g: topo_order._gpu_sku_perf("NVIDIA GeForce RTX 3090") for g in (0, 1, 3, 4, 5, 6, 7)}
        gpu_perf[8] = topo_order._gpu_sku_perf("NVIDIA GeForce RTX 3090 Ti")

        ordered, info = topo_order.choose_gpu_order(
            [0, 1, 3, 4, 5, 6, 7, 8],
            links,
            tp=4,
            pp=2,
            dcp=2,
            heavy_pp_stage=1,
            gpu_perf=gpu_perf,
        )
        self.assertTrue(info["reordered"])
        self.assertEqual(ordered[:4], [3, 4, 5, 6])
        self.assertEqual(ordered[4:], [0, 1, 7, 8])

    def test_optimal_input_order_is_preserved(self) -> None:
        links = _make_dual_socket_links((0, 1, 7, 8), (3, 4, 5, 6))
        gpu_perf = {g: topo_order._gpu_sku_perf("NVIDIA GeForce RTX 3090") for g in (0, 1, 3, 4, 5, 6, 7)}
        gpu_perf[8] = topo_order._gpu_sku_perf("NVIDIA GeForce RTX 3090 Ti")

        ordered, info = topo_order.choose_gpu_order(
            [3, 4, 5, 6, 0, 1, 7, 8],
            links,
            tp=4,
            pp=2,
            dcp=2,
            heavy_pp_stage=1,
            gpu_perf=gpu_perf,
        )
        self.assertFalse(info["reordered"])
        self.assertEqual(ordered, [3, 4, 5, 6, 0, 1, 7, 8])

    def test_dcp_prefers_contiguous_nvlink_or_pix_partners(self) -> None:
        links = _make_dual_socket_links(
            (0, 1, 2, 3),
            (4, 5, 6, 7),
            intra="PHB",
            fast_pairs=((0, 2, "NV4"), (1, 3, "NV4"), (4, 6, "PIX"), (5, 7, "PIX")),
        )
        ordered, info = topo_order.choose_gpu_order(
            [0, 1, 2, 3, 4, 5, 6, 7],
            links,
            tp=4,
            pp=2,
            dcp=2,
        )
        self.assertTrue(info["reordered"])
        stage0_pairs = {frozenset(ordered[0:2]), frozenset(ordered[2:4])}
        stage1_pairs = {frozenset(ordered[4:6]), frozenset(ordered[6:8])}
        self.assertEqual(stage0_pairs | stage1_pairs, {frozenset((0, 2)), frozenset((1, 3)), frozenset((4, 6)), frozenset((5, 7))})

    def test_quad_tp2_pp2_groups_pcie_switches(self) -> None:
        links = _make_dual_socket_links((0, 2), (1, 3), intra="PIX", inter="SYS")
        ordered, info = topo_order.choose_gpu_order(
            [0, 1, 2, 3],
            links,
            tp=2,
            pp=2,
            dcp=2,
        )
        self.assertTrue(info["reordered"])
        self.assertIn(set(ordered[:2]), ({0, 2}, {1, 3}))
        self.assertIn(set(ordered[2:]), ({0, 2}, {1, 3}))
        self.assertEqual(set(ordered), {0, 1, 2, 3})

    def test_16gpu_greedy_swap_isolates_sockets(self) -> None:
        socket0 = tuple(range(0, 8))
        socket1 = tuple(range(8, 16))
        links = _make_dual_socket_links(socket0, socket1, intra="PHB", inter="SYS")
        scrambled = [0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]
        ordered, info = topo_order.choose_gpu_order(scrambled, links, tp=8, pp=2, dcp=2)
        self.assertTrue(info["reordered"])
        self.assertIn(set(ordered[:8]), (set(socket0), set(socket1)))
        self.assertIn(set(ordered[8:]), (set(socket0), set(socket1)))

    def test_detect_gpu_order_parses_nvidia_smi_matrix(self) -> None:
        links = _make_dual_socket_links((0, 1, 7, 8), (3, 4, 5, 6))
        table = _format_topo_matrix([0, 1, 3, 4, 5, 6, 7, 8], links)
        parsed_links, _ = preflight.parse_topo_matrix(table)
        self.assertTrue(parsed_links)

        gpu_perf = {g: topo_order._gpu_sku_perf("RTX 3090") for g in (0, 1, 3, 4, 5, 6, 7, 8)}
        ordered_csv, info = topo_order.detect_gpu_order(
            "0,1,3,4,5,6,7,8",
            tp=4,
            pp=2,
            dcp=2,
            topo_text=table,
            gpu_perf=gpu_perf,
        )
        self.assertTrue(info["reordered"])
        ordered = [int(x) for x in ordered_csv.split(",")]
        self.assertEqual({frozenset(ordered[:4]), frozenset(ordered[4:])}, {frozenset((0, 1, 7, 8)), frozenset((3, 4, 5, 6))})


class LaunchTopologyTests(unittest.TestCase):
    """Tests for launcher multi-GPU AUTO_TOPO integration."""

    def test_build_hy4flash_populates_multi_topo_plan_only_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            (ckpt / "config.json").write_text(
                json.dumps({"text_config": {"engram_fp8_embedding": True}}),
                encoding="utf-8",
            )
            env_off = {"GPUS": "0,1,3,4,5,6,7,8", "AUTO_TOPO": "0"}
            plan_off = launch.build("hy4flash", "hy4flash-octo-3090", td, env_off, [])
            self.assertEqual(plan_off.topo, {})

            env_on = {"GPUS": "0,1,3,4,5,6,7,8", "AUTO_TOPO": "1"}
            plan_on = launch.build("hy4flash", "hy4flash-octo-3090", td, env_on, [])
            self.assertEqual(
                plan_on.topo,
                {
                    "on": True,
                    "mode": "multi",
                    "strict": False,
                    "tp": 4,
                    "pp": 2,
                    "dcp": 2,
                    "heavy_pp_stage": 1,
                },
            )

    def test_topology_multi_reorders_and_respects_strict_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plan = launch.Plan(
                model="hy4flash",
                checkpoint="hy4flash",
                profile={"id": "hy4flash-octo-3090"},
                ckpt=td,
                env={"CUDA_VISIBLE_DEVICES": "0,1,3,4,5,6,7,8"},
                args=[],
                extra=[],
                repo=Path(td),
                venv=td,
                tree=None,
                cache_root=td,
                status="untested",
                p2p_mode="on",
                topo={"on": True, "mode": "multi", "strict": False, "tp": 4, "pp": 2, "dcp": 2, "heavy_pp_stage": 1},
            )
            buf = io.StringIO()
            with (
                mock.patch.object(
                    launch.TO,
                    "detect_gpu_order",
                    return_value=("3,4,5,6,0,1,7,8", {"reordered": True, "reason": "reordered"}),
                ),
                contextlib.redirect_stdout(buf),
            ):
                launch._topology(plan)
            self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "3,4,5,6,0,1,7,8")
            decision = json.loads(plan.env["TOPO_DECISION_JSON"])
            self.assertEqual(decision["input"], "0,1,3,4,5,6,7,8")
            self.assertEqual(decision["ordered"], "3,4,5,6,0,1,7,8")
            self.assertTrue(decision["reordered"])

            plan_strict = launch.Plan(
                model="hy4flash",
                checkpoint="hy4flash",
                profile={"id": "hy4flash-octo-3090"},
                ckpt=td,
                env={"CUDA_VISIBLE_DEVICES": "0,1,3,4,5,6,7,8"},
                args=[],
                extra=[],
                repo=Path(td),
                venv=td,
                tree=None,
                cache_root=td,
                status="untested",
                p2p_mode="on",
                topo={"on": True, "mode": "multi", "strict": True, "tp": 4, "pp": 2, "dcp": 2, "heavy_pp_stage": 1},
            )
            with (
                mock.patch.object(
                    launch.TO,
                    "detect_gpu_order",
                    return_value=("0,1,3,4,5,6,7,8", {"reordered": False, "reason": "nvidia_smi_failed"}),
                ),
                contextlib.redirect_stdout(io.StringIO()),
                self.assertRaises(launch.LaunchError),
            ):
                launch._topology(plan_strict)

    def test_host_phase_invokes_topology_for_hy4flash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td)
            (ckpt / "config.json").write_text(
                json.dumps({"text_config": {"engram_fp8_embedding": True}}),
                encoding="utf-8",
            )
            plan = launch.build(
                "hy4flash",
                "hy4flash-octo-3090",
                td,
                {"GPUS": "0,1,3,4,5,6,7,8", "AUTO_TOPO": "1"},
                [],
            )
            with (
                mock.patch.object(launch, "check_cache_links"),
                mock.patch.object(launch, "_verify_native", return_value=[]),
                mock.patch.object(launch, "_toolchain"),
                mock.patch.object(launch, "_hy4_memory_warnings", return_value=[]),
                mock.patch.object(launch.os, "access", return_value=True),
                mock.patch.object(launch.os, "makedirs"),
                mock.patch.object(
                    launch.TO,
                    "detect_gpu_order",
                    return_value=("0,1,7,8,3,4,5,6", {"reordered": True, "reason": "reordered"}),
                ) as detect_mock,
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                launch.host_phase(plan)
            detect_mock.assert_called_once_with(
                "0,1,3,4,5,6,7,8",
                tp=4,
                pp=2,
                dcp=2,
                heavy_pp_stage=1,
            )
            self.assertEqual(plan.env["CUDA_VISIBLE_DEVICES"], "0,1,7,8,3,4,5,6")
            decision = json.loads(plan.env["TOPO_DECISION_JSON"])
            self.assertEqual(decision["ordered"], "0,1,7,8,3,4,5,6")


if __name__ == "__main__":
    unittest.main()
