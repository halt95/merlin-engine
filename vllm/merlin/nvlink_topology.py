# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
'''NVLink-pair topology detection, disjoint pair matching, and rank mapping.

Pure planning functions keyed by normalized PCI bus identity, plus a thin
injectable NVML + CUDA peer-probe layer and ran-proof counters for box tests.
Standard library only at import time.
'''

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

NVLINK_PAIR_AR_ENV = "MERLIN_NVLINK_PAIR_AR"
BAR1_MIN_MIB = 1024

TRANSPORT_NCCL_NVL = "nccl_nvl"
TRANSPORT_PAIR_IPC_AR = "pair_ipc_ar"
TRANSPORT_NCCL_SHM = "nccl_shm"

TOPO_NVLINK_PAIRS = "nvlink_pairs"
TOPO_FULL_P2P = "full_p2p"
TOPO_PARTIAL_NO_MATCHING = "partial_no_matching"
TOPO_NOP2P = "nop2p"

_BUS_ID_RE = re.compile(
    r"^(?:(?P<domain>[0-9a-fA-F]{1,8}):)?"
    r"(?P<bus>[0-9a-fA-F]{2}):(?P<dev>[0-9a-fA-F]{2})\.(?P<fn>[0-7])$"
)
_BAR1_RESOURCE_INDEX = 1

_RAN_PROOF: dict[str, Any] = {
    "nvml_probe_calls": 0,
    "cuda_peer_probe_calls": 0,
    "bar1_probe_calls": 0,
    "live_detect_calls": 0,
    "tags": [],
}


def ran_proof_snapshot() -> dict[str, Any]:
    '''Return a copy of the module ran-proof counters and tags.'''
    return {
        "nvml_probe_calls": int(_RAN_PROOF["nvml_probe_calls"]),
        "cuda_peer_probe_calls": int(_RAN_PROOF["cuda_peer_probe_calls"]),
        "bar1_probe_calls": int(_RAN_PROOF["bar1_probe_calls"]),
        "live_detect_calls": int(_RAN_PROOF["live_detect_calls"]),
        "tags": list(_RAN_PROOF["tags"]),
    }


def reset_ran_proof() -> None:
    '''Reset ran-proof counters and tags (for deterministic tests).'''
    _RAN_PROOF["nvml_probe_calls"] = 0
    _RAN_PROOF["cuda_peer_probe_calls"] = 0
    _RAN_PROOF["bar1_probe_calls"] = 0
    _RAN_PROOF["live_detect_calls"] = 0
    _RAN_PROOF["tags"] = []


def _note_ran_proof(counter: str, tag: str | None = None) -> None:
    _RAN_PROOF[counter] = int(_RAN_PROOF.get(counter, 0)) + 1
    if tag and tag not in _RAN_PROOF["tags"]:
        _RAN_PROOF["tags"].append(tag)


def nvlink_pair_ar_requested(environ: Mapping[str, str] | None = None) -> bool:
    '''Parse MERLIN_NVLINK_PAIR_AR strictly (unset or "0" -> False, "1" -> True).'''
    env = os.environ if environ is None else environ
    if NVLINK_PAIR_AR_ENV not in env:
        return False
    raw = env[NVLINK_PAIR_AR_ENV]
    if raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"{NVLINK_PAIR_AR_ENV} must be '0' or '1', got {raw!r}"
    )


def normalize_bus_id(bus_id: str) -> str:
    '''Normalize a PCI bus ID to lowercase dddd:bb:dd.f form.'''
    m = _BUS_ID_RE.fullmatch((bus_id or "").strip())
    if not m:
        raise ValueError(f"invalid PCI bus ID: {bus_id!r}")
    domain = int(m.group("domain") or "0", 16)
    return f"{domain:04x}:{m.group('bus').lower()}:{m.group('dev').lower()}.{m.group('fn')}"


@dataclass(frozen=True)
class DeviceProbe:
    '''Per-GPU NVML bridge, CUDA peer, and BAR1 observation keyed by PCI bus ID.'''

    device_index: int
    bus_id: str
    name: str = ""
    bar1_mib: int | None = None
    nvlink_peers: tuple[str, ...] = ()
    nvlink_link_counts: Mapping[str, int] = field(default_factory=dict)
    nvlink_inactive_peers: tuple[str, ...] = ()
    cuda_can_access_peers: tuple[str, ...] = ()


@dataclass(frozen=True)
class PeerEdge:
    '''Undirected peer relation between two GPUs keyed by normalized PCI bus ID.'''

    bus_a: str
    bus_b: str
    idx_a: int
    idx_b: int
    nvml_active: bool
    nvml_link_count: int
    nvml_broken: bool
    cuda_a_to_b: bool
    cuda_b_to_a: bool
    bar1_ok: bool
    reason: str

    @property
    def cuda_bidirectional(self) -> bool:
        return self.cuda_a_to_b and self.cuda_b_to_a

    @property
    def usable_nvlink_bridge(self) -> bool:
        return self.nvml_active and self.cuda_bidirectional and self.bar1_ok

    @property
    def usable_cuda_p2p(self) -> bool:
        return self.cuda_bidirectional and self.bar1_ok


@dataclass(frozen=True)
class PeerGraph:
    '''Normalized PCI-bus-keyed peer graph over a set of probed GPUs.'''

    devices: tuple[DeviceProbe, ...]
    by_bus: Mapping[str, DeviceProbe]
    edges: Mapping[tuple[str, str], PeerEdge]
    nvlink_edges: tuple[PeerEdge, ...]
    broken_edges: tuple[PeerEdge, ...]


@dataclass(frozen=True)
class GroupTransportPlan:
    '''Resolved NVLink transport plan for one tensor-parallel group.'''

    group_index: int
    ranks: tuple[int, ...]
    device_indices: tuple[int, ...]
    bus_ids: tuple[str, ...]
    nvlink_pairs: tuple[tuple[int, int], ...]
    transport: str
    nccl_p2p_level: str | None
    nccl_p2p_disable: bool
    uses_pair_ipc_ar: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class NvlinkTopologyPlan:
    '''Complete NVLink-pair detection, matching, rank-mapping, and transport plan.'''

    tp_size: int
    pp_size: int
    world_size: int
    topology_class: str
    matched_pairs_bus: tuple[tuple[str, str], ...]
    matched_pairs_devices: tuple[tuple[int, int], ...]
    matched_pairs_ranks: tuple[tuple[int, int], ...]
    matched_link_counts: tuple[int, ...]
    rank_to_device: tuple[int, ...]
    rank_to_bus: tuple[str, ...]
    reordered: bool
    groups: tuple[GroupTransportPlan, ...]
    transport: str
    pair_ar_requested: bool
    pair_ar_enabled: bool
    usable: bool
    reasons: tuple[str, ...]
    env_overrides: Mapping[str, str]


def _canon_pair(bus_a: str, bus_b: str) -> tuple[str, str]:
    return (bus_a, bus_b) if bus_a < bus_b else (bus_b, bus_a)


def _normalize_probe(probe: DeviceProbe) -> DeviceProbe:
    bus = normalize_bus_id(probe.bus_id)
    nv_peers = tuple(
        dict.fromkeys(
            normalize_bus_id(p) for p in probe.nvlink_peers if normalize_bus_id(p) != bus
        )
    )
    nv_inactive = tuple(
        dict.fromkeys(
            normalize_bus_id(p)
            for p in probe.nvlink_inactive_peers
            if normalize_bus_id(p) != bus
        )
    )
    cuda_peers = tuple(
        dict.fromkeys(
            normalize_bus_id(p)
            for p in probe.cuda_can_access_peers
            if normalize_bus_id(p) != bus
        )
    )
    counts: dict[str, int] = {}
    for remote, cnt in (probe.nvlink_link_counts or {}).items():
        rb = normalize_bus_id(remote)
        if rb != bus:
            counts[rb] = int(cnt)
    return DeviceProbe(
        device_index=int(probe.device_index),
        bus_id=bus,
        name=str(probe.name or ""),
        bar1_mib=None if probe.bar1_mib is None else int(probe.bar1_mib),
        nvlink_peers=nv_peers,
        nvlink_link_counts=counts,
        nvlink_inactive_peers=nv_inactive,
        cuda_can_access_peers=cuda_peers,
    )


def build_peer_graph(
    probes: Sequence[DeviceProbe],
    *,
    bar1_min_mib: int = BAR1_MIN_MIB,
) -> PeerGraph:
    '''Build an undirected peer graph keyed by normalized PCI bus identity.'''
    norm = tuple(_normalize_probe(p) for p in probes)
    by_bus: dict[str, DeviceProbe] = {}
    for dev in norm:
        if dev.bus_id in by_bus:
            raise ValueError(f"duplicate PCI bus ID in device probes: {dev.bus_id}")
        by_bus[dev.bus_id] = dev

    edges: dict[tuple[str, str], PeerEdge] = {}
    nvlink_edges: list[PeerEdge] = []
    broken_edges: list[PeerEdge] = []

    ordered = sorted(norm, key=lambda d: d.bus_id)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            a_nv = b.bus_id in a.nvlink_peers
            b_nv = a.bus_id in b.nvlink_peers
            a_cnt = a.nvlink_link_counts.get(b.bus_id, 1 if a_nv else 0)
            b_cnt = b.nvlink_link_counts.get(a.bus_id, 1 if b_nv else 0)
            a_inact = b.bus_id in a.nvlink_inactive_peers or (a_nv and a_cnt <= 0)
            b_inact = a.bus_id in b.nvlink_inactive_peers or (b_nv and b_cnt <= 0)

            nvml_active = a_nv and b_nv and a_cnt > 0 and b_cnt > 0 and not (a_inact or b_inact)
            nvml_link_count = min(a_cnt, b_cnt) if nvml_active else 0
            nvml_seen = a_nv or b_nv or a_inact or b_inact
            nvml_broken = nvml_seen and not nvml_active

            cuda_a_to_b = b.bus_id in a.cuda_can_access_peers
            cuda_b_to_a = a.bus_id in b.cuda_can_access_peers
            cuda_bidir = cuda_a_to_b and cuda_b_to_a
            cuda_one_way = cuda_a_to_b != cuda_b_to_a

            a_bar1_ok = a.bar1_mib is None or a.bar1_mib >= bar1_min_mib
            b_bar1_ok = b.bar1_mib is None or b.bar1_mib >= bar1_min_mib
            bar1_ok = a_bar1_ok and b_bar1_ok

            reasons: list[str] = []
            if nvml_active and cuda_bidir and bar1_ok:
                reasons.append(f"usable NV{nvml_link_count} bridge")
            else:
                if nvml_broken:
                    if a_inact or b_inact:
                        reasons.append("broken NVLink bridge (inactive or zero active links)")
                    else:
                        reasons.append("broken NVLink bridge (one-sided NVML peer state)")
                if cuda_one_way:
                    reasons.append(
                        f"single-direction CUDA peer access (GPU {a.device_index}->{b.device_index}={cuda_a_to_b}, "
                        f"{b.device_index}->{a.device_index}={cuda_b_to_a})"
                    )
                elif nvml_active and not cuda_bidir:
                    reasons.append("NVLink active in NVML but CUDA peer access is disabled in both directions")
                if (nvml_active or cuda_bidir) and not bar1_ok:
                    reasons.append(
                        f"insufficient BAR1 (< {bar1_min_mib} MiB: GPU {a.device_index}={a.bar1_mib}, "
                        f"GPU {b.device_index}={b.bar1_mib})"
                    )
                if not reasons:
                    reasons.append("no NVLink bridge and no bidirectional CUDA peer access")

            edge = PeerEdge(
                bus_a=a.bus_id,
                bus_b=b.bus_id,
                idx_a=a.device_index,
                idx_b=b.device_index,
                nvml_active=nvml_active,
                nvml_link_count=nvml_link_count,
                nvml_broken=nvml_broken,
                cuda_a_to_b=cuda_a_to_b,
                cuda_b_to_a=cuda_b_to_a,
                bar1_ok=bar1_ok,
                reason="; ".join(reasons),
            )
            edges[(a.bus_id, b.bus_id)] = edge
            if edge.usable_nvlink_bridge:
                nvlink_edges.append(edge)
            elif nvml_seen or cuda_one_way or (nvml_active and not bar1_ok):
                broken_edges.append(edge)

    nvlink_edges.sort(key=lambda e: (min(e.idx_a, e.idx_b), max(e.idx_a, e.idx_b)))
    broken_edges.sort(key=lambda e: (min(e.idx_a, e.idx_b), max(e.idx_a, e.idx_b)))
    return PeerGraph(
        devices=norm,
        by_bus=by_bus,
        edges=edges,
        nvlink_edges=tuple(nvlink_edges),
        broken_edges=tuple(broken_edges),
    )


def find_disjoint_pair_matching(
    graph: PeerGraph,
    required_pairs: int | None = None,
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    '''Find a deterministic maximum-cardinality vertex-disjoint NVLink pair matching.'''
    adj: dict[str, list[tuple[str, int]]] = {d.bus_id: [] for d in graph.devices}
    for e in graph.nvlink_edges:
        adj[e.bus_a].append((e.bus_b, e.nvml_link_count))
        adj[e.bus_b].append((e.bus_a, e.nvml_link_count))

    # Order vertices by device index for deterministic tie-breaking.
    vertices = [d.bus_id for d in sorted(graph.devices, key=lambda d: d.device_index)]
    idx_of = {d.bus_id: d.device_index for d in graph.devices}
    for v in vertices:
        adj[v].sort(key=lambda item: (-item[1], idx_of[item[0]]))

    best_pairs: list[tuple[str, str]] = []
    best_score: tuple[int, int, tuple[tuple[int, int], ...]] | None = None

    def _score(pairs: list[tuple[str, str]], links: int) -> tuple[int, int, tuple[tuple[int, int], ...]]:
        dev_pairs = tuple(
            sorted((min(idx_of[a], idx_of[b]), max(idx_of[a], idx_of[b])) for a, b in pairs)
        )
        # Prefer larger cardinality, higher total NVLink count, then lower device indices.
        neg_lex = tuple((-a, -b) for a, b in dev_pairs)
        return (len(pairs), links, neg_lex)

    used: set[str] = set()
    cur: list[tuple[str, str]] = []

    def _search(start: int, cur_links: int) -> None:
        nonlocal best_pairs, best_score
        # Find next unmatched vertex with at least one unmatched neighbor.
        u_pos = start
        while u_pos < len(vertices):
            u = vertices[u_pos]
            if u not in used and any(nb not in used for nb, _ in adj[u]):
                break
            u_pos += 1

        if u_pos >= len(vertices):
            sc = _score(cur, cur_links)
            if best_score is None or sc > best_score:
                best_score = sc
                best_pairs = list(cur)
            return

        rem_unmatched = sum(1 for v in vertices[u_pos:] if v not in used)
        max_possible = len(cur) + rem_unmatched // 2
        if best_score is not None and max_possible < best_score[0]:
            return

        u = vertices[u_pos]
        used.add(u)
        for v, lcnt in adj[u]:
            if v in used:
                continue
            used.add(v)
            pair = (u, v) if idx_of[u] < idx_of[v] else (v, u)
            cur.append(pair)
            _search(u_pos + 1, cur_links + lcnt)
            cur.pop()
            used.remove(v)
        used.remove(u)

        # Also consider leaving u unmatched (necessary on non-bipartite / odd-cycle graphs).
        if best_score is None or len(cur) + (rem_unmatched - 1) // 2 >= best_score[0]:
            _search(u_pos + 1, cur_links)

    _search(0, 0)
    best_pairs.sort(key=lambda p: (idx_of[p[0]], idx_of[p[1]]))

    reasons: list[str] = []
    for e in graph.broken_edges:
        reasons.append(f"GPU {e.idx_a}<->GPU {e.idx_b}: {e.reason}")
    if required_pairs is not None:
        if len(best_pairs) >= required_pairs:
            best_pairs = best_pairs[:required_pairs]
            reasons.append(
                f"matched {len(best_pairs)} disjoint NVLink pair(s) (needed {required_pairs})"
            )
        else:
            reasons.append(
                f"found {len(best_pairs)} usable NVLink pair(s); need {required_pairs} disjoint pair(s)"
            )
    return tuple(best_pairs), tuple(reasons)


def map_ranks_for_layout(
    graph: PeerGraph,
    matched_pairs: Sequence[tuple[str, str]],
    *,
    tp_size: int,
    pp_size: int = 1,
) -> tuple[tuple[int, ...], tuple[str, ...], tuple[tuple[int, int], ...]]:
    '''Map ranks so every matched NVLink bridge sits inside a TP group.

    Ranks run TP-fastest (rank = stage * tp_size + tp_rank):
    - TP2xPP2 (FN, Hy4): pair 0 -> ranks (0, 1), pair 1 -> ranks (2, 3)
    - TP2 (Inkling TP2): pair 0 -> ranks (0, 1)
    - TP4 (Inkling TP4): pair 0 -> ranks (0, 1), pair 1 -> ranks (2, 3)
    '''
    if tp_size < 1 or pp_size < 1:
        raise ValueError(f"tp_size and pp_size must be >= 1 (got tp={tp_size}, pp={pp_size})")
    world_size = tp_size * pp_size
    if tp_size < 2 or tp_size % 2 != 0:
        raise ValueError(f"NVLink pair rank mapping requires even tp_size >= 2 (got tp={tp_size})")
    needed_pairs = world_size // 2
    if len(matched_pairs) < needed_pairs:
        raise ValueError(
            f"need {needed_pairs} disjoint NVLink pairs for TP{tp_size}xPP{pp_size}, "
            f"got {len(matched_pairs)}"
        )

    idx_of = {d.bus_id: d.device_index for d in graph.devices}
    chosen = sorted(
        (
            (a, b) if idx_of[a] < idx_of[b] else (b, a)
            for a, b in matched_pairs[:needed_pairs]
        ),
        key=lambda p: (idx_of[p[0]], idx_of[p[1]]),
    )
    rank_to_bus: list[str] = []
    rank_to_device: list[int] = []
    rank_pairs: list[tuple[int, int]] = []
    seen: set[str] = set()
    for a, b in chosen:
        if a in seen or b in seen:
            raise ValueError(f"matched pairs are not vertex-disjoint: {chosen}")
        seen.add(a)
        seen.add(b)
        r0 = len(rank_to_bus)
        rank_to_bus.extend((a, b))
        rank_to_device.extend((idx_of[a], idx_of[b]))
        rank_pairs.append((r0, r0 + 1))

    return tuple(rank_to_device), tuple(rank_to_bus), tuple(rank_pairs)


def _classify_topology(graph: PeerGraph, matched_count: int, required_pairs: int) -> str:
    n = len(graph.devices)
    if required_pairs >= 1 and matched_count >= required_pairs:
        return TOPO_NVLINK_PAIRS
    if n >= 2 and all(e.usable_cuda_p2p for e in graph.edges.values()) and not graph.nvlink_edges:
        return TOPO_FULL_P2P
    if any(e.usable_cuda_p2p or e.nvml_broken or (e.cuda_a_to_b != e.cuda_b_to_a) for e in graph.edges.values()):
        return TOPO_PARTIAL_NO_MATCHING
    return TOPO_NOP2P


def plan_nvlink_topology(
    probes: Sequence[DeviceProbe],
    *,
    tp_size: int,
    pp_size: int = 1,
    pair_ar_requested: bool = False,
    bar1_min_mib: int = BAR1_MIN_MIB,
) -> NvlinkTopologyPlan:
    '''Pure planner: build peer graph, match disjoint pairs, map ranks, decide transport.'''
    if tp_size < 1 or pp_size < 1:
        raise ValueError(f"tp_size and pp_size must be >= 1 (got tp={tp_size}, pp={pp_size})")
    world_size = tp_size * pp_size
    graph = build_peer_graph(probes, bar1_min_mib=bar1_min_mib)

    required_pairs = world_size // 2 if (tp_size >= 2 and tp_size % 2 == 0) else 0
    matched_bus, match_reasons = find_disjoint_pair_matching(
        graph, required_pairs=required_pairs if required_pairs > 0 else None
    )
    reasons = list(match_reasons)
    topo_class = _classify_topology(graph, len(matched_bus), required_pairs)

    if len(graph.devices) < world_size:
        reasons.append(f"need {world_size} GPUs for TP{tp_size}xPP{pp_size}, found {len(graph.devices)}")

    usable = (
        required_pairs >= 1
        and len(graph.devices) >= world_size
        and len(matched_bus) >= required_pairs
    )

    if usable:
        rank_to_dev, rank_to_bus, rank_pairs = map_ranks_for_layout(
            graph, matched_bus, tp_size=tp_size, pp_size=pp_size
        )
        matched_bus = matched_bus[:required_pairs]
        matched_devs = tuple(
            (graph.by_bus[a].device_index, graph.by_bus[b].device_index)
            for a, b in matched_bus
        )
        matched_links = tuple(
            graph.edges[_canon_pair(a, b)].nvml_link_count for a, b in matched_bus
        )
        orig_order = tuple(d.device_index for d in graph.devices[:world_size])
        reordered = rank_to_dev != orig_order
        transport = TRANSPORT_PAIR_IPC_AR if pair_ar_requested else TRANSPORT_NCCL_NVL
        if pair_ar_requested:
            reasons.append(
                f"{NVLINK_PAIR_AR_ENV}=1 requested: using guarded intra-pair IPC all-reduce "
                f"(TP{tp_size}xPP{pp_size})"
            )
        else:
            reasons.append(
                "default NVLink arm: NCCL with NCCL_P2P_LEVEL=NVL inside bridged pairs (stock numerics)"
            )
        groups: list[GroupTransportPlan] = []
        for g_idx in range(pp_size):
            r_start = g_idx * tp_size
            g_ranks = tuple(range(r_start, r_start + tp_size))
            g_devs = rank_to_dev[r_start : r_start + tp_size]
            g_buses = rank_to_bus[r_start : r_start + tp_size]
            g_pairs = tuple((i, i + 1) for i in range(0, tp_size, 2))
            g_reason = (
                f"TP group {g_idx} ranks {g_ranks} -> GPUs {g_devs}: "
                f"NVLink pairs {g_pairs}, transport={transport}"
            )
            groups.append(
                GroupTransportPlan(
                    group_index=g_idx,
                    ranks=g_ranks,
                    device_indices=g_devs,
                    bus_ids=g_buses,
                    nvlink_pairs=g_pairs,
                    transport=transport,
                    nccl_p2p_level="NVL",
                    nccl_p2p_disable=False,
                    uses_pair_ipc_ar=pair_ar_requested,
                    reasons=(g_reason,),
                )
            )
        env_overrides: dict[str, str] = {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in rank_to_dev),
            "NCCL_P2P_LEVEL": "NVL",
        }
        if pair_ar_requested:
            env_overrides[NVLINK_PAIR_AR_ENV] = "1"
        return NvlinkTopologyPlan(
            tp_size=tp_size,
            pp_size=pp_size,
            world_size=world_size,
            topology_class=topo_class,
            matched_pairs_bus=matched_bus,
            matched_pairs_devices=matched_devs,
            matched_pairs_ranks=rank_pairs,
            matched_link_counts=matched_links,
            rank_to_device=rank_to_dev,
            rank_to_bus=rank_to_bus,
            reordered=reordered,
            groups=tuple(groups),
            transport=transport,
            pair_ar_requested=pair_ar_requested,
            pair_ar_enabled=pair_ar_requested,
            usable=True,
            reasons=tuple(reasons),
            env_overrides=env_overrides,
        )

    # Fallback: preserve original device order, force host/SHM transport.
    sel = graph.devices[:world_size]
    rank_to_dev = tuple(d.device_index for d in sel)
    rank_to_bus = tuple(d.bus_id for d in sel)
    matched_devs = tuple(
        (graph.by_bus[a].device_index, graph.by_bus[b].device_index) for a, b in matched_bus
    )
    matched_links = tuple(
        graph.edges[_canon_pair(a, b)].nvml_link_count for a, b in matched_bus
    )
    if pair_ar_requested:
        reasons.append(f"{NVLINK_PAIR_AR_ENV}=1 disabled: usable NVLink pair matching not available")
    groups = []
    for g_idx in range(pp_size):
        r_start = g_idx * tp_size
        g_devs = rank_to_dev[r_start : r_start + tp_size]
        g_buses = rank_to_bus[r_start : r_start + tp_size]
        g_ranks = tuple(range(r_start, r_start + len(g_devs)))
        groups.append(
            GroupTransportPlan(
                group_index=g_idx,
                ranks=g_ranks,
                device_indices=g_devs,
                bus_ids=g_buses,
                nvlink_pairs=(),
                transport=TRANSPORT_NCCL_SHM,
                nccl_p2p_level=None,
                nccl_p2p_disable=True,
                uses_pair_ipc_ar=False,
                reasons=("fallback to host/SHM transport (insufficient usable NVLink pairs)",),
            )
        )
    env_overrides = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "NCCL_P2P_DISABLE": "1",
    }
    if rank_to_dev:
        env_overrides["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in rank_to_dev)
    return NvlinkTopologyPlan(
        tp_size=tp_size,
        pp_size=pp_size,
        world_size=world_size,
        topology_class=topo_class,
        matched_pairs_bus=matched_bus,
        matched_pairs_devices=matched_devs,
        matched_pairs_ranks=(),
        matched_link_counts=matched_links,
        rank_to_device=rank_to_dev,
        rank_to_bus=rank_to_bus,
        reordered=False,
        groups=tuple(groups),
        transport=TRANSPORT_NCCL_SHM,
        pair_ar_requested=pair_ar_requested,
        pair_ar_enabled=False,
        usable=False,
        reasons=tuple(reasons),
        env_overrides=env_overrides,
    )


def probes_from_preflight_inventory(inv: Any) -> list[DeviceProbe]:
    '''Convert a tools/merlin/preflight.Inventory into DeviceProbe records.'''
    gpus = list(getattr(inv, "gpus", ()))
    by_idx = {int(g.index): g for g in gpus}
    bus_of = {
        int(g.index): normalize_bus_id(g.bus_id or f"0000:{0x01 + int(g.index):02x}:00.0")
        for g in gpus
    }
    nv_peers: dict[int, list[str]] = {i: [] for i in by_idx}
    nv_counts: dict[int, dict[str, int]] = {i: {} for i in by_idx}
    for item in getattr(inv, "links", None) or ():
        if len(item) < 3:
            continue
        a, b, kind = int(item[0]), int(item[1]), str(item[2]).upper()
        m = re.fullmatch(r"NV(\d+)", kind)
        if m and a in by_idx and b in by_idx and a != b:
            cnt = int(m.group(1))
            nv_peers[a].append(bus_of[b])
            nv_peers[b].append(bus_of[a])
            nv_counts[a][bus_of[b]] = cnt
            nv_counts[b][bus_of[a]] = cnt

    cuda_peers: dict[int, list[str]] = {i: [] for i in by_idx}
    p2p_ok = getattr(inv, "p2p_ok", None)
    if p2p_ok is not None:
        for pair in p2p_ok:
            if len(pair) < 2:
                continue
            a, b = int(pair[0]), int(pair[1])
            if a in by_idx and b in by_idx and a != b:
                cuda_peers[a].append(bus_of[b])
    elif getattr(inv, "p2p", None) == "on":
        for a in by_idx:
            for b in by_idx:
                if a != b:
                    cuda_peers[a].append(bus_of[b])

    out: list[DeviceProbe] = []
    for g in gpus:
        idx = int(g.index)
        out.append(
            DeviceProbe(
                device_index=idx,
                bus_id=bus_of[idx],
                name=str(getattr(g, "name", "") or ""),
                bar1_mib=getattr(g, "bar1_mib", None),
                nvlink_peers=tuple(nv_peers[idx]),
                nvlink_link_counts=dict(nv_counts[idx]),
                cuda_can_access_peers=tuple(cuda_peers[idx]),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Thin injectable NVML / CUDA / sysfs probe layer (GPU-only live path)
# ---------------------------------------------------------------------------

def _read_sysfs_bar1_mib(bus_id: str, sysfs_root: Path = Path("/sys/bus/pci/devices")) -> int | None:
    _note_ran_proof("bar1_probe_calls", "sysfs_bar1_probe")
    resource = sysfs_root / normalize_bus_id(bus_id) / "resource"
    try:
        lines = resource.read_text(encoding="utf-8").splitlines()
        if len(lines) <= _BAR1_RESOURCE_INDEX:
            return None
        parts = lines[_BAR1_RESOURCE_INDEX].split()
        if len(parts) < 2:
            return None
        start, end = int(parts[0], 16), int(parts[1], 16)
    except (OSError, ValueError):
        return None
    if end <= start:
        return None
    return (end - start + 1) // (1024 * 1024)


def _default_nvml_probe(device_indices: Sequence[int] | None = None) -> list[dict[str, Any]]:
    _note_ran_proof("nvml_probe_calls", "nvml_live_probe")
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return []
    pynvml.nvmlInit()
    try:
        count = int(pynvml.nvmlDeviceGetCount())
        indices = list(range(count)) if device_indices is None else [int(i) for i in device_indices]
        records: list[dict[str, Any]] = []
        for idx in indices:
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            pci = pynvml.nvmlDeviceGetPciInfo(h)
            raw_bus = pci.busId.decode("utf-8") if isinstance(pci.busId, bytes) else str(pci.busId)
            bus = normalize_bus_id(raw_bus)
            raw_name = pynvml.nvmlDeviceGetName(h)
            name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
            bar1_mib: int | None = None
            try:
                bar1 = pynvml.nvmlDeviceGetBAR1MemoryInfo(h)
                bar1_mib = int(bar1.bar1Total) // (1024 * 1024)
            except Exception:  # noqa: BLE001
                bar1_mib = None
            active_counts: dict[str, int] = {}
            inactive: list[str] = []
            max_links = int(getattr(pynvml, "NVML_NVLINK_MAX_LINKS", 18))
            for link in range(max_links):
                try:
                    state = pynvml.nvmlDeviceGetNvLinkState(h, link)
                    remote_pci = pynvml.nvmlDeviceGetNvLinkRemotePciInfo(h, link)
                    r_raw = (
                        remote_pci.busId.decode("utf-8")
                        if isinstance(remote_pci.busId, bytes)
                        else str(remote_pci.busId)
                    )
                    r_bus = normalize_bus_id(r_raw)
                except Exception:  # noqa: BLE001
                    continue
                if state:
                    active_counts[r_bus] = active_counts.get(r_bus, 0) + 1
                else:
                    inactive.append(r_bus)
            records.append(
                {
                    "device_index": idx,
                    "bus_id": bus,
                    "name": name,
                    "bar1_mib": bar1_mib,
                    "nvlink_peers": tuple(active_counts),
                    "nvlink_link_counts": active_counts,
                    "nvlink_inactive_peers": tuple(dict.fromkeys(inactive)),
                }
            )
        return records
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:  # noqa: BLE001
            pass


def _default_cuda_peer_probe(bus_ids_by_index: Mapping[int, str]) -> dict[str, tuple[str, ...]]:
    _note_ran_proof("cuda_peer_probe_calls", "cuda_peer_live_probe")
    try:
        import torch
    except ImportError:
        return {}
    if not torch.cuda.is_available():
        return {}
    # Match visible CUDA ordinals by PCI bus ID so probes stay keyed by PCI bus identity.
    bus_to_cuda_ord: dict[str, int] = {}
    for ordinal in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(ordinal)
        dom = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if dom is None or bus is None or dev is None:
            continue
        bdf = normalize_bus_id(f"{int(dom):04x}:{int(bus):02x}:{int(dev):02x}.0")
        bus_to_cuda_ord[bdf] = ordinal

    peers: dict[str, tuple[str, ...]] = {}
    target_buses = [normalize_bus_id(b) for b in bus_ids_by_index.values()]
    for bus_a in target_buses:
        ord_a = bus_to_cuda_ord.get(bus_a)
        if ord_a is None:
            peers[bus_a] = ()
            continue
        reachable: list[str] = []
        for bus_b in target_buses:
            if bus_b == bus_a:
                continue
            ord_b = bus_to_cuda_ord.get(bus_b)
            if ord_b is None:
                continue
            try:
                if torch.cuda.can_device_access_peer(ord_a, ord_b):
                    reachable.append(bus_b)
            except Exception:  # noqa: BLE001
                continue
        peers[bus_a] = tuple(reachable)
    return peers


def probe_devices_live(
    *,
    nvml_probe: Callable[[Sequence[int] | None], Sequence[Mapping[str, Any]]] | None = None,
    cuda_peer_probe: Callable[[Mapping[int, str]], Mapping[str, Sequence[str]]] | None = None,
    bar1_reader: Callable[[str], int | None] | None = None,
    device_indices: Sequence[int] | None = None,
) -> list[DeviceProbe]:
    '''Probe NVML bridges, bidirectional CUDA peer access, and BAR1 keyed by PCI bus ID.'''
    _note_ran_proof("live_detect_calls", "probe_devices_live")
    nvml_fn = _default_nvml_probe if nvml_probe is None else nvml_probe
    cuda_fn = _default_cuda_peer_probe if cuda_peer_probe is None else cuda_peer_probe
    bar1_fn = _read_sysfs_bar1_mib if bar1_reader is None else bar1_reader

    raw = list(nvml_fn(device_indices))
    if not raw:
        return []
    bus_by_idx = {int(r["device_index"]): normalize_bus_id(str(r["bus_id"])) for r in raw}
    cuda_map = cuda_fn(bus_by_idx)

    probes: list[DeviceProbe] = []
    for r in raw:
        idx = int(r["device_index"])
        bus = bus_by_idx[idx]
        bar1 = r.get("bar1_mib")
        if bar1 is None:
            bar1 = bar1_fn(bus)
        probes.append(
            DeviceProbe(
                device_index=idx,
                bus_id=bus,
                name=str(r.get("name", "")),
                bar1_mib=None if bar1 is None else int(bar1),
                nvlink_peers=tuple(r.get("nvlink_peers", ())),
                nvlink_link_counts=dict(r.get("nvlink_link_counts", {})),
                nvlink_inactive_peers=tuple(r.get("nvlink_inactive_peers", ())),
                cuda_can_access_peers=tuple(cuda_map.get(bus, ())),
            )
        )
    return probes


def detect_nvlink_topology(
    *,
    tp_size: int,
    pp_size: int = 1,
    pair_ar_requested: bool | None = None,
    probe_fn: Callable[[], Sequence[DeviceProbe]] | None = None,
    bar1_min_mib: int = BAR1_MIN_MIB,
    environ: Mapping[str, str] | None = None,
) -> NvlinkTopologyPlan:
    '''Detect NVLink pairs on the host (or via injectable probe_fn) and return a plan.'''
    want_pair_ar = (
        nvlink_pair_ar_requested(environ)
        if pair_ar_requested is None
        else bool(pair_ar_requested)
    )
    probes = list(probe_devices_live() if probe_fn is None else probe_fn())
    return plan_nvlink_topology(
        probes,
        tp_size=tp_size,
        pp_size=pp_size,
        pair_ar_requested=want_pair_ar,
        bar1_min_mib=bar1_min_mib,
    )
