#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Generic topology-aware GPU ordering for multi-GPU TP x PP (x DCP) layouts.

Standard library only; inspects ``nvidia-smi topo -m`` without creating a CUDA
context. For <= 8 cards an exact search enumerates distinct TP/DCP groupings;
for larger rigs a deterministic swap-refinement heuristic is used. Ties always
preserve the caller's input order.
"""

from __future__ import annotations

import itertools
import re
import subprocess
from collections.abc import Mapping, Sequence
from typing import Any


def _load_parse_topo_matrix():
    """Lazy-load ``preflight.parse_topo_matrix`` only when generic AUTO_TOPO runs."""
    try:
        from .preflight import parse_topo_matrix
    except ImportError:
        try:
            from tools.merlin.preflight import parse_topo_matrix
        except ImportError:
            import preflight

            parse_topo_matrix = preflight.parse_topo_matrix
    return parse_topo_matrix


def _normalise_bus_id(raw: Any) -> str | None:
    """Normalise a PCI bus id to lowercase ``dddddddd:bb:dd.f`` for PCI sort order."""
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode("ascii", "replace")
    s = str(raw).strip().rstrip("\x00").lower()
    m = re.fullmatch(r"(?:([0-9a-f]+):)?([0-9a-f]{1,2}):([0-9a-f]{1,2})(?:\.([0-7]))?", s)
    if not m:
        return None
    dom = int(m.group(1) or "0", 16)
    bus = int(m.group(2), 16)
    dev = int(m.group(3), 16)
    func = m.group(4) or "0"
    return f"{dom:08x}:{bus:02x}:{dev:02x}.{func}"


def _build_pci_ordinal_map(
    bus_ids: Mapping[int, str],
) -> tuple[dict[int, int], dict[int, int]] | None:
    """Build ``(cuda_ordinal -> topo_idx, topo_idx -> cuda_ordinal)`` under
    ``CUDA_DEVICE_ORDER=PCI_BUS_ID``."""
    if not bus_ids:
        return None
    pairs: list[tuple[str, int]] = []
    seen_bus: set[str] = set()
    for topo_idx, raw_bus in bus_ids.items():
        norm = _normalise_bus_id(raw_bus)
        if norm is None or norm in seen_bus:
            return None
        seen_bus.add(norm)
        pairs.append((norm, int(topo_idx)))
    pairs.sort()
    ordinal_to_topo = {ordinal: topo_idx for ordinal, (_, topo_idx) in enumerate(pairs)}
    topo_to_ordinal = {topo_idx: ordinal for ordinal, topo_idx in ordinal_to_topo.items()}
    return ordinal_to_topo, topo_to_ordinal


def link_rank(kind: Any) -> int:
    """Order NVIDIA topology link types by bandwidth/locality strength."""
    if not isinstance(kind, str):
        return 0
    k = kind.strip().upper()
    m = re.fullmatch(r"NV(\d+)", k)
    if m:
        return 600 + min(int(m.group(1)), 99)
    return {
        "PIX": 500,
        "PXB": 400,
        "PHB": 300,
        "NODE": 200,
        "SYS": 100,
    }.get(k, 0)


def _gpu_sku_perf(name: str) -> tuple[int, int, str]:
    """Conservative tie-breaker score favoring higher-tier SKUs on heavy stages."""
    up = name.upper()
    tier = 0
    for token, bonus in (
        ("PRO 6000", 5),
        ("A100", 4),
        ("A40", 3),
        ("RTX 5090", 5),
        ("RTX 4090", 4),
        ("RTX 3090 TI", 3),
        ("RTX 3090", 2),
        ("RTX 3080", 1),
    ):
        if token in up:
            tier = max(tier, bonus)
    if "TI" in up.split():
        tier += 1
    return (tier, 1 if "SUPER" in up else 0, up)


def _build_adj(
    gpu_ids: Sequence[int],
    links: Sequence[Sequence[Any]],
) -> dict[tuple[int, int], int]:
    wanted = set(gpu_ids)
    adj: dict[tuple[int, int], int] = {}
    for entry in links:
        if len(entry) < 3:
            continue
        a, b, kind = int(entry[0]), int(entry[1]), entry[2]
        if a in wanted and b in wanted and a != b:
            rk = link_rank(kind)
            lo, hi = (a, b) if a < b else (b, a)
            if rk > adj.get((lo, hi), 0):
                adj[(lo, hi)] = rk
    return adj


def _edge(adj: Mapping[tuple[int, int], int], a: int, b: int) -> int:
    if a == b:
        return 600
    lo, hi = (a, b) if a < b else (b, a)
    return adj.get((lo, hi), 0)


def _intra_links(adj: Mapping[tuple[int, int], int], group: Sequence[int]) -> list[int]:
    if len(group) < 2:
        return [600]
    return [_edge(adj, a, b) for a, b in itertools.combinations(group, 2)]


def _score_stages(
    stages: Sequence[Sequence[int]],
    adj: Mapping[tuple[int, int], int],
    tp: int,
    pp: int,
    dcp: int,
    heavy_pp_stage: int | None,
    gpu_perf: Mapping[int, tuple[int, ...]] | None,
) -> tuple:
    # 1. Intra-DCP clique quality (tightest sub-groups for DCP KV/LSE collectives).
    if dcp > 1 and dcp < tp:
        # Within a TP stage of `tp` ranks, DCP partners sit stride `tp // dcp` apart
        # or contiguous; vLLM forms contiguous chunks of size dcp per DCP group when
        # ranks within a TP group are adjacent: [rank // dcp] shares a DCP communicator
        # OR rank % dcp depends on orthogonal mapping. In Merlin/vLLM KV-interleave DCP,
        # default DCP ranks are contiguous pairs within TP: tp_group[k*dcp : (k+1)*dcp].
        dcp_mins: list[int] = []
        dcp_sum = 0
        for st in stages:
            for start in range(0, tp, dcp):
                sub = st[start : start + dcp]
                el = _intra_links(adj, sub)
                dcp_mins.append(min(el))
                dcp_sum += sum(el)
        dcp_score = (min(dcp_mins), dcp_sum)
    elif dcp == tp and tp > 1:
        dcp_mins = [min(_intra_links(adj, st)) for st in stages]
        dcp_sum = sum(sum(_intra_links(adj, st)) for st in stages)
        dcp_score = (min(dcp_mins), dcp_sum)
    else:
        dcp_score = (0, 0)

    # 2. Intra-TP clique quality (most critical after DCP: TP AllReduce runs every layer).
    tp_edge_lists = [_intra_links(adj, st) for st in stages]
    tp_mins = [min(el) for el in tp_edge_lists]
    phb_intact = sum(1 for m in tp_mins if m >= 300)  # PHB or better (PIX/PXB/NVLink)
    tp_sum = sum(sum(el) for el in tp_edge_lists)
    tp_score = (min(tp_mins), phb_intact, tp_sum)

    # 3. Assign the best TP clique (and faster SKUs on ties) to heavy_pp_stage.
    if heavy_pp_stage is not None and 0 <= heavy_pp_stage < pp:
        hst = stages[heavy_pp_stage]
        hel = tp_edge_lists[heavy_pp_stage]
        hperf = (
            tuple(sorted((gpu_perf[g] for g in hst), reverse=True))
            if gpu_perf and all(g in gpu_perf for g in hst)
            else ()
        )
        heavy_score = (min(hel), sum(hel), hperf)
    else:
        heavy_score = (0, 0, ())

    # 4. Cross-PP send/recv edge affinity for matching TP ranks across adjacent stages.
    pp_edges = 0
    if pp > 1:
        for s in range(pp - 1):
            for r in range(tp):
                pp_edges += _edge(adj, stages[s][r], stages[s + 1][r])

    return (dcp_score, tp_score, heavy_score, pp_edges)


def _canonical_dcp_blocks(
    tp_group: Sequence[int],
    dcp: int,
    pos_of: Mapping[int, int],
) -> list[list[int]]:
    blocks = [
        sorted(tp_group[i : i + dcp], key=pos_of.__getitem__)
        for i in range(0, len(tp_group), dcp)
    ]
    blocks.sort(key=lambda b: pos_of[b[0]])
    return blocks


def _enum_exact_stages(
    gpu_ids: Sequence[int],
    adj: Mapping[tuple[int, int], int],
    tp: int,
    pp: int,
    dcp: int,
    heavy_pp_stage: int | None,
    gpu_perf: Mapping[int, tuple[int, ...]] | None,
) -> list[list[int]]:
    pos_of = {g: idx for idx, g in enumerate(gpu_ids)}
    pool = tuple(gpu_ids)

    # Generate distinct TP sets first, ignoring internal order, then canonicalize DCP sub-blocks.
    def gen_tp_partitions(rem: tuple[int, ...], left: int):
        if left == 1:
            yield [rem]
            return
        first, rest = rem[0], rem[1:]
        for pick in itertools.combinations(rest, tp - 1):
            grp = (first, *pick)
            rem_next = tuple(x for x in rest if x not in pick)
            for tail in gen_tp_partitions(rem_next, left - 1):
                yield [grp, *tail]

    best_score = _score_stages(
        [list(gpu_ids[i * tp : (i + 1) * tp]) for i in range(pp)],
        adj, tp, pp, dcp, heavy_pp_stage, gpu_perf,
    )
    best_stages = [list(gpu_ids[i * tp : (i + 1) * tp]) for i in range(pp)]

    for tp_sets in gen_tp_partitions(pool, pp):
        # For each TP set, generate canonical DCP partitions (or sorted single group if dcp <= 1 or dcp == tp).
        per_set_variants: list[list[list[int]]] = []
        for s in tp_sets:
            if dcp <= 1 or dcp == tp:
                per_set_variants.append([sorted(s, key=pos_of.__getitem__)])
            else:
                # Partition TP group of size `tp` into `tp // dcp` sub-groups of size `dcp`.
                subs: list[list[int]] = []
                # Exact small partition for tp <= 8
                def gen_dcp(r: tuple[int, ...], blocks_acc: list[tuple[int, ...]]):
                    if not r:
                        flat: list[int] = []
                        for blk in blocks_acc:
                            flat.extend(blk)
                        subs.append(flat)
                        return
                    h, tail = r[0], r[1:]
                    for pk in itertools.combinations(tail, dcp - 1):
                        blk = tuple(sorted((h, *pk), key=pos_of.__getitem__))
                        nxt = tuple(x for x in tail if x not in pk)
                        gen_dcp(nxt, [*blocks_acc, blk])

                gen_dcp(tuple(sorted(s, key=pos_of.__getitem__)), [])
                per_set_variants.append(subs)

        # Evaluate assignment of ordered TP sets onto PP stages.
        for assigned_sets in itertools.permutations(range(pp)):
            for variant_combo in itertools.product(*(per_set_variants[idx] for idx in assigned_sets)):
                stages = [list(v) for v in variant_combo]
                # For multi-stage PP without DCP sub-permutations of TP rank positions when pp > 1
                # and dcp == 1, preserve ascending index order inside each stage.
                sc = _score_stages(stages, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)
                if sc > best_score:
                    best_score = sc
                    best_stages = stages
    return best_stages


def _greedy_refine_stages(
    gpu_ids: Sequence[int],
    adj: Mapping[tuple[int, int], int],
    tp: int,
    pp: int,
    dcp: int,
    heavy_pp_stage: int | None,
    gpu_perf: Mapping[int, tuple[int, ...]] | None,
) -> list[list[int]]:
    pos_of = {g: idx for idx, g in enumerate(gpu_ids)}
    stages = [list(gpu_ids[i * tp : (i + 1) * tp]) for i in range(pp)]
    best_score = _score_stages(stages, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)

    improved = True
    while improved:
        improved = False
        flat = [g for st in stages for g in st]
        n = len(flat)
        for i in range(n):
            for j in range(i + 1, n):
                si, ri = divmod(i, tp)
                sj, rj = divmod(j, tp)
                if si == sj and (dcp <= 1 or dcp == tp):
                    continue
                cand = [list(st) for st in stages]
                cand[si][ri], cand[sj][rj] = cand[sj][rj], cand[si][ri]
                if dcp <= 1 or dcp == tp:
                    cand[si].sort(key=pos_of.__getitem__)
                    cand[sj].sort(key=pos_of.__getitem__)
                else:
                    cand[si] = [g for blk in _canonical_dcp_blocks(cand[si], dcp, pos_of) for g in blk]
                    cand[sj] = [g for blk in _canonical_dcp_blocks(cand[sj], dcp, pos_of) for g in blk]
                sc = _score_stages(cand, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)
                if sc > best_score:
                    best_score = sc
                    stages = cand
                    improved = True
        if dcp > 1 and pp > 1 and tp > dcp:
            blocks_per_stage = tp // dcp
            total_blocks = pp * blocks_per_stage
            for bi in range(total_blocks):
                for bj in range(bi + 1, total_blocks):
                    si, ki = divmod(bi, blocks_per_stage)
                    sj, kj = divmod(bj, blocks_per_stage)
                    if si == sj:
                        continue
                    cand = [list(st) for st in stages]
                    a0, b0 = ki * dcp, kj * dcp
                    cand[si][a0 : a0 + dcp], cand[sj][b0 : b0 + dcp] = (
                        cand[sj][b0 : b0 + dcp],
                        cand[si][a0 : a0 + dcp],
                    )
                    cand[si] = [g for blk in _canonical_dcp_blocks(cand[si], dcp, pos_of) for g in blk]
                    cand[sj] = [g for blk in _canonical_dcp_blocks(cand[sj], dcp, pos_of) for g in blk]
                    sc = _score_stages(cand, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)
                    if sc > best_score:
                        best_score = sc
                        stages = cand
                        improved = True
    return stages


def choose_gpu_order(
    gpu_ids: Sequence[int],
    links: Sequence[Sequence[Any]],
    tp: int,
    pp: int,
    dcp: int = 1,
    heavy_pp_stage: int | None = None,
    gpu_perf: Mapping[int, tuple[int, ...]] | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Choose the highest-locality GPU ordering for ``TP x PP (x DCP)``.

    Input order is preserved whenever no alternative permutation scores strictly higher.
    """
    ids = [int(x) for x in gpu_ids]
    expected = tp * pp
    if tp < 1 or pp < 1 or dcp < 1 or tp % dcp != 0 or len(ids) != expected:
        raise ValueError(
            f"invalid layout tp={tp}, pp={pp}, dcp={dcp} for {len(ids)} GPUs"
        )
    if len(ids) <= 1 or len(set(ids)) != len(ids):
        return ids, {"reordered": False, "reason": "trivial_or_duplicate"}

    adj = _build_adj(ids, links)
    if not adj:
        return ids, {"reordered": False, "reason": "no_topology_links"}

    input_stages = [list(ids[i * tp : (i + 1) * tp]) for i in range(pp)]
    input_score = _score_stages(input_stages, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)

    if len(ids) <= 8:
        best_stages = _enum_exact_stages(ids, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)
    else:
        best_stages = _greedy_refine_stages(ids, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)

    best_score = _score_stages(best_stages, adj, tp, pp, dcp, heavy_pp_stage, gpu_perf)
    if best_score <= input_score:
        return ids, {"reordered": False, "reason": "kept_input", "score": repr(input_score)}

    out = [g for st in best_stages for g in st]
    return out, {
        "reordered": out != ids,
        "reason": "reordered" if out != ids else "kept_input",
        "stages": best_stages,
        "input_score": repr(input_score),
        "chosen_score": repr(best_score),
    }


def _parse_gpu_inventory(
    text: str,
) -> tuple[dict[int, str], dict[int, tuple[int, ...]]]:
    """Parse ``nvidia-smi --query-gpu=index,pci.bus_id,name --format=csv,noheader``."""
    bus_ids: dict[int, str] = {}
    perf: dict[int, tuple[int, ...]] = {}
    seen_bus: set[str] = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",", 2)]
        if len(parts) < 2 or not parts[0].isdigit():
            return {}, {}
        idx = int(parts[0])
        norm = _normalise_bus_id(parts[1])
        if norm is None or idx in bus_ids or norm in seen_bus:
            return {}, {}
        seen_bus.add(norm)
        bus_ids[idx] = norm
        if len(parts) == 3 and parts[2]:
            perf[idx] = _gpu_sku_perf(parts[2])
    return bus_ids, perf


def _query_gpu_inventory(
    run_fn=None,
) -> tuple[dict[int, str], dict[int, tuple[int, ...]]]:
    runner = run_fn or (
        lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    )
    try:
        res = runner(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id,name", "--format=csv,noheader"]
        )
        if getattr(res, "returncode", 1) != 0:
            return {}, {}
        return _parse_gpu_inventory(res.stdout or "")
    except (OSError, subprocess.SubprocessError):
        return {}, {}


def _query_gpu_perf(run_fn=None) -> dict[int, tuple[int, ...]]:
    runner = run_fn or (
        lambda cmd: subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    )
    try:
        res = runner(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"])
        if getattr(res, "returncode", 1) != 0:
            return {}
        out: dict[int, tuple[int, ...]] = {}
        for line in (res.stdout or "").splitlines():
            parts = [p.strip() for p in line.split(",", 1)]
            if len(parts) == 2 and parts[0].isdigit():
                out[int(parts[0])] = _gpu_sku_perf(parts[1])
        return out
    except (OSError, subprocess.SubprocessError):
        return {}


def detect_gpu_order(
    raw_gpus: str,
    *,
    tp: int,
    pp: int,
    dcp: int = 1,
    heavy_pp_stage: int | None = None,
    topo_text: str | None = None,
    gpu_perf: Mapping[int, tuple[int, ...]] | None = None,
    gpu_bus_ids: Mapping[int, str] | None = None,
    gpu_query_text: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Inspect ``nvidia-smi topo -m`` and return ``(ordered_csv, info)`` safely.

    Both launchers set ``CUDA_DEVICE_ORDER=PCI_BUS_ID``, so numeric entries in
    ``raw_gpus`` are PCI-ordered CUDA ordinals rather than ``nvidia-smi``
    indices. Map them to topology indices via PCI bus IDs before scoring, then
    map the chosen order back to PCI-ordered CUDA ordinals.
    """
    tokens = [t.strip() for t in raw_gpus.split(",") if t.strip()]
    if not all(t.isdigit() for t in tokens):
        return raw_gpus, {"reordered": False, "reason": "non_numeric_gpu_ids"}
    gpu_ids = [int(t) for t in tokens]
    if len(gpu_ids) != tp * pp:
        return raw_gpus, {"reordered": False, "reason": "gpu_count_mismatch"}

    try:
        parse_topo_matrix = _load_parse_topo_matrix()
    except ImportError:
        return raw_gpus, {"reordered": False, "reason": "topo_parser_unavailable"}

    live_topo = topo_text is None
    if live_topo:
        try:
            cp = subprocess.run(
                ["nvidia-smi", "topo", "-m"],
                capture_output=True,
                text=True,
                timeout=15,
            )
        except (OSError, subprocess.SubprocessError) as err:
            return raw_gpus, {"reordered": False, "reason": f"nvidia_smi_error:{err}"}
        if cp.returncode != 0 or not cp.stdout.strip():
            return raw_gpus, {"reordered": False, "reason": "nvidia_smi_failed"}
        topo_text = cp.stdout

    links, _ = parse_topo_matrix(topo_text)
    if not links:
        return raw_gpus, {"reordered": False, "reason": "empty_topo_matrix"}

    inv_perf: dict[int, tuple[int, ...]] = {}
    if gpu_bus_ids is not None:
        ordinal_map = _build_pci_ordinal_map(gpu_bus_ids)
        if ordinal_map is None:
            return raw_gpus, {"reordered": False, "reason": "gpu_bus_id_unavailable"}
        ordinal_to_topo, topo_to_ordinal = ordinal_map
    elif gpu_query_text is not None:
        bus_map, inv_perf = _parse_gpu_inventory(gpu_query_text)
        ordinal_map = _build_pci_ordinal_map(bus_map)
        if ordinal_map is None:
            return raw_gpus, {"reordered": False, "reason": "gpu_bus_id_unavailable"}
        ordinal_to_topo, topo_to_ordinal = ordinal_map
    elif live_topo:
        bus_map, inv_perf = _query_gpu_inventory()
        ordinal_map = _build_pci_ordinal_map(bus_map)
        if ordinal_map is None:
            return raw_gpus, {"reordered": False, "reason": "gpu_bus_id_unavailable"}
        ordinal_to_topo, topo_to_ordinal = ordinal_map
    else:
        ordinal_to_topo = {g: g for g in gpu_ids}
        topo_to_ordinal = {g: g for g in gpu_ids}

    if any(o not in ordinal_to_topo for o in gpu_ids):
        return raw_gpus, {"reordered": False, "reason": "gpu_ordinal_out_of_range"}

    if gpu_perf is not None:
        perf = dict(gpu_perf)
    elif inv_perf:
        perf = inv_perf
    elif live_topo:
        perf = _query_gpu_perf()
    else:
        perf = {}

    topo_ids = [ordinal_to_topo[o] for o in gpu_ids]
    ordered_topo, info = choose_gpu_order(
        topo_ids,
        links,
        tp=tp,
        pp=pp,
        dcp=dcp,
        heavy_pp_stage=heavy_pp_stage,
        gpu_perf=perf or None,
    )
    ordered = [topo_to_ordinal[t] for t in ordered_topo]
    if "stages" in info:
        info = dict(info)
        info["topo_stages"] = info["stages"]
        info["stages"] = [[topo_to_ordinal[t] for t in st] for st in info["stages"]]
    if any(ordinal_to_topo[o] != o for o in gpu_ids):
        info = dict(info)
        info["ordinal_to_topo"] = {str(o): ordinal_to_topo[o] for o in gpu_ids}
    return ",".join(map(str, ordered)), info
