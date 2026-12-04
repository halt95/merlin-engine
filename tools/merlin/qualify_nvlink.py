#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
'''Community NVLink-pair qualification tool (merlin qualify-nvlink).

What it does:
- Detects NVLink pairs via vllm/merlin/nvlink_topology.py (loaded by path so
  this CLI remains standard-library only and never imports torch/CUDA at boot).
- Plans the four comparison arms (host_transport, stock, nvl_nccl, pair_ar) on
  the exact same ordered devices, bracketing candidates with repeated host
  controls, and verifies the transport each arm actually executed.
- Evaluates the qualification suite per row: T=0 tokcmp, 524 MiB VRAM floor
  through warm-up + one 8 MP request, 4K/128K c1/c8 decode, 10K cold prefill,
  and a 128K needle. A failed control arm makes the run inconclusive, not
  qualified.
- Emits a strictly allowlisted JSON report (only known fields and enumerated
  values; any free-form string is dropped or hashed) written atomically with
  mode 0600 and audited by find_forbidden_leaks().
'''

from __future__ import annotations

import argparse
import getpass
import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
REPORT_SCHEMA_VERSION = 1
VRAM_FLOOR_MIB = 524
DEFAULT_MIN_CONTROL_BAND_PCT = 2.0
UNTESTED_COMMUNITY_LABEL = "untested (community-reported)"

REQUIRED_WORKLOADS: tuple[str, ...] = (
    "tokcmp_t0",
    "floor_524mib_8mp",
    "decode_4k_c1",
    "decode_4k_c8",
    "decode_128k_c1",
    "decode_128k_c8",
    "prefill_10k_cold",
    "needle_128k",
)

DECODE_CELL_KEYS: tuple[str, ...] = (
    "c1_4k",
    "c8_4k",
    "c1_128k",
    "c8_128k",
)

_TOPO_MOD_CACHE: Any | None = None

_RAN_PROOF: dict[str, Any] = {
    "detect_calls": 0,
    "runner_arm_calls": 0,
    "dry_run_calls": 0,
    "report_writes": 0,
    "tags": [],
}


def ran_proof_snapshot() -> dict[str, Any]:
    '''Return a copy of qualify_nvlink ran-proof counters and tags.'''
    return {
        "detect_calls": int(_RAN_PROOF["detect_calls"]),
        "runner_arm_calls": int(_RAN_PROOF["runner_arm_calls"]),
        "dry_run_calls": int(_RAN_PROOF["dry_run_calls"]),
        "report_writes": int(_RAN_PROOF["report_writes"]),
        "tags": list(_RAN_PROOF["tags"]),
    }


def reset_ran_proof() -> None:
    '''Reset ran-proof counters and tags (for deterministic tests).'''
    _RAN_PROOF["detect_calls"] = 0
    _RAN_PROOF["runner_arm_calls"] = 0
    _RAN_PROOF["dry_run_calls"] = 0
    _RAN_PROOF["report_writes"] = 0
    _RAN_PROOF["tags"] = []


def _note_ran_proof(counter: str, tag: str | None = None) -> None:
    _RAN_PROOF[counter] = int(_RAN_PROOF.get(counter, 0)) + 1
    if tag and tag not in _RAN_PROOF["tags"]:
        _RAN_PROOF["tags"].append(tag)


def load_nvlink_topology(repo: Path | None = None) -> Any:
    '''Load vllm/merlin/nvlink_topology.py by file path without importing vllm.'''
    global _TOPO_MOD_CACHE
    if repo is None:
        existing = sys.modules.get("vllm.merlin.nvlink_topology")
        if existing is not None:
            return existing
        if _TOPO_MOD_CACHE is not None:
            return _TOPO_MOD_CACHE
    root = Path(repo) if repo is not None else REPO
    path = root / "vllm" / "merlin" / "nvlink_topology.py"
    spec = importlib.util.spec_from_file_location("_merlin_nvlink_topology", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load nvlink_topology from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    if repo is None:
        _TOPO_MOD_CACHE = mod
    return mod


@dataclass(frozen=True)
class RowSpec:
    '''Qualification row contract (preserving FP8 KV, BF16 draft, medium effort).'''

    family: str
    profile_id: str
    tp_size: int
    pp_size: int
    is_vlm: bool
    kv_cache_dtype: str
    draft_head_dtype: str
    reasoning_effort: str
    max_model_len: int
    max_num_seqs: int
    kv_cache_memory_bytes: int
    stock_p2p_env: Mapping[str, str]


ROW_SPECS: dict[str, RowSpec] = {
    "flash-next": RowSpec(
        family="flash-next",
        profile_id="fn-quad-3090",
        tp_size=2,
        pp_size=2,
        is_vlm=True,
        kv_cache_dtype="fp8_e4m3",
        draft_head_dtype="bf16",
        reasoning_effort="medium",
        max_model_len=262144,
        max_num_seqs=8,
        kv_cache_memory_bytes=4_100_000_000,
        stock_p2p_env={
            "VLLM_SKIP_P2P_CHECK": "1",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_PROTO": "Simple",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",
        },
    ),
    "hy4flash": RowSpec(
        family="hy4flash",
        profile_id="hy4flash-quad-3090",
        tp_size=2,
        pp_size=2,
        is_vlm=False,
        kv_cache_dtype="fp8_ds_mla",
        draft_head_dtype="bf16",
        reasoning_effort="medium",
        max_model_len=262144,
        max_num_seqs=8,
        kv_cache_memory_bytes=1_600_000_000,
        stock_p2p_env={
            "VLLM_SKIP_P2P_CHECK": "1",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_PROTO": "Simple",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",
        },
    ),
    "inkling2-mini-tp2": RowSpec(
        family="inkling2-mini",
        profile_id="inkling2-mini-tp2-3090",
        tp_size=2,
        pp_size=1,
        is_vlm=True,
        kv_cache_dtype="fp8_e4m3",
        draft_head_dtype="bf16",
        reasoning_effort="medium",
        max_model_len=1_048_576,
        max_num_seqs=8,
        kv_cache_memory_bytes=12_100_000_000,
        stock_p2p_env={
            "VLLM_SKIP_P2P_CHECK": "1",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_PROTO": "Simple",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",
        },
    ),
    "inkling2-mini-tp4": RowSpec(
        family="inkling2-mini",
        profile_id="inkling2-mini-tp4-3090",
        tp_size=4,
        pp_size=1,
        is_vlm=True,
        kv_cache_dtype="fp8_e4m3",
        draft_head_dtype="bf16",
        reasoning_effort="medium",
        max_model_len=1_048_576,
        max_num_seqs=8,
        kv_cache_memory_bytes=16_000_000_000,
        stock_p2p_env={
            "VLLM_SKIP_P2P_CHECK": "1",
            "NCCL_P2P_LEVEL": "SYS",
            "NCCL_PROTO": "Simple",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "1",
        },
    ),
}


@dataclass(frozen=True)
class ArmSpec:
    '''One qualification arm pinned to the same ordered devices.'''

    arm_id: str
    role: str  # "control" | "stock_reference" | "candidate"
    intended_transport: str
    ordered_devices: tuple[int, ...]
    env_set: Mapping[str, str]
    env_unset: tuple[str, ...]
    sealed_quality_required: bool = False


@dataclass(frozen=True)
class ArmRunSpec:
    '''One scheduled execution in the bracketed run order.'''

    run_index: int
    rep_index: int
    arm: ArmSpec


@dataclass(frozen=True)
class QualificationPlan:
    '''Complete arm plan and bracketed execution schedule for one row.'''

    row: RowSpec
    topology_plan: Any
    ordered_devices: tuple[int, ...]
    arms: tuple[ArmSpec, ...]
    schedule: tuple[ArmRunSpec, ...]
    include_pair_ar: bool
    control_reps: int


@dataclass(frozen=True)
class ObservedTransport:
    '''Transport actually taken by an arm (parsed from server/NCCL/ran-proof logs).'''

    nccl_p2p_disabled: bool
    nccl_p2p_level: str | None = None
    nvlink_used: bool = False
    ipc_ar_used: bool = False
    pair_ar_used: bool = False
    ran_proof_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class TransportVerification:
    '''Verification verdict comparing intended vs observed transport.'''

    intended_transport: str
    verified_transport: str
    transport_ok: bool
    stock_took_nvlink: bool
    physical_pcie_comparison_valid: bool
    reason: str


@dataclass(frozen=True)
class TokcmpResult:
    matched_prompts: int
    total_prompts: int
    first_diff_token: int | None = None

    @property
    def all_match(self) -> bool:
        return self.total_prompts > 0 and self.matched_prompts == self.total_prompts


@dataclass(frozen=True)
class FloorResult:
    min_free_mib: float
    eight_mp_image_ran: bool = True
    eight_mp_image_ok: bool = True
    xid_count: int = 0
    uncorrected_aer_count: int = 0
    corrected_aer_count: int = 0  # Settled rule: corrected AER is NOT a failure.


@dataclass(frozen=True)
class DecodeCell:
    tok_s: float
    step_ms: float
    acceptance: float


@dataclass(frozen=True)
class PrefillResult:
    ttft_s: float
    tok_s: float


@dataclass(frozen=True)
class NeedleResult:
    found: bool
    ttft_s: float


@dataclass(frozen=True)
class ArmRunResult:
    '''Measured result returned by the injectable runner for one scheduled arm run.'''

    arm_id: str
    rep_index: int
    observed_transport: ObservedTransport
    pool_tokens: int
    fit_ok: bool
    tokcmp: TokcmpResult
    floor: FloorResult
    decode: Mapping[str, DecodeCell]
    prefill_10k: PrefillResult
    needle_128k: NeedleResult
    sealed_quality_passed: bool | None = None
    ran_proof: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ArmVerdict:
    arm_id: str
    role: str
    passed: bool
    transport_ok: bool
    identity_ok: bool
    equal_pool: bool
    clean_floor: bool
    needle_ok: bool
    no_regression: bool
    sealed_quality_ok: bool
    repeatable_gain: bool
    stock_took_nvlink: bool
    physical_pcie_comparison_valid: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class QualificationVerdict:
    qualified: bool
    promote_pair_ar: bool
    control_band_pct: float
    identity_ok: bool
    equal_pool: bool
    clean_floor: bool
    no_regression: bool
    transport_verified: bool
    needle_128k_ok: bool
    arm_verdicts: Mapping[str, ArmVerdict]
    deltas_vs_host_pct: Mapping[str, Mapping[str, float]]
    reasons: tuple[str, ...]
    inconclusive: bool = False


def resolve_row_spec(model_key: str, *, pair_count: int = 2) -> RowSpec:
    '''Resolve a CLI model key to its RowSpec.'''
    if model_key == "inkling2-mini":
        return ROW_SPECS["inkling2-mini-tp4" if pair_count >= 2 else "inkling2-mini-tp2"]
    if model_key not in ROW_SPECS:
        known = ", ".join(sorted([*ROW_SPECS, "inkling2-mini"]))
        raise ValueError(f"unknown model {model_key!r}; expected one of: {known}")
    return ROW_SPECS[model_key]


def plan_qualification_arms(
    topo_plan: Any,
    row: RowSpec,
    *,
    include_pair_ar: bool = True,
    control_reps: int = 2,
    repo: Path | None = None,
) -> QualificationPlan:
    '''Plan all qualification arms on the exact same ordered devices.

    Brackets candidate arms with repeated host_transport controls so A/A noise
    is measured directly on the member's own hardware.
    '''
    if control_reps < 1:
        raise ValueError(f"control_reps must be >= 1, got {control_reps}")
    topo = load_nvlink_topology(repo)
    pair_ar_env = topo.NVLINK_PAIR_AR_ENV
    ordered = tuple(int(i) for i in topo_plan.rank_to_device)
    if len(ordered) != row.tp_size * row.pp_size:
        raise ValueError(
            f"topology plan provides {len(ordered)} devices; row {row.profile_id} "
            f"needs {row.tp_size * row.pp_size}"
        )
    cvd = ",".join(str(i) for i in ordered)
    common_env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": cvd,
    }

    host_arm = ArmSpec(
        arm_id="host_transport",
        role="control",
        intended_transport=topo.TRANSPORT_NCCL_SHM,
        ordered_devices=ordered,
        env_set={
            **common_env,
            "NCCL_P2P_DISABLE": "1",
            pair_ar_env: "0",
        },
        env_unset=(
            "NCCL_P2P_LEVEL",
            "NCCL_PROTO",
            "NCCL_ALGO",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
        ),
    )

    stock_arm = ArmSpec(
        arm_id="stock",
        role="stock_reference",
        intended_transport="stock_recipe",
        ordered_devices=ordered,
        env_set={
            **common_env,
            **dict(row.stock_p2p_env),
            pair_ar_env: "0",
        },
        env_unset=("NCCL_P2P_DISABLE",),
    )

    nvl_nccl_arm = ArmSpec(
        arm_id="nvl_nccl",
        role="candidate",
        intended_transport=topo.TRANSPORT_NCCL_NVL,
        ordered_devices=ordered,
        env_set={
            **common_env,
            "NCCL_P2P_LEVEL": "NVL",
            pair_ar_env: "0",
        },
        env_unset=(
            "NCCL_P2P_DISABLE",
            "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
        ),
    )

    arms: list[ArmSpec] = [host_arm, stock_arm, nvl_nccl_arm]
    if include_pair_ar:
        pair_ar_arm = ArmSpec(
            arm_id="pair_ar",
            role="candidate",
            intended_transport=topo.TRANSPORT_PAIR_IPC_AR,
            ordered_devices=ordered,
            env_set={
                **common_env,
                "NCCL_P2P_LEVEL": "NVL",
                pair_ar_env: "1",
            },
            env_unset=("NCCL_P2P_DISABLE",),
            # TP4 pair-reduce -> leader-exchange changes reduction order.
            sealed_quality_required=(row.tp_size == 4),
        )
        arms.append(pair_ar_arm)

    # Bracket candidates with repeated host_transport controls:
    # host(0) -> stock -> nvl_nccl -> [pair_ar] -> host(1) [-> host(2)...]
    schedule: list[ArmRunSpec] = []
    run_idx = 0
    schedule.append(ArmRunSpec(run_index=run_idx, rep_index=0, arm=host_arm))
    run_idx += 1
    for a in arms[1:]:
        schedule.append(ArmRunSpec(run_index=run_idx, rep_index=0, arm=a))
        run_idx += 1
    for rep in range(1, control_reps):
        schedule.append(ArmRunSpec(run_index=run_idx, rep_index=rep, arm=host_arm))
        run_idx += 1

    return QualificationPlan(
        row=row,
        topology_plan=topo_plan,
        ordered_devices=ordered,
        arms=tuple(arms),
        schedule=tuple(schedule),
        include_pair_ar=include_pair_ar,
        control_reps=control_reps,
    )


_VALID_NCCL_P2P_LEVELS: frozenset[str] = frozenset(
    {"NVL", "PIX", "PXB", "PHB", "NODE", "SYS", "LOC"}
)


def _sanitize_nccl_level(raw: str | None) -> str:
    lvl = (raw or "").strip().upper()
    if not lvl:
        return "NONE"
    return lvl if lvl in _VALID_NCCL_P2P_LEVELS else "OTHER"


def verify_arm_transport(
    arm: ArmSpec,
    observed: ObservedTransport,
    *,
    host_control_verified: bool = True,
    repo: Path | None = None,
) -> TransportVerification:
    '''Verify the actual transport taken by an arm and label NVLink leakage.'''
    topo = load_nvlink_topology(repo)
    if observed.pair_ar_used:
        actual = topo.TRANSPORT_PAIR_IPC_AR
    elif observed.nvlink_used and not observed.nccl_p2p_disabled:
        actual = topo.TRANSPORT_NCCL_NVL
    elif observed.nccl_p2p_disabled and not observed.nvlink_used and not observed.ipc_ar_used:
        actual = topo.TRANSPORT_NCCL_SHM
    elif observed.ipc_ar_used:
        actual = "pcie_ipc"
    else:
        actual = "unknown"

    stock_took_nvlink = arm.arm_id == "stock" and bool(observed.nvlink_used)

    if arm.arm_id == "host_transport":
        ok = (
            observed.nccl_p2p_disabled
            and not observed.nvlink_used
            and not observed.ipc_ar_used
            and not observed.pair_ar_used
        )
        reason = (
            "verified forced host/SHM transport"
            if ok
            else f"host_transport arm leaked peer/NVLink transport (observed {actual})"
        )
        return TransportVerification(
            intended_transport=arm.intended_transport,
            verified_transport=actual,
            transport_ok=ok,
            stock_took_nvlink=False,
            physical_pcie_comparison_valid=ok,
            reason=reason,
        )

    if arm.arm_id == "stock":
        reason = (
            "stock recipe arm also took NVLink; use forced host_transport arm for physical PCIe/SHM delta"
            if stock_took_nvlink
            else f"stock recipe arm observed transport {actual}"
        )
        return TransportVerification(
            intended_transport=arm.intended_transport,
            verified_transport=actual,
            transport_ok=(actual != "unknown"),
            stock_took_nvlink=stock_took_nvlink,
            physical_pcie_comparison_valid=host_control_verified and not stock_took_nvlink,
            reason=reason,
        )

    if arm.arm_id == "nvl_nccl":
        safe_lvl = _sanitize_nccl_level(observed.nccl_p2p_level)
        ok = (
            not observed.nccl_p2p_disabled
            and safe_lvl == "NVL"
            and observed.nvlink_used
            and not observed.pair_ar_used
        )
        reason = (
            "verified NVL NCCL P2P level over NVLink (stock numerics)"
            if ok
            else f"nvl_nccl arm did not verify NVLink NCCL transport (observed {actual}, level {safe_lvl})"
        )
        return TransportVerification(
            intended_transport=arm.intended_transport,
            verified_transport=actual,
            transport_ok=ok,
            stock_took_nvlink=False,
            physical_pcie_comparison_valid=host_control_verified and ok,
            reason=reason,
        )

    if arm.arm_id == "pair_ar":
        ok = (
            not observed.nccl_p2p_disabled
            and observed.nvlink_used
            and observed.pair_ar_used
        )
        reason = (
            "verified pair-aware NVLink IPC all-reduce"
            if ok
            else f"pair_ar arm did not verify pair-aware IPC execution (observed {actual})"
        )
        return TransportVerification(
            intended_transport=arm.intended_transport,
            verified_transport=actual,
            transport_ok=ok,
            stock_took_nvlink=False,
            physical_pcie_comparison_valid=host_control_verified and ok,
            reason=reason,
        )

    return TransportVerification(
        intended_transport=arm.intended_transport,
        verified_transport=actual,
        transport_ok=False,
        stock_took_nvlink=False,
        physical_pcie_comparison_valid=False,
        reason="unknown arm",
    )


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _pct_delta(candidate: float, baseline: float) -> float:
    if baseline == 0.0:
        return 0.0
    return ((candidate - baseline) / baseline) * 100.0


def _compute_control_band_pct(
    control_runs: Sequence[ArmRunResult],
    min_band_pct: float = DEFAULT_MIN_CONTROL_BAND_PCT,
) -> float:
    '''Compute empirical A/A spread across repeated host_transport controls.'''
    if len(control_runs) < 2:
        return float(min_band_pct)
    max_spread = 0.0
    for key in DECODE_CELL_KEYS:
        toks = [r.decode[key].tok_s for r in control_runs if key in r.decode]
        steps = [r.decode[key].step_ms for r in control_runs if key in r.decode]
        for series in (toks, steps):
            if len(series) >= 2 and _mean(series) > 0:
                spread = ((max(series) - min(series)) / _mean(series)) * 100.0
                max_spread = max(max_spread, spread)
    ttfts = [r.prefill_10k.ttft_s for r in control_runs if r.prefill_10k.ttft_s > 0]
    if len(ttfts) >= 2 and _mean(ttfts) > 0:
        max_spread = max(max_spread, ((max(ttfts) - min(ttfts)) / _mean(ttfts)) * 100.0)
    return round(max(float(min_band_pct), max_spread), 3)


def evaluate_qualification(
    plan: QualificationPlan,
    results: Sequence[ArmRunResult],
    *,
    min_control_band_pct: float = DEFAULT_MIN_CONTROL_BAND_PCT,
    repo: Path | None = None,
) -> QualificationVerdict:
    '''Compute qualify verdict: identity, equal pool, clean floor, no regression.

    A failed host_transport control arm makes the run inconclusive, not qualified.
    '''
    arms_by_id = {a.arm_id: a for a in plan.arms}
    runs_by_arm: dict[str, list[ArmRunResult]] = {}
    for res in results:
        runs_by_arm.setdefault(res.arm_id, []).append(res)

    control_runs = runs_by_arm.get("host_transport", [])
    if not control_runs:
        raise ValueError("missing host_transport control results")

    control_verifs = [
        verify_arm_transport(arms_by_id["host_transport"], r.observed_transport, repo=repo)
        for r in control_runs
    ]
    host_control_verified = all(v.transport_ok for v in control_verifs)
    control_band = _compute_control_band_pct(control_runs, min_control_band_pct)
    control_pool = control_runs[0].pool_tokens
    control_pool_consistent = all(r.pool_tokens == control_pool and r.fit_ok for r in control_runs)

    # Aggregate control baselines across repeated control runs.
    ctrl_decode_tok = {
        k: _mean([r.decode[k].tok_s for r in control_runs if k in r.decode])
        for k in DECODE_CELL_KEYS
    }
    ctrl_decode_step = {
        k: _mean([r.decode[k].step_ms for r in control_runs if k in r.decode])
        for k in DECODE_CELL_KEYS
    }
    ctrl_decode_acc = {
        k: _mean([r.decode[k].acceptance for r in control_runs if k in r.decode])
        for k in DECODE_CELL_KEYS
    }
    ctrl_prefill_ttft = _mean([r.prefill_10k.ttft_s for r in control_runs])

    arm_verdicts: dict[str, ArmVerdict] = {}
    deltas_vs_host: dict[str, dict[str, float]] = {}

    for arm in plan.arms:
        arm_runs = runs_by_arm.get(arm.arm_id, [])
        if not arm_runs:
            arm_verdicts[arm.arm_id] = ArmVerdict(
                arm_id=arm.arm_id,
                role=arm.role,
                passed=False,
                transport_ok=False,
                identity_ok=False,
                equal_pool=False,
                clean_floor=False,
                needle_ok=False,
                no_regression=False,
                sealed_quality_ok=not arm.sealed_quality_required,
                repeatable_gain=False,
                stock_took_nvlink=False,
                physical_pcie_comparison_valid=False,
                reasons=(f"arm {arm.arm_id} has no recorded runs",),
            )
            continue

        verifs = [
            verify_arm_transport(
                arm, r.observed_transport, host_control_verified=host_control_verified, repo=repo
            )
            for r in arm_runs
        ]
        t_ok = all(v.transport_ok for v in verifs)
        stock_nvl = any(v.stock_took_nvlink for v in verifs)
        pcie_cmp_valid = all(v.physical_pcie_comparison_valid for v in verifs)

        id_ok = all(r.tokcmp.all_match for r in arm_runs)
        eq_pool = control_pool_consistent and all(
            r.pool_tokens == control_pool and r.fit_ok for r in arm_runs
        )

        # Floor check: >= 524 MiB free, 8 MP image OK (for VLMs), 0 Xid, 0 uncorrected AER.
        # Settled rule: corrected PCIe AER is NOT a failure.
        floor_ok = True
        floor_reasons: list[str] = []
        for r in arm_runs:
            fl = r.floor
            if fl.min_free_mib < VRAM_FLOOR_MIB:
                floor_ok = False
                floor_reasons.append(
                    f"min_free_mib {fl.min_free_mib:.1f} < {VRAM_FLOOR_MIB} MiB floor"
                )
            if plan.row.is_vlm and (not fl.eight_mp_image_ran or not fl.eight_mp_image_ok):
                floor_ok = False
                floor_reasons.append("8 MP image floor check did not pass")
            if fl.xid_count > 0:
                floor_ok = False
                floor_reasons.append(f"detected {fl.xid_count} GPU Xid error(s)")
            if fl.uncorrected_aer_count > 0:
                floor_ok = False
                floor_reasons.append(
                    f"detected {fl.uncorrected_aer_count} uncorrected/fatal PCIe AER error(s)"
                )

        needle_ok = all(r.needle_128k.found for r in arm_runs)
        sealed_ok = (not arm.sealed_quality_required) or all(
            r.sealed_quality_passed is True for r in arm_runs
        )

        arm_deltas: dict[str, float] = {}
        regressed_reasons: list[str] = []
        gain_outside_band = False
        for k in DECODE_CELL_KEYS:
            c_tok = _mean([r.decode[k].tok_s for r in arm_runs if k in r.decode])
            c_step = _mean([r.decode[k].step_ms for r in arm_runs if k in r.decode])
            c_acc = _mean([r.decode[k].acceptance for r in arm_runs if k in r.decode])
            d_tok = round(_pct_delta(c_tok, ctrl_decode_tok[k]), 3)
            d_step = round(_pct_delta(c_step, ctrl_decode_step[k]), 3)
            d_acc = round(_pct_delta(c_acc, ctrl_decode_acc[k]), 3)
            arm_deltas[f"decode_{k}_tok_s_pct"] = d_tok
            arm_deltas[f"decode_{k}_step_ms_pct"] = d_step
            arm_deltas[f"decode_{k}_acceptance_pct"] = d_acc
            if arm.role == "candidate":
                if d_tok < -control_band:
                    regressed_reasons.append(
                        f"decode {k} tok/s regressed {d_tok:+.2f}% (band +/-{control_band:.2f}%)"
                    )
                if d_step > control_band:
                    regressed_reasons.append(
                        f"decode {k} step_ms regressed {d_step:+.2f}% (band +/-{control_band:.2f}%)"
                    )
                if d_acc < -control_band:
                    regressed_reasons.append(
                        f"decode {k} acceptance dropped {d_acc:+.2f}% (band +/-{control_band:.2f}%)"
                    )
                if d_tok > control_band or d_step < -control_band:
                    gain_outside_band = True

        c_ttft = _mean([r.prefill_10k.ttft_s for r in arm_runs])
        d_ttft = round(_pct_delta(c_ttft, ctrl_prefill_ttft), 3)
        arm_deltas["prefill_10k_ttft_pct"] = d_ttft
        if arm.role == "candidate":
            if d_ttft > control_band:
                regressed_reasons.append(
                    f"10K cold prefill TTFT regressed {d_ttft:+.2f}% (band +/-{control_band:.2f}%)"
                )
            if d_ttft < -control_band:
                gain_outside_band = True

        deltas_vs_host[arm.arm_id] = arm_deltas
        no_reg = len(regressed_reasons) == 0

        reasons: list[str] = []
        if not t_ok:
            reasons.extend(v.reason for v in verifs if not v.transport_ok)
        if stock_nvl:
            reasons.append("stock recipe arm also took NVLink (not a PCIe baseline)")
        if not id_ok:
            reasons.append("T=0 tokcmp mismatch")
        if not eq_pool:
            reasons.append("KV pool tokens or fit mismatch vs control")
        reasons.extend(floor_reasons)
        if not needle_ok:
            reasons.append("128K needle check failed")
        reasons.extend(regressed_reasons)
        if not sealed_ok:
            reasons.append("sealed quality check required for arithmetic-changing collective")

        passed = t_ok and id_ok and eq_pool and floor_ok and needle_ok and no_reg and sealed_ok
        arm_verdicts[arm.arm_id] = ArmVerdict(
            arm_id=arm.arm_id,
            role=arm.role,
            passed=passed,
            transport_ok=t_ok,
            identity_ok=id_ok,
            equal_pool=eq_pool,
            clean_floor=floor_ok,
            needle_ok=needle_ok,
            no_regression=no_reg,
            sealed_quality_ok=sealed_ok,
            repeatable_gain=gain_outside_band,
            stock_took_nvlink=stock_nvl,
            physical_pcie_comparison_valid=pcie_cmp_valid,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    ctrl_v = arm_verdicts["host_transport"]
    nvl_v = arm_verdicts["nvl_nccl"]
    pair_v = arm_verdicts.get("pair_ar")
    control_passed = ctrl_v.passed
    inconclusive = not control_passed
    qualified = control_passed and nvl_v.passed
    promote_pair_ar = bool(
        qualified
        and pair_v is not None
        and pair_v.passed
        and pair_v.repeatable_gain
        and pair_v.sealed_quality_ok
    )

    top_reasons: list[str] = []
    if not control_passed:
        top_reasons.append("host_transport control arm failed; run inconclusive")
        top_reasons.extend(f"host_transport: {r}" for r in ctrl_v.reasons)
    top_reasons.extend(f"nvl_nccl: {r}" for r in nvl_v.reasons)
    if pair_v is not None and not promote_pair_ar:
        if pair_v.reasons:
            top_reasons.extend(f"pair_ar: {r}" for r in pair_v.reasons)
        elif not pair_v.repeatable_gain:
            top_reasons.append("pair_ar: no repeatable gain outside control band; keep nvl_nccl default")

    return QualificationVerdict(
        qualified=qualified,
        promote_pair_ar=promote_pair_ar,
        control_band_pct=control_band,
        identity_ok=ctrl_v.identity_ok and nvl_v.identity_ok,
        equal_pool=ctrl_v.equal_pool and nvl_v.equal_pool,
        clean_floor=ctrl_v.clean_floor and nvl_v.clean_floor,
        no_regression=nvl_v.no_regression,
        transport_verified=ctrl_v.transport_ok and nvl_v.transport_ok,
        needle_128k_ok=ctrl_v.needle_ok and nvl_v.needle_ok,
        arm_verdicts=arm_verdicts,
        deltas_vs_host_pct=deltas_vs_host,
        reasons=tuple(dict.fromkeys(top_reasons)),
        inconclusive=inconclusive,
    )


# ---------------------------------------------------------------------------
# Strict allowlist report projection & leak guard
# ---------------------------------------------------------------------------

ALLOWED_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "tool",
        "status_label",
        "build",
        "checkpoint",
        "hardware",
        "topology",
        "settings",
        "arms",
        "aggregates",
        "verdict",
    }
)

_ALLOWED_ARM_IDS: frozenset[str] = frozenset(
    {"host_transport", "stock", "nvl_nccl", "pair_ar"}
)
_ALLOWED_ARM_ROLES: frozenset[str] = frozenset(
    {"control", "stock_reference", "candidate", "unknown"}
)
_ALLOWED_TOPO_CLASSES: frozenset[str] = frozenset(
    {"nvlink_pairs", "full_p2p", "partial_no_matching", "nop2p"}
)
_ALLOWED_FAMILIES: frozenset[str] = frozenset(spec.family for spec in ROW_SPECS.values())
_ALLOWED_PROFILES: frozenset[str] = frozenset(spec.profile_id for spec in ROW_SPECS.values())
_ALLOWED_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})
_ALLOWED_KV_DTYPES: frozenset[str] = frozenset({"fp8_e4m3", "fp8_ds_mla"})
_ALLOWED_DRAFT_DTYPES: frozenset[str] = frozenset({"bf16"})

_FORBIDDEN_KEY_NAMES: frozenset[str] = frozenset(
    {
        "hostname",
        "host",
        "fqdn",
        "username",
        "user",
        "ip",
        "ip_address",
        "uuid",
        "gpu_uuid",
        "mig",
        "mig_id",
        "serial",
        "bus_id",
        "bus_ids",
        "pci_bus_id",
        "pci_bus_ids",
        "path",
        "paths",
        "models_dir",
        "ckpt_dir",
        "checkpoint_dir",
        "env",
        "environ",
        "environment",
        "prompt",
        "prompts",
        "completion",
        "completions",
        "response",
        "api_key",
        "token",
        "secret",
        "password",
        "credentials",
    }
)

_HEX_HASH_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
_DRIVER_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,2}$")
_GPU_MODEL_ALLOW_RE = re.compile(
    r"^(?:NVIDIA\s+)?(?:GeForce\s+)?"
    r"(?:RTX|GTX|Tesla|Quadro|TITAN|[AHLB])\s*[0-9]{2,4}[A-Za-z]?"
    r"(?:\s+(?:Ti|SUPER|Ada|Generation|SXM\d?|PCIe|NVL|PRO|Blackwell|Workstation|Max-Q|GPU)){0,4}$",
    re.IGNORECASE,
)
_RAN_PROOF_TAG_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}(?::[a-z][a-z0-9_]{0,31})?$")
_RAN_PROOF_COUNT_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

_GPU_UUID_PAT = re.compile(
    r"\b(?:(?:GPU|MIG)-(?:GPU-)?[0-9a-fA-F]{4,}(?:-[0-9a-fA-F]{2,})*|"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b",
    re.IGNORECASE,
)
_PCI_BDF_PAT = re.compile(
    r"(?<![0-9a-fA-F:])(?:[0-9a-fA-F]{1,8}:)?[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b"
)
_UNIX_PATH_PAT = re.compile(
    r"(?:^|(?<=[\s'\"=(,:]))(?:"
    r"~[A-Za-z0-9._-]*[/\\]\S*|"
    r"~(?=$|[\s'\"(),;])|"
    r"/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._/-]*|"
    r"/(?:home|root|mnt|opt|tmp|var|etc|usr|srv|data|scratch|media|run|sys|proc|dev|bin|lib|boot|Users|Volumes)\b(?:/\S*)?"
    r")"
)
_WIN_PATH_PAT = re.compile(r"(?:[A-Za-z]:[/\\]|\\\\[A-Za-z0-9._-]+\\)[^\s'\")]*")
_SECRET_PAT = re.compile(r"\b(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{8,}|Bearer\s+\S+)\b")
_ENV_ASSIGN_PAT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{1,}=\S+")
_IPV4_PAT = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_IPV6_PAT = re.compile(
    r"(?<![0-9a-fA-F:])(?:(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}|"
    r"(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{0,4}|"
    r"::(?:[0-9a-fA-F]{1,4}:){0,5}[0-9a-fA-F]{1,4})(?![0-9a-fA-F:])"
)
_FQDN_PAT = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\."
    r"(?:lan|local|localdomain|internal|intranet|corp|home|arpa|com|net|org|io|dev|edu|gov|uk|de|fr|cloud|ai|co|us|eu)\b",
    re.IGNORECASE,
)

_GENERIC_IDENTITY_TOKENS: frozenset[str] = frozenset(
    {
        "localhost",
        "root",
        "user",
        "admin",
        "unknown",
        "none",
        "default",
        "runner",
        "ubuntu",
        "linux",
        "windows",
        "host",
        "node",
        "local",
    }
)

_ALLOWED_REASON_RE = re.compile(
    r"^(?:(?:host_transport|stock|nvl_nccl|pair_ar): )?(?:"
    r"verified forced host/SHM transport|"
    r"host_transport arm leaked peer/NVLink transport \(observed (?:nccl_nvl|pair_ipc_ar|nccl_shm|pcie_ipc|unknown)\)|"
    r"stock recipe arm also took NVLink; use forced host_transport arm for physical PCIe/SHM delta|"
    r"stock recipe arm observed transport (?:nccl_nvl|pair_ipc_ar|nccl_shm|pcie_ipc|unknown)|"
    r"verified NVL NCCL P2P level over NVLink \(stock numerics\)|"
    r"nvl_nccl arm did not verify NVLink NCCL transport \(observed (?:nccl_nvl|pair_ipc_ar|nccl_shm|pcie_ipc|unknown), level (?:NVL|PIX|PXB|PHB|NODE|SYS|LOC|NONE|OTHER)\)|"
    r"verified pair-aware NVLink IPC all-reduce|"
    r"pair_ar arm did not verify pair-aware IPC execution \(observed (?:nccl_nvl|pair_ipc_ar|nccl_shm|pcie_ipc|unknown)\)|"
    r"unknown arm|"
    r"arm (?:host_transport|stock|nvl_nccl|pair_ar) has no recorded runs|"
    r"min_free_mib -?\d+(?:\.\d+)? < \d+ MiB floor|"
    r"8 MP image floor check did not pass|"
    r"detected \d+ GPU Xid error\(s\)|"
    r"detected \d+ uncorrected/fatal PCIe AER error\(s\)|"
    r"decode (?:c1_4k|c8_4k|c1_128k|c8_128k) tok/s regressed [+-]\d+(?:\.\d+)?% \(band \+/-\d+(?:\.\d+)?%\)|"
    r"decode (?:c1_4k|c8_4k|c1_128k|c8_128k) step_ms regressed [+-]\d+(?:\.\d+)?% \(band \+/-\d+(?:\.\d+)?%\)|"
    r"decode (?:c1_4k|c8_4k|c1_128k|c8_128k) acceptance dropped [+-]\d+(?:\.\d+)?% \(band \+/-\d+(?:\.\d+)?%\)|"
    r"10K cold prefill TTFT regressed [+-]\d+(?:\.\d+)?% \(band \+/-\d+(?:\.\d+)?%\)|"
    r"stock recipe arm also took NVLink \(not a PCIe baseline\)|"
    r"T=0 tokcmp mismatch|"
    r"KV pool tokens or fit mismatch vs control|"
    r"128K needle check failed|"
    r"sealed quality check required for arithmetic-changing collective|"
    r"host_transport control arm failed; run inconclusive|"
    r"no repeatable gain outside control band; keep nvl_nccl default"
    r")$"
)


def _local_identity_tokens(extra_tokens: Sequence[str] = ()) -> tuple[str, ...]:
    '''Collect non-trivial local hostname and username tokens for leak detection.'''
    candidates: list[str] = []
    for fn in (socket.gethostname, socket.getfqdn, getpass.getuser):
        try:
            val = fn()
            if val:
                candidates.append(str(val))
        except Exception:  # noqa: BLE001
            pass
    for env_key in ("HOSTNAME", "COMPUTERNAME", "USER", "USERNAME"):
        val = os.environ.get(env_key)
        if val:
            candidates.append(val)
    candidates.extend(str(t) for t in extra_tokens if t)

    out: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        s = raw.strip()
        parts = [s]
        if "." in s:
            parts.append(s.split(".", 1)[0])
        for tok in parts:
            tl = tok.lower()
            if (
                len(tok) < 3
                or tok.isdigit()
                or tl in _GENERIC_IDENTITY_TOKENS
                or tl in seen
            ):
                continue
            seen.add(tl)
            out.append(tok)
    return tuple(out)


def _string_forbidden_labels(
    text: str, *, identity_tokens: Sequence[str] = ()
) -> list[str]:
    found: list[str] = []
    for label, pat in (
        ("gpu_uuid", _GPU_UUID_PAT),
        ("pci_bus_id", _PCI_BDF_PAT),
        ("unix_path", _UNIX_PATH_PAT),
        ("windows_path", _WIN_PATH_PAT),
        ("secret_token", _SECRET_PAT),
        ("env_assignment", _ENV_ASSIGN_PAT),
        ("ipv4_address", _IPV4_PAT),
        ("ipv6_address", _IPV6_PAT),
        ("fqdn", _FQDN_PAT),
    ):
        if pat.search(text):
            found.append(label)
    for tok in identity_tokens:
        if re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(tok)}(?![A-Za-z0-9_])",
            text,
            re.IGNORECASE,
        ):
            found.append("hostname_or_user")
            break
    return found


def _clean_enum(raw: Any, allowed: frozenset[str], default: str = "unknown") -> str:
    s = str(raw or "").strip()
    return s if s in allowed else default


def _clean_hash(raw: Any, default: str = "unknown") -> str:
    s = str(raw or "").strip()
    return s.lower() if _HEX_HASH_RE.fullmatch(s) else default


def _clean_driver(raw: Any) -> str:
    s = str(raw or "").strip()
    return s if _DRIVER_RE.fullmatch(s) else "unknown"


def _clean_gpu_model(raw: Any) -> str:
    '''Allowlist standard GPU marketing names; drop any free-form or leaking string.'''
    s = " ".join(str(raw or "").split())
    if not s or not _GPU_MODEL_ALLOW_RE.fullmatch(s):
        return "unknown"
    if _string_forbidden_labels(s, identity_tokens=_local_identity_tokens()):
        return "unknown"
    return s


def _hash_freeform(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]
    return f"redacted_freeform_sha256:{digest}"


def _clean_reason_text(text: str) -> str:
    '''Allowlist known qualification reason templates; hash any free-form string.'''
    s = " ".join(str(text or "").split())
    if not s:
        return _hash_freeform("")
    if _ALLOWED_REASON_RE.fullmatch(s) and not _string_forbidden_labels(
        s, identity_tokens=_local_identity_tokens()
    ):
        return s
    return _hash_freeform(s)


def _clean_ran_proof_tag(raw: Any) -> str | None:
    '''Allowlist lowercase identifier tags; drop any free-form or forbidden tag.'''
    s = str(raw or "").strip()
    if not _RAN_PROOF_TAG_RE.fullmatch(s):
        return None
    for colon_part in s.split(":"):
        if colon_part in _FORBIDDEN_KEY_NAMES:
            return None
        for under_part in colon_part.split("_"):
            if under_part in _FORBIDDEN_KEY_NAMES:
                return None
    if _string_forbidden_labels(s, identity_tokens=_local_identity_tokens()):
        return None
    return s


def _clean_ran_proof_count_key(raw: Any) -> str | None:
    '''Allowlist lowercase snake_case counter keys; drop forbidden or free-form keys.'''
    s = str(raw or "").strip()
    if not _RAN_PROOF_COUNT_KEY_RE.fullmatch(s):
        return None
    if s in _FORBIDDEN_KEY_NAMES:
        return None
    for part in s.split("_"):
        if part in _FORBIDDEN_KEY_NAMES:
            return None
    if _string_forbidden_labels(s, identity_tokens=_local_identity_tokens()):
        return None
    return s


def find_forbidden_leaks(
    obj: Any,
    *,
    prefix: str = "",
    extra_forbidden_tokens: Sequence[str] = (),
) -> list[str]:
    '''Recursively audit a report object for forbidden keys or leaked sensitive patterns.'''
    id_tokens = _local_identity_tokens(extra_forbidden_tokens)
    return _find_forbidden_leaks_impl(obj, prefix=prefix, identity_tokens=id_tokens)


def _find_forbidden_leaks_impl(
    obj: Any,
    *,
    prefix: str,
    identity_tokens: Sequence[str],
) -> list[str]:
    leaks: list[str] = []
    if isinstance(obj, Mapping):
        if prefix == "":
            extra = set(obj.keys()) - ALLOWED_TOP_LEVEL_KEYS
            for k in sorted(extra):
                leaks.append(f"disallowed top-level key: {k}")
        for k, v in obj.items():
            ks = str(k)
            path = f"{prefix}.{ks}" if prefix else ks
            if ks.lower() in _FORBIDDEN_KEY_NAMES:
                leaks.append(f"forbidden key: {path}")
            leaks.extend(
                _find_forbidden_leaks_impl(
                    v, prefix=path, identity_tokens=identity_tokens
                )
            )
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            leaks.extend(
                _find_forbidden_leaks_impl(
                    item, prefix=f"{prefix}[{i}]", identity_tokens=identity_tokens
                )
            )
    elif isinstance(obj, str):
        for label in _string_forbidden_labels(obj, identity_tokens=identity_tokens):
            leaks.append(f"forbidden {label} in {prefix}")
    return leaks


def build_allowlisted_report(
    plan: QualificationPlan,
    results: Sequence[ArmRunResult],
    verdict: QualificationVerdict,
    *,
    build_meta: Mapping[str, Any],
    checkpoint_meta: Mapping[str, Any],
    hardware_meta: Mapping[str, Any],
) -> dict[str, Any]:
    '''Project qualification data strictly into the allowlisted community report schema.

    Emits only known fields and enumerated values; drops or hashes any
    free-form string, then verifies zero forbidden leaks before returning.
    '''
    tp = plan.topology_plan
    power_w = hardware_meta.get("power_limit_w")
    power_val = None if power_w is None else round(float(power_w), 1)
    power_cap_220w = None if power_val is None else (abs(power_val - 220.0) <= 1.0)

    arm_entries: list[dict[str, Any]] = []
    for res in results:
        av = verdict.arm_verdicts.get(res.arm_id)
        decode_out: dict[str, dict[str, float]] = {}
        for k in DECODE_CELL_KEYS:
            if k in res.decode:
                c = res.decode[k]
                decode_out[k] = {
                    "tok_s": round(float(c.tok_s), 3),
                    "step_ms": round(float(c.step_ms), 3),
                    "acceptance": round(float(c.acceptance), 4),
                }
        rp_tags: list[str] = []
        for raw_tag in res.observed_transport.ran_proof_tags or ():
            clean_tag = _clean_ran_proof_tag(raw_tag)
            if clean_tag is not None and clean_tag not in rp_tags:
                rp_tags.append(clean_tag)
        rp_counts: dict[str, int] = {}
        for k, v in (res.ran_proof or {}).items():
            if not (isinstance(v, int) and not isinstance(v, bool)):
                continue
            clean_key = _clean_ran_proof_count_key(k)
            if clean_key is not None:
                rp_counts[clean_key] = int(v)
        arm_entries.append(
            {
                "arm_id": _clean_enum(res.arm_id, _ALLOWED_ARM_IDS),
                "rep_index": int(res.rep_index),
                "role": _clean_enum(av.role if av else "unknown", _ALLOWED_ARM_ROLES),
                "transport_ok": bool(av.transport_ok) if av else False,
                "stock_took_nvlink": bool(av.stock_took_nvlink) if av else False,
                "physical_pcie_comparison_valid": (
                    bool(av.physical_pcie_comparison_valid) if av else False
                ),
                "pool_tokens": int(res.pool_tokens),
                "fit_ok": bool(res.fit_ok),
                "tokcmp": {
                    "matched_prompts": int(res.tokcmp.matched_prompts),
                    "total_prompts": int(res.tokcmp.total_prompts),
                    "all_match": bool(res.tokcmp.all_match),
                    "first_diff_token": (
                        None
                        if res.tokcmp.first_diff_token is None
                        else int(res.tokcmp.first_diff_token)
                    ),
                },
                "floor": {
                    "min_free_mib": round(float(res.floor.min_free_mib), 1),
                    "floor_mib": VRAM_FLOOR_MIB,
                    "passed": bool(av.clean_floor) if av else False,
                    "eight_mp_image_ran": bool(res.floor.eight_mp_image_ran),
                    "eight_mp_image_ok": bool(res.floor.eight_mp_image_ok),
                    "xid_count": int(res.floor.xid_count),
                    "uncorrected_aer_count": int(res.floor.uncorrected_aer_count),
                    "corrected_aer_count": int(res.floor.corrected_aer_count),
                },
                "decode": decode_out,
                "prefill_10k": {
                    "ttft_s": round(float(res.prefill_10k.ttft_s), 4),
                    "tok_s": round(float(res.prefill_10k.tok_s), 2),
                },
                "needle_128k": {
                    "found": bool(res.needle_128k.found),
                    "ttft_s": round(float(res.needle_128k.ttft_s), 4),
                },
                "sealed_quality_passed": (
                    None
                    if res.sealed_quality_passed is None
                    else bool(res.sealed_quality_passed)
                ),
                "ran_proof": {
                    "counts": rp_counts,
                    "tags": rp_tags,
                },
            }
        )

    allowed_delta_keys = {
        *(f"decode_{k}_tok_s_pct" for k in DECODE_CELL_KEYS),
        *(f"decode_{k}_step_ms_pct" for k in DECODE_CELL_KEYS),
        *(f"decode_{k}_acceptance_pct" for k in DECODE_CELL_KEYS),
        "prefill_10k_ttft_pct",
    }

    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "tool": "merlin-qualify-nvlink",
        "status_label": UNTESTED_COMMUNITY_LABEL,
        "build": {
            "git_sha": _clean_hash(build_meta.get("git_sha")),
            "tree_clean": bool(build_meta.get("tree_clean", False)),
        },
        "checkpoint": {
            "family": _clean_enum(plan.row.family, _ALLOWED_FAMILIES),
            "profile_id": _clean_enum(plan.row.profile_id, _ALLOWED_PROFILES),
            "manifest_sha256": _clean_hash(checkpoint_meta.get("manifest_sha256")),
            "reasoning_effort": _clean_enum(plan.row.reasoning_effort, _ALLOWED_EFFORTS),
            "kv_cache_dtype": _clean_enum(plan.row.kv_cache_dtype, _ALLOWED_KV_DTYPES),
            "draft_head_dtype": _clean_enum(plan.row.draft_head_dtype, _ALLOWED_DRAFT_DTYPES),
        },
        "hardware": {
            "driver_version": _clean_driver(hardware_meta.get("driver_version")),
            "gpu_model": _clean_gpu_model(hardware_meta.get("gpu_model")),
            "gpu_count": int(hardware_meta.get("gpu_count", len(plan.ordered_devices))),
            "vram_mib": int(hardware_meta.get("vram_mib", 0)),
            "power_limit_w": power_val,
            "power_cap_220w": power_cap_220w,
        },
        "topology": {
            "topology_class": _clean_enum(tp.topology_class, _ALLOWED_TOPO_CLASSES),
            "tp_size": int(tp.tp_size),
            "pp_size": int(tp.pp_size),
            "reordered": bool(tp.reordered),
            "nvlink_pair_count": len(tp.matched_pairs_ranks),
            "rank_pairs": [[int(a), int(b)] for a, b in tp.matched_pairs_ranks],
            "link_counts": [int(c) for c in tp.matched_link_counts],
        },
        "settings": {
            "max_model_len": int(plan.row.max_model_len),
            "max_num_seqs": int(plan.row.max_num_seqs),
            "kv_cache_memory_bytes": int(plan.row.kv_cache_memory_bytes),
            "vram_floor_mib": VRAM_FLOOR_MIB,
            "control_reps": int(plan.control_reps),
            "include_pair_ar": bool(plan.include_pair_ar),
            "reasoning_effort": _clean_enum(plan.row.reasoning_effort, _ALLOWED_EFFORTS),
            "workloads": list(REQUIRED_WORKLOADS),
        },
        "arms": arm_entries,
        "aggregates": {
            "control_band_pct": round(float(verdict.control_band_pct), 3),
            "deltas_vs_host_pct": {
                _clean_enum(arm_id, _ALLOWED_ARM_IDS): {
                    k: round(float(v), 3)
                    for k, v in d.items()
                    if k in allowed_delta_keys
                }
                for arm_id, d in verdict.deltas_vs_host_pct.items()
                if arm_id in _ALLOWED_ARM_IDS
            },
        },
        "verdict": {
            "qualified": bool(verdict.qualified),
            "inconclusive": bool(verdict.inconclusive),
            "promote_pair_ar": bool(verdict.promote_pair_ar),
            "identity_ok": bool(verdict.identity_ok),
            "equal_pool": bool(verdict.equal_pool),
            "clean_floor": bool(verdict.clean_floor),
            "no_regression": bool(verdict.no_regression),
            "transport_verified": bool(verdict.transport_verified),
            "needle_128k_ok": bool(verdict.needle_128k_ok),
            "arm_verdicts": {
                _clean_enum(arm_id, _ALLOWED_ARM_IDS): {
                    "passed": bool(av.passed),
                    "transport_ok": bool(av.transport_ok),
                    "identity_ok": bool(av.identity_ok),
                    "equal_pool": bool(av.equal_pool),
                    "clean_floor": bool(av.clean_floor),
                    "needle_ok": bool(av.needle_ok),
                    "no_regression": bool(av.no_regression),
                    "sealed_quality_ok": bool(av.sealed_quality_ok),
                    "repeatable_gain": bool(av.repeatable_gain),
                    "reasons": [_clean_reason_text(r) for r in av.reasons],
                }
                for arm_id, av in verdict.arm_verdicts.items()
                if arm_id in _ALLOWED_ARM_IDS
            },
            "reasons": [_clean_reason_text(r) for r in verdict.reasons],
        },
    }

    leaks = find_forbidden_leaks(report)
    if leaks:
        raise ValueError(f"refusing report with forbidden leaks: {leaks}")
    return report


def write_report(report: Mapping[str, Any], path: Path) -> None:
    '''Atomically write a verified allowlisted JSON report with mode 0600.'''
    leaks = find_forbidden_leaks(report)
    if leaks:
        raise ValueError(f"refusing to write report with forbidden leaks: {leaks}")
    payload = json.dumps(report, indent=2, sort_keys=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        if hasattr(os, "chmod"):
            os.chmod(tmp, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        if hasattr(os, "chmod"):
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _note_ran_proof("report_writes", "report_written")


# ---------------------------------------------------------------------------
# Injectable orchestration & CLI
# ---------------------------------------------------------------------------

ArmRunner = Callable[[ArmRunSpec, RowSpec, Path | None], ArmRunResult]


def _default_build_meta(repo: Path) -> dict[str, Any]:
    git_sha = "unknown"
    tree_clean = False
    try:
        cp = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if cp.returncode == 0:
            git_sha = cp.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if st.returncode == 0:
            tree_clean = not bool(st.stdout.strip())
    except OSError:
        pass
    return {"git_sha": git_sha, "tree_clean": tree_clean}


def _default_checkpoint_meta(models_dir: Path | None) -> dict[str, Any]:
    if models_dir is None or not models_dir.is_dir():
        return {"manifest_sha256": "unknown"}
    for name in ("checkpoint.sha256", "model.safetensors.index.json", "config.json"):
        p = models_dir / name
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            return {"manifest_sha256": digest}
    return {"manifest_sha256": "unknown"}


def run_qualification(
    *,
    model: str,
    models_dir: Path | None = None,
    report_path: Path | None = None,
    include_pair_ar: bool = True,
    control_reps: int = 2,
    dry_run: bool = False,
    probe_fn: Callable[[], Sequence[Any]] | None = None,
    runner: ArmRunner | None = None,
    build_meta: Mapping[str, Any] | None = None,
    checkpoint_meta: Mapping[str, Any] | None = None,
    hardware_meta: Mapping[str, Any] | None = None,
    repo: Path | None = None,
) -> tuple[QualificationPlan, dict[str, Any] | None]:
    '''Detect pairs, plan arms, execute via injectable runner, build/write report.'''
    _note_ran_proof("detect_calls", "qualify_detect")
    root = Path(repo) if repo is not None else REPO
    topo = load_nvlink_topology(root)

    probes = list(topo.probe_devices_live() if probe_fn is None else probe_fn())
    graph = topo.build_peer_graph(probes)
    matched, _ = topo.find_disjoint_pair_matching(graph)
    row = resolve_row_spec(model, pair_count=len(matched))
    topo_plan = topo.plan_nvlink_topology(
        probes,
        tp_size=row.tp_size,
        pp_size=row.pp_size,
        pair_ar_requested=False,
    )
    if not topo_plan.usable:
        raise RuntimeError(
            f"no usable NVLink pair matching for {row.profile_id} "
            f"(TP{row.tp_size}xPP{row.pp_size}): {'; '.join(topo_plan.reasons)}"
        )

    plan = plan_qualification_arms(
        topo_plan,
        row,
        include_pair_ar=include_pair_ar,
        control_reps=control_reps,
        repo=root,
    )
    if dry_run:
        _note_ran_proof("dry_run_calls", "qualify_dry_run")
        return plan, None

    if runner is None:
        raise RuntimeError(
            "live GPU bench runner not yet wired (part 2 integration); "
            "pass --dry-run to inspect the arm plan or inject a runner in tests"
        )

    results: list[ArmRunResult] = []
    for run_spec in plan.schedule:
        _note_ran_proof("runner_arm_calls", f"arm_ran:{run_spec.arm.arm_id}")
        results.append(runner(run_spec, row, models_dir))

    verdict = evaluate_qualification(plan, results, repo=root)
    b_meta = dict(build_meta) if build_meta is not None else _default_build_meta(root)
    c_meta = (
        dict(checkpoint_meta)
        if checkpoint_meta is not None
        else _default_checkpoint_meta(models_dir)
    )
    h_meta = dict(hardware_meta) if hardware_meta is not None else {
        "driver_version": "unknown",
        "gpu_model": probes[0].name if probes else "unknown",
        "gpu_count": len(plan.ordered_devices),
        "vram_mib": 0,
        "power_limit_w": None,
    }
    report = build_allowlisted_report(
        plan,
        results,
        verdict,
        build_meta=b_meta,
        checkpoint_meta=c_meta,
        hardware_meta=h_meta,
    )
    if report_path is not None:
        write_report(report, report_path)
    return plan, report


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="merlin qualify-nvlink",
        description="Detect NVLink pairs and run the community qualification suite.",
    )
    ap.add_argument(
        "--model",
        default="flash-next",
        choices=sorted([*ROW_SPECS, "inkling2-mini"]),
        help="model lane to qualify (default: flash-next)",
    )
    ap.add_argument("--models-dir", type=Path, default=None, help="local checkpoint directory")
    ap.add_argument(
        "--report",
        type=Path,
        default=Path("nvlink-report.json"),
        help="output path for the allowlisted JSON report (default: nvlink-report.json)",
    )
    ap.add_argument(
        "--no-pair-ar",
        action="store_true",
        help="skip the opt-in pair-aware IPC all-reduce arm",
    )
    ap.add_argument(
        "--control-reps",
        type=int,
        default=2,
        help="repeated host_transport control runs to bracket candidates (default: 2)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="detect pairs and print the resolved arm plan without launching servers",
    )
    return ap


def main(
    argv: Sequence[str] | None = None,
    *,
    out: Any = None,
    probe_fn: Callable[[], Sequence[Any]] | None = None,
    runner: ArmRunner | None = None,
) -> int:
    stream = sys.stdout if out is None else out
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        plan, report = run_qualification(
            model=args.model,
            models_dir=args.models_dir,
            report_path=None if args.dry_run else args.report,
            include_pair_ar=not args.no_pair_ar,
            control_reps=args.control_reps,
            dry_run=args.dry_run,
            probe_fn=probe_fn,
            runner=runner,
        )
    except (RuntimeError, ValueError) as err:
        print(f"qualify-nvlink: {err}", file=sys.stderr)
        return 2

    if args.dry_run:
        summary = {
            "profile_id": plan.row.profile_id,
            "tp_size": plan.row.tp_size,
            "pp_size": plan.row.pp_size,
            "rank_pairs": [list(p) for p in plan.topology_plan.matched_pairs_ranks],
            "reordered": plan.topology_plan.reordered,
            "schedule": [
                {"run": s.run_index, "arm": s.arm.arm_id, "rep": s.rep_index}
                for s in plan.schedule
            ],
        }
        stream.write(json.dumps(summary, indent=2) + "\n")
        return 0

    assert report is not None
    verdict = report["verdict"]
    stream.write(
        f"qualify-nvlink: qualified={verdict['qualified']} "
        f"inconclusive={verdict['inconclusive']} "
        f"promote_pair_ar={verdict['promote_pair_ar']} "
        f"report={args.report}\n"
    )
    return 0 if verdict["qualified"] else 1


if __name__ == "__main__":
    sys.exit(main())
