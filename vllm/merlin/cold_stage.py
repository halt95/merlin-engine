# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Batched cold-expert promotion and bounded double-buffered GPU prefill staging.

Default OFF (``MERLIN_COLD_STAGE`` unset or ``0``): no staging buffers are
allocated, prefill calls stay on the stock UVA cold path, and adaptive
promotion (when enabled) keeps the existing per-layer path.

With ``MERLIN_COLD_STAGE=1`` (on top of ``MERLIN_COLD_EXPERTS``):

1. **Batched hot-expert promotion** (between steps, outside CUDA graphs):
   evaluates all registered layers on GPU, stacks the compact decision metadata
   into one tensor, and performs a single D2H sync per decision across all
   layers and experts. Only active swaps copy bytes (direct pinned H2D when the
   host master view is present) and publish map updates at fixed addresses.
   Prefill steps count routed expert hits on GPU while skipping mid-prefill
   swaps, then trigger a one-shot prefill-to-decode warm burst before decode
   step 1 (scaled by ``1 / sqrt(prefill_tokens)`` so long prefills do not lock
   out subsequent decode routing).

2. **Bounded GPU staging for heavy-hit cold experts during prefill** (eager
   prefill calls with ``M >= MERLIN_COLD_STAGE_MIN_TOKENS`` and above
   ``MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX``, never inside a CUDA graph): allocates
   one fixed-size, double-buffered Marlin-layout GPU pool per shape signature
   bounded strictly by ``MERLIN_COLD_STAGE_MB``. Heavy cold experts
   (``hits >= MERLIN_COLD_STAGE_MIN_HITS``) stream through the ping-pong buffers
   on a dedicated copy stream overlapped with GPU Marlin compute (starting with
   batch 0 overlapped against the hot experts); the light cold tail stays on
   direct UVA. Every (token, k) row is written once into the shared row buffer
   and reduced once by the caller's single combine, keeping output bits
   identical to the direct UVA and resident paths.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.merlin.cold_stage")  # not logging.getLogger: its info_once knows no scope

ENV_STAGE = "MERLIN_COLD_STAGE"
ENV_BUDGET_MB = "MERLIN_COLD_STAGE_MB"
ENV_MIN_HITS = "MERLIN_COLD_STAGE_MIN_HITS"
ENV_MIN_TOKENS = "MERLIN_COLD_STAGE_MIN_TOKENS"
ENV_BURST = "MERLIN_COLD_STAGE_BURST"
ENV_PREFILL_OPT = "MERLIN_COLD_STAGE_PREFILL_OPT"
ENV_NAMES = (
    ENV_STAGE,
    ENV_BUDGET_MB,
    ENV_MIN_HITS,
    ENV_MIN_TOKENS,
    ENV_BURST,
    ENV_PREFILL_OPT,
)

DEFAULT_BUDGET_MB = 48
DEFAULT_MIN_HITS = 8
DEFAULT_MIN_TOKENS = 33
DEFAULT_BURST = 16
# Explicit row threshold for MERLIN_COLD_STAGE_PREFILL_OPT=1: strictly eager
# prefill chunks only (never fires on decode steps or small eager batches).
PREFILL_OPT_MIN_ROWS = 64
_MIB = 1 << 20

_STATE: dict[str, Any] = {"settings": "unset", "prefill_opt": "unset"}
_PROMO: dict[str, Any] = {"prefill_pending": False}
_POOLS: dict[tuple, "DoubleBufferedStagePool | None"] = {}
_STAT_KEYS = (
    "staged_calls",
    "staged_batches",
    "staged_experts",
    "staged_hits",
    "prefill_opt_calls",
    "tail_calls",
    "tail_experts",
    "tail_hits",
    "uva_fallback_calls",
    "zero_cold_skips",
    "promo_decisions",
    "promo_d2h_syncs",
    "promo_swaps",
    "warm_bursts",
    "warm_burst_swaps",
    "prefill_skips",
    "pool_allocated_bytes",
    "pool_slots_per_buf",
)
_STATS: dict[str, int] = {k: 0 for k in _STAT_KEYS}


@dataclass(frozen=True)
class StageSettings:
    budget_bytes: int
    budget_mb: int
    min_hits: int
    min_tokens: int
    burst: int


def _gpu_sync_allowed() -> Any:
    """Allow deliberate host syncs under VLLM_GPU_SYNC_CHECK."""
    try:
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed
    except Exception:
        return contextlib.nullcontext()
    return gpu_sync_allowed()


def _parse_switch(env: dict[str, str], name: str) -> bool:
    raw = env.get(name)
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(f'{name} must be exactly "0" or "1" (or unset), got {raw!r}')


def _parse_int(env: dict[str, str], name: str, default: int, minimum: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    if not (raw.isascii() and raw.isdigit()):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}")
    val = int(raw)
    if val < minimum:
        raise ValueError(f"{name}={val} must be >= {minimum}")
    return val


def _parse_settings(env: dict[str, str]) -> StageSettings | None:
    if not _parse_switch(env, ENV_STAGE):
        return None
    budget_mb = _parse_int(env, ENV_BUDGET_MB, DEFAULT_BUDGET_MB, 1)
    min_hits = _parse_int(env, ENV_MIN_HITS, DEFAULT_MIN_HITS, 1)
    min_tokens = _parse_int(env, ENV_MIN_TOKENS, DEFAULT_MIN_TOKENS, 1)
    burst = _parse_int(env, ENV_BURST, DEFAULT_BURST, 0)
    return StageSettings(budget_mb * _MIB, budget_mb, min_hits, min_tokens, burst)


def _read_envs_settings() -> StageSettings | None:
    """Read MERLIN_COLD_STAGE* knobs through ``vllm.envs``."""
    import vllm.envs as envs

    try:
        if not envs.MERLIN_COLD_STAGE:
            return None
        budget_mb = int(envs.MERLIN_COLD_STAGE_MB)
        min_hits = int(envs.MERLIN_COLD_STAGE_MIN_HITS)
        min_tokens = int(envs.MERLIN_COLD_STAGE_MIN_TOKENS)
        burst = int(envs.MERLIN_COLD_STAGE_BURST)
    except AttributeError:
        # Fallback if the >100 KB vllm/merlin/envs.py registry wiring is not yet applied.
        return _parse_settings(os.environ)
    return StageSettings(budget_mb * _MIB, budget_mb, min_hits, min_tokens, burst)


def stage_settings(environ: dict[str, str] | None = None) -> StageSettings | None:
    """Return active staging/promotion settings, or None when MERLIN_COLD_STAGE is off."""
    cache = environ is None
    if cache and _STATE["settings"] != "unset":
        return _STATE["settings"]
    out = _read_envs_settings() if environ is None else _parse_settings(environ)
    if cache:
        _STATE["settings"] = out
    return out


def enabled(environ: dict[str, str] | None = None) -> bool:
    return stage_settings(environ) is not None


def _read_prefill_opt_env() -> bool:
    """Read MERLIN_COLD_STAGE_PREFILL_OPT through ``vllm.envs``."""
    import vllm.envs as envs

    try:
        return bool(envs.MERLIN_COLD_STAGE_PREFILL_OPT)
    except AttributeError:
        return _parse_switch(os.environ, ENV_PREFILL_OPT)


def prefill_opt_enabled(environ: dict[str, str] | None = None) -> bool:
    """True when ``MERLIN_COLD_STAGE_PREFILL_OPT=1`` (default False)."""
    cache = environ is None
    if cache and _STATE["prefill_opt"] != "unset":
        return bool(_STATE["prefill_opt"])
    out = _read_prefill_opt_env() if environ is None else _parse_switch(environ, ENV_PREFILL_OPT)
    if cache:
        _STATE["prefill_opt"] = out
    return out


def prefill_opt_active(num_tokens: int, capturing: bool = False) -> bool:
    """True when ``MERLIN_COLD_STAGE_PREFILL_OPT=1`` applies to this prefill call.

    Checks the opt-in env switch FIRST before any row-count or capture check so
    default-OFF costs one cached boolean test and leaves base behavior untouched.
    Activates strictly on eager prefill chunks with ``num_tokens >= PREFILL_OPT_MIN_ROWS``
    (64), never on decode steps or under CUDA graph capture.
    """
    if not prefill_opt_enabled():
        return False
    if capturing or num_tokens < PREFILL_OPT_MIN_ROWS:
        return False
    return True


def _stream_ctx(stream: Any) -> Any:
    if stream is None:
        return contextlib.nullcontext()
    if isinstance(stream, torch.cuda.Stream):
        return torch.cuda.stream(stream)
    return stream if hasattr(stream, "__enter__") else contextlib.nullcontext()


def _current_stream(dev: torch.device) -> Any:
    return torch.cuda.current_stream(dev) if dev.type == "cuda" else None


def stage_active(num_tokens: int, capturing: bool) -> bool:
    """True when an eager prefill call should run through the staging planner.

    Never fires under CUDA graph capture, below ``MERLIN_COLD_STAGE_MIN_TOKENS``,
    or at/below ``MERLIN_COLD_EXPERTS_ADAPTIVE_MMAX`` (so eager decode calls stay
    on the decode path and do not arm ``prefill_pending``).
    """
    if capturing:
        return False
    st = stage_settings()
    if st is None or num_tokens < st.min_tokens:
        return False
    from vllm.merlin.cold_experts import adaptive_settings

    ad = adaptive_settings()
    return ad is None or num_tokens > ad.mmax


def stats() -> dict[str, int]:
    """Snapshot of staging and batched-promotion counters."""
    return dict(_STATS)


def _refresh_pool_stats() -> None:
    live = [p for p in _POOLS.values() if p is not None]
    _STATS["pool_allocated_bytes"] = sum(p.total_weight_bytes for p in live)
    _STATS["pool_slots_per_buf"] = max((p.slots_per_buf for p in live), default=0)


def reset_stats() -> None:
    for k in _STAT_KEYS:
        _STATS[k] = 0
    _refresh_pool_stats()


def reset_runtime_state() -> None:
    """Clear boot-warmup routing state and counters while keeping pools and settings."""
    _PROMO["prefill_pending"] = False
    reset_stats()


def clear() -> None:
    _STATE["settings"] = "unset"
    _STATE["prefill_opt"] = "unset"
    _PROMO["prefill_pending"] = False
    _POOLS.clear()
    for k in _STAT_KEYS:
        _STATS[k] = 0


# --------------------------------------------------------------- pure planner & bounds
def expert_bytes(
    w1_tail: Sequence[int],
    w1_elem: int,
    w2_tail: Sequence[int],
    w2_elem: int,
    s1_tail: Sequence[int],
    s1_elem: int,
    s2_tail: Sequence[int],
    s2_elem: int,
) -> int:
    """Bytes for one expert's Marlin weights and scales."""
    return (
        math.prod(w1_tail) * w1_elem
        + math.prod(w2_tail) * w2_elem
        + math.prod(s1_tail) * s1_elem
        + math.prod(s2_tail) * s2_elem
    )


def split_expert_bytes(split: Any) -> int:
    return expert_bytes(
        split.master_w1.shape[1:],
        split.master_w1.element_size(),
        split.master_w2.shape[1:],
        split.master_w2.element_size(),
        split.scale1.shape[1:],
        split.scale1.element_size(),
        split.scale2.shape[1:],
        split.scale2.element_size(),
    )


def compute_staging_slots(
    bytes_per_expert: int,
    budget_bytes: int,
    num_buffers: int = 2,
    max_experts: int | None = None,
) -> int:
    """Experts per half-buffer such that ``num_buffers * slots * bytes_per_expert <= budget_bytes``.

    Returns 0 when even one slot per buffer would exceed ``budget_bytes``.
    """
    if bytes_per_expert <= 0:
        raise ValueError(f"bytes_per_expert must be > 0, got {bytes_per_expert}")
    if budget_bytes < 0:
        raise ValueError(f"budget_bytes must be >= 0, got {budget_bytes}")
    if num_buffers < 1:
        raise ValueError(f"num_buffers must be >= 1, got {num_buffers}")
    if max_experts is not None and max_experts < 0:
        raise ValueError(f"max_experts must be >= 0, got {max_experts}")
    slots = budget_bytes // (num_buffers * bytes_per_expert)
    if max_experts is not None:
        slots = min(slots, max_experts)
    return slots


def prefill_weight_scale(prefill_tokens: int) -> float:
    """Damping factor ``1 / sqrt(T)`` applied when folding prefill counts into decode counts."""
    return 1.0 / math.sqrt(float(max(1, prefill_tokens)))


@dataclass(frozen=True)
class PrefillStagePlan:
    """Disjoint partition of active local cold experts for one prefill call."""

    batches: tuple[tuple[tuple[int, int], ...], ...]  # ((global_id, local_row), ...) per batch
    tail: tuple[tuple[int, int], ...]  # light-tail (global_id, local_row) for direct UVA
    heavy_hits: int
    tail_hits: int
    total_cold_hits: int


def plan_cold_batches(
    cold_hits: Sequence[int],
    cold_map: Sequence[int],
    slots_per_buf: int,
    min_hits: int,
) -> PrefillStagePlan:
    """Partition active cold experts into bounded heavy batches (heaviest first) and a UVA tail.

    Every expert with ``cold_map[g] >= 0`` and ``cold_hits[g] > 0`` appears in
    either exactly one batch (when ``slots_per_buf > 0`` and ``hits >= min_hits``)
    or ``tail``. Inactive and non-cold experts are omitted.
    """
    if len(cold_hits) != len(cold_map):
        raise ValueError(
            f"cold_hits length {len(cold_hits)} != cold_map length {len(cold_map)}"
        )
    if slots_per_buf < 0:
        raise ValueError(f"slots_per_buf must be >= 0, got {slots_per_buf}")
    if min_hits < 1:
        raise ValueError(f"min_hits must be >= 1, got {min_hits}")

    heavy: list[tuple[int, int, int]] = []
    tail: list[tuple[int, int]] = []
    heavy_hits = 0
    tail_hits = 0
    for g, (hits_raw, loc_raw) in enumerate(zip(cold_hits, cold_map)):
        loc = int(loc_raw)
        hits = int(hits_raw)
        if loc < 0 or hits <= 0:
            continue
        if slots_per_buf > 0 and hits >= min_hits:
            heavy.append((hits, g, loc))
            heavy_hits += hits
        else:
            tail.append((g, loc))
            tail_hits += hits

    heavy.sort(key=lambda item: (-item[0], item[1]))
    batches: tuple[tuple[tuple[int, int], ...], ...]
    if heavy:
        batches = tuple(
            tuple((g, loc) for _, g, loc in heavy[i : i + slots_per_buf])
            for i in range(0, len(heavy), slots_per_buf)
        )
    else:
        batches = ()
    return PrefillStagePlan(
        batches=batches,
        tail=tuple(tail),
        heavy_hits=heavy_hits,
        tail_hits=tail_hits,
        total_cold_hits=heavy_hits + tail_hits,
    )


# ------------------------------------------------------- double-buffered GPU staging
class _StageHalfBuffer:
    """One half of the double-buffered Marlin-layout GPU staging pool."""

    def __init__(
        self,
        slots: int,
        w1_tail: tuple[int, ...],
        w1_dtype: torch.dtype,
        w2_tail: tuple[int, ...],
        w2_dtype: torch.dtype,
        s1_tail: tuple[int, ...],
        s1_dtype: torch.dtype,
        s2_tail: tuple[int, ...],
        s2_dtype: torch.dtype,
        global_experts: int,
        device: torch.device,
    ) -> None:
        is_cuda = device.type == "cuda"
        self.w1 = torch.empty((slots, *w1_tail), dtype=w1_dtype, device=device)
        self.w2 = torch.empty((slots, *w2_tail), dtype=w2_dtype, device=device)
        self.s1 = torch.empty((slots, *s1_tail), dtype=s1_dtype, device=device)
        self.s2 = torch.empty((slots, *s2_tail), dtype=s2_dtype, device=device)
        self.expert_map = torch.full((global_experts,), -1, dtype=torch.int32, device=device)
        self.map_host = torch.full(
            (global_experts,), -1, dtype=torch.int32, device="cpu", pin_memory=is_cuda
        )
        self.prev_globals: list[int] = []
        self.ready_ev = torch.cuda.Event() if is_cuda else None
        self.done_ev = torch.cuda.Event() if is_cuda else None
        self.map_copied_ev = torch.cuda.Event() if is_cuda else None
        self.has_done_ev = False
        self.has_map_copied_ev = False
        # Lazy index buffers for batched scale gather under MERLIN_COLD_STAGE_PREFILL_OPT=1.
        self._slots = slots
        self._device = device
        self._is_cuda = is_cuda
        self.loc_idx: torch.Tensor | None = None
        self.loc_idx_host: torch.Tensor | None = None

    def _ensure_loc_idx(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.loc_idx is None or self.loc_idx_host is None:
            self.loc_idx = torch.empty((self._slots,), dtype=torch.long, device=self._device)
            self.loc_idx_host = torch.empty(
                (self._slots,), dtype=torch.long, device="cpu", pin_memory=self._is_cuda
            )
        return self.loc_idx, self.loc_idx_host

    def stage_batch(
        self,
        batch: tuple[tuple[int, int], ...],
        split: Any,
        copy_stream: torch.cuda.Stream | None,
        *,
        defer_scales: bool = False,
    ) -> None:
        if self.has_map_copied_ev and self.map_copied_ev is not None:
            with _gpu_sync_allowed():
                self.map_copied_ev.synchronize()
        for g in self.prev_globals:
            self.map_host[g] = -1
        self.prev_globals = [g for g, _ in batch]
        if defer_scales:
            loc_idx, loc_idx_host = self._ensure_loc_idx()
            for slot, (g, loc) in enumerate(batch):
                self.map_host[g] = slot
                loc_idx_host[slot] = loc
        else:
            for slot, (g, _loc) in enumerate(batch):
                self.map_host[g] = slot

        ctx = _stream_ctx(copy_stream)
        src_w1 = split.host_w1 if split.host_w1 is not None else split.master_w1
        src_w2 = split.host_w2 if split.host_w2 is not None else split.master_w2
        with ctx:
            if copy_stream is not None and self.has_done_ev and self.done_ev is not None:
                copy_stream.wait_event(self.done_ev)
            self.expert_map.copy_(self.map_host, non_blocking=True)
            if defer_scales:
                n = len(batch)
                if n > 0:
                    loc_idx[:n].copy_(loc_idx_host[:n], non_blocking=True)
            if copy_stream is not None and self.map_copied_ev is not None:
                self.map_copied_ev.record(copy_stream)
                self.has_map_copied_ev = True
            if defer_scales:
                for slot, (_g, loc) in enumerate(batch):
                    self.w1[slot].copy_(src_w1[loc], non_blocking=True)
                    self.w2[slot].copy_(src_w2[loc], non_blocking=True)
            else:
                for slot, (_g, loc) in enumerate(batch):
                    self.w1[slot].copy_(src_w1[loc], non_blocking=True)
                    self.w2[slot].copy_(src_w2[loc], non_blocking=True)
                    self.s1[slot].copy_(split.scale1[loc], non_blocking=True)
                    self.s2[slot].copy_(split.scale2[loc], non_blocking=True)
            if copy_stream is not None and self.ready_ev is not None:
                self.ready_ev.record(copy_stream)

    def gather_scales(self, split: Any, batch_len: int) -> None:
        """Batched D2D gather of GPU-resident scales for ``batch_len`` staged experts.

        Replaces ``2 * batch_len`` per-expert ``.copy_()`` launches with two in-place
        ``torch.index_select(..., out=...)`` calls (zero extra allocations, bitwise
        identical to per-slot copies). Caller must wait on ``map_copied_ev`` first.
        """
        if batch_len <= 0:
            return
        assert self.loc_idx is not None
        idx = self.loc_idx[:batch_len]
        torch.index_select(split.scale1, 0, idx, out=self.s1[:batch_len])
        torch.index_select(split.scale2, 0, idx, out=self.s2[:batch_len])


class DoubleBufferedStagePool:
    """Fixed-size ping-pong GPU staging pool shared across layers of matching shape."""

    def __init__(
        self,
        slots_per_buf: int,
        bytes_per_expert: int,
        budget_bytes: int,
        w1_tail: tuple[int, ...],
        w1_dtype: torch.dtype,
        w2_tail: tuple[int, ...],
        w2_dtype: torch.dtype,
        s1_tail: tuple[int, ...],
        s1_dtype: torch.dtype,
        s2_tail: tuple[int, ...],
        s2_dtype: torch.dtype,
        global_experts: int,
        device: torch.device,
    ) -> None:
        if slots_per_buf < 1:
            raise ValueError(f"slots_per_buf must be >= 1, got {slots_per_buf}")
        total = 2 * slots_per_buf * bytes_per_expert
        if total > budget_bytes:
            raise ValueError(
                f"staging pool {total} B exceeds budget {budget_bytes} B"
            )
        is_cuda = device.type == "cuda"
        self.slots_per_buf = slots_per_buf
        self.bytes_per_expert = bytes_per_expert
        self.total_weight_bytes = total
        self.budget_bytes = budget_bytes
        self.global_experts = global_experts
        self.device = device
        self._is_cuda = is_cuda
        self.copy_stream = torch.cuda.Stream(device=device) if is_cuda else None
        self.buffers = (
            _StageHalfBuffer(
                slots_per_buf, w1_tail, w1_dtype, w2_tail, w2_dtype,
                s1_tail, s1_dtype, s2_tail, s2_dtype, global_experts, device,
            ),
            _StageHalfBuffer(
                slots_per_buf, w1_tail, w1_dtype, w2_tail, w2_dtype,
                s1_tail, s1_dtype, s2_tail, s2_dtype, global_experts, device,
            ),
        )
        self.tail_map = torch.full((global_experts,), -1, dtype=torch.int32, device=device)
        self.tail_map_host = torch.full(
            (global_experts,), -1, dtype=torch.int32, device="cpu", pin_memory=is_cuda
        )
        self.tail_prev_globals: list[int] = []
        self.tail_map_copied_ev = torch.cuda.Event() if is_cuda else None
        self.has_tail_map_copied_ev = False
        # Lazy pinned host buffer and events for async cold_hits D2H overlap (0 GPU VRAM).
        self.cold_hits_host: torch.Tensor | None = None
        self.hits_ready_ev: Any = None
        self.hits_copied_ev: Any = None
        self.has_hits_copied_ev = False
        self._hits_seq: int = 0

    def ensure_async_hits(self) -> tuple[torch.Tensor, Any, Any]:
        if self.cold_hits_host is None:
            self.cold_hits_host = torch.empty(
                (self.global_experts,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self._is_cuda,
            )
        if self._is_cuda:
            if self.hits_ready_ev is None:
                self.hits_ready_ev = torch.cuda.Event()
            if self.hits_copied_ev is None:
                self.hits_copied_ev = torch.cuda.Event()
        return self.cold_hits_host, self.hits_ready_ev, self.hits_copied_ev

    def enqueue_cold_hits_d2h(
        self,
        cold_hits_i32: torch.Tensor,
        main_stream: Any,
    ) -> int:
        """Queue non-blocking ``cold_hits`` D2H onto ``copy_stream`` without draining ``main_stream``.

        Returns a monotonic generation token validated by ``finish_cold_hits_d2h``
        so out-of-order ``plan_prefill`` calls on a shared pool cannot silently
        consume another layer's hit counts.
        """
        hits_host, ready_ev, copied_ev = self.ensure_async_hits()
        self._hits_seq += 1
        seq = self._hits_seq
        if self.copy_stream is not None and main_stream is not None:
            if ready_ev is not None:
                ready_ev.record(main_stream)
            with _stream_ctx(self.copy_stream):
                if ready_ev is not None:
                    self.copy_stream.wait_event(ready_ev)
                if cold_hits_i32.device.type == "cuda":
                    cold_hits_i32.record_stream(self.copy_stream)
                hits_host.copy_(cold_hits_i32, non_blocking=True)
                if copied_ev is not None:
                    copied_ev.record(self.copy_stream)
                    self.has_hits_copied_ev = True
        else:
            hits_host.copy_(cold_hits_i32, non_blocking=False)
            self.has_hits_copied_ev = False
        return seq

    def finish_cold_hits_d2h(self, expected_seq: int | None = None) -> list[int]:
        """Complete the queued ``cold_hits`` D2H transfer and return per-expert counts."""
        if expected_seq is not None and (expected_seq <= 0 or expected_seq != self._hits_seq):
            raise RuntimeError(
                "cold_stage async cold_hits generation mismatch: "
                f"expected seq {expected_seq}, active pool seq is {self._hits_seq} "
                "(shared pool cold_hits_host was overwritten or never enqueued "
                "before run_staged consumed this plan)"
            )
        if self.has_hits_copied_ev and self.hits_copied_ev is not None:
            with _gpu_sync_allowed():
                self.hits_copied_ev.synchronize()
            self.has_hits_copied_ev = False
        assert self.cold_hits_host is not None
        return self.cold_hits_host.tolist()

    def prepare_tail_map(
        self,
        tail: tuple[tuple[int, int], ...],
        main_stream: torch.cuda.Stream | None,
    ) -> torch.Tensor:
        if self.has_tail_map_copied_ev and self.tail_map_copied_ev is not None:
            with _gpu_sync_allowed():
                self.tail_map_copied_ev.synchronize()
        for g in self.tail_prev_globals:
            self.tail_map_host[g] = -1
        self.tail_prev_globals = [g for g, _ in tail]
        for g, loc in tail:
            self.tail_map_host[g] = loc
        self.tail_map.copy_(self.tail_map_host, non_blocking=True)
        if main_stream is not None and self.tail_map_copied_ev is not None:
            self.tail_map_copied_ev.record(main_stream)
            self.has_tail_map_copied_ev = True
        return self.tail_map


def _pool_key(split: Any, budget_bytes: int) -> tuple:
    return (
        str(split.master_w1.device),
        tuple(split.master_w1.shape[1:]),
        split.master_w1.dtype,
        tuple(split.master_w2.shape[1:]),
        split.master_w2.dtype,
        tuple(split.scale1.shape[1:]),
        split.scale1.dtype,
        tuple(split.scale2.shape[1:]),
        split.scale2.dtype,
        int(split.cold_map.numel()),
        int(budget_bytes),
    )


def get_or_create_pool(split: Any, budget_bytes: int) -> DoubleBufferedStagePool | None:
    """Return the fixed-size shared staging pool for ``split``'s shape, or None if budget < 2 experts."""
    key = _pool_key(split, budget_bytes)
    if key in _POOLS:
        return _POOLS[key]
    per_expert = split_expert_bytes(split)
    max_experts = int(split.master_w1.shape[0])
    slots = compute_staging_slots(per_expert, budget_bytes, num_buffers=2, max_experts=max_experts)
    if slots <= 0:
        _POOLS[key] = None
        return None
    pool = DoubleBufferedStagePool(
        slots_per_buf=slots,
        bytes_per_expert=per_expert,
        budget_bytes=budget_bytes,
        w1_tail=tuple(split.master_w1.shape[1:]),
        w1_dtype=split.master_w1.dtype,
        w2_tail=tuple(split.master_w2.shape[1:]),
        w2_dtype=split.master_w2.dtype,
        s1_tail=tuple(split.scale1.shape[1:]),
        s1_dtype=split.scale1.dtype,
        s2_tail=tuple(split.scale2.shape[1:]),
        s2_dtype=split.scale2.dtype,
        global_experts=int(split.cold_map.numel()),
        device=split.master_w1.device,
    )
    _POOLS[key] = pool
    _refresh_pool_stats()
    return pool


def preallocate_for_splits(splits: Sequence[Any], environ: dict[str, str] | None = None) -> None:
    """Preallocate shared staging pools at attach time (before KV sizing and graph capture)."""
    st = stage_settings(environ)
    if st is None or not splits:
        return
    created: set[tuple] = set()
    for s in splits:
        key = _pool_key(s, st.budget_bytes)
        if key in created:
            continue
        pool = get_or_create_pool(s, st.budget_bytes)
        created.add(key)
        if pool is not None:
            logger.info(
                "cold experts staging: allocated 2x%d Marlin slots (%.2f MiB <= %d MiB budget), "
                "min_hits=%d min_tokens=%d burst=%d",
                pool.slots_per_buf,
                pool.total_weight_bytes / _MIB,
                st.budget_mb,
                st.min_hits,
                st.min_tokens,
                st.burst,
            )
        else:
            logger.warning(
                "cold experts staging: budget %d MiB is below 2 experts (%.2f MiB each); "
                "prefill staging disabled (UVA fallback)",
                st.budget_mb,
                split_expert_bytes(s) / _MIB,
            )


@dataclass
class _StagedPrefill:
    pool: DoubleBufferedStagePool
    plan: PrefillStagePlan | None
    topk_ids: torch.Tensor
    block_size: int
    num_experts: int
    align: Any
    align_args: tuple
    align_kwargs: dict
    prefill_opt: bool = False
    min_hits: int = DEFAULT_MIN_HITS
    pending_cold_hits: torch.Tensor | None = None
    hits_seq: int = 0


def _count_hits(topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Exact int64 per-expert token hit counts on device without a host sync."""
    flat = topk_ids.reshape(-1).long()
    live = (flat >= 0) & (flat < num_experts)
    safe = torch.where(live, flat, flat.new_full((), num_experts))
    return torch.bincount(safe, minlength=num_experts + 1)[:num_experts]


def record_prefill_hits(split: Any, topk_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Count prefill hits on GPU and accumulate into ``split.prefill_counts`` for warm burst."""
    hits = _count_hits(topk_ids, num_experts)
    if split.prefill_counts is not None:
        split.prefill_counts.add_(hits.to(split.prefill_counts.dtype))
        split.prefill_tokens += int(topk_ids.shape[0])
        _PROMO["prefill_pending"] = True
    return hits


def plan_prefill(
    split: Any,
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    align: Any,
    align_args: tuple,
    align_kwargs: dict,
) -> _StagedPrefill | None:
    """Plan one eager prefill call: returns ``_StagedPrefill`` or None to keep the stock UVA path."""
    st = stage_settings()
    if st is None:
        return None
    use_opt = prefill_opt_active(int(topk_ids.shape[0]))
    if use_opt:
        logger.info_once(
            "%s=1 active: experts from host RAM are staged while the card computes, from %d rows",
            ENV_PREFILL_OPT,
            PREFILL_OPT_MIN_ROWS,
            scope="process",  # whichever stage has the layers with experts in host RAM
        )
    hits = record_prefill_hits(split, topk_ids, num_experts)
    pool = get_or_create_pool(split, st.budget_bytes)
    if pool is None:
        _STATS["uva_fallback_calls"] += 1
        return None
    cold_hits = torch.where(split.cold_map >= 0, hits, hits.new_zeros(()))
    if use_opt:
        cold_hits_i32 = cold_hits.to(dtype=torch.int32)
        main_stream = _current_stream(split.master_w1.device)
        hits_seq = pool.enqueue_cold_hits_d2h(cold_hits_i32, main_stream)
        return _StagedPrefill(
            pool=pool,
            plan=None,
            topk_ids=topk_ids,
            block_size=block_size,
            num_experts=num_experts,
            align=align,
            align_args=align_args,
            align_kwargs=align_kwargs,
            prefill_opt=True,
            min_hits=st.min_hits,
            pending_cold_hits=cold_hits_i32,
            hits_seq=hits_seq,
        )
    with _gpu_sync_allowed():
        cold_hits_host = cold_hits.to(dtype=torch.int32).to("cpu").tolist()
        if split.cold_map_host is None:
            split.cold_map_host = split.cold_map.to("cpu").tolist()
    plan = plan_cold_batches(cold_hits_host, split.cold_map_host, pool.slots_per_buf, st.min_hits)
    if not plan.batches and plan.tail:
        _STATS["uva_fallback_calls"] += 1
        return None
    return _StagedPrefill(
        pool=pool,
        plan=plan,
        topk_ids=topk_ids,
        block_size=block_size,
        num_experts=num_experts,
        align=align,
        align_args=align_args,
        align_kwargs=align_kwargs,
    )


def _run_staged_prefill_opt(
    split: Any,
    split_obj: Any,
    staged: _StagedPrefill,
    common: dict,
    gemms: Any,
    main_stream: Any,
) -> None:
    """Execute prefill staging under ``MERLIN_COLD_STAGE_PREFILL_OPT=1``.

    1. Launch hot-expert GEMMs immediately on ``main_stream`` so async ``cold_hits``
       D2H and host batch planning overlap with hot compute without draining the GPU.
    2. Complete ``cold_hits`` D2H, plan batches, and launch ``batches[0]`` H2D on
       ``copy_stream`` while hot GEMMs continue running.
    3. For every staged batch, enforce the race-free ordering:
       ``main_stream.wait_event(buf.map_copied_ev)`` -> ``staged.align(...)``
       -> ``buf.gather_scales(...)`` -> ``main_stream.wait_event(buf.ready_ev)``
       -> ``gemms(...)`` -> ``buf.done_ev.record(main_stream)``.
    """
    pool = staged.pool
    _STATS["prefill_opt_calls"] += 1

    if split_obj.hot is not None:
        gemms(
            **{
                **common,
                "w1": split.hot_w1,
                "w2": split.hot_w2,
                "w1_scale": split.hot_s1,
                "w2_scale": split.hot_s2,
                "expert_map": split.hot_map,
                "sorted_token_ids": split_obj.hot[0],
                "expert_ids": split_obj.hot[1],
                "num_tokens_post_padded": split_obj.hot[2],
            }
        )

    plan = staged.plan
    if plan is None:
        cold_hits_host = pool.finish_cold_hits_d2h(expected_seq=staged.hits_seq)
        staged.pending_cold_hits = None
        if split.cold_map_host is None:
            with _gpu_sync_allowed():
                split.cold_map_host = split.cold_map.to("cpu").tolist()
        plan = plan_cold_batches(
            cold_hits_host, split.cold_map_host, pool.slots_per_buf, staged.min_hits
        )
        staged.plan = plan

    batches = plan.batches
    if not batches and plan.tail:
        _STATS["uva_fallback_calls"] += 1
        st_ids, e_ids, ntp = staged.align(
            staged.topk_ids,
            staged.block_size,
            staged.num_experts,
            split.cold_map,
            *staged.align_args,
            **staged.align_kwargs,
        )
        gemms(
            **{
                **common,
                "expert_map": split.cold_map,
                "sorted_token_ids": st_ids,
                "expert_ids": e_ids,
                "num_tokens_post_padded": ntp,
            }
        )
        return

    if batches:
        pool.buffers[0].stage_batch(
            batches[0], split, pool.copy_stream, defer_scales=True
        )
        _STATS["staged_calls"] += 1
        _STATS["staged_batches"] += len(batches)
        _STATS["staged_experts"] += sum(len(b) for b in batches)
        _STATS["staged_hits"] += plan.heavy_hits
        for b_idx in range(len(batches)):
            cur = b_idx & 1
            if b_idx + 1 < len(batches):
                nxt = (b_idx + 1) & 1
                pool.buffers[nxt].stage_batch(
                    batches[b_idx + 1], split, pool.copy_stream, defer_scales=True
                )
            buf = pool.buffers[cur]
            # Race-free sequence: wait map_copied_ev BEFORE reading buf.expert_map/loc_idx,
            # then run align + batched scale gather overlapped with weight H2D DMA,
            # then wait ready_ev BEFORE launching Marlin GEMMs.
            if main_stream is not None and buf.map_copied_ev is not None:
                main_stream.wait_event(buf.map_copied_ev)
            st_ids, e_ids, ntp = staged.align(
                staged.topk_ids,
                staged.block_size,
                staged.num_experts,
                buf.expert_map,
                *staged.align_args,
                **staged.align_kwargs,
            )
            buf.gather_scales(split, len(batches[b_idx]))
            if main_stream is not None and buf.ready_ev is not None:
                main_stream.wait_event(buf.ready_ev)
            gemms(
                **{
                    **common,
                    "w1": buf.w1,
                    "w2": buf.w2,
                    "w1_scale": buf.s1,
                    "w2_scale": buf.s2,
                    "expert_map": buf.expert_map,
                    "sorted_token_ids": st_ids,
                    "expert_ids": e_ids,
                    "num_tokens_post_padded": ntp,
                }
            )
            if main_stream is not None and buf.done_ev is not None:
                buf.done_ev.record(main_stream)
                buf.has_done_ev = True

    if plan.tail:
        _STATS["tail_calls"] += 1
        _STATS["tail_experts"] += len(plan.tail)
        _STATS["tail_hits"] += plan.tail_hits
        tail_map = pool.prepare_tail_map(plan.tail, main_stream)
        st_ids, e_ids, ntp = staged.align(
            staged.topk_ids,
            staged.block_size,
            staged.num_experts,
            tail_map,
            *staged.align_args,
            **staged.align_kwargs,
        )
        gemms(
            **{
                **common,
                "expert_map": tail_map,
                "sorted_token_ids": st_ids,
                "expert_ids": e_ids,
                "num_tokens_post_padded": ntp,
            }
        )
    elif not batches:
        _STATS["zero_cold_skips"] += 1


def run_staged(split: Any, split_obj: Any, common: dict, gemms: Any) -> None:
    """Execute hot + double-buffered heavy cold batches + light UVA tail into ``common['output']``."""
    staged: _StagedPrefill = split_obj.staged
    dev = split.master_w1.device
    main_stream = _current_stream(dev)
    if staged.prefill_opt:
        _run_staged_prefill_opt(split, split_obj, staged, common, gemms, main_stream)
        return
    pool = staged.pool
    plan = staged.plan
    assert plan is not None
    batches = plan.batches

    if batches:
        pool.buffers[0].stage_batch(batches[0], split, pool.copy_stream)

    if split_obj.hot is not None:
        gemms(
            **{
                **common,
                "w1": split.hot_w1,
                "w2": split.hot_w2,
                "w1_scale": split.hot_s1,
                "w2_scale": split.hot_s2,
                "expert_map": split.hot_map,
                "sorted_token_ids": split_obj.hot[0],
                "expert_ids": split_obj.hot[1],
                "num_tokens_post_padded": split_obj.hot[2],
            }
        )

    if batches:
        _STATS["staged_calls"] += 1
        _STATS["staged_batches"] += len(batches)
        _STATS["staged_experts"] += sum(len(b) for b in batches)
        _STATS["staged_hits"] += plan.heavy_hits
        for b_idx in range(len(batches)):
            cur = b_idx & 1
            if b_idx + 1 < len(batches):
                nxt = (b_idx + 1) & 1
                pool.buffers[nxt].stage_batch(batches[b_idx + 1], split, pool.copy_stream)
            buf = pool.buffers[cur]
            if main_stream is not None and buf.ready_ev is not None:
                main_stream.wait_event(buf.ready_ev)
            st_ids, e_ids, ntp = staged.align(
                staged.topk_ids,
                staged.block_size,
                staged.num_experts,
                buf.expert_map,
                *staged.align_args,
                **staged.align_kwargs,
            )
            gemms(
                **{
                    **common,
                    "w1": buf.w1,
                    "w2": buf.w2,
                    "w1_scale": buf.s1,
                    "w2_scale": buf.s2,
                    "expert_map": buf.expert_map,
                    "sorted_token_ids": st_ids,
                    "expert_ids": e_ids,
                    "num_tokens_post_padded": ntp,
                }
            )
            if main_stream is not None and buf.done_ev is not None:
                buf.done_ev.record(main_stream)
                buf.has_done_ev = True

    if plan.tail:
        _STATS["tail_calls"] += 1
        _STATS["tail_experts"] += len(plan.tail)
        _STATS["tail_hits"] += plan.tail_hits
        tail_map = pool.prepare_tail_map(plan.tail, main_stream)
        st_ids, e_ids, ntp = staged.align(
            staged.topk_ids,
            staged.block_size,
            staged.num_experts,
            tail_map,
            *staged.align_args,
            **staged.align_kwargs,
        )
        gemms(
            **{
                **common,
                "expert_map": tail_map,
                "sorted_token_ids": st_ids,
                "expert_ids": e_ids,
                "num_tokens_post_padded": ntp,
            }
        )
    elif not batches:
        _STATS["zero_cold_skips"] += 1


# ------------------------------------------------------- batched 1-sync promotion
def batched_promote(
    layers: Iterable[Any],
    swaps: int,
    margin: float,
    *,
    is_burst: bool = False,
) -> int:
    """Promote hot experts across ``layers`` with ONE stacked D2H sync per decision.

    Computes candidate/victim selection on GPU for every eligible layer, stacks
    the ``[L, 6, k_max]`` decision table into a single host transfer, then runs
    weight/scale copies and fixed-address map updates only for layers and lanes
    whose ``swap`` predicate is true (using plain active-row copies, no Triton
    kernels, so nothing compiles or loads after READY).
    """
    if swaps <= 0:
        return 0
    eligible: list[tuple[Any, int]] = []
    for s in layers:
        if s.counts is None or s.row_global is None or s.row_local is None:
            continue
        n_hot = int(s.row_global.numel())
        n_cold = int(s.plan.n_local) - n_hot
        k = min(swaps, n_hot, n_cold)
        if k > 0:
            eligible.append((s, k))
    if not eligible:
        return 0

    k_max = max(k for _, k in eligible)
    gpu_plans = []
    stacked_rows = []
    for s, k in eligible:
        dev = s.counts.device
        cold_score = torch.where(
            s.cold_map >= 0, s.counts, torch.full_like(s.counts, -1.0)
        )
        cand_val, cand_g = cold_score.topk(k)
        vic_val, vic_r = s.counts[s.row_global].topk(k, largest=False)
        cand_raw = s.cold_map[cand_g]
        swap = (cand_val > vic_val + margin) & (cand_val > 0.0) & (cand_raw >= 0)
        cand_l = cand_raw.long().clamp_min(0)
        vic_g = s.row_global[vic_r]
        vic_l = s.row_local[vic_r]
        gpu_plans.append((s, k, swap, cand_g, cand_l, vic_r, vic_g, vic_l))

        row = torch.zeros((6, k_max), dtype=torch.int64, device=dev)
        row[0, :k] = swap.to(torch.int64)
        row[1, :k] = cand_g.to(torch.int64)
        row[2, :k] = cand_l.to(torch.int64)
        row[3, :k] = vic_r.to(torch.int64)
        row[4, :k] = vic_g.to(torch.int64)
        row[5, :k] = vic_l.to(torch.int64)
        stacked_rows.append(row)

    packed = torch.stack(stacked_rows, dim=0)  # [L, 6, k_max]
    with _gpu_sync_allowed():
        host_plan = packed.to("cpu").tolist()
    _STATS["promo_decisions"] += 1
    _STATS["promo_d2h_syncs"] += 1

    total_swaps = 0
    for i, (s, k, swap, cand_g, cand_l, vic_r, vic_g, vic_l) in enumerate(gpu_plans):
        sw_row, cg_row, cl_row, vr_row, vg_row, vl_row = host_plan[i]
        active = [j for j in range(k) if sw_row[j]]
        if not active:
            continue
        m = len(active)
        src_w1 = s.host_w1 if s.host_w1 is not None else s.master_w1
        src_w2 = s.host_w2 if s.host_w2 is not None else s.master_w2
        # Bytes first: direct contiguous row copies only for active swaps (no Triton kernels).
        for j in active:
            dst = vr_row[j]
            src = cl_row[j]
            s.hot_w1[dst].copy_(src_w1[src], non_blocking=True)
            s.hot_w2[dst].copy_(src_w2[src], non_blocking=True)
        for hot_s, scale in ((s.hot_s1, s.scale1), (s.hot_s2, s.scale2)):
            for j in active:
                hot_s[vr_row[j]].copy_(scale[cl_row[j]], non_blocking=True)
        # Then publish maps on the same stream (fixed tensor addresses, graph-safe).
        hot_r = vic_r.to(s.hot_map.dtype)
        neg = torch.full_like(hot_r, -1)
        s.hot_map[cand_g] = torch.where(swap, hot_r, s.hot_map[cand_g])
        s.cold_map[cand_g] = torch.where(swap, neg, s.cold_map[cand_g])
        s.hot_map[vic_g] = torch.where(swap, neg, s.hot_map[vic_g])
        s.cold_map[vic_g] = torch.where(swap, vic_l.to(s.cold_map.dtype), s.cold_map[vic_g])
        s.row_global[vic_r] = torch.where(swap, cand_g, vic_g)
        s.row_local[vic_r] = torch.where(swap, cand_l, vic_l)
        if s.cold_map_host is not None:
            for j in active:
                s.cold_map_host[cg_row[j]] = -1
                s.cold_map_host[vg_row[j]] = vl_row[j]
        if s.moved is None:
            s.moved = torch.zeros(1, dtype=torch.long, device=s.counts.device)
        s.moved.add_(m)
        total_swaps += m

    _STATS["promo_swaps"] += total_swaps
    if is_burst:
        _STATS["warm_burst_swaps"] += total_swaps
    return total_swaps


def run_warm_burst(layers: Sequence[Any], burst_k: int) -> int:
    """Fold damped prefill counts into decode counts and run one-shot warm promotion."""
    eligible = [
        s
        for s in layers
        if s.counts is not None and s.prefill_counts is not None and s.prefill_tokens > 0
    ]
    if not eligible or burst_k <= 0:
        for s in layers:
            if s.prefill_counts is not None:
                s.prefill_counts.zero_()
            s.prefill_tokens = 0
        _PROMO["prefill_pending"] = False
        return 0
    for s in eligible:
        scale = prefill_weight_scale(s.prefill_tokens)
        s.counts.add_(s.prefill_counts, alpha=scale)
        s.prefill_counts.zero_()
        s.prefill_tokens = 0
    _PROMO["prefill_pending"] = False
    _STATS["warm_bursts"] += 1
    return batched_promote(eligible, burst_k, margin=0.0, is_burst=True)


def adaptive_step_batched(
    layers: Sequence[Any],
    adaptive_cfg: Any,
    adaptive_state: dict[str, Any],
    num_tokens: int | None,
    log_moved: Any,
    post_moved: Any,
) -> None:
    """Step-boundary batched promotion and prefill-to-decode warm burst."""
    stage_st = stage_settings()
    if stage_st is None:
        return
    if num_tokens is not None and num_tokens > adaptive_cfg.mmax:
        _STATS["prefill_skips"] += 1
        return

    burst_ran = False
    if _PROMO["prefill_pending"]:
        burst_ran = True
        if stage_st.burst > 0:
            adaptive_state["epoch"] += 1
            log_moved(final=False)
            run_warm_burst(layers, stage_st.burst)
            post_moved(adaptive_state["steps"])
        else:
            run_warm_burst(layers, 0)

    adaptive_state["steps"] += 1
    step = adaptive_state["steps"]
    if not burst_ran and step % adaptive_cfg.period == 0:
        adaptive_state["epoch"] += 1
        log_moved(final=False)
        batched_promote(layers, adaptive_cfg.swaps, adaptive_cfg.margin, is_burst=False)
        post_moved(step)
    if adaptive_cfg.window and step % adaptive_cfg.window == 0:
        adaptive_state["epoch"] += 1
        for s in layers:
            if s.counts is not None:
                s.counts.mul_(0.5)
