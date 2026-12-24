# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NVMe KV tier card KVD-6: fused disk -> RAM -> GPU restore (worker side).

Serial path (KVD-2 to KVD-4): the scheduler issues a FILL (disk -> host rows) for a
request that returns after a long absence; when every rank has acked, it
publishes the rows as a host unit and the unchanged ``PrefixHitPlan`` restores
them host -> GPU. For a request that waits behind nothing, the read time and the
H2D time add up. The fused path overlaps them: a fill that a head-of-queue request
is waiting on is read in chunks (rows are verified by ``DiskRowStore`` as they
land), and each chunk's H2D is issued as soon as it is verified, while the next
chunks are still being read. Time is about max(read, H2D) instead of the sum.

Scope. This module is the worker-side pipeline plus the scheduler's decision
helpers, both CPU-testable:
  * ``FusedRestoreRunner``: chunked reads into the host rows, ordered H2D
    issue, a window of chunks in flight, cancellation, timeout, and failure of
    any chunk.
  * ``BackendH2D``: adapter to ``DmaCopyBackend.launch_copy`` for production.
  * ``FusedConfig`` / ``should_fuse``: the sub-switch and the head-of-queue rule.

Key off the pending fill (NVKV-API.md): ``FusedOp`` is the pending fill of
``DiskTierScheduler`` (txn -> host rows, plus the GPU block each lands in and the
load event the request waits on). The fill is the same fill: when it succeeds the
scheduler publishes the same host unit as on the serial path (the rows are in
host memory either way); the fused path only adds the early H2D.

Failure rules (the same as the serial path's, stricter in one place):
  * a chunk that fails verification/short/missing is never copied to the GPU;
    the op fails, issues no further chunks, and reports ``failed`` with the
    failed keys. The request recomputes (the load event is reported failed).
    Host rows of a failed fill are never published.
  * H2D already issued for earlier chunks is not undone: the GPU blocks hold
    unverified-as-a-whole content until the op reports ``ok``; the scheduler
    must not mark them computed before then (it does not: the load event is
    unfinished).
  * a result is reported only when the op is QUIESCENT (no read in flight, no
    H2D handle pending), so the host rows and GPU blocks can be freed or reused
    at once. The one exception: at a cancel or the timeout the reads still in
    flight are given up (``DiskRowStore.cancel``). A row inside a read that the
    disk does not answer is then a failed key with the reason ``ROW_BUSY``: its
    host row stays in use until the store's ``take_late`` names it. No GPU block
    waits for such a row, as nothing unverified is uploaded.

Imports only stdlib (no torch, no CUDA).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence

RowKey = tuple[int, bytes]
ROW_BUSY = "busy"  # the store module's (importing it here would import vllm, and torch with it)

FUSED_ENV = "MERLIN_KV_DISK_TIER__FUSED"
CHUNK_ROWS_ENV = "MERLIN_KV_DISK_TIER__FUSED_CHUNK_ROWS"
WINDOW_ENV = "MERLIN_KV_DISK_TIER__FUSED_WINDOW"
MIN_ROWS_ENV = "MERLIN_KV_DISK_TIER__FUSED_MIN_ROWS"
TIMEOUT_ENV = "MERLIN_KV_DISK_TIER__FILL_TIMEOUT_S"  # shared with the serial fill (design 2.5)

DEFAULT_CHUNK_ROWS = 2
DEFAULT_WINDOW = 4
DEFAULT_MIN_ROWS = 4
DEFAULT_TIMEOUT_S = 30.0
CHUNK_TXN_BASE = 1 << 40  # the runner's private read txn ids; the store needs ids unique per kind


# --------------------------------------------------------------------------- config / decision


def _env_switch(name: str, env: Mapping[str, str]) -> bool:
    raw = env.get(name)
    if raw is None or raw == "":
        return False
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {raw!r}")
    return raw == "1"


def _env_posint(name: str, env: Mapping[str, str], default: int) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    if not (raw.isascii() and raw.isdigit()) or int(raw) < 1:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return int(raw)


@dataclass(frozen=True)
class FusedConfig:
    chunk_rows: int = DEFAULT_CHUNK_ROWS
    window: int = DEFAULT_WINDOW
    min_rows: int = DEFAULT_MIN_ROWS
    timeout_s: float = DEFAULT_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.chunk_rows < 1 or self.window < 1 or self.min_rows < 1 or self.timeout_s <= 0:
            raise ValueError("chunk_rows, window, min_rows must be >= 1 and timeout_s > 0")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "FusedConfig | None":
        """None = the sub-switch is off (the serial fill is the only path).

        ``MERLIN_KV_DISK_TIER__FUSED=1`` needs the disk tier on; anything else
        is a boot error rather than a silent off."""
        env = os.environ if environ is None else environ
        if not _env_switch(FUSED_ENV, env):
            return None
        gib = env.get("MERLIN_KV_DISK_TIER_GIB", "0")
        if not (gib.isascii() and gib.isdigit()) or int(gib) <= 0:
            raise ValueError(f"{FUSED_ENV}=1 requires MERLIN_KV_DISK_TIER_GIB > 0")
        raw_t = env.get(TIMEOUT_ENV)
        try:
            timeout = DEFAULT_TIMEOUT_S if raw_t in (None, "") else float(raw_t)
        except ValueError:
            raise ValueError(f"{TIMEOUT_ENV} must be a number, got {raw_t!r}") from None
        return cls(_env_posint(CHUNK_ROWS_ENV, env, DEFAULT_CHUNK_ROWS), _env_posint(WINDOW_ENV, env, DEFAULT_WINDOW),
                   _env_posint(MIN_ROWS_ENV, env, DEFAULT_MIN_ROWS), timeout)


def should_fuse(cfg: FusedConfig | None, *, waiting_position: int, n_rows: int, read_only_tier: bool = False) -> bool:
    """Scheduler rule: fuse a fill only for the request at the head of the waiting queue.

    A request that waits behind others has its disk time hidden by the queue wait
    (promote-ahead), so the serial path costs it nothing; below ``min_rows`` the
    chunking cannot beat one wave. ``read_only_tier`` is accepted for symmetry:
    fills are reads, so ro mode fuses like rw."""
    if cfg is None:
        return False
    return waiting_position == 0 and n_rows >= cfg.min_rows


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class FusedRow:
    host_row: int
    key: RowKey
    gpu_block: int


@dataclass(frozen=True)
class FusedOp:
    """The pending fill of the scheduler (txn -> host rows, unit) plus the GPU side."""

    txn: int
    event_idx: int  # the load event the request waits on (reported ok/failed by the worker glue)
    unit_id: str
    rows: tuple[FusedRow, ...]  # chain order; ``gpu_block < 0``: read into the host row only
    # (host row, gpu block) pairs already resident on the host: uploaded at submit, no read.
    resident: tuple[tuple[int, int], ...] = ()


@dataclass
class FusedResult:
    txn: int
    event_idx: int
    status: str  # ok | failed | cancelled | timeout
    reason: str = ""
    failed_keys: dict[RowKey, str] = field(default_factory=dict)
    rows_total: int = 0
    rows_read: int = 0
    rows_h2d: int = 0
    bytes_read: int = 0
    wall_s: float = 0.0
    read_s: float = 0.0  # time with at least one chunk read in flight
    h2d_s: float = 0.0  # time with at least one H2D pending
    overlap_s: float = 0.0  # time with both (sampled at pump calls)

    def to_report(self) -> tuple:
        """Shape for ``disk_reports["fused"][txn]`` (the same ok/fail idea as a fill report)."""
        if self.status == "ok":
            return ("ok",)
        return ("fail", self.status, dict(self.failed_keys))


class H2DHandle(Protocol):
    def done(self) -> bool: ...
    def failed(self) -> bool: ...


class RowReader(Protocol):
    """``cancel(kind, txn)`` as in ``DiskRowStore`` is optional: a reader without it is waited for."""

    def submit_read(self, txn: int, items: Sequence[tuple[RowKey, list[memoryview]]]) -> None: ...
    def poll(self) -> list[Any]: ...


H2DIssuer = Callable[[Sequence[int], Sequence[int]], H2DHandle]
IovFor = Callable[[int], list[memoryview]]


class _Op:
    def __init__(self, op: FusedOp, chunks: list[tuple[FusedRow, ...]], now: float) -> None:
        self.op = op
        self.chunks = chunks
        self.t0 = now
        self.last = now
        self.next_submit = 0
        self.next_h2d = 0
        self.inflight: dict[int, int] = {}  # chunk index -> private txn
        self.read_ok: set[int] = set()
        self.handles: list[H2DHandle] = []
        self.abort: str | None = None  # status the op ends with once quiescent
        self.reason = ""
        self.failed_keys: dict[RowKey, str] = {}
        self.res = FusedResult(op.txn, op.event_idx, "ok", rows_total=len(op.rows))


# --------------------------------------------------------------------------- runner


class FusedRestoreRunner:
    """Chunked disk reads with the GPU upload of each verified chunk issued in chain order.

    Single-threaded by contract: ``submit``/``pump``/``cancel`` are called from the
    worker's engine thread (the store and the copy backend do the threading).
    ``pump()`` is non-blocking."""

    def __init__(self, store: RowReader, iov_for: IovFor, issue_h2d: H2DIssuer, cfg: FusedConfig, *,
                 clock: Callable[[], float] = time.monotonic, txn_base: int = CHUNK_TXN_BASE) -> None:
        self.store, self.iov_for, self.issue_h2d, self.cfg, self._clock = store, iov_for, issue_h2d, cfg, clock
        self._ops: dict[int, _Op] = {}
        self._order: deque[int] = deque()
        self._chunk_owner: dict[int, tuple[int, int]] = {}  # private txn -> (op txn, chunk idx)
        self._busy_owner: dict[int, int] = {}  # private txn with ROW_BUSY rows -> op txn
        self._next_txn = int(txn_base)
        self._done: list[FusedResult] = []
        self.counters = {"ops": 0, "ok": 0, "failed": 0, "cancelled": 0, "timeout": 0, "chunks_read": 0,
                         "h2d_launches": 0, "rows_h2d": 0}

    # -- API
    def submit(self, op: FusedOp) -> None:
        if op.txn in self._ops:
            raise ValueError(f"fused txn {op.txn} already in flight")
        if not op.rows:
            raise ValueError("fused op without rows")
        n = self.cfg.chunk_rows
        chunks = [tuple(op.rows[i:i + n]) for i in range(0, len(op.rows), n)]
        st = _Op(op, chunks, self._clock())
        self._ops[op.txn] = st
        self._order.append(op.txn)
        self.counters["ops"] += 1
        if op.resident:
            try:
                st.handles.append(self.issue_h2d([h for h, _ in op.resident], [g for _, g in op.resident]))
                st.res.rows_h2d += len(op.resident)
                self.counters["h2d_launches"] += 1
                self.counters["rows_h2d"] += len(op.resident)
            except Exception as exc:  # noqa: BLE001
                self._abort(st, "failed", f"h2d issue: {type(exc).__name__}: {exc}")
        self._fill_window(st)

    def cancel(self, txn: int, reason: str = "cancelled") -> bool:
        """Stop issuing; the result (status cancelled) arrives once nothing is in flight."""
        st = self._ops.get(txn)
        if st is None:
            return False
        self._abort(st, "cancelled", reason)
        self._give_up_reads(st)
        return True

    def late_owner(self, ptxn: int) -> int | None:
        """The op whose chunk read ``ptxn`` had ROW_BUSY rows, for the store's ``take_late``."""
        return self._busy_owner.get(ptxn)

    def pending(self) -> list[int]:
        return list(self._order)

    def pump(self) -> list[Any]:
        """Advance every op. Returns store results that were not the runner's (the shared poll)."""
        leftovers: list[Any] = []
        for r in self.store.poll():
            owner = self._chunk_owner.pop(r.txn, None) if r.kind == "read" else None
            if owner is None:
                leftovers.append(r)
                continue
            otxn, ci = owner
            st = self._ops.get(otxn)
            if st is None:
                continue
            st.inflight.pop(ci, None)
            st.res.bytes_read += r.bytes
            self.counters["chunks_read"] += 1
            if r.failed_keys:
                if ROW_BUSY in r.failed_keys.values():
                    self._busy_owner[r.txn] = otxn
                st.failed_keys.update(r.failed_keys)
                self._abort(st, "failed", "read " + ",".join(sorted(set(r.failed_keys.values()))))
            else:
                st.res.rows_read += len(st.chunks[ci])
                st.read_ok.add(ci)
        now = self._clock()
        for txn in list(self._order):
            st = self._ops[txn]
            self._account(st, now)
            if st.abort is None:
                self._issue_h2d(st)
            if st.abort is None:
                for h in st.handles:
                    if h.done() and h.failed():
                        self._abort(st, "failed", "h2d failed")
                        break
            if now - st.t0 > self.cfg.timeout_s:
                self._abort(st, "timeout", f"fused restore exceeded {self.cfg.timeout_s:g} s")
                self._give_up_reads(st)
            if st.abort is None:
                self._fill_window(st)
            self._maybe_finish(st, now)
        return leftovers

    def take_results(self) -> list[FusedResult]:
        out, self._done = self._done, []
        return out

    # -- internals
    def _account(self, st: _Op, now: float) -> None:
        dt = max(0.0, now - st.last)
        st.last = now
        reading = bool(st.inflight)
        uploading = any(not h.done() for h in st.handles)
        if reading:
            st.res.read_s += dt
        if uploading:
            st.res.h2d_s += dt
        if reading and uploading:
            st.res.overlap_s += dt

    def _fill_window(self, st: _Op) -> None:
        while st.abort is None and st.next_submit < len(st.chunks) and len(st.inflight) < self.cfg.window:
            ci = st.next_submit
            chunk = st.chunks[ci]
            ptxn = self._next_txn
            self._next_txn += 1
            try:
                self.store.submit_read(ptxn, [(r.key, self.iov_for(r.host_row)) for r in chunk])
            except Exception as exc:  # noqa: BLE001 - closed/refused store, bad buffers: fail the op, not the engine
                self._abort(st, "failed", f"submit: {type(exc).__name__}: {exc}")
                return
            self._chunk_owner[ptxn] = (st.op.txn, ci)
            st.inflight[ci] = ptxn
            st.next_submit += 1

    def _issue_h2d(self, st: _Op) -> None:
        # In chain order: chunk i is uploaded only after chunk i-1 was issued. One launch per
        # run of consecutive verified chunks keeps the launch count down when reads run ahead.
        run: list[FusedRow] = []
        while st.next_h2d in st.read_ok:
            run.extend(r for r in st.chunks[st.next_h2d] if r.gpu_block >= 0)
            st.read_ok.discard(st.next_h2d)
            st.next_h2d += 1
        if not run:
            return
        try:
            h = self.issue_h2d([r.host_row for r in run], [r.gpu_block for r in run])
        except Exception as exc:  # noqa: BLE001
            self._abort(st, "failed", f"h2d issue: {type(exc).__name__}: {exc}")
            return
        st.handles.append(h)
        st.res.rows_h2d += len(run)
        self.counters["h2d_launches"] += 1
        self.counters["rows_h2d"] += len(run)

    def _abort(self, st: _Op, status: str, reason: str) -> None:
        if st.abort is None:
            st.abort, st.reason = status, reason

    def _give_up_reads(self, st: _Op) -> None:
        """An aborted op does not wait for the disk: its reads end with the next ``poll()``."""
        cancel = getattr(self.store, "cancel", None)
        if cancel is not None:
            for ptxn in st.inflight.values():
                cancel("read", ptxn)

    def _maybe_finish(self, st: _Op, now: float) -> None:
        if st.inflight or any(not h.done() for h in st.handles):
            return
        if st.abort is None:
            if st.next_h2d < len(st.chunks):
                return
            st.res.status = "ok"
        else:
            st.res.status, st.res.reason = st.abort, st.reason
            if st.abort == "failed" and any(h.failed() for h in st.handles) and not st.failed_keys:
                st.res.reason = st.res.reason or "h2d failed"
            st.res.failed_keys = dict(st.failed_keys)
        # A failed H2D that finished after the last check still fails an op that looked ok.
        if st.res.status == "ok" and any(h.failed() for h in st.handles):
            st.res.status, st.res.reason = "failed", "h2d failed"
        st.res.wall_s = now - st.t0
        self.counters[st.res.status] += 1
        self._done.append(st.res)
        del self._ops[st.op.txn]
        self._order.remove(st.op.txn)
        for ptxn in [p for p, (o, _) in self._chunk_owner.items() if o == st.op.txn]:
            self._chunk_owner.pop(ptxn, None)


# --------------------------------------------------------------------------- production adapter


class _EventHandle:
    __slots__ = ("idx", "events", "failed_set")

    def __init__(self, idx: int, events: list, failed_set: set[int]) -> None:
        self.idx, self.events, self.failed_set = idx, events, failed_set

    def done(self) -> bool:
        return bool(self.events) and bool(self.events[0][1].query())

    def failed(self) -> bool:
        return self.idx in self.failed_set


class BackendH2D:
    """``H2DIssuer`` over ``DmaCopyBackend.launch_copy`` (load direction).

    Each launch gets a private events list and failure set (private event ids from a
    high range), so the worker's ordered ``_load_events`` high-water-mark logic is not
    touched; the load event the request waits on is reported by the runner's result.
    ``wait_event`` is called per launch (the worker records the compute-done event
    there so a reused GPU block is not overwritten before its last writer finished).
    NOT exercised on a GPU in the CPU tests: that is a reference-host row's job."""

    def __init__(self, backend: Any, wait_event: Callable[[], Any] | None = None, base: int = 1 << 50) -> None:
        self.backend, self.wait_event, self._next = backend, wait_event, int(base)
        self._lock = threading.Lock()

    def __call__(self, host_rows: Sequence[int], gpu_blocks: Sequence[int]) -> H2DHandle:
        with self._lock:
            idx = self._next
            self._next += 1
        events: list = []
        failed: set[int] = set()
        self.backend.launch_copy(list(host_rows), list(gpu_blocks), is_store=False, event_idx=idx,
                                 events_list=events, wait_event=self.wait_event() if self.wait_event else None,
                                 failed_events=failed)
        return _EventHandle(idx, events, failed)


# --------------------------------------------------------------------------- worker glue


class FusedWorkerHooks:
    """The three call sites the worker needs (wired once KVD-2's worker lands).

    ``bind(disk_fused)``: from the step metadata, ``{txn: (event_idx, unit_id, [(host_row, key, gpu_block)])}``.
    ``step()``: once per worker step (``build_connector_worker_meta`` / ``get_finished``); returns the
    store's non-fused results and the finished fused results.
    ``shutdown()``: cancels every op and waits (bounded) for quiescence."""

    def __init__(self, runner: FusedRestoreRunner) -> None:
        self.runner = runner

    def bind(self, disk_fused: Mapping[int, tuple]) -> None:
        for txn, entry in disk_fused.items():
            event_idx, unit_id, rows = entry[0], entry[1], entry[2]
            resident = tuple((int(h), int(g)) for h, g in (entry[3] if len(entry) > 3 else ()))
            self.runner.submit(FusedOp(int(txn), int(event_idx), unit_id,
                                       tuple(FusedRow(int(h), (int(k[0]), bytes(k[1])), int(g)) for h, k, g in rows),
                                       resident))

    def cancel(self, txns: Sequence[int]) -> None:
        for t in txns:
            self.runner.cancel(t)

    def step(self) -> tuple[list[Any], list[FusedResult]]:
        left = self.runner.pump()
        return left, self.runner.take_results()

    def shutdown(self, timeout_s: float = 10.0) -> list[FusedResult]:
        for t in self.runner.pending():
            self.runner.cancel(t, "shutdown")
        end = time.monotonic() + timeout_s
        out: list[FusedResult] = []
        while self.runner.pending() and time.monotonic() < end:
            self.runner.pump()
            out += self.runner.take_results()
            time.sleep(0.002)
        out += self.runner.take_results()
        return out
