# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Metric names and the census line of the NVMe KV tier (NVMe KV design 2.8 and 9; KVD-5).

One place for the names: the engine (``kv_disk_tier.register_prom``) takes its series from ``MetricName`` and ``INFO_LABELS``, so the scheduler and worker halves of the tier, the kit that reads the log, the docs and the tests
agree. Pure Python; ``prometheus_client`` is imported only when ``DiskTierPrometheus`` is built (the engine ships it).

- ``MetricName``: the ``vllm:merlin_kv_disk_*`` Prometheus names. Ours; upstream's labels are left untouched.
- ``DiskTierSnapshot``: the cumulative counters and the gauges the tier keeps; ``delta`` gives what moved between two snapshots.
- ``census_line``: the one INFO line every 60 s while the counters move (same cadence as the host tier's TIER_LOG_INTERVAL_S).
- ``DiskTierPrometheus``: counters and gauges fed from snapshots. Fill time is a p50/p95 gauge (label ``quantile``), because the engine's
  stats payload carries counters and gauges only.

Disk-restored tokens still arrive as ``external_kv_transfer`` in ``vllm:prompt_tokens_by_source``; a kit separates disk from RAM
returns with ``restored_tokens_total`` deltas.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

GIB = 2**30
CENSUS_INTERVAL_S = 60.0
SPILL_OUTCOMES = ("ok", "late", "skip_budget", "fail")
FILL_OUTCOMES = ("ok", "verify_fail", "timeout")
FILL_QUANTILES = ("0.5", "0.95")


class MetricName:
    # design 2.8
    USED_BYTES = "vllm:merlin_kv_disk_used_bytes"
    UNITS = "vllm:merlin_kv_disk_units"
    BYTES_WRITTEN = "vllm:merlin_kv_disk_bytes_written_total"
    BYTES_READ = "vllm:merlin_kv_disk_bytes_read_total"
    SPILLS = "vllm:merlin_kv_disk_spills_total"  # {outcome}
    FILLS = "vllm:merlin_kv_disk_fills_total"  # {outcome}
    RESTORED_TOKENS = "vllm:merlin_kv_disk_restored_tokens_total"
    FILL_SECONDS = "vllm:merlin_kv_disk_fill_seconds"  # gauge {quantile}: p50 and p95 of the recent fills, seconds
    WRITE_BUDGET_REMAINING = "vllm:merlin_kv_disk_write_budget_remaining_bytes"
    INFO = "vllm:merlin_kv_disk_info"  # config gauge, value 1: dir, ns, capacity, mode, budget
    # design 9 (adapt to the user's drive)
    SPILL_RATE = "vllm:merlin_kv_disk_spill_rate_bytes_per_second"
    SPILL_QUEUE_DEPTH = "vllm:merlin_kv_disk_spill_queue_depth"  # units being spilled (written) now
    KEPT_IN_RAM = "vllm:merlin_kv_disk_units_kept_in_ram_total"  # units that stayed in RAM because the spill window was full or the rate limit said no
    WRITE_LATENCY_STEP = "vllm:merlin_kv_disk_write_latency_step"  # the limiter's detector: 1 = a write-latency step is active


ALL_NAMES = tuple(v for k, v in vars(MetricName).items() if k.isupper())
INFO_LABELS = ("dir", "ns", "capacity_bytes", "mode", "write_budget_gib_per_day")


@dataclass
class DiskTierSnapshot:
    """Cumulative counters (monotonic) and current gauges of one tier."""

    ns: str = ""
    # gauges
    used_bytes: int = 0
    capacity_bytes: int = 0
    units: int = 0
    rows: int = 0
    budget_left_bytes: int = 0
    fill_ms_p50: float = 0.0
    fill_ms_p95: float = 0.0
    read_gibps_p50: float = 0.0
    spill_rate_bps: float = 0.0
    spill_queue_depth: int = 0
    write_step: bool = False
    # counters
    spills_ok: int = 0
    spills_late: int = 0
    spills_skip_budget: int = 0
    spills_fail: int = 0
    fills_ok: int = 0
    fills_verify_fail: int = 0
    fills_timeout: int = 0
    restored_units: int = 0
    restored_tokens: int = 0
    bytes_written: int = 0
    bytes_read: int = 0
    kept_in_ram: int = 0

    COUNTERS = (
        "spills_ok", "spills_late", "spills_skip_budget", "spills_fail", "fills_ok", "fills_verify_fail", "fills_timeout",
        "restored_units", "restored_tokens", "bytes_written", "bytes_read", "kept_in_ram",
    )

    def moved(self, prev: "DiskTierSnapshot | None") -> bool:
        """True when any counter moved since ``prev`` (None = the first look: moved when anything is non-zero)."""
        return any(getattr(self, k) != (getattr(prev, k) if prev else 0) for k in self.COUNTERS)

    def delta(self, prev: "DiskTierSnapshot | None") -> dict[str, int]:
        return {k: getattr(self, k) - (getattr(prev, k) if prev else 0) for k in self.COUNTERS}


def _g(n: float) -> str:
    return f"{n / GIB:.1f}"


def census_line(s: DiskTierSnapshot) -> str:
    """``KV disk tier: ns=... used=<GiB>/<cap> ...`` (design 2.8) plus the design 9 fields: current spill rate, queue depth,
    units kept in RAM because the spill queue was full, and the write-latency step detector."""
    return (
        f"KV disk tier: ns={s.ns[:16]} used={_g(s.used_bytes)}/{_g(s.capacity_bytes)} units={s.units} rows={s.rows} "
        f"spills ok={s.spills_ok} late={s.spills_late} skip_budget={s.spills_skip_budget} fail={s.spills_fail} "
        f"fills ok={s.fills_ok} verify_fail={s.fills_verify_fail} timeout={s.fills_timeout} "
        f"restored_units={s.restored_units} restored_tokens={s.restored_tokens} "
        f"bytes_w={s.bytes_written} bytes_r={s.bytes_read} budget_left={_g(s.budget_left_bytes)} "
        f"fill_ms p50/p95={s.fill_ms_p50:.1f}/{s.fill_ms_p95:.1f} read_GBps p50={s.read_gibps_p50:.2f} "
        f"spill_rate_MBps={s.spill_rate_bps / 1e6:.0f} queue={s.spill_queue_depth} kept_in_ram={s.kept_in_ram} "
        f"write_step={1 if s.write_step else 0}"
    )


class CensusLogger:
    """Emits ``census_line`` at most once per interval and only while the counters move (design 2.8)."""

    def __init__(self, log: Any, interval_s: float = CENSUS_INTERVAL_S) -> None:
        self._log = log
        self._interval = interval_s
        self._last_t: float | None = None
        self._last: DiskTierSnapshot | None = None

    def maybe_log(self, now: float, snap: DiskTierSnapshot) -> bool:
        if self._last_t is not None and now - self._last_t < self._interval:
            return False
        if not snap.moved(self._last):
            self._last_t = now
            return False
        self._log.info("%s", census_line(snap))
        self._last_t = now
        self._last = DiskTierSnapshot(**{f.name: getattr(snap, f.name) for f in fields(snap)})
        return True


class DiskTierPrometheus:
    """The Prometheus side: build once per process, then ``update(snapshot)`` on each stats tick.

    ``registry`` None uses prometheus_client's default registry. ``labels`` are constant label values (for example the engine
    index), applied to every series.
    """

    def __init__(self, registry: Any = None, labels: dict[str, str] | None = None) -> None:
        import prometheus_client as pc

        kw = {"registry": registry} if registry is not None else {}
        self._labels = dict(labels or {})
        names = list(self._labels)
        self._prev: DiskTierSnapshot | None = None

        def gauge(name: str, doc: str, extra: tuple[str, ...] = ()) -> Any:
            return pc.Gauge(name, doc, [*names, *extra], **kw)

        def counter(name: str, doc: str, extra: tuple[str, ...] = ()) -> Any:
            # prometheus_client appends _total itself; the names here carry it already
            return pc.Counter(name.removesuffix("_total"), doc, [*names, *extra], **kw)

        self.used = gauge(MetricName.USED_BYTES, "Bytes the NVMe KV tier holds")
        self.units = gauge(MetricName.UNITS, "Restore units on the NVMe KV tier")
        self.budget = gauge(MetricName.WRITE_BUDGET_REMAINING, "Write budget left today, bytes")
        self.spill_rate = gauge(MetricName.SPILL_RATE, "Current spill write rate, bytes per second")
        self.queue = gauge(MetricName.SPILL_QUEUE_DEPTH, "Units waiting to spill")
        self.step = gauge(MetricName.WRITE_LATENCY_STEP, "1 while the limiter sees a write-latency step (an SLC cache cliff)")
        self.info = gauge(MetricName.INFO, "NVMe KV tier configuration", INFO_LABELS)
        self.written = counter(MetricName.BYTES_WRITTEN, "Bytes written to the NVMe KV tier")
        self.read = counter(MetricName.BYTES_READ, "Bytes read from the NVMe KV tier")
        self.spills = counter(MetricName.SPILLS, "Spills to the NVMe KV tier by outcome", ("outcome",))
        self.fills = counter(MetricName.FILLS, "Fills from the NVMe KV tier by outcome", ("outcome",))
        self.restored = counter(MetricName.RESTORED_TOKENS, "Tokens restored from the NVMe KV tier")
        self.kept = counter(MetricName.KEPT_IN_RAM, "Units kept in RAM because the spill queue was full")
        self.fill_q = gauge(MetricName.FILL_SECONDS, "Seconds to fill one unit from the NVMe KV tier, p50 and p95", ("quantile",))

    def _l(self, m: Any) -> Any:
        return m.labels(**self._labels) if self._labels else m

    def set_info(self, *, dir: str, ns: str, capacity_bytes: int, mode: str, write_budget_gib_per_day: float) -> None:
        vals = {"dir": dir, "ns": ns[:16], "capacity_bytes": str(capacity_bytes), "mode": mode,
                "write_budget_gib_per_day": f"{write_budget_gib_per_day:g}"}
        self.info.labels(**self._labels, **vals).set(1)

    def update(self, s: DiskTierSnapshot) -> None:
        d = s.delta(self._prev)
        self._l(self.used).set(s.used_bytes)
        self._l(self.units).set(s.units)
        self._l(self.budget).set(s.budget_left_bytes)
        self._l(self.spill_rate).set(s.spill_rate_bps)
        self._l(self.queue).set(s.spill_queue_depth)
        self._l(self.step).set(1 if s.write_step else 0)
        self._l(self.written).inc(d["bytes_written"])
        self._l(self.read).inc(d["bytes_read"])
        self._l(self.restored).inc(d["restored_tokens"])
        self._l(self.kept).inc(d["kept_in_ram"])
        for o in SPILL_OUTCOMES:
            self.spills.labels(**self._labels, outcome=o).inc(d[f"spills_{o}"])
        for o in FILL_OUTCOMES:
            self.fills.labels(**self._labels, outcome=o).inc(d[f"fills_{o}"])
        for q, ms in zip(FILL_QUANTILES, (s.fill_ms_p50, s.fill_ms_p95)):
            self.fill_q.labels(**self._labels, quantile=q).set(ms / 1e3)
        self._prev = DiskTierSnapshot(**{f.name: getattr(s, f.name) for f in fields(s)})
