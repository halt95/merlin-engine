# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Host-tier loss diagnostics (24-agent swarm test).

Read-only: nothing here changes a plan, a copy or a loss. Two kinds of
evidence, each as cumulative counters (``TierRuntime.unit_counters``, names
``short_*`` and ``lossdiag_*``) plus rate-limited log lines:

* A short eviction plan (``UnitTable.plan`` that cannot meet its need, probes
  excluded): the rows needed and found, and why candidates gave nothing:
  ``leased`` (an exclusive row not free now: referenced ``ref``, out of the
  free queue ``offq``, a protected restore row ``prot``), ``lane`` (a lane
  that may not displace published content met a non running-twin class),
  ``protected`` (the admission filter kept a protected unit), ``rule_a``
  (lone mode skipped a published unit), ``zero_gain`` (only shared rows left,
  no releasable co-owner set). The plan's dominant reason (most rows) counts
  ``short_why_<reason>``; ``none`` when no candidate was blocked (the
  candidates ran out). The log line adds the host row census and the leased
  rows of every candidate by role (``res``: a write-back reservation).
* A non-capacity unit loss (``missed_copy`` / ``stall`` / ``escape``): the
  state of every member at the loss (host row, GPU block in the free queue
  dirty or clean, referenced, demoting, gone; write-back backlog, hold,
  hold-ahead, reservation, issued), the unit's start / abandon / last
  progress, and whether a room plan for it was short. The log line adds each
  free-queue member's position from the head (the next reclaim is 0).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.merlin.kv_host_tier_units import EvictionPlan, RestoreUnit, UnitTable

logger = init_logger(__name__)

# Short-plan reasons, in the order the log line prints them.
SHORT_REASONS = ("leased", "lane", "protected", "rule_a", "zero_gain")
# Member states at a loss (one per member).
MEMBER_STATES = (
    "host", "dup", "fq_dirty", "fq_clean", "ref", "demoting", "pinned", "gone",
)
# Write-back flags of a GPU member (any number per member).
WB_FLAGS = ("backlog", "held", "ahead", "res", "issued")
# Positions of free-queue members walked at most this far (log lines only).
QUEUE_WALK_MAX = 1 << 20
# The walk's start verdicts (``WriteBack._start_verdict``; "start" = none,
# "unmet" = the walk never judged the unit), counted per non-capacity loss.
VERDICTS = (
    "start", "unmet", "assembly", "credits", "held_capped", "gpu_tight",
    "stalled", "not_ready", "never_fit",
)
# A room plan for a unit counts as "short before the loss" this many steps back.
SHORT_RECENT_STEPS = 64


@dataclass
class ShortPlanCounters:
    """Cumulative short-plan evidence (``UnitTable.plan``, counted plans)."""

    short_plans_seen: int = 0
    short_need_rows: int = 0
    short_found_rows: int = 0  # idle + freed, summed over short plans
    short_missing_rows: int = 0
    short_no_displace: int = 0  # plans of a lane that may not displace
    short_lone_mode: int = 0
    short_for_units: int = 0  # plans for a unit's room (``for_units``)
    short_leased_units: int = 0  # visited + bulk-settled leased candidates
    short_leased_rows: int = 0  # visited leased candidates' take rows
    short_leased_ref: int = 0  # of those rows: referenced
    short_leased_offq: int = 0  # ref 0, out of the free queue
    short_leased_prot: int = 0  # protected restore rows
    short_lane_units: int = 0
    short_lane_rows: int = 0
    short_protected_units: int = 0
    short_protected_rows: int = 0
    short_rule_a_units: int = 0
    short_rule_a_rows: int = 0
    short_zero_gain_units: int = 0
    short_why_leased: int = 0
    short_why_lane: int = 0
    short_why_protected: int = 0
    short_why_rule_a: int = 0
    short_why_zero_gain: int = 0
    short_why_none: int = 0
    short_log_lines: int = 0
    short_log_suppressed: int = 0


@dataclass
class LossDiagCounters:
    """Cumulative member states at non-capacity unit losses."""

    lossdiag_units: int = 0
    lossdiag_members: int = 0
    lossdiag_m_host: int = 0
    lossdiag_m_dup: int = 0
    lossdiag_m_fq_dirty: int = 0
    lossdiag_m_fq_clean: int = 0
    lossdiag_m_ref: int = 0
    lossdiag_m_demoting: int = 0
    lossdiag_m_pinned: int = 0
    lossdiag_m_gone: int = 0
    lossdiag_wb_backlog: int = 0
    lossdiag_wb_held: int = 0
    lossdiag_wb_ahead: int = 0
    lossdiag_wb_res: int = 0
    lossdiag_wb_issued: int = 0
    lossdiag_u_started: int = 0  # the write-back had started the unit
    lossdiag_u_abandoned: int = 0
    lossdiag_u_short_room: int = 0  # a room plan for it was short recently
    lossdiag_u_no_copy: int = 0  # no member on the host, none issued
    lossdiag_u_skip_stamped: int = 0
    # The walk's last start verdict for the lost unit (``VERDICTS``).
    lossdiag_v_start: int = 0
    lossdiag_v_unmet: int = 0
    lossdiag_v_assembly: int = 0
    lossdiag_v_credits: int = 0
    lossdiag_v_held_capped: int = 0
    lossdiag_v_gpu_tight: int = 0
    lossdiag_v_stalled: int = 0
    lossdiag_v_not_ready: int = 0
    lossdiag_v_never_fit: int = 0
    lossdiag_log_lines: int = 0
    lossdiag_log_suppressed: int = 0


class _Limiter:
    """The first ``first`` lines, then at most one per ``every`` seconds."""

    __slots__ = ("first", "every", "n", "last", "dropped")

    def __init__(self, first: int, every: float) -> None:
        self.first, self.every = first, every
        self.n, self.last, self.dropped = 0, 0.0, 0

    def allow(self) -> bool:
        now = time.monotonic()
        if self.n < self.first or now - self.last >= self.every:
            self.n += 1
            self.last = now
            return True
        self.dropped += 1
        return False


class LossDiag:
    """Owned by one ``UnitTable`` (``table.diag``); the write-back walker
    registers itself as ``table.wb_diag`` (read with ``getattr`` only)."""

    def __init__(self, table: "UnitTable") -> None:
        self.table = table
        self.short = ShortPlanCounters()
        self.loss = LossDiagCounters()
        self._short_log = _Limiter(40, 10.0)
        self._loss_log = _Limiter(120, 2.0)
        # uid -> step of the last short room plan made for it (bounded).
        self.short_for: OrderedDict[int, int] = OrderedDict()
        # The key whose loss is being booked (``_on_key_lost``) and the GPU
        # block id last unhashed by a reclaim, with the step.
        self.lost_key: Any = None
        self.last_reclaim: tuple[int, int] | None = None
        self._failed = False

    # -- short plans --------------------------------------------------------

    def on_short_plan(
        self, plan: "EvictionPlan", why: dict[str, list[int]],
        leased_units: int, cands: list, lone: bool,
    ) -> None:
        try:
            self._on_short_plan(plan, why, leased_units, cands, lone)
        except Exception:  # diag never breaks serving
            self._fail("short plan")

    def _on_short_plan(self, plan, why, leased_units, cands, lone) -> None:
        s = self.short
        found = plan.idle + len(plan.rows)
        s.short_plans_seen += 1
        s.short_need_rows += plan.need_rows
        s.short_found_rows += found
        s.short_missing_rows += max(0, plan.need_rows - found)
        s.short_no_displace += not plan.displace_published
        s.short_lone_mode += bool(lone)
        if plan.for_units:
            s.short_for_units += 1
            for uid in plan.for_units:
                self.short_for[uid] = plan.step
                self.short_for.move_to_end(uid)
            while len(self.short_for) > 65536:
                self.short_for.popitem(last=False)
        s.short_leased_units += leased_units
        lz = why.get("leased", [0, 0, 0, 0, 0])
        s.short_leased_rows += lz[1]
        s.short_leased_ref += lz[2]
        s.short_leased_offq += lz[3]
        s.short_leased_prot += lz[4]
        for r in ("lane", "protected", "rule_a"):
            got = why.get(r)
            if got:
                setattr(s, f"short_{r}_units", getattr(s, f"short_{r}_units") + got[0])
                setattr(s, f"short_{r}_rows", getattr(s, f"short_{r}_rows") + got[1])
        zg = why.get("zero_gain")
        if zg:
            s.short_zero_gain_units += zg[0]
        dom, best = "none", 0
        for r in SHORT_REASONS:
            got = why.get(r)
            if not got:
                continue
            w = got[1] if r != "zero_gain" else got[0]
            if r == "leased":
                w = max(w, leased_units)
            if w > best:
                dom, best = r, w
        if dom == "none" and leased_units:
            dom = "leased"
        name = f"short_why_{dom}"
        setattr(s, name, getattr(s, name) + 1)
        if not self._short_log.allow():
            s.short_log_suppressed += 1
            return
        s.short_log_lines += 1
        dropped, self._short_log.dropped = self._short_log.dropped, 0
        logger.info(
            "KV tier lossdiag: short plan step=%d need=%d idle=%d freed=%d "
            "missing=%d displace=%d lone=%d for=%s cands=%d victims=%d "
            "classes{%s} why{%s bulk_leased_units=%d dominant=%s} "
            "leased_all{%s} host{%s} suppressed=%d",
            plan.step, plan.need_rows, plan.idle, len(plan.rows),
            max(0, plan.need_rows - found), int(plan.displace_published),
            int(bool(lone)), list(plan.for_units)[:8], len(cands),
            len(plan.victims),
            " ".join(f"{k}={v}" for k, v in plan.classes.items()),
            " ".join(
                f"{r}={'/'.join(str(x) for x in why[r])}"
                for r in SHORT_REASONS if r in why
            ),
            leased_units, dom, self._leased_all(cands), self._host_census(),
            dropped,
        )

    def _res_rows(self) -> set[int]:
        wb = getattr(self.table, "wb_diag", None)
        out: set[int] = set()
        for rows, _todo in (getattr(wb, "_res", None) or {}).values():
            out.update(b.block_id for b in rows)
        return out

    def _leased_all(self, cands) -> str:
        """Every candidate with an exclusive row not free now, its
        exclusive rows by state (log lines only)."""
        t = self.table
        res = self._res_rows()
        prot = t._protected_rows
        units = rows = n_res = n_ref = n_offq = n_prot = 0
        for c in cands:
            excl = c.exclusive
            if not excl or all(t._row_free_now(b) for b in excl):
                continue
            units += 1
            for b in excl:
                rows += 1
                if b.block_id in res:
                    n_res += 1
                elif b.ref_cnt > 0:
                    n_ref += 1
                elif b.prev_free_block is None:
                    n_offq += 1
                elif b.block_id in prot:
                    n_prot += 1
        return (
            f"units={units} rows={rows} res={n_res} ref={n_ref} "
            f"offq={n_offq} prot={n_prot}"
        )

    def _host_census(self) -> str:
        """Host rows by state: idle (no key) or keyed, free-queued,
        referenced (``res``: reserved by the write-back), out of the queue at
        ref 0, protected (log lines only; one pass over the pool)."""
        t = self.table
        res = self._res_rows()
        prot = t._protected_rows
        n = q_idle = q_keyed = ref = n_res = offq = n_prot = 0
        for b in t.host_pool.blocks:
            if b.is_null:
                continue
            n += 1
            bid = b.block_id
            if bid in prot:
                n_prot += 1
            if b.ref_cnt > 0:
                ref += 1
                n_res += bid in res
            elif b.prev_free_block is None:
                offq += 1
            elif b.block_hash is None:
                q_idle += 1
            else:
                q_keyed += 1
        return (
            f"rows={n} q_unkeyed={q_idle} q_keyed={q_keyed} ref={ref} "
            f"res={n_res} offq={offq} prot={n_prot} "
            f"held_units={len(t._held)} abandoned={len(t._abandoned)}"
        )

    # -- losses -------------------------------------------------------------

    def on_loss(self, unit: "RestoreUnit", cause: str) -> None:
        try:
            self._on_loss(unit, cause)
        except Exception:
            self._fail("loss")

    def _wb_sets(self) -> dict[str, Any]:
        wb = getattr(self.table, "wb_diag", None)
        if wb is None:
            return {}
        return {
            "backlog": {b.block_id for b in getattr(wb, "backlog", ())},
            "held": getattr(wb, "_held_gpu", {}),
            "ahead": getattr(wb, "_ahead_held", {}),
            "res": getattr(wb, "_res_members", {}),
            "issued": getattr(wb, "_res_issued", {}),
        }

    def _on_loss(self, unit, cause) -> None:
        t = self.table
        L = self.loss
        L.lossdiag_units += 1
        tier = getattr(t.gpu_pool, "tier", None)
        wbs = self._wb_sets()
        states = dict.fromkeys(MEMBER_STATES, 0)
        flags = dict.fromkeys(WB_FLAGS, 0)
        fq: list[tuple[int, int]] = []  # (block id, member index)
        issued_any = False
        members = [k for k in t.ordered(unit) if k in unit.required]
        for i, key in enumerate(members):
            g = t._gpu_block(key)
            h = t._host_block(key)
            if g is None:
                st = "host" if h is not None else "gone"
            elif h is not None:
                st = "dup"
            else:
                bid = g.block_id
                for f in WB_FLAGS:
                    if bid in wbs.get(f, ()):
                        flags[f] += 1
                        issued_any |= f == "issued"
                if tier is not None and bid in getattr(tier, "_demoting", ()):
                    st = "demoting"
                    issued_any = True
                elif g.ref_cnt > 0:
                    st = "ref" if bid not in wbs.get("held", ()) else "pinned"
                elif g.prev_free_block is not None:
                    dirty = tier is not None and tier.is_dirty(g)
                    st = "fq_dirty" if dirty else "fq_clean"
                    fq.append((bid, i))
                else:
                    st = "pinned"
            states[st] += 1
        L.lossdiag_members += len(members)
        for st, v in states.items():
            name = f"lossdiag_m_{st}"
            setattr(L, name, getattr(L, name) + v)
        for f, v in flags.items():
            name = f"lossdiag_wb_{f}"
            setattr(L, name, getattr(L, name) + v)
        wb = getattr(t, "wb_diag", None)
        started = wb is not None and unit.uid in getattr(wb, "_started", ())
        progress = (
            getattr(wb, "_unit_progress", {}).get(unit.uid) if wb is not None else None
        )
        abandoned = unit.uid in t._abandoned
        short_at = self.short_for.get(unit.uid)
        short_recent = short_at is not None and t.step - short_at <= SHORT_RECENT_STEPS
        skip = t._skip_cause.get(unit.uid)
        verdict = (getattr(wb, "diag_verdicts", None) or {}).get(unit.uid)
        vname = verdict[0] if verdict is not None else "unmet"
        if vname in VERDICTS:
            name = f"lossdiag_v_{vname}"
            setattr(L, name, getattr(L, name) + 1)
        L.lossdiag_u_started += started
        L.lossdiag_u_abandoned += abandoned
        L.lossdiag_u_short_room += short_recent
        L.lossdiag_u_skip_stamped += skip is not None
        if not states["host"] and not states["dup"] and not issued_any:
            L.lossdiag_u_no_copy += 1
        if not self._loss_log.allow():
            L.lossdiag_log_suppressed += 1
            return
        L.lossdiag_log_lines += 1
        dropped, self._loss_log.dropped = self._loss_log.dropped, 0
        pos = self._queue_positions({b for b, _ in fq})
        far = 1 << 30
        fq.sort(key=lambda x: pos.get(x[0], far))
        fq_txt = " ".join(f"m{i}@{pos.get(b, '?')}" for b, i in fq[:12])
        lk = self.lost_key
        lk_idx = members.index(lk) if lk in members else -1
        last_use = t._last_use.get(unit.uid)
        logger.info(
            "KV tier lossdiag: lost uid=%d cause=%s step=%d age=%s tokens=%d "
            "members=%d lost_member=%d reclaim=%s unit{started=%d abandoned=%d "
            "progress=%s short_room_at=%s skip=%s published=%d held_rows=%d "
            "verdict=%s} "
            "states{%s} wb{%s} fq{n=%d %s} gpu_free=%d suppressed=%d",
            unit.uid, cause, t.step,
            (t.step - last_use) if last_use is not None else "?",
            unit.boundary, len(members), lk_idx, self.last_reclaim,
            int(started), int(abandoned), progress, short_at, skip,
            int(unit.uid in t._published), len(t._held.get(unit.uid, ())),
            verdict,
            " ".join(f"{k}={v}" for k, v in states.items() if v),
            " ".join(f"{k}={v}" for k, v in flags.items() if v),
            len(fq), fq_txt, t.gpu_pool.get_num_free_blocks(), dropped,
        )

    def _queue_positions(self, ids: set[int]) -> dict[int, int]:
        """Free-queue position from the head (next reclaim = 0) of ``ids``."""
        out: dict[int, int] = {}
        if not ids:
            return out
        q = self.table.gpu_pool.free_block_queue
        cur = q.fake_free_list_head.next_free_block
        tail = q.fake_free_list_tail
        i = 0
        while cur is not None and cur is not tail and i < QUEUE_WALK_MAX:
            if cur.block_id in ids:
                out[cur.block_id] = i
                if len(out) == len(ids):
                    break
            cur = cur.next_free_block
            i += 1
        return out

    def _fail(self, what: str) -> None:
        if not self._failed:
            self._failed = True
            logger.warning(
                "KV tier lossdiag: %s diag failed (once)", what, exc_info=True
            )
