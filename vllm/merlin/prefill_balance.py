# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Cohort prefill balancing. ``VLLM_MERLIN_PREFILL_BALANCE``, strict 0/1,
default on.

When the per-step prefill chunk ``Q`` is wider than twice
``--long-prefill-token-threshold`` (for example ``Q = 4096`` with threshold
``512``) and multiple prompts are prefilling with no active decoders, a prompt
that enters the scheduler first under async scheduling receives full ``Q``
chunks while its peer is still arriving. Once the peer joins, the threshold
caps every prompt equally to ``lpt`` tokens per step: two prompts consume only
``2 * lpt`` of the ``Q`` budget, leaving ``Q - 2 * lpt`` unused and locking in
the leader's head start. The leader then enters decode early while the lagging
peer drains its remaining prefill across many eager mixed steps, slowing the
decoding stream for the entire tail.

With this switch on (active inside ``PrefillRuns`` whenever no session is
decoding, ``lpt > 0``, ``Q >= MIN_SLICES * lpt``, chunked prefill is enabled,
and adaptive ``lpt`` is off):

* Running prefills are partitioned into prompt-length cohorts (a new cohort
  starts when a prompt exceeds the current cohort's shortest length by more
  than ``max(Q, anchor // 4)``), and shorter cohorts are served first so short
  prompts are never held behind much longer ones.
* When seats are open and waiting prefills are ready, up to
  ``min(ready_waiting, Q // lpt - 1) * lpt`` tokens are reserved so newly
  arriving peers (such as streams 9-10 in a 10-seat burst) are admitted
  immediately and join the balancing loop on the next step.
* Within each cohort, the step's ``Q`` budget is water-filled in ``lpt``
  quanta toward the largest remaining prefill count while respecting each
  request's Mamba block boundary cap. A lagging peer catches up at up to full
  ``Q`` per step, equalized peers split the full ``Q`` budget (``2048 + 2048``
  for two 32K prompts, ``8 * 512`` for eight 4K prompts), and peers finish
  prefill together so they enter graphed decode without mixed-step overlap.
* Single-stream prefills (fewer than two running prefills) and steps that
  already carry decoders are untouched.
* Steps whose running prefills fill ``Q`` in an ``lpt`` lockstep that serves
  every one of them, with no ready waiter on an open seat (an 8-prompt 4K burst at ``8 * 512``, equal lengths or not, its
  final tail slices included) are untouched: nothing is idle to redistribute, so the schedule is the
  switch-off one exactly.
* Rows whose chunk holds fewer than ``MIN_SLICES`` threshold slices (the
  1,024- and 2,048-token chunk rows at ``lpt = 512``: Flash-Next, Swift and the
  Qwen4 sm80/sm89 rows) are untouched: only the 4,096-chunk Qwen4 DFlash2
  rows were measured with the balance.

Only WHEN a prefill chunk is scheduled changes, never what tokens are fed or
sampled. Runtime-only scheduler policy (AOT: no, CAPTURE: no).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.merlin.prefill_runs import RunsConfig, RunsStep
    from vllm.v1.core.sched.scheduler import Scheduler

logger = init_logger(__name__)

KNOB = "VLLM_MERLIN_PREFILL_BALANCE"
MIN_SLICES_KNOB = "MERLIN_PREFILL_BALANCE_MIN_SLICES"
# Default minimum long-prefill-threshold slices per chunk (4096 / 512 = 8 on
# the Qwen4 DFlash2 rows). Override via MERLIN_PREFILL_BALANCE_MIN_SLICES (>= 2)
# to opt in on narrower chunks such as 2048 / 512 = 4.
MIN_SLICES = 8


def enabled_from_env() -> bool:
    """``VLLM_MERLIN_PREFILL_BALANCE`` (strict 0/1, default on; registered in
    vllm/merlin/envs.py)."""
    import vllm.envs as envs

    return bool(envs.VLLM_MERLIN_PREFILL_BALANCE)


def min_slices_from_env() -> int:
    """``MERLIN_PREFILL_BALANCE_MIN_SLICES`` (integer >= 2, default 8;
    registered in vllm/merlin/envs.py)."""
    import vllm.envs as envs

    return int(envs.MERLIN_PREFILL_BALANCE_MIN_SLICES)


def eligible(
    sched: Scheduler, cfg: RunsConfig, min_slices: int | None = None
) -> bool:
    """Whether the scheduler's geometry lets the balance act at all."""
    lpt = getattr(sched.scheduler_config, "long_prefill_token_threshold", 0) or 0
    slices = min_slices_from_env() if min_slices is None else min_slices
    if slices < 2:
        raise ValueError(
            f"{MIN_SLICES_KNOB} must be an integer >= 2, got {slices!r}"
        )
    return bool(
        sched.scheduler_config.enable_chunked_prefill
        and not getattr(sched, "adaptive_long_prefill_threshold", False)
        and lpt > 0
        and cfg.chunk >= slices * lpt
    )


@dataclass(frozen=True)
class _Item:
    rid: str
    rem: int
    total: int
    cap_limit: int


def _partition_cohorts(items: list[_Item], peer_gap: int) -> list[list[_Item]]:
    """Group running prefills by prompt length, shortest cohort first, while
    preserving ``running`` order inside each cohort."""
    by_len = sorted(range(len(items)), key=lambda i: items[i].total)
    cohorts: list[list[_Item]] = []
    anchor = -1
    group: list[int] = []
    for idx in by_len:
        total = items[idx].total
        if not group:
            anchor = total
            group = [idx]
        elif total <= anchor + max(peer_gap, anchor // 4):
            group.append(idx)
        else:
            cohorts.append([items[i] for i in sorted(group)])
            anchor = total
            group = [idx]
    if group:
        cohorts.append([items[i] for i in sorted(group)])
    return cohorts


def _waterfill_cohort(
    items: list[_Item],
    budget: int,
    quantum: int,
) -> dict[str, int]:
    """Allocate up to ``budget`` tokens across one cohort to minimize
    ``max(rem - alloc)``, keeping every non-finishing, non-boundary slice a
    multiple of ``quantum``."""
    alloc: dict[str, int] = {it.rid: 0 for it in items}
    rem_budget = budget

    while rem_budget > 0:
        # If a lagging peer hit its per-step boundary cap (e.g. a Mamba block
        # boundary) with tokens still left, do not advance leaders below its
        # post-step remaining count or the gap would widen.
        clamp_floor = 0
        for it in items:
            a = alloc[it.rid]
            if a == it.cap_limit and a < it.rem:
                post = it.rem - a
                if post > clamp_floor:
                    clamp_floor = post

        best_it: _Item | None = None
        best_post = -1
        best_inc = 0
        for it in items:
            a = alloc[it.rid]
            room = it.cap_limit - a
            if room <= 0:
                continue
            post = it.rem - a
            if post <= clamp_floor:
                continue
            inc = room if room <= quantum else quantum
            if inc > rem_budget:
                continue
            if post > best_post:
                best_post = post
                best_it = it
                best_inc = inc

        if best_it is None:
            break
        alloc[best_it.rid] += best_inc
        rem_budget -= best_inc

    return alloc


def plan_step(
    items: list[_Item],
    budget: int,
    quantum: int,
    peer_gap: int,
) -> dict[str, int]:
    """Compute per-request prefill caps for one decoder-free step."""
    caps: dict[str, int] = {it.rid: 0 for it in items}
    rem_budget = budget
    for cohort in _partition_cohorts(items, peer_gap):
        if rem_budget <= 0:
            break
        c_alloc = _waterfill_cohort(cohort, rem_budget, quantum)
        used = 0
        for rid, amt in c_alloc.items():
            caps[rid] = amt
            used += amt
        rem_budget -= used
    return caps


@dataclass
class BalanceStats:
    """Cumulative counters (one log line per 1000 steps when they move)."""

    steps: int = 0
    deferred: int = 0
    _logged: tuple[int, ...] = ()
    _next_log_step: int = 0


@dataclass
class PrefillBalance:
    stats: BalanceStats = field(default_factory=BalanceStats)

    def apply(self, sched: Scheduler, cfg: RunsConfig, step: RunsStep) -> None:
        """Populate ``step.balance_caps`` on a decoder-free step when cohort
        equalization applies.

        The balance only hands out chunk budget the threshold-capped schedule
        would leave idle, peers it would leave out, or seats to ready waiters.
        With exactly ``Q // lpt`` running prefills the lockstep fills the chunk
        and serves every peer (eight 4K prompts at 8 x 512); if no ready
        waiter has an open seat there is nothing to balance, and the step
        returns untouched, so the schedule is the switch-off one exactly
        (unequal prompt lengths included)."""
        # Geometry was checked once in state(); lpt is fixed after init.
        lpt = sched.scheduler_config.long_prefill_token_threshold
        chunk = cfg.chunk

        running_prefills = []
        lpt_fill = 0
        for req in sched.running:
            if not req.is_prefill_chunk:
                continue
            if sched.current_step < req.next_decode_eligible_step:
                continue
            rem = min(
                req.num_tokens - req.num_computed_tokens,
                sched.max_model_len
                - req.num_computed_tokens
                - sched.num_sampled_tokens_per_step,
            )
            if rem > 0:
                running_prefills.append((req, rem))
                lpt_fill += rem if rem < lpt else lpt
        if len(running_prefills) < 2:
            return
        # The threshold-capped schedule runs the prefills in lockstep at lpt
        # each. With Q // lpt of them (8 x 512 = 4096) it spends the whole
        # chunk and every peer gets its slice (tail slices of the last chunk
        # included), so it is kept as is. More peers than fit (a 10-prompt
        # burst) would leave some out each step, which the balance evens out.
        lockstep_full = (
            len(running_prefills) * lpt >= chunk and lpt_fill <= chunk
        )

        avail_seats = max(
            0,
            sched.max_num_active_reqs
            - len(sched.running)
            - sched.num_waiting_for_streaming_input,
        )
        if lockstep_full and (
            avail_seats == 0 or not (sched.waiting or sched.kv_holding_waiting)
        ):
            # Nothing to balance: the lockstep fills the chunk and nobody can
            # be admitted. Leave the step exactly as the switch-off schedule.
            return
        if any(req.has_encoder_inputs for req, _ in running_prefills):
            return

        from vllm.v1.request import RequestStatus

        ready_waiting = 0
        if avail_seats > 0:
            landed = sched.finished_recving_kv_req_ids
            for queue in (sched.kv_holding_waiting, sched.waiting):
                for req in queue:
                    if ready_waiting >= avail_seats:
                        break
                    if (
                        req.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
                        or (
                            req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                            and req.request_id in landed
                        )
                    ) and not (0 < req.num_computed_tokens >= req.num_tokens - 1):
                        ready_waiting += 1
        if lockstep_full and not ready_waiting:
            return

        need_mamba = getattr(sched, "need_mamba_block_aligned_split", False)
        items: list[_Item] = []
        for req, rem in running_prefills:
            limit = min(rem, chunk)
            if need_mamba:
                limit = sched._mamba_block_aligned_split(req, limit)
            if limit > 0:
                items.append(
                    _Item(
                        rid=req.request_id,
                        rem=rem,
                        total=req.num_tokens,
                        cap_limit=limit,
                    )
                )
        if len(items) < 2:
            return

        max_wait_slots = max(0, cfg.chunk // lpt - 1)
        reserve_wait = min(ready_waiting, max_wait_slots) * lpt
        running_budget = cfg.chunk - reserve_wait

        caps = plan_step(items, running_budget, lpt, cfg.chunk)
        if not any(caps.values()):
            return

        step.active = True
        step.balance_caps = caps
        step.balance_admit_cap = lpt

    def end_step(self, sched: Scheduler, step: RunsStep) -> None:
        if step.balance_caps is None:
            return
        self.stats.steps += 1
        self.stats.deferred += sum(1 for c in step.balance_caps.values() if c == 0)
        self._maybe_log(sched)

    def _maybe_log(self, sched: Scheduler) -> None:
        s = self.stats
        now = (s.steps, s.deferred)
        if now != s._logged and sched.current_step >= s._next_log_step:
            logger.info(
                "Prefill balance: %d balanced steps (%d leader deferrals)",
                *now,
            )
            s._logged = now
            s._next_log_step = sched.current_step + 1000


def state(sched: Scheduler, cfg: RunsConfig) -> PrefillBalance | None:
    """Return the per-scheduler balancer, or None when the switch is off.
    Raises ValueError on an invalid env value."""
    if not enabled_from_env():
        return None
    min_slices = min_slices_from_env()
    if not eligible(sched, cfg, min_slices=min_slices):
        return None
    logger.info(
        "Prefill balance: switch on; chunk %d, quantum %d, min_slices %d "
        "(cohort peer equalization active when no session is decoding)",
        cfg.chunk,
        sched.scheduler_config.long_prefill_token_threshold,
        min_slices,
    )
    return PrefillBalance()
