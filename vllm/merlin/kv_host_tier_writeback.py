# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Host-RAM KV tier, write-back engine and admission gate.

GPU and host are two levels of one cache. The GPU side's block state is the
allocator's (``BlockPool.tier``, vllm/v1/core/kv_tier_state.py): ``DIRTY``
(hashed, stored by the tier, some key not on the host), ``CLEAN`` (host-backed
or not worth keeping) or ``DEMOTING`` (a copy is in flight; the source is
touched, so it is not in the free queue). The state is derived on every query
(host backing is revalidated against the host directory), so a host unkey or
reset needs no reverse transition here. This module decides and issues copies:

* Walker (``WriteBack.select``). Once per scheduler step it reads the next
  reclaims in the allocator's own pop order (``iter_pool_reclaims``:
  junction priority and ``EvictGroups`` expansion included) over a window of
  the running headroom plus the admission gate's ``demand_hint``. The first
  dirty member of a restore unit schedules the
  whole unit (``UnitTable.gpu_members``, endpoints last); members it cannot
  issue this step wait in a backlog. For an idle waiting head, ready reserved
  copies that return usable GPU blocks get one finite detour per wait record;
  otherwise exact waiting-draw victims precede the backlog. Other work follows
  it. Only ready
  content is copied (``BlockTierState.is_ready``: every rank retired its
  writer and no commit was masked). Copies are bounded by DMA credits (``P``)
  and by the running requests' allocation headroom: a copy pin never takes a
  free block a running request needs this step. With the host pool full and
  nothing evictable a dirty victim is left to be reclaimed (counted
  ``demote_dropped_host_full``): a host copy is optional, storage safety is
  not.
  A victim that is not ready yet does not use up the window: the walk reaches
  past it (up to ``P`` more victims), so a ready victim behind an unready head
  is still saved this step.
* Host eviction. A copy takes the host pool's next rows in its
  own pop order, which is LRU by last use (whole host units go together:
  ``EvictGroups``). Nothing is refused by recency or by a value rank. A unit
  with fewer than ``TINY_FA_PAGES`` full-attention pages is not copied
  (``demote_skipped_tiny``); a unit the host cannot hold now is not started
  (``demote_unit_too_large``). Host rows come from idle rows, else from
  ``UnitTable.plan``/``apply`` (exclusive rows only, no recency
  refusal). A unit-less copy never takes an idle row that is the only host
  copy of a free GPU block's content (un-keying it re-dirties that
  block, so the copy moves a dirty block instead of removing one); rows are
  judged as if the ones taken before them were gone, and a block that loses
  nothing (already dirty, or clean whatever the host holds) protects no row.
  The admission mirror applies the same decision.
* Transactions (``DemoteTxn``). One store event is one transaction with an
  id (the event index), the cache epoch at issue and the demotion tickets of
  its sources. It publishes only when every rank acked it (idempotent per
  rank) and its epoch is current; each host copy is registered only if its
  source still holds the content the copy read (``demote_still_valid``) and
  the keys snapshotted at issue (TierRuntime.keys_to_register). Published
  sources go to the FRONT of the GPU free queue (``end_demote``); anything
  else is released normally and stays dirty.
* Admission gate (``WriteBack.admit``, installed on KVCacheManager). WAITING /
  PREEMPTED allocations, plus running growth on Hy4's chunk-grid lane and
  lanes with ``gate_running`` enabled:
  the gate simulates the allocation's pops
  (the next reclaims after the blocks it adopts) and, if they hold protected
  content (dirty and ready), returns a demotion wait (no blocks, shortfall 0,
  so no pin is yielded) and feeds ``demand_hint``. A real shortfall that
  in-flight demotions will cover is a demotion wait too. The gate escapes
  after ``ESCAPE_STEPS`` counted waits without progress on the request's
  own deficit, with a batch-scaled total-wait backstop, or at once when the
  walker cannot progress. The idle breaker also releases waits after
  ``IDLE_BREAK_STEPS`` consecutive walker steps with nothing running,
  selected or in flight (``gate_idle_breaks``), preserving real shortfalls;
  a re-copy of content already landed once in the current waiting episode,
  under no new key, is not progress for it.
  Dirty reclaims from escapes are counted ``demote_missed_escape``.
  Hy4 running growth waits without preemption while preserving dependencies.
  Other layouts retain bounded admission waits and running-miss accounting.
  DMA leases survive either policy's escape; quiescence owns their release.

Accounts. There is no retention account: admitted restores are bounded by a
restores-in-flight cap in the planner, and the tier's minimum size is one
max-length restore unit (the math, ``kv_host_tier``).
Quarantine (``account_quarantine``): stale-epoch demotions still in flight
plus abandoned loads' destinations. ``H_run`` (``account_running``): the exact
block need of the running requests' next step, computed by the scheduler hook
after allocation and consumed by the next walk; ``select`` falls back to the R
estimate only when no hook ran (the walker driven directly).
DMA credits (``P``) are issued, not completed copies, in both directions: the
walker only issues demotions into credits that in-flight restores leave free.
Restores never wait on credits here, and their reservations (host hit pins,
GPU destinations) take none, so a restore larger than ``P`` is never
deadlocked by the cap. Pinned restore sources are reported as
``promote_pins``.
"""

import operator
import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import compress
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.merlin.kv_host_tier_lifecycle import TxnAcks, TxnState
from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_tier_state as _kts
from vllm.v1.core.kv_tier_state import BlockState, iter_pool_reclaims

if TYPE_CHECKING:
    from vllm.merlin.kv_host_tier_units import UnitTable
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.kv_tier_state import BlockTierState, DemoteTicket
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Gate tuning envs, documented under "KV RAM cache tuning knobs" in
# models/flash-next/docs/reference.md; refused with the tier off
# (kv_host_tier.post_init).
CREDITS_ENV = "MERLIN_KV_HOST_TIER__COPY_CREDITS"
ESCAPE_ENV = "MERLIN_KV_HOST_TIER__ESCAPE_STEPS"
DEFAULT_COPY_CREDITS = 32
DEFAULT_ESCAPE_STEPS = 8
# Idle walker steps (nothing running, selected or in flight) after
# which the admission gate stops holding waiters.
IDLE_BREAK_STEPS = 2
# A unit with fewer full-attention pages than this is not worth
# a host copy (a flush or a short probe); it is the next eviction instead.
# On NemoChonk only, pages are one rank's (``UnitTable.fa_pages``).
TINY_FA_PAGES = 2
# Units assembling at once (their landed rows are held until publish);
# a new unit waits while this many are in progress, so held halves never fill
# the host. MERLIN_KV_HOST_TIER__MAX_ASSEMBLING overrides it.
MAX_ASSEMBLING = 8
# Before any unit is recorded, the walker's hold cap (``_hold_cap``) is this
# fraction of the GPU pool: a third, as it was when MAX_ASSEMBLING + 1 was 3.
# It does not follow MAX_ASSEMBLING: at 8 units a ninth of a 3x262K pool is
# smaller than one 262K request, so its first preempt grace would be refused.
COLD_HOLD_CAP_DIVISOR = 3
ASSEMBLING_ENV = "MERLIN_KV_HOST_TIER__MAX_ASSEMBLING"
N_RESTORE_ENV = "MERLIN_KV_HOST_TIER__N_RESTORE"
DEFAULT_N_RESTORE = 2
# Per-direction DMA credits. The demotion direction (D) has its own row cap and
# an optional byte cap per rank; the restore direction (R) keeps
# ``COPY_CREDITS`` (``credits_cap``, read by the plans tick). One shared credit
# pool would throttle write-back to a fraction of the stream rate when acks
# take several steps.
CREDITS_D_ENV = "MERLIN_KV_HOST_TIER__COPY_CREDITS_D"
BYTES_D_ENV = "MERLIN_KV_HOST_TIER__COPY_BYTES_D_MIB"
# Optional total write-back source-reference cap (0 = off).
STORE_PINS_ENV = "MERLIN_KV_HOST_TIER__MAX_PENDING_STORE_BLOCKS"
# Keep a published successor's predecessor as its fallback restore point
# (``kv_host_tier_units``); 0/unset = off.
FALLBACK_ENV = "MERLIN_KV_HOST_TIER__FALLBACK_BOUNDARY"
# A block the walk meets that belongs to more than one restore unit is
# copied as a lone row (``WriteBack._met_members``); 0/unset = the owners'
# union is judged and started as one unit, as before.
SHARED_LONE_ENV = "MERLIN_KV_HOST_TIER__SHARED_ROW_LONE"
# Room-plan cap: at most this many host eviction plans per
# write-back walk; 0/unset = no cap.
ROOM_PLAN_CAP_ENV = "MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP"
# Room plan-ahead: a walk's first short
# room for a unit copy plans once for the credit look-ahead; 0/unset = off.
ROOM_PLAN_AHEAD_ENV = "MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD"
# Host eviction takes free-pool duplicates before host-only units
# (``kv_host_tier_units``); 1 or unset = on, 0 = the order without it.
DUP_FIRST_ENV = "MERLIN_KV_HOST_TIER__EVICT_DUPLICATES_FIRST"
# Host copies whose GPU pages are reused next are evicted last, and never for
# pages reused later (``kv_host_tier_units``); units in progress count a page
# they share once (``WriteBack._over_host``). 1 = on (acts only with
# DUP_FIRST_ENV on), 0/unset = off (the default).
NEAR_LAST_ENV = "MERLIN_KV_HOST_TIER__EVICT_NEAR_DUPLICATES_LAST"
# A waiting restore's copy starts on any step a restore slot is free, not
# only on a step with a free running seat (``kv_host_tier_plans``); 1 = on,
# 0/unset = off (the default).
START_ANY_STEP_ENV = "MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP"
# The restore copy budget per step is COPY_CREDITS rows per restore slot
# (N_RESTORE x COPY_CREDITS) instead of COPY_CREDITS shared by every
# restore in flight; 1/unset = on (the default), 0 = off.
CREDITS_PER_SLOT_ENV = "MERLIN_KV_HOST_TIER__RESTORE_CREDITS_PER_SLOT"
# A freed running seat waits (one hold, bounded) for the seat-queue head
# whose restore copy is in flight or waiting for a slot, instead of going
# to a later arrival; 1 = on (acts only with START_ANY_STEP_ENV on),
# 0/unset = off (the default).
SEAT_HOLD_ENV = "MERLIN_KV_HOST_TIER__RESTORE_SEAT_HOLD"
# The D default is 64 rows when neither COPY_CREDITS_D nor COPY_CREDITS is set
# (COPY_CREDITS stays the restore direction's 32); an explicit COPY_CREDITS
# is what D follows when COPY_CREDITS_D is unset, and COPY_CREDITS_D sets
# another.
DEFAULT_COPY_CREDITS_D = 64
# Inkling's 128 KiB rows scale the default D row cap so demotion keeps up with
# prefill churn while staying <= 128 MiB/step per rank (1024 rows at 128 KiB).
INKLING_COPY_BYTES_D_TARGET = 128 << 20
MAX_SCALED_COPY_CREDITS_D = 2048
# An admission whose draw would reclaim the
# GPU twin of a unit evicted early waits at most this many walks for the
# unit's re-copy, then draws anyway (a veto, ``dup_first_draw_vetoes``).
DUP_FIRST_DRAW_WAIT_WALKS = 2
GATE_ENVS = (
    CREDITS_ENV, ESCAPE_ENV, N_RESTORE_ENV, ASSEMBLING_ENV,
    CREDITS_D_ENV, BYTES_D_ENV, STORE_PINS_ENV, FALLBACK_ENV, SHARED_LONE_ENV,
    DUP_FIRST_ENV, NEAR_LAST_ENV, ROOM_PLAN_CAP_ENV, ROOM_PLAN_AHEAD_ENV,
    START_ANY_STEP_ENV, CREDITS_PER_SLOT_ENV, SEAT_HOLD_ENV,
    "MERLIN_KV_HOST_TIER__VERIFY_RESTORE",
)


def copy_credits() -> int:
    from vllm.merlin.envs import _e2_positive_int

    return _e2_positive_int(CREDITS_ENV, DEFAULT_COPY_CREDITS)


def copy_credits_d() -> int | None:
    """Demotion-direction row credits: ``COPY_CREDITS_D`` when set; None =
    follow ``credits_cap`` when only ``COPY_CREDITS`` is set explicitly;
    64 when neither is set."""
    from vllm.merlin.envs import _e2_positive_int

    if CREDITS_D_ENV in os.environ:
        return _e2_positive_int(CREDITS_D_ENV, DEFAULT_COPY_CREDITS_D)
    if CREDITS_ENV in os.environ:
        return None
    return DEFAULT_COPY_CREDITS_D


def default_copy_credits_d(
    kv_cache_config: "KVCacheConfig | None",
    row_bytes: int,
) -> int:
    """Per-lane default demotion row credits when neither COPY_CREDITS_D nor
    COPY_CREDITS was set explicitly.

    Non-Inkling lanes keep ``DEFAULT_COPY_CREDITS_D`` (64). Inkling's small
    rows (128 KiB) scale to ``<= INKLING_COPY_BYTES_D_TARGET`` (128 MiB/step),
    clamped to ``[DEFAULT_COPY_CREDITS_D, MAX_SCALED_COPY_CREDITS_D]``."""
    if kv_cache_config is None or row_bytes <= 0:
        return DEFAULT_COPY_CREDITS_D
    from vllm.merlin.inkling2_kv_groups import loop_cache_alignment

    if loop_cache_alignment(kv_cache_config, allow_eagle=True) is None:
        return DEFAULT_COPY_CREDITS_D
    return scaled_copy_credits_d(row_bytes)


def scaled_copy_credits_d(row_bytes: int) -> int:
    """Rows of ``row_bytes`` in ``INKLING_COPY_BYTES_D_TARGET``, within the limits above."""
    scaled = INKLING_COPY_BYTES_D_TARGET // row_bytes
    return max(DEFAULT_COPY_CREDITS_D, min(scaled, MAX_SCALED_COPY_CREDITS_D))


def _is_running_request(request: Any) -> bool:
    """Whether ``request`` is a RUNNING (not admitting) request. Only a
    ``gate_running`` lane keeps its running growth out of the waiting head's
    need; every other lane keeps the base behavior."""
    status = getattr(request, "status", None)
    return getattr(status, "name", None) == "RUNNING"


def copy_bytes_d() -> int:
    """Demotion-direction byte cap per rank (0 = rows only)."""
    from vllm.merlin.envs import _e2_nonneg_int

    return _e2_nonneg_int(BYTES_D_ENV, default=0) << 20


def fallback_boundary() -> bool:
    """Whether a published successor keeps its predecessor as its
    fallback restore point (exactly 0 or 1; unset = off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(FALLBACK_ENV, default=False))


def shared_row_lone() -> bool:
    """Whether a met block with more than one owning unit is copied as a
    lone row (exactly 0 or 1; unset = off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(SHARED_LONE_ENV, default=False))
def evict_duplicates_first() -> bool:
    """Whether host eviction takes free-pool duplicates before host-only
    units (exactly 0 or 1; unset = on)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(DUP_FIRST_ENV, default=True))


def evict_near_duplicates_last() -> bool:
    """Whether host eviction takes the copies whose GPU pages are reused next
    last, and none for pages reused later (exactly 0 or 1; unset = off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(NEAR_LAST_ENV, default=False))


def restore_start_any_step() -> bool:
    """Whether a waiting restore's copy may start on a step with no free
    running seat (exactly 0 or 1; unset = off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(START_ANY_STEP_ENV, default=False))


def restore_credits_per_slot() -> bool:
    """Whether the restore copy budget is COPY_CREDITS rows per restore slot
    (exactly 0 or 1; unset = on; 0: COPY_CREDITS for all restores)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(CREDITS_PER_SLOT_ENV, default=True))


def restore_seat_hold() -> bool:
    """Whether a freed running seat is held for the seat-queue head whose
    restore copy is in flight or waiting for a slot (exactly 0 or 1; unset =
    off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(SEAT_HOLD_ENV, default=False))


def room_plan_ahead() -> bool:
    """Whether a walk's first short ``room`` for a unit copy plans for the
    walk's credit look-ahead (exactly 0 or 1; unset = off)."""
    from vllm.merlin.envs import _e2_strict_switch

    return bool(_e2_strict_switch(ROOM_PLAN_AHEAD_ENV, default=False))


def _plain_free_queue(pool: "BlockPool") -> bool:
    """True when ``pool`` has no active eviction groups and no free-evictable
    junctions, so ``iter_pool_reclaims`` follows plain ``free_block_queue``
    order with zero collateral breaks."""
    groups = pool.evict_groups
    if groups._block_group:
        return False
    if groups.junctions and groups.junctions.free_evictable():
        return False
    return True


def _stage5_switch(name: str) -> bool:
    from vllm.merlin.stand_down import switch_on

    return switch_on(name)


def room_plan_cap() -> int:
    """Eviction plans one write-back walk may run (``room``), 0 = no cap."""
    from vllm.merlin.envs import _e2_nonneg_int

    return _e2_nonneg_int(ROOM_PLAN_CAP_ENV, default=0)


def max_pending_store_blocks() -> int:
    """Maximum distinct write-back source blocks, or zero for no cap."""
    from vllm.merlin.envs import _e2_nonneg_int

    return _e2_nonneg_int(STORE_PINS_ENV, default=0)


def escape_steps() -> int:
    from vllm.merlin.envs import _e2_positive_int

    return _e2_positive_int(ESCAPE_ENV, DEFAULT_ESCAPE_STEPS)


def n_restore() -> int:
    from vllm.merlin.envs import _e2_positive_int

    return _e2_positive_int(N_RESTORE_ENV, DEFAULT_N_RESTORE)


def max_assembling() -> int:
    from vllm.merlin.envs import _e2_positive_int

    return _e2_positive_int(ASSEMBLING_ENV, MAX_ASSEMBLING)


def derive_reserve(
    kv_cache_config: "KVCacheConfig",
    max_num_batched_tokens: int,
    cp_world_size: int = 1,
) -> tuple[int, int]:
    """``(R, alignment_groups)``: the running headroom bound. ``R`` is the
    step's token budget in blocks per group (plus the sliding window and the
    recurrent rotation pair), and ``alignment_groups`` the number of groups in
    which every running request can need one more block in one step (a block
    edge crossing, or an align-mode recurrent rotation); the walker adds one
    block per running request per such group, so independently aligned
    requests are not rounded down to one block."""
    from vllm.merlin.inkling2_kv_groups import loop_cache_alignment
    from vllm.v1.core.kv_cache_utils import is_mamba_group, resolve_dcp_kv_block_size
    from vllm.v1.core.single_type_kv_cache_manager import (
        SlidingWindowManager,
        sconv_tail_of,
    )

    # The token-budget sliding formula below is Inkling-only: every other lane
    # (Flash-Next, Hy4, 27B) keeps the base ``window + 1`` reserve.
    inkling = loop_cache_alignment(kv_cache_config, allow_eagle=True) is not None
    reserve = 0
    align_groups = 0
    for g in kv_cache_config.prefix_cacheable_groups:
        # vllm#61452: the group's policy is its manager config.
        params = g.manager_config.params
        block_size = resolve_dcp_kv_block_size(g, cp_world_size)
        if is_mamba_group(g):
            # Align-mode rotation: the running state block and its successor,
            # and a new state block per running request at a boundary.
            reserve += 2
            align_groups += 1
        elif isinstance(params, SlidingWindowManager.Params):
            # The tail lives on the manager Params.
            sconv_tail = sconv_tail_of(g.manager_config)
            if sconv_tail is not None:
                _, rollback, lookahead = sconv_tail
                retained = params.sliding_window - 1 + params.extra_retained_tokens
                reserve += cdiv(retained + rollback + lookahead, block_size) + 1
            elif not inkling:
                reserve += cdiv(params.sliding_window, block_size) + 1
            else:
                reserve += max(
                    cdiv(params.sliding_window, block_size) + 1,
                    cdiv(max_num_batched_tokens, block_size),
                )
            align_groups += 1
        else:
            reserve += cdiv(max_num_batched_tokens, block_size)
            align_groups += 1
    return reserve, align_groups


def _has_conv_group_without_sconv_tail(cfg: "KVCacheConfig") -> bool:
    """Whether an Inkling conv_state group lacks ``sconv_tail`` (0.35: a
    sliding-window manager policy without InklingSconvTailManager's tail)."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        SlidingWindowManager,
        sconv_tail_of,
    )

    for g in cfg.kv_cache_groups:
        if not any(".conv_state" in name for name in g.layer_names):
            continue
        if (
            isinstance(g.manager_config.params, SlidingWindowManager.Params)
            and sconv_tail_of(g.manager_config) is None
        ):
            return True
    return False


@dataclass
class WritebackCounters:
    """Cumulative write-back counters, on the tier log line."""

    demoted: int = 0
    demoted_units: int = 0  # mirrors UnitCounters.units_host_registered
    # ``room()`` calls (observational).
    room_calls: int = 0
    # Room-plan cap (``MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP``): eviction plans
    # ``room`` ran, and ``room`` refusals at the walk's plan cap (the copy
    # waits for the next walk).
    room_plans: int = 0
    room_plan_capped: int = 0
    # Room plan-ahead (``MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD``): look-ahead
    # plans run (in ``room_plans`` too), and those that fell short (the walk
    # then planned for the copy's own need).
    room_plans_ahead: int = 0
    room_plans_ahead_short: int = 0
    # ``room()`` plans skipped: the walk's own unsatisfied plan, same table.
    room_short_memo: int = 0
    demote_redemoted: int = 0  # mirrors TierBlockCounters.reclaimed_backed
    demote_missed_running: int = 0
    demote_missed_escape: int = 0
    # Loss diag (mirrors ``UnitTable.on_gpu_dirty_reclaim``): the
    # missed rows above (running + escape) by the reclaimed block's group
    # kind, and the distinct restore units they hit. A DFlash2 unit is 14
    # rows (FA + recurrent + SW) and an MTP unit 12, so per-row counts are
    # not per-unit counts.
    demote_missed_fa: int = 0
    demote_missed_recurrent: int = 0
    demote_missed_sw: int = 0
    demote_missed_other: int = 0
    demote_missed_units: int = 0
    unit_lost: int = 0  # mirrors UnitCounters.units_lost
    demote_dropped_host_full: int = 0
    # A victim met with every DMA credit taken (in-flight copies and
    # restores): not started, left to be reclaimed, counted once.
    demote_dropped_credits: int = 0
    # A unit under TINY_FA_PAGES full-attention pages is not copied
    # (the next eviction). Nothing is refused by recency or by a value rank
    # (no retention interval).
    demote_skipped_tiny: int = 0
    # A unit the host cannot hold now is not started.
    demote_unit_too_large: int = 0
    # A new unit waited for MAX_ASSEMBLING units in progress to publish, or
    # for their remaining rows (with its own) to fit the host cache.
    demote_assembly_waits: int = 0
    # A unit that fits the host cache waited because the rows it needs are
    # pinned now (leases, held or staged rows): a wait, not never_fit.
    demote_host_busy: int = 0
    # A unit not started because pinning all its
    # free GPU members would take the running headroom (a wait; its loss,
    # if reclaimed, is missed_copy).
    demote_gpu_tight: int = 0
    # Host rows reserved for started units' members not issued yet,
    # now and peak.
    reserved_rows: int = 0
    reserved_rows_peak: int = 0
    # Unit members pinned on the GPU until their copy issues, and the
    # peak held at once.
    demote_held: int = 0
    demote_held_peak: int = 0
    # Current gauges, set at snapshot time (not cumulative): GPU blocks
    # held for a pending copy, and the distinct restore units they belong
    # to (counted by unit, not by reservation key: one key can span
    # several units and a held referenced member need not be reserved).
    held_gpu_now: int = 0
    held_units_now: int = 0
    # A pin, or a unit start, refused by the hold
    # budget (the running headroom plus the waiting head's need, and at most
    # one restore unit of free blocks pinned); and pins released because a
    # held unit made no copy progress for HOLD_STALL steps.
    demote_held_capped: int = 0
    demote_held_released: int = 0
    # Free members of a unit just recorded (finish / preemption) pinned at
    # once, before the next step's running allocation (``hold_recorded``).
    demote_held_at_record: int = 0
    # A dirty reclaim-window victim whose unit the walk refused for now
    # (``held_capped`` or ``assembly``): the unit held ahead whole so the
    # next allocation cannot reclaim it before it starts
    # (``_protect_threatened``; 24-agent swarm test). Members pinned,
    # speculative hold-ahead pins displaced for them, and threatened victims
    # left unpinned (the whole unit did not fit the hold budget, the running
    # headroom, the waiting head's floor or the store-pin cap).
    demote_threat_held: int = 0
    demote_threat_displaced: int = 0
    demote_threat_unprotected: int = 0
    # A copy not issued this step because its
    # new DMA source pin on a free block would breach H_run + the waiting
    # head's need (the walk stops there; counted once per stop).
    demote_copy_capped: int = 0
    # Cumulative time in the walker (select), microseconds.
    select_us: int = 0
    # Exact H_run skipped: free blocks far above the bound.
    h_run_skipped: int = 0
    demote_not_ready: int = 0
    demote_discarded: int = 0
    demote_wait_steps: int = 0
    demote_wait_max: int = 0
    # Escaping admissions: once per request until it waits again, ends or is
    # preempted (a re-poll before it allocates is the same escape).
    demote_escapes: int = 0
    # Waits released because nothing was running and the walker sat
    # idle with nothing in flight (no progress source; otherwise a livelock).
    gate_idle_breaks: int = 0
    credits: int = 0
    credits_peak: int = 0
    promote_pins: int = 0
    # Quarantine: storage of issued copies that no longer publish (stale
    # epoch demotions, abandoned loads) until quiescence; <= issued DMA.
    quarantine: int = 0
    quarantine_peak: int = 0
    # Exact running headroom H_run of the last walk, and its peak.
    h_run: int = 0
    h_run_peak: int = 0
    restore_failed: int = 0  # mirrors TierCounters.restore_failed
    stale_epoch_txns: int = 0
    # cache_thrash session breaks: host-backed (hashes kept) / destructive.
    thrash_demoted: int = 0
    thrash_unit_lost: int = 0
    # Stored-group pages reclaimed as no restore dependency (out-of-
    # window sliding-window pages); mirrors TierBlockCounters.
    reclaimed_unretained: int = 0
    # Copy rows per lane,
    # host-aware yield, preempt grace, backing repair, per-direction credits
    # and the unique-row assembly ledger.
    copy_grace_rows: int = 0
    copy_preempt_rows: int = 0
    copy_running_rows: int = 0
    copy_repair_rows: int = 0
    copy_reactive_rows: int = 0
    yield_incomplete: int = 0
    yield_waited_steps: int = 0
    grace_offers: int = 0  # GRACE offers a walk accepted
    preempt_grace_taken: int = 0
    preempt_grace_expired: int = 0  # past PREEMPT_GRACE_STEPS
    preempt_grace_shed: int = 0  # released early: free pool under the floor
    preempt_grace_refused: int = 0
    backing_revoked: int = 0
    repair_pending: int = 0
    repair_done: int = 0
    lane2_rows: int = 0
    lane2_late: int = 0
    credits_d_issued: int = 0
    credits_r_issued: int = 0
    bytes_d_inflight_peak: int = 0
    bytes_r_inflight_peak: int = 0
    assembly_unique_rows_peak: int = 0
    assembly_unique_bytes_peak: int = 0
    copyq_offer_skipped: int = 0  # offers the walker could not place


@dataclass
class DemoteTxn:
    """One demotion transaction = one store event."""

    txn_id: int
    epoch: int
    tickets: list["DemoteTicket"]
    acked_ranks: set[int] = field(default_factory=set)
    acks: "TxnAcks | None" = None


_REF_CNT = operator.attrgetter("ref_cnt")


class _WalkUnit:
    """One owner set's unit as the walk sees it (``WriteBack._walk_order``).

    Fixed for the entry's life (``WriteBack._walk_forget`` drops it when a
    host row it depends on is evicted): the GPU members in order, the
    state-DIRTY ones (``dirty``), the ids of the owners' host rows, the keys
    whose loss from the host changes any of it, how many members count as a
    GPU row (in flight or ``_dirty``) and whether one is in flight. Kept
    current from the walk's own logs: ``act`` (state-DIRTY, not picked, not in
    flight: the only members ``take`` can act on, ``copies`` and ``fresh``
    can count) and ``res_first`` (the first reserved member)."""

    __slots__ = (
        "owners", "members", "idset", "pos", "dirty", "host_ids", "ukeys",
        "seen", "gpu_rows", "infl_any", "act", "pk_cur", "res_first", "res_cur",
        "act_ver", "agg_key", "agg", "credits_ver", "thr_key", "thr",
    )

    def __init__(self, owners, members, ids, dirty, host_ids, ukeys) -> None:
        self.owners = owners
        self.members = members  # ``ids``: their block ids
        self.idset = set(ids)
        self.pos = dict(zip(ids, range(len(ids))))
        self.dirty = dirty
        self.host_ids = host_ids
        self.ukeys = ukeys
        self.seen = False  # every member id is in the walk's ``step_seen``
        self.gpu_rows = 0
        self.infl_any = False
        self.act: list = []
        self.pk_cur = 0  # how much of the walk's ``picked`` list was read
        self.res_first: int | None = None  # member position
        self.res_cur = 0  # how much of the walk's reservation log was read
        # ``WriteBack._walk_aggr``: what the judgment reads of ``act``, kept
        # while ``act`` (``act_ver``), the walk's reservations and holds are
        # unchanged.
        self.act_ver = 0
        self.agg_key: tuple | None = None
        self.agg: tuple | None = None
        self.credits_ver = -1  # ``act_ver`` its members were credit-dropped at
        # ``WriteBack._protect_threatened``: the ``fresh`` members a hold-ahead
        # of this owner set would pin, kept while ``agg`` and the unit table
        # are unchanged.
        self.thr_key: tuple | None = None
        self.thr: tuple | None = None


class WriteBack:
    # Per-walk unit memo:
    # ``_select`` judged one unit's whole member list again for every victim
    # node that maps to it but is not one of its members (a duplicate-key
    # twin): O(victims x members) per step. On: the list is kept per owner
    # set for the walk and only the members that can matter (state-DIRTY,
    # reserved or in flight) are visited. Off: the walk of 3.0.3.0.
    _unit_memo = True
    # Tests: every memo answer is compared with the full computation.
    _unit_memo_check = False
    # ``_walk_fresh``'s last answer: (met block id, memo entry, aggregate key).
    _fresh_from: tuple | None = None

    def __init__(
        self,
        cpu_pool: "BlockPool",
        prefix_cacheable_group_ids: Iterable[int],
        reserve_blocks: int,
        alignment_groups: int,
        world_size: int,
        credits_cap: int | None = None,
        escape_after: int | None = None,
    ) -> None:
        self.cpu_pool = cpu_pool
        self.group_ids = frozenset(prefix_cacheable_group_ids)
        self.reserve = reserve_blocks
        self.alignment_groups = alignment_groups
        self.world_size = world_size
        self.credits_cap = copy_credits() if credits_cap is None else credits_cap
        # Per-direction credits. Demotion copies use
        # ``credits_d`` rows (and ``bytes_d`` bytes per rank when set) and
        # never subtract restore DMA; restores keep ``credits_cap`` (the
        # plans tick) and stop subtracting the walker's in-flight copies
        # (split directions). An explicit ``credits_cap`` sets both
        # directions.
        # None = the D credits follow ``credits_cap`` (read live, so a
        # caller that changes ``credits_cap`` changes both).
        self._credits_d_explicit = (
            credits_cap is not None
            or CREDITS_D_ENV in os.environ
            or CREDITS_ENV in os.environ
        )
        self._credits_d: int | None = (
            copy_credits_d() if credits_cap is None else None
        )
        self._bytes_d = copy_bytes_d() if credits_cap is None else 0
        self.max_store_pins = max_pending_store_blocks()

        self.shared_row_lone = shared_row_lone()
        self.room_plan_cap = room_plan_cap()
        self.room_plan_ahead = room_plan_ahead()
        # The rows of the units in progress,
        # each once (``_over_host``): (their dict, uids read, host rows, GPU pages).
        self._together: tuple[dict, set[int], set[int], set[int]] | None = None
        # ``MERLIN_KV_TIER_GC_FREEZE`` (default off).
        from vllm.merlin.kv_host_tier_gc import TierGcFreeze, gc_freeze_on

        self.gc_freeze: TierGcFreeze | None = (
            TierGcFreeze() if gc_freeze_on() else None
        )
        # Inkling step-cost switches (all default off; parity-checked
        # under MERLIN_KV_TIER_STEPCOST_PARITY=1).
        self._dirty_victims = _stage5_switch("MERLIN_KV_TIER_DIRTY_VICTIMS")
        self._walk_hub_dirty = _stage5_switch("MERLIN_KV_TIER_WALK_HUB_DIRTY")
        self._event_select_skip = _stage5_switch(
            "MERLIN_KV_TIER_EVENT_SELECT_SKIP"
        )
        # Owners of a row the walk copied alone (``_met_members``): a landed
        # shared row they hold does not give them an assembly slot.
        self._lone_owners: set[int] = set()
        # MERLIN_KV_TIER_DIAG=1: one line per ``never_fit`` verdict of the
        # walk (``_diag_never_fit``). Debug only; off, the verdict path reads
        # this one attribute.
        from vllm.merlin.stand_down import switch_on

        self._diag = switch_on("MERLIN_KV_TIER_DIAG")
        # Host row bytes per rank (set by the runtime; 0 = rows only).
        self._row_bytes = 0
        # Lane config captured by ``bind_manager`` for per-lane defaults.
        self._kv_cache_config: KVCacheConfig | None = None
        # When True, ``KVCacheManager.allocate_slots`` routes RUNNING requests
        # through ``admit`` (bounded by escape + idle breaker; never deadlocks).
        self.gate_running = False
        # True once the restore direction keeps its own credit account
        # (``plans.begin_tick`` does not subtract ``in_flight``; the planner
        # sets it). Until then the D budget also subtracts restore DMA.
        self.split_directions = False
        # The copy scheduler (``kv_host_tier_copyq.CopyQueue``), created by
        # ``bind`` with a unit table; offers flow only once ``bind_manager``
        # gave it the KVCacheManager (grace pins, SessionYield).
        self.copyq: Any = None
        # GPU block id -> the copy-queue offer its issued copy belongs to.
        self._offer_of: dict[int, Any] = {}
        # Lane-1 inputs captured by ``account_running`` (the scheduler's
        # running list and coordinator of the step just scheduled).
        self._running_reqs: Sequence[Any] = ()
        self._coordinator: Any = None
        # Lane-1 rows the copy scheduler may offer this walk (``_lane1_allow``,
        # set by ``_select``; 0 = none).
        self._lane1_allow = 0
        self.escape_after = escape_steps() if escape_after is None else escape_after
        self.gpu_pool: BlockPool | None = None
        self.units: UnitTable | None = None
        self.counters = WritebackCounters()
        # Units in progress at once (MAX_ASSEMBLING unless overridden).
        self.max_assembling = max_assembling()
        # Exact H_run of this step, set by ``account_running`` from the
        # scheduler hook and consumed by the next ``select`` (None: no hook ran
        # this step, ``select`` falls back to the reserve estimate).
        self.h_run: int | None = None
        # This step's running headroom as account_running computed it (exact,
        # or the conservative bound when the exact value was not needed);
        # read by prefetch, which runs between account_running and the walker,
        # and cleared when the walker consumes the step.
        self.headroom_now: int | None = None
        self.epoch = 0
        self.step = 0
        # Consecutive walker steps with nothing running, nothing in
        # flight and nothing selected (``select``); the gate holds no waiter
        # once it reaches IDLE_BREAK_STEPS.
        self.idle_steps = 0
        # Requests whose fresh wait reset ``idle_steps`` in this idle stretch
        # (goal 4c, ``_gate_idle_for``); cleared by progress.
        self._idle_fresh: set[str] = set()
        # GPU block id -> its demotion ticket, for every source still pinned.
        self.in_flight: dict[int, DemoteTicket] = {}
        # Tickets selected this step, awaiting their store event (``issue``).
        self._staged: list[DemoteTicket] = []
        self.txns: dict[int, DemoteTxn] = {}
        # Demotions unwound by a per-rank failure report.
        self.failed_txns = 0
        # Unit members not yet issued: they go first next step.
        self.backlog: list[KVCacheBlock] = []
        # Largest allocation the gate made wait since the last walk.
        self.demand_hint = 0
        # Restore (H2D) blocks issued and not completed: they hold credits.
        self.promote_dma = 0
        # Credits kept free for a restore
        # batch waiting to issue (credits never exceed P).
        self.promote_reserved = 0
        # Per waiting request: [total waited steps, last counted step, largest
        # allocation, lowest deficit of the current run of consecutive waits
        # (the previous progress value when unscoped), consecutive stalled
        # steps].
        self._waits: dict[str, list[int]] = {}
        # Exact victims of waiting Hy4 draws, by request and generation,
        # with the GPU hits the draw adopts. A retry replaces its draw;
        # admission or cancellation withdraws it. GPU hits can expose victims
        # beyond the ordinary queue lookahead.
        self._demand_victims: dict[str, tuple[dict[int, int], frozenset[int]]] = {}
        # A wait record's initial recyclable reservations, never replenished.
        # Each selected source can extend that record's bounded wait once.
        self._release_detours: dict[str, tuple[list[int], dict[int, int]]] = {}
        # Dirty reclaims escaped admissions are about to make.
        self._escape_pending = 0
        # Request id -> its preemption count when an
        # escape was last counted (``demote_escapes`` once per escaping
        # admission, not per poll); dropped when it waits again or ends.
        self._escaped: dict[str, int] = {}
        # BlockTierState.counters.reclaimed_dirty already attributed.
        self._dirty_seen = 0
        # (block id, generation) already counted as dropped (host full).
        self._dropped: set[tuple[int, int]] = set()
        # (block id, generation) of unit-less blocks refused by Rule A to
        # spare published host units (policy drops, not walker misses).
        self._dropped_rule_a: set[tuple[int, int]] = set()
        # (block id, generation) already counted as dropped (no credits).
        self._dropped_cr: set[tuple[int, int]] = set()
        # GPU members of a selected unit not copied
        # yet (out of credits, or not ready) are pinned here until their copy
        # is issued, so a running allocation cannot reclaim them first. Pinned
        # only while the free pool stays above the running headroom.
        self._held_gpu: dict[int, "KVCacheBlock"] = {}
        # Goal 4b hold-ahead: held members of units judged past the credit
        # stop, NOT started (no host rows reserved, not in the backlog), and
        # the walker step their hold began. Released (to the GPU free queue's
        # tail) by the first walk with D credits, or after
        # ``_hold_stall_steps``; the hold budget (``_shed_holds``) and
        # ``_sweep_held`` apply to them as to every hold.
        self._ahead_held: dict[int, int] = {}
        # The hold-ahead pins that protect a threatened reclaim victim
        # (``_protect_threatened``), not speculative ones: never displaced
        # for a speculative hold. A subset of ``_ahead_held``.
        self._threat_held: set[int] = set()
        # (block id, generation) already counted as tiny (not copied).
        self._skipped: set[tuple[int, int]] = set()
        # (block id, generation) already counted as a too-large unit.
        self._too_large: set[tuple[int, int]] = set()
        # Per-step unit membership memo, cleared at each walk.
        self._members_memo: dict[int, list] = {}
        # Per-walk unit memo (``_walk_order``), replaced at each walk.
        self._walk_units: dict[tuple, _WalkUnit] = {}
        # The GPU block of each unit key a walk read (``owner_set_view``).
        self._walk_gpu_of: dict = {}
        self._walk_fp: tuple | None = None
        self._walk_res_log: list[int] = []  # block ids reserved this walk
        self._walk_epoch = 0  # host rows left the directory (``_alloc_rows``, ``room``)
        self.memo_builds = 0
        self.memo_hits = 0
        # Demotions issued or completed so far: the gate's progress signal.
        self._progress = 0
        # GPU block id -> (generation, keys the host held for it, walk
        # step) of its last published reactive / repair copy. A later copy of
        # that same content under no new key, landed in the head's waiting
        # episode, is a re-copy (its host copy was displaced while the source
        # stayed on the GPU): no progress for the idle breaker
        # (``_breaker_progress``).
        self._landed: dict[int, tuple[int, frozenset, int]] = {}
        # The same memo for a published copy of ANY lane (copy-queue
        # GRACE / PREEMPT / RUNNING included). Preserve mode's unbounded
        # demotion wait (``_progress_in_flight``) counts any lane's first copy
        # as progress, so it needs the re-copy history of every lane.
        self._landed_any: dict[int, tuple[int, frozenset, int]] = {}
        # The current blocked head's deficit
        # episode. Per wait record (``_waits``, by identity): [record, walk
        # step first seen, walk step its current run of consecutive counted
        # waits began, its last counted wait step]. The episode starts at the
        # current head's run (``_ep_start``, None without a waiter): the
        # head is the record that counted a wait last, the oldest on a tie.
        # Other waiters' records coming and going, and stale records, never
        # anchor it (``_note_episode``).
        self._born: dict[str, list] = {}
        self._ep_start: int | None = None
        # The running headroom of the last walk (``_start_verdict`` in the
        # gate's mirror; 0 before any walk).
        self._last_headroom = 0
        # The host rows of the last ``select``'s picks, in pick order, each
        # held with one ref: the store transfer takes them as its
        # destinations (the manager allocates nothing).
        self.host_rows: list[KVCacheBlock] | None = None
        # Unit-wide reservation: ledger id -> (host rows held
        # with one ref each, {GPU member id: generation} still to issue), and
        # GPU member id -> ledger id. A started unit reserves a row for every
        # missing destination, unready members included; P bounds only the
        # copies issued per step.
        self._res: dict[int, tuple[list[KVCacheBlock], dict[int, int]]] = {}
        self._res_members: dict[int, int] = {}
        # The cap on charged holds (``_charged``; None: one
        # restore unit's worth, ``_hold_cap``), the waiting head's new-block
        # need (the latest admission since the last walk; the walk's copy in
        # ``_last_head_need``), and each reservation's last progress step.
        self.hold_cap: int | None = None
        self._cap_step = -1
        self._cap_now = 0
        self._head_need = 0
        self._last_head_need = 0
        # The stuck-head re-copy rule (``_recopy_takes_short_head``): per
        # request, the need of its last poll the gate released (not held)
        # with a real shortfall; and, per request polled since the last walk
        # that asks that need again still short (``_stuck``), the allocator's
        # free-block floor (free blocks at the poll plus its shortfall) and
        # the need, with the walk's copy (every stuck request, not only the
        # last poll's).
        self._short_released: dict[str, int] = {}
        self._stuck: dict[str, tuple[int, int]] = {}
        self._last_stuck: dict[str, tuple[int, int]] = {}
        # GPU blocks admissions drew since
        # the last walk (their restore destinations included;
        # ``note_draws``), and the previous walk's count: both widen the
        # reclaim reach the duplicates-first guard reads. Admissions held
        # for a unit's re-copy: request id -> [last walk, walks held,
        # vetoed]; the units the walk copies first (a draw met them, or the
        # walk's own lookahead did), in order.
        self._draws = 0
        self._last_draws = 0
        self._df_holds: dict[str, list] = {}
        self._df_forced: dict[int, None] = {}
        self._res_progress: dict[int, int] = {}
        # Issued member -> its reservation key, so a landing counts as the
        # unit's progress too.
        self._res_issued: dict[int, int] = {}
        # Units started by a reservation, until published or lost.
        self._started: set[int] = set()
        # Unit id -> its last copy progress step (a
        # reservation, an issue or a finished copy of a member), kept apart
        # from the reservations: the sweep can drop a reservation whose unit
        # keeps assembling (``_release_stalled_units``).
        self._unit_progress: dict[int, int] = {}
        self._prune_step = 0
        self._walk_abandoned_inflight: set[int] | None = None
        # Per unit, the walk's last start
        # verdict: (verdict or "start", step, unit rows, committed rows,
        # units in progress). Read by the loss diag only; bounded.
        self.diag_verdicts: dict[int, tuple] = {}
        # Units of the last ``_active_units`` with copy work of their own
        # (backlog, reservation, copy in flight), plus those a walk starts
        # after it: the units that take an assembly slot (``_slots_taken``).
        self._slot_work: set[int] = set()

    # -- binding ------------------------------------------------------------
    def bind(self, gpu_pool: "BlockPool", units: "UnitTable | None") -> None:
        """Attach to the GPU pool's tier state (mounted by
        ``kv_host_tier_units.mount``) and the unit table."""
        assert gpu_pool.tier is not None, "mount the tier state first"
        self.gpu_pool = gpu_pool
        self.units = units
        self._dirty_seen = gpu_pool.tier.counters.reclaimed_dirty
        gpu_pool.tier.rule_a_dropped_fn = self._is_rule_a_unitless_drop
        if units is not None and hasattr(units, "reclaim_escaping"):
            # Per-cause unit loss (``units_lost_escape``).
            units.reclaim_escaping = self._reclaim_escaping
            # Read-only member states at a loss.
            units.wb_diag = self
        # cache_thrash: a yielded session's break demotes instead of
        # destroying when the session is host-backed (HostTierEviction).
        gpu_pool.evict_groups.host_tier = self
        if units is not None and self.copyq is None:
            from vllm.merlin.kv_host_tier_copyq import CopyQueue

            self.copyq = CopyQueue(self)
        if units is not None and self.copyq is not None:
            # Backing revocation: the unit table reports a host
            # twin it evicted while the GPU still holds the key, through
            # ``revoke_hook(gpu_blocks, step)`` when it defines one.
            if hasattr(units, "revoke_hook"):
                units.revoke_hook = self.copyq.revoke_backing
            # Duplicate classes (``UnitTable.plan``): "running" / "imminent" GPU
            # twins, from the copy scheduler (grace, waiter and tier pins).
            if hasattr(units, "twin_kind"):
                units.twin_kind = self.copyq.twin_kind
            if hasattr(units, "grace_early"):
                units.grace_early = self.copyq.grace_early_twin
        hub = getattr(gpu_pool.tier, "_index_hub", None)
        if hub is None:
            from vllm.merlin.kv_host_tier_index import attach_index_hub

            hub = attach_index_hub(gpu_pool, self.cpu_pool, gpu_pool.tier, units)
        hub.bind_writeback(self)

    def _apply_lane_defaults(self) -> None:
        cfg = self._kv_cache_config
        if cfg is None:
            return
        from vllm.merlin.inkling2_kv_groups import loop_cache_alignment

        if loop_cache_alignment(cfg, allow_eagle=True) is not None:
            # Gate running growth only on the degraded layout (a conv group
            # without sconv_tail churns ~13K blocks/step); with sconv_tail
            # on, a demotion wait would stall decode for nothing.
            self.gate_running = _has_conv_group_without_sconv_tail(cfg)
            if not self._credits_d_explicit and self._row_bytes > 0:
                self._credits_d = default_copy_credits_d(cfg, self._row_bytes)
        # A finished 2,500-token prompt leaves 312 rows of 104 to 208 KiB, so 64 rows
        # a step fell behind the prefill and most evicted prompts were lost. Only Muse sets boundary_step.
        elif getattr(self.units, "boundary_step", 0) and not self._credits_d_explicit and self._row_bytes > 0:
            self._credits_d = scaled_copy_credits_d(self._row_bytes)

    def _log_effective_credits(self) -> None:
        """One boot line with the demotion credits in force (after the lane
        defaults and any env override), for the reference-host kit to read."""
        rows = self._d_capacity()
        logger.info(
            "host-RAM KV tier: demotion copy credits D=%d rows/step "
            "(%d bytes/step per rank, row %d bytes), running gate %s",
            self.credits_d,
            rows * self._row_bytes,
            self._row_bytes,
            "on" if self.gate_running else "off",
        )
        if self._near_last:
            logger.info(
                "host-RAM KV tier: copies whose GPU pages are reused next are "
                "evicted last (%s=1)", NEAR_LAST_ENV,
            )

    def bind_manager(self, kv_cache_manager: Any) -> Any:
        """Give the copy scheduler the KVCacheManager (grace
        pins, SessionYield order, the coordinator) and return it for the
        manager's ``install_tier_hooks``. None without a unit table."""
        coord = getattr(kv_cache_manager, "coordinator", None)
        cfg = getattr(coord, "kv_cache_config", None) or getattr(
            kv_cache_manager, "kv_cache_config", None
        )
        if cfg is not None:
            self._kv_cache_config = cfg
            self._apply_lane_defaults()
            self._log_effective_credits()
        if self.copyq is None:
            return None
        self.copyq.bind_manager(kv_cache_manager)
        return self.copyq

    @property
    def tier(self) -> "BlockTierState":
        assert self.gpu_pool is not None and self.gpu_pool.tier is not None
        return self.gpu_pool.tier

    @property
    def _preserve_units(self) -> bool:
        """Hy4's chunk-grid lane preserves dependencies during running growth.

        Other layouts retain bounded, best-effort admission and head floors.
        """
        return bool(
            self.gpu_pool is not None
            and self.gpu_pool.prefill_chunk_size
            and self.units is not None
        )

    def _tiny(self, block: "KVCacheBlock") -> bool:
        """Whether every unit ``block`` belongs to has fewer than
        ``TINY_FA_PAGES`` full-attention pages (no unit: not tiny)."""
        if self.units is None:
            return False
        units = list(self.units.unit_of_block(block))
        return bool(units) and all(self.units.fa_pages(u.uid) < TINY_FA_PAGES for u in units)

    def _store_pins_fit(self, blocks, picked_ids=()) -> bool:
        """Count distinct store sources, including held, staged and issued.

        Count referenced sources too: their request can release
        them while the tier still owns a reference. Restore pins are separate.
        """
        cap = self.max_store_pins
        if not cap:
            return True
        # Bounded by the cap, not by the pin count: the union is built
        # source by source and the check fails as soon as it passes the
        # cap. Each source adds at most cap + 1 new ids before that and
        # repeats at most cap ids already seen, so one call is O(cap) however
        # many pins are held (the walk calls it per candidate block).
        seen: set[int] = set()

        def over(ids) -> bool:
            for bid in ids:
                if bid not in seen:
                    seen.add(bid)
                    if len(seen) > cap:
                        return True
            return False

        return not (
            over(self._held_gpu)
            or over(self.in_flight)
            or over(picked_ids)
            or over(t.block.block_id for t in self._staged)
            or over(b.block_id for b in blocks)
        )

    def _hold(
        self, blocks, gpu_free: int, headroom: int, pending: list,
        picked_ids=(), charged: int | None = None,
    ) -> int:
        """Pin unit members that wait for a copy. A block already
        referenced costs no free block; a free one is pinned only while the
        free pool stays above the running headroom. Returns the free count.

        The pins go to ``pending`` and are applied (``touch``) after the walk:
        touching a free block unlinks it from the GPU free queue the walk is
        iterating (``iter_pool_reclaims``), which ended the walk there."""
        pin = []
        floor = headroom + (0 if self._preserve_units else self._last_head_need)
        cap = self._hold_cap()
        charged = self._charged() if charged is None else charged
        for b in blocks:
            if b.block_id in self._held_gpu or b.block_id in self.in_flight:
                continue
            if not self._dirty(b) or not self._in_unit(b):
                continue
            if not self._store_pins_fit([b], picked_ids):
                continue
            if b.ref_cnt == 0:
                if gpu_free - 1 < headroom:
                    continue
                if self._recopy_takes_short_head(b, gpu_free, headroom):
                    self.counters.demote_held_capped += 1
                    continue
                if gpu_free - 1 < floor or charged >= cap:
                    # The hold budget: never pin the blocks the
                    # waiting head needs, nor more than one unit's worth.
                    self.counters.demote_held_capped += 1
                    continue
                gpu_free -= 1
                charged += 1
            pin.append(b)
            self._held_gpu[b.block_id] = b
        if pin:
            pending.extend(pin)
            c = self.counters
            c.demote_held += len(pin)
            c.demote_held_peak = max(c.demote_held_peak, len(self._held_gpu))
        return gpu_free

    def _recopy_takes_short_head(
        self, block: "KVCacheBlock", gpu_free: int, headroom: int
    ) -> bool:
        """Pinning free ``block`` for a re-copy would take a
        block the waiting head needs while it is short of free blocks.

        Preserve mode lets an urgent copy pin a free block below the head's
        floor: the copy saves the head's dirty victim. A head refused for a
        real shortfall (fewer free blocks than its need) that asks again,
        still short, for the need a released poll did not fit
        (``_stuck``, ``_note_short``) has no victim a copy can save; it
        needs frees.
        A re-copy, content that already landed under every key it carries
        now (``_landed_any``, any waiting episode), frees nothing either: a
        same-key twin storm re-copying the superseded twins pinned one free
        block at every admission poll, so a head one block short whose plan
        cannot be lowered (a fresh miss, or computed tokens) never got the
        released pin. A first copy still pins as before, and so does any
        copy for a head never released short, or released once and then
        fitting (a plan that lowers its need fits on the next poll).

        The floor is the allocator's own (the free blocks at the
        stuck poll plus its shortfall: the watermark, reserved tails and
        free prefix hits it adopts are in it), and at least the running
        headroom plus the stuck need; every request stuck since the last
        walk counts (a later poll in the same ``schedule()`` pass does not
        clear it), and a unit started whole is not exempt (``take``)."""
        if not (self._preserve_units and self._last_stuck) or block.ref_cnt:
            return False
        floor = max(
            max(f, headroom + n) for f, n in self._last_stuck.values()
        )
        if gpu_free - 1 >= floor:
            return False
        rec = self._landed_any.get(block.block_id)
        return (
            rec is not None
            and rec[0] == self.tier.generation[block.block_id]
            and self._gpu_keys(block) <= rec[1]
        )

    def _charged(self) -> int:
        """Held GPU blocks the hold budget charges: those whose only ref is
        the tier's pin (``ref_cnt == 1``), whether pinned free or held while
        referenced and since released by their request.
        In-flight copy sources are not holds (the DMA needs them) and are
        bounded by the credits instead."""
        held = self._held_gpu
        # One C-level pass: the walk asks once per judged unit.
        n = list(map(_REF_CNT, held.values())).count(1)
        return n - sum(
            1 for bid in held.keys() & self.in_flight.keys()
            if held[bid].ref_cnt == 1
        )

    def _shed_holds(self, headroom: int) -> None:
        """Make the hold budget a real admission guarantee:
        re-measured every walk, while the charged holds exceed the
        cap or the free pool is below ``headroom`` plus the waiting head's
        need, release charged holds, the most recently started unit's
        not-yet-issued members first. A released member stays queued and
        reclaimable: a reclaim before its copy is a missed copy. Counted in
        ``demote_held_released``."""
        cap = self._hold_cap()
        floor = headroom + (0 if self._preserve_units else self._last_head_need)
        charged = self._charged()
        gpu_free = self.gpu_pool.get_num_free_blocks()
        if charged <= cap and gpu_free >= floor:
            return
        order: list[int] = []
        seen: set[int] = set()
        for key in reversed(list(self._res)):
            for bid in reversed(list(self._res[key][1])):
                if bid not in seen:
                    seen.add(bid)
                    order.append(bid)
        for bid in reversed(list(self._held_gpu)):
            if bid not in seen:
                seen.add(bid)
                order.append(bid)
        shed = []
        for bid in order:
            if charged <= cap and gpu_free >= floor:
                break
            b = self._held_gpu.get(bid)
            if b is None or b.ref_cnt != 1 or bid in self.in_flight:
                continue
            shed.append(b)
            charged -= 1
            gpu_free += 1
        if shed:
            self.counters.demote_held_released += len(shed)
            self._release_held(shed)

    def _hold_cap(self) -> int:
        """Free GPU blocks the walker may hold at once: one restore unit's
        worth (the largest recorded unit, read once per walk step), or a
        third of the GPU pool (``COLD_HOLD_CAP_DIVISOR``) before any unit is
        recorded."""
        if self.hold_cap is not None:
            return self.hold_cap
        if self._cap_step != self.step:
            self._cap_step = self.step
            largest = max(
                (len(u.required) for u in self.units.units.values()), default=0
            ) if self.units is not None else 0
            self._cap_now = largest or max(
                1, self.gpu_pool.num_gpu_blocks // COLD_HOLD_CAP_DIVISOR
            )
        return self._cap_now

    def _hold_stall_steps(self) -> int:
        """Walker steps without copy progress after which a held unit's pins
        are released."""
        return 2 * max(1, self.escape_after)

    def _in_unit(self, block: "KVCacheBlock") -> bool:
        """``block`` still belongs to a recorded restore unit (always True
        without a unit table)."""
        return self.units is None or self.units.has_unit(block)

    def _release_held(self, blocks) -> None:
        out = [b for b in blocks if self._held_gpu.pop(b.block_id, None) is not None]
        if out:
            self.gpu_pool.free_blocks(out)

    def _sweep_held(self, tier) -> None:
        """Drop holds whose block is no longer dirty (backed, superseded or
        unhashed), no longer in the backlog, or whose unit was lost: a lost
        unit's surviving members are no restore point, so copying them is
        waste and holding them pins GPU blocks for nothing."""
        if self.units is not None and self.backlog:
            self.backlog = [b for b in self.backlog if self._in_unit(b)]
        if not self._held_gpu:
            self._ahead_held.clear()
            self._threat_held.clear()
            return
        queued = {b.block_id for b in self.backlog}
        queued.update(self._ahead_held)  # hold-ahead: held, not queued
        stale = [
            b for bid, b in self._held_gpu.items()
            if bid not in queued or not self._dirty(b) or not self._in_unit(b)
        ]
        self._release_held(stale)
        if self._ahead_held:
            self._ahead_held = {
                bid: t for bid, t in self._ahead_held.items()
                if bid in self._held_gpu
            }
        if self._threat_held:
            self._threat_held.intersection_update(self._ahead_held)

    def _diag_verdict(self, node_units, verdict, rows, committed, n_active) -> None:
        """note the walk's start verdict for
        ``node_units`` (diag only; changes nothing)."""
        log = self.diag_verdicts
        v = (verdict or "start", self.step, rows, committed, n_active)
        for u in node_units:
            log.pop(u.uid, None)
            log[u.uid] = v
        while len(log) > 65536:
            del log[next(iter(log))]

    def _host_capacity(self) -> int:
        """Data rows of the host cache (the pool's null row excluded)."""
        return self.cpu_pool.num_gpu_blocks - 1

    def _unit_rows(self, units, gpu_blocks, host=None, pending=None) -> int:
        """Host rows ``units`` occupy once complete: their rows already on
        the host plus each GPU member not backed there (ready or not, copies
        in flight included). ``host``: the ids of the owners' host rows, when
        the caller holds them already (``_WalkUnit``). ``pending``: a memo of
        block id -> "not backed" shared by the calls of one sum."""
        if host is None:
            host = set()
            for unit in units:
                host.update(b.block_id for b in self.units.host_members(unit))
        if pending is None:
            gpu = sum(
                1 for m in gpu_blocks
                if m.block_id in self.in_flight or self._dirty(m)
            )
            return len(host) + gpu
        gpu = 0
        for m in gpu_blocks:
            got = pending.get(m.block_id)
            if got is None:
                got = pending[m.block_id] = (
                    m.block_id in self.in_flight or self._dirty(m)
                )
            gpu += got
        return len(host) + gpu

    def _committed_rows(self, active: dict) -> int:
        """The host rows the units in progress take once complete, summed.
        24-agent swarm test: the units of a swarm share the system prompt's
        GPU pages, so each page's tier state is read once per sum, not once
        per unit (46 units in progress x 1,200 members: 0.7 s of a 0.9 s
        walk, CPU soak)."""
        tier = self.tier
        hub = getattr(tier, "_index_hub", None)
        if hub is not None and hub.committed is not None and hub.active:
            hub.flush()
            out = hub.committed.total(active)
            if _kts._STEPCOST_PARITY:
                tc = tier.counters
                saved = (tc.backing_unproven, tc.backing_foreign)
                hub.committed.verify_against_ref(active, out)
                tc.backing_unproven, tc.backing_foreign = saved
            return out
        return self._committed_rows_ref(active)

    def _committed_rows_ref(self, active: dict) -> int:
        """Reference full-scan committed row count over ``active`` units."""
        pending: dict[int, bool] = {}
        return sum(
            self._unit_rows([u], self.units.gpu_members(u), pending=pending)
            for u in active.values()
        )


    @property
    def _near_last(self) -> bool:
        return self.units is not None and getattr(self.units, "near_last", False)

    def _near_args(self, blocks=(), *, spare: bool = False) -> dict[str, int]:
        """``UnitTable.plan``'s ``before`` for room for copies of the GPU pages
        ``blocks`` (empty with the switch off). ``spare``: take no near
        duplicate at all, for a unit-less copy (complete units outrank
        fragments, rule A) and for rows wanted ahead of the need."""
        if not self._near_last:
            return {}
        from vllm.merlin.kv_host_tier_units import NEVER_REUSED

        if spare:
            return {"before": NEVER_REUSED}
        return {"before": self.units.reuse_position(blocks, self.step)}

    def _over_host(
        self, active: dict, committed: int, rows: int, order=None, host=None,
        node_units=(),
    ) -> bool:
        """Whether the units in progress (``active``) and ``rows`` more exceed
        the host. ``committed`` (``_committed_rows``) counts a page once per
        unit that shares it, and one page of a session's copy brings all its
        turns into ``active``: ten turns count as ten whole units.
        with the switch on, a sum that is too
        large is checked again with each page counted once: ``active`` and,
        when ``order`` is given, the unit it lists (``host``: its host row
        ids, read from ``node_units`` when None). Not on the Hy4 lane, whose
        gate holds every allocation by its own rule (``_preserve_units``)."""
        cap = self._host_capacity()
        if committed + rows <= cap:
            return False
        if not self._near_last or self._preserve_units or rows > cap:
            return True
        # The host backing of a unit in progress is protected and its state
        # moves only between walks, so one reading per ``active`` lasts; a
        # start adds its unit.
        got = self._together
        if got is None or got[0] is not active:
            got = self._together = (active, set(), set(), set())
        _, seen, all_host, all_gpu = got
        pending: dict[int, bool] = {}

        def waits(m: "KVCacheBlock") -> bool:
            out = pending.get(m.block_id)
            if out is None:
                out = pending[m.block_id] = (
                    m.block_id in self.in_flight or self._dirty(m)
                )
            return out

        new = [u for uid, u in active.items() if uid not in seen]
        if new:
            # One read for all of them: the turns of a session list mostly the
            # same pages.
            seen.update(u.uid for u in new)
            members, _, host_ids, _ = self.units.owner_set_view(new, {})
            all_host.update(host_ids)
            all_gpu.update(m.block_id for m in members if waits(m))
        if order is not None:
            if host is None:
                host = self._host_rows_of(node_units)
            rows = len(set(host) - all_host) + sum(
                1 for m in order if m.block_id not in all_gpu and waits(m)
            )
        over = len(all_host) + len(all_gpu) + rows > cap
        nd = self.units.near_dup_counters
        if nd is not None and not over:
            nd.near_dup_shared_fits += 1
        return over

    def _active_units(self) -> dict:
        """Units in progress (MAX_ASSEMBLING, protection, committed
        footprint): from the start of their reservation until they publish
        or are lost (a unit whose every member is issued but
        not yet acked stays in progress). Also any unit with rows landed and
        held, members in the backlog or reserved, or a copy in flight."""
        units = self.units
        out: dict = {}
        if units is None:
            return out
        lone = self._lone_owners
        if lone:
            done = [u for u in lone if u not in units.units or units.is_published(u)]
            lone.difference_update(done)
        for uid in units.assembling_uids():
            unit = units.units.get(uid)
            if unit is None:
                continue
            if uid in lone and units.holds_only_shared(uid):
                # Held only rows a
                # lone copy brought (shared with other owners): no slot.
                # Work of its own (backlog, reserved, in flight) adds it back.
                continue
            out[uid] = unit
        work: set[int] = set()
        for block in self.backlog:
            for unit in units.unit_of_block(block):
                out[unit.uid] = unit
                work.add(unit.uid)
        for bid in self._res_members:
            for unit in units.unit_of_block(self.gpu_pool.blocks[bid]):
                out[unit.uid] = unit
                work.add(unit.uid)
        for ticket in self.in_flight.values():
            for unit in units.unit_of_block(ticket.block):
                out[unit.uid] = unit
                work.add(unit.uid)
        self._slot_work = work
        # Started units leave only on publication or loss. One with no work
        # left of any kind (nothing reserved, queued, in flight or held:
        # completed by other copies) is dropped too, so it cannot pin the
        # host or an assembly slot forever.
        # A unit that gave up its start is not in progress.
        out = {uid: u for uid, u in out.items() if not units.is_abandoned(uid)}
        for uid in list(self._started):
            unit = units.units.get(uid)
            if unit is None or units.is_published(uid) or uid not in out:
                self._started.discard(uid)
        return out

    def _slots_taken(self, active: dict) -> int:
        """The assembly slots (MAX_ASSEMBLING) ``active`` takes: its units
        with copy work of their own (a backlog member, a reserved member, a
        copy in flight; ``_active_units``), or started by this walk. A
        unit that only holds landed rows (staged by a lane copy, or a start
        whose reservation the sweep dropped; its other members referenced by
        a running turn or already backed) takes none:
        it has nothing for a slot to bound, and its rows stay in the
        committed footprint (``_committed_rows``), which keeps held halves
        from filling the host. 24-agent swarm test: right after the
        tier filled, such units (staged by GRACE copies that could not
        displace for the rest) took every slot, so the walk refused the
        start of a unit at the free-queue head (``assembly``) and the
        running allocation reclaimed it (missed_copy; an abandoned one,
        stall). CPU repro: 9 in progress, 4 with work, 2 units lost.

        Only a started unit, or one that holds a reservation. A page of its
        copy that others share is work of theirs too in ``_slot_work``, but
        nothing of theirs is in progress. Counted, one session page in
        flight took every slot (one per turn, 10 to 30), and the walk refused
        all starts with the copy credits free (box run 12-22:
        ``assembly``, 19 in progress)."""
        work = self._slot_work & (self._started | self._res.keys())
        return sum(1 for uid in active if uid in work)

    def _host_rows_of(self, units) -> set[int]:
        """Host row ids ``units`` depend on (an extending unit's keys include
        its predecessor's prefix, so its visible rows are among them)."""
        return self.units.host_rows_of(units)

    def _alloc_rows(self, n: int, guarded: bool = False) -> list["KVCacheBlock"]:
        """Allocate ``n`` host rows, exactly the idle ownerless rows the
        reservation counted (``front_rows``; ``guarded``: only rows a
        unit-less copy may take, ``_guarded_skip``), never an unselected
        unit's row; fewer when fewer are idle."""
        if n <= 0:
            return []
        if self.units is None:
            return self.cpu_pool.get_new_blocks(
                min(n, self.cpu_pool.get_num_free_blocks())
            )
        rows = self.units.front_rows(n, self._guarded_skip() if guarded else None)
        if rows and self._walk_units:
            # The rows' keys leave the host directory: members they backed
            # turn dirty (the walk's unit memo, ``_walk_forget``).
            self._walk_forget(
                [k for row in rows for k in self.units._keys_of(self.cpu_pool, row)]
            )
            self._walk_epoch += 1
        got = self.cpu_pool.get_new_blocks(len(rows)) if rows else []
        assert [b.block_id for b in got] == [b.block_id for b in rows]
        return got

    def _guarded_skip(self):
        """The un-keying guard as an ``idle_rows`` skip, judged in free-queue order as
        if every row it passed so far were already taken (two
        same-content copies each looked spare while the other existed, and
        one allocation took both). ``idle_rows`` calls it only for idle
        ownerless rows and keeps exactly the rows it passes, so the rows a
        scan returns may all be taken together. One scan per closure."""
        gone: set[int] = set()

        def skip(row: "KVCacheBlock") -> bool:
            if self._backs_free_twin(row, gone):
                return True
            gone.add(row.block_id)
            return False

        return skip

    def _guarded_rows(self, n: int) -> list["KVCacheBlock"]:
        """Up to ``n`` idle rows a unit-less copy may take (``_guarded_skip``),
        in the order ``_alloc_rows(n, guarded=True)`` takes them."""
        return self.units.idle_rows(n, self._guarded_skip())

    def _backs_free_twin(self, row: "KVCacheBlock", gone=frozenset()) -> bool:
        """Taking host ``row`` (with the rows ``gone`` taken already)
        would turn a reclaimable GPU block DIRTY again. The row is the only
        host copy of some key of a GPU block in the free queue (ref 0) that
        still holds the very content the row was copied from, and that block
        is CLEAN now by its host backing (backing is revalidated per query,
        so un-keying the row re-dirties it). A unit-less copy into such a row
        only moves a dirty block, never removes one: the next walk copies the
        twin back (the residue round robin).

        A twin that loses nothing is not protected: one already
        DIRTY (a key missing, e.g. a new alias: taking its own old row and
        copying it lands every key), or one CLEAN whatever the host holds
        (masked, or outside every retained window)."""
        if row.block_hash is None:
            return False
        tier = self.tier
        src = tier.host_src.get(row.block_id)
        if src is None:
            return False
        host = self.cpu_pool.cached_block_hash_to_block
        gpu = self.gpu_pool.cached_block_hash_to_block
        keys = [row.block_hash]
        keys.extend(self.cpu_pool.cached_block_hashes_by_block.get(row.block_id, ()))
        for key in keys:
            if any(
                h is not row and h.block_id not in gone
                and tier.host_src.get(h.block_id) == src
                for h in host.get_blocks(key)
            ):
                continue  # another host copy keeps the twin backed
            for twin in gpu.get_blocks(key):
                if (
                    twin.ref_cnt == 0 and tier.content_id(twin) == src
                    and self._backing_needed(twin, src, gone)
                ):
                    return True
        return False

    def _backing_needed(self, twin: "KVCacheBlock", cid: int, gone) -> bool:
        """``twin`` (content ``cid``) is CLEAN only because the host holds
        every key it carries in a copy of ``cid`` outside ``gone``
        (``BlockTierState.state`` without its counters): losing one of
        those copies would make it DIRTY."""
        tier = self.tier
        if not tier.is_eligible(twin) or tier.is_masked(twin):
            return False  # CLEAN whatever the host holds
        if (
            tier.retains_fn is not None
            and not tier.retains_fn(twin)
            and not tier._host_holds_foreign(twin)
        ):
            return False  # no restore reads it: CLEAN regardless
        host = self.cpu_pool.cached_block_hash_to_block
        src = tier.host_src
        return all(
            any(
                h.block_id not in gone and src.get(h.block_id) == cid
                for h in host.get_blocks(key)
            )
            for key in self._gpu_keys(twin)
        )

    def _reserve(self, key: int, members, rows) -> None:
        self._res_progress[key] = self.step
        self._note_unit_progress(members)
        held, todo = self._res.setdefault(key, ([], {}))
        held.extend(rows)
        gen = self.tier.generation
        for m in members:
            todo[m.block_id] = gen[m.block_id]
            self._res_members[m.block_id] = key
            self._walk_res_log.append(m.block_id)
        self._note_reserved()

    def _note_reserved(self) -> None:
        c = self.counters
        c.reserved_rows = sum(len(rows) for rows, _ in self._res.values())
        c.reserved_rows_peak = max(c.reserved_rows_peak, c.reserved_rows)

    def _note_unit_progress(self, blocks) -> None:
        """Copy progress of the units ``blocks`` belong to."""
        if self.units is None:
            return
        for b in blocks:
            for unit in self.units.unit_of_block(b):
                self._unit_progress[unit.uid] = self.step

    def _draw_row(self, bid: int) -> "KVCacheBlock":
        """The reserved row of ``bid``'s unit that its copy issues into."""
        key = self._res_members.pop(bid)
        rows, todo = self._res[key]
        todo.pop(bid, None)
        row = rows.pop()
        self._res_progress[key] = self.step  # a copy issued: progress
        self._note_unit_progress((self.gpu_pool.blocks[bid],))
        self._res_issued[bid] = key
        if not rows and not todo:
            del self._res[key]
            self._res_progress.pop(key, None)
        return row

    def _unpick(self, blocks) -> None:
        """Picked ``blocks`` get no copy after all: release their reserved
        rows, their holds and their offers."""
        rows: list[KVCacheBlock] = []
        for b in blocks:
            bid = b.block_id
            self._offer_of.pop(bid, None)
            key = self._res_members.pop(bid, None)
            if key is None:
                continue
            held, todo = self._res[key]
            todo.pop(bid, None)
            rows.append(held.pop())
            if not held and not todo:
                del self._res[key]
                self._res_progress.pop(key, None)
        if rows:
            self.cpu_pool.free_blocks(rows)
        self._release_held(blocks)

    def _sweep_reserved(self, tier) -> None:
        """Release reserved rows whose member no longer needs a copy: its
        content changed (generation), it is backed or clean, or its unit was
        lost, or it left the backlog (no copy will draw it). A unit lost or
        fully issued holds no row."""
        released: list[KVCacheBlock] = []
        queued = {b.block_id for b in self.backlog}
        for key in list(self._res):
            rows, todo = self._res[key]
            for bid, gen in list(todo.items()):
                b = self.gpu_pool.blocks[bid]
                if (
                    bid not in queued
                    or tier.generation[bid] != gen or not self._dirty(b)
                    or not self._in_unit(b)
                ):
                    del todo[bid]
                    self._res_members.pop(bid, None)
            extra = len(rows) - len(todo)
            if extra > 0:
                released.extend(rows[len(todo):])
                del rows[len(todo):]
            if not rows and not todo:
                del self._res[key]
                self._res_progress.pop(key, None)
        if released:
            self.cpu_pool.free_blocks(released)
        self._note_reserved()

    def _release_stalled(self) -> None:
        """Liveness: a started unit whose copies made no
        progress (nothing issued or finished for it) for
        ``_hold_stall_steps`` walker steps, and that has NO copy in flight
        (the pipe stalled for it: credits never returned), gives up its
        start: its pins and reserved rows are released,
        its queued members leave the backlog, its landed rows are released
        (an abandoned fragment), and it is not restarted while a copy of it
        is still in flight. A reclaim of its members is a missed copy."""
        limit = self._hold_stall_steps()
        stalled = [
            key for key in self._res
            if self.step - self._res_progress.get(key, self.step) >= limit
            and not self._key_in_flight(key)
        ]
        for key in stalled:
            rows, todo = self._res.pop(key)
            self._res_progress.pop(key, None)
            for bid in [b for b, k in self._res_issued.items() if k == key]:
                del self._res_issued[bid]
            members = set(todo)
            for bid in members:
                self._res_members.pop(bid, None)
            blocks = [self.gpu_pool.blocks[bid] for bid in members]
            uids = {
                u.uid for b in blocks for u in self.units.unit_of_block(b)
            } if self.units is not None else set()
            held = [b for b in blocks if b.block_id in self._held_gpu]
            self.counters.demote_held_released += len(held)
            self._release_held(held)
            self.backlog = [b for b in self.backlog if b.block_id not in members]
            if rows:
                self.cpu_pool.free_blocks(rows)
            for uid in uids:
                self.units.abandon(uid)
                self._started.discard(uid)
        if stalled:
            self._note_reserved()
        if self.units is not None:
            self._release_stalled_units(limit)

    def _release_stalled_units(self, limit: int) -> None:
        """The per-unit half of the stall
        release. A unit assembling (holding landed, unpublished rows) that
        has no reserved member (a reservation's own stall release covers
        those) and no member copy in flight, and made no copy progress for
        ``limit`` walker steps, gives up its start as a stalled reservation
        does: its landed rows are released (handed to a co-owner still
        assembling, else an abandoned fragment), its queued members leave the
        backlog unpinned, and the walker restarts it when it meets it again.
        Reached when ``_sweep_reserved`` drops a reservation whose unit
        survives: a CoW hash move (``BlockPool.move_block_hashes``) carried
        its last reserved member's key to a block the running request keeps,
        outside the reactive window. The timeout frees its staged rows and its
        MAX_ASSEMBLING slot while that block is held."""
        units = self.units
        live = set(units.assembling_uids())
        for uid, since in list(self._unit_progress.items()):
            if (
                uid not in units.units or units.is_published(uid)
                or units.is_abandoned(uid)
                or (uid not in live and self.step - since >= limit)
            ):
                del self._unit_progress[uid]
        # Only a unit past the limit is judged (the common walk stops here).
        due = sorted(
            uid for uid in live
            if self.step - self._unit_progress.setdefault(uid, self.step) >= limit
        )
        if not due:
            return
        blocks = self.gpu_pool.blocks
        busy = {
            u.uid for bid in self._res_members
            for u in units.unit_of_block(blocks[bid])
        }
        busy.update(
            u.uid for t in self.in_flight.values()
            for u in units.unit_of_block(t.block)
        )
        released: list[KVCacheBlock] = []
        dropped: set[int] = set()  # their queued members, filtered once
        for uid in due:
            unit = units.units.get(uid)
            if (
                uid in busy or unit is None
                or units.is_published(uid) or units.is_abandoned(uid)
            ):
                continue
            members = units.gpu_members(unit)
            if any(m.block_id in self.in_flight for m in members):
                continue
            dropped.update(m.block_id for m in members)
            held = [m for m in members if m.block_id in self._held_gpu]
            self.counters.demote_held_released += len(held)
            released.extend(held)
            units.abandon(uid)
            self._started.discard(uid)
            del self._unit_progress[uid]
        if dropped:
            self.backlog = [b for b in self.backlog if b.block_id not in dropped]
        self._release_held(released)

    def _key_in_flight(self, key: int) -> bool:
        """A copy of reservation ``key``'s unit is in flight: one it issued,
        or any GPU member of the units its queued members belong to."""
        if any(
            k == key and bid in self.in_flight
            for bid, k in self._res_issued.items()
        ):
            return True
        if self.units is None or not self.in_flight:
            return False
        _, todo = self._res[key]
        seen: set = set()
        for bid in todo:
            for u in self.units.unit_of_block(self.gpu_pool.blocks[bid]):
                if u.uid in seen:
                    continue
                seen.add(u.uid)
                if any(
                    m.block_id in self.in_flight
                    for m in self.units.gpu_members(u)
                ):
                    return True
        return False

    def _release_reserved_all(self) -> None:
        rows = [r for held, _ in self._res.values() for r in held]
        self._res.clear()
        self._res_members.clear()
        self._res_progress.clear()
        self._res_issued.clear()
        if rows:
            self.cpu_pool.free_blocks(rows)
        self._note_reserved()

    def _note_skip(self, block: "KVCacheBlock", cause: str) -> None:
        if self.units is not None:
            for unit in self.units.unit_of_block(block):
                self.units.note_skip(unit, cause, block)

    def _met_members(
        self, block: "KVCacheBlock", *, cached: bool = True, picked_ids=(),
        owners_out: list | None = None,
    ) -> list["KVCacheBlock"]:
        """What the walk (and the admission mirror) takes as the unit of a
        met block: its owners' GPU members (``_unit_members``), or with
        ``SHARED_ROW_LONE`` on, the block alone when more than one unit owns
        it AND the owners' union would never fit the host (``_unit_rows`` of
        the owners and their members over ``_host_capacity``: the
        ``never_fit`` test of ``_start_verdict``). Such a union, for a page
        every live unit shares, was refused whole, took every owner's GPU
        members out of the step's walk and stamped every owner's loss cause.
        Any union that fits (a session's predecessor and successor sharing
        their prefix, a few forks) fans out exactly as with the switch off.
        A shared row restores nothing by itself: each owner is a lookup
        source only once host-complete (``publish_unit``). Copied alone it
        lands once and every owner it completes publishes; an owner it
        leaves incomplete holds the row (``hold_unpublished``) without an
        assembly slot (``_active_units``) until it publishes or a co-owner's
        publication makes the row visible.

        Owners that can never start together (``_too_wide``) but would fit
        the host are met as one of them (``_one_owner``). ``owners_out``
        receives the owners met."""
        if self.units is None:
            return [block] if cached else []
        members = (
            self._unit_members(block) if cached
            else self._unit_members_uncached(block)
        )
        if getattr(self, "shared_row_lone", False):
            owners = self.units.unit_of_block(block)
            if len(owners) > 1:
                order = [block] + [m for m in members if m is not block]
                if self._unit_rows(owners, order) > self._host_capacity():
                    if cached:  # the walk's own take, not the gate's mirror
                        self._lone_owners.update(u.uid for u in owners)
                    return [block]
        owners = self.units.unit_of_block(block)
        if (
            len(owners) > 1 and self._too_wide(len(members))
            and any(m is block for m in members)
            and self._too_wide(self._sources(members, picked_ids))
            and self._unit_rows(owners, members) <= self._host_capacity()
        ):
            owners = self._one_owner(owners)
            members = self.units.gpu_members(owners[0])
        if owners_out is not None:
            owners_out[:] = owners
        return members

    def _is_unit_page(self, block: "KVCacheBlock") -> bool:
        """``block`` is the GPU copy its owners' members resolve to, not a
        duplicate of it."""
        return any(self.units._gpu_block(k) is block for k in self._gpu_keys(block))

    def _sources(self, members, picked_ids=()) -> int:
        """The ``members`` still to copy that the hold budget pays for: free,
        or off the free queue by the tier's pin alone (``_walk_aggr`` counts
        the same)."""
        return sum(
            1 for m in members
            if (m.ref_cnt == 0 or (m.ref_cnt == 1 and m.block_id in self._held_gpu))
            and m.block_id not in picked_ids
            and m.block_id not in self.in_flight
            and m.block_id not in self._res_members
            and self._dirty(m)
        )

    def _too_wide(self, sources: int) -> bool:
        """An owner set with ``sources`` copy sources to hold can never start:
        the hold cap is one unit's worth. A session's turns share a page and
        each keep ~150 pages of their own, so about ten uncopied turns met
        together were refused ``held_capped`` on every walk, with the copy
        pipeline idle, and counted as judged: the walk then passed over the
        pages of any one of them at the head of the GPU free queue, and the
        next allocation reclaimed those uncopied (box run 12-22)."""
        # Preserve mode (Hy4) starts a waiting head's victims past the cap.
        return not self._preserve_units and sources > self._hold_cap()

    def _one_owner(self, owners: list) -> list:
        """The one of ``owners`` a block they share is copied with (the oldest
        that has not given up its start): the copy serves every owner."""
        for u in owners:
            if not self.units.is_abandoned(u.uid):
                return [u]
        return owners[:1]

    def _unit_members(self, block: "KVCacheBlock") -> list["KVCacheBlock"]:
        if self.units is None:
            return [block]
        memo = self._members_memo.get(block.block_id)
        if memo is not None:
            return memo
        out = self._unit_members_uncached(block)
        self._members_memo[block.block_id] = out
        return out

    def _unit_members_uncached(self, block: "KVCacheBlock") -> list["KVCacheBlock"]:
        out: list[KVCacheBlock] = []
        seen: set[int] = set()
        for unit in self.units.unit_of_block(block):
            for member in self.units.gpu_members(unit):
                if member.block_id not in seen:
                    seen.add(member.block_id)
                    out.append(member)
        return out or [block]

    def _walk_order(self, node, step_seen: set, picked: list, picked_ids: set):
        """``(order, n_order, entry, agg)`` for the met ``node``: what
        ``_met_members`` and the walk's ``order`` give, kept per owner set.
        ``order`` is the met block then the unit's members ``take`` can act
        on (state-DIRTY, not picked, not in flight), in the unit's member
        order: every other member is a no-op in ``take``, ``copies``, the
        ``fresh`` scan and the ``again`` re-check (``dirty_order`` for the
        two readers that also see the picked ones). ``n_order``: the true
        length of the full order (the ``lone`` test). ``agg``: what
        ``_start_verdict`` reads of the members it would otherwise scan
        ``(GPU rows, first reserved key, a copy in flight)``. ``entry`` is
        None when not memoized: ``order`` is then the full one.

        A member's state changes in a walk only when a host row loses its
        key (``_walk_forget`` from ``_alloc_rows``; ``room`` applying a plan
        clears the memo) or when a unit is lost doing it (the table's
        sizes). Reservations and picks are followed from the walk's logs;
        copies in flight, landings, registrations and GPU changes are
        outside the walk."""
        owners = self.units.unit_of_block(node)
        entry = self._walk_entry(owners, picked, picked_ids) if owners else None
        wide = (
            entry is not None and len(owners) > 1
            and len(entry.host_ids) + entry.gpu_rows <= self._host_capacity()
            and self._too_wide(self._walk_aggr(entry)[6])
        )
        if wide and node.block_id in entry.idset:
            wide = False
            owners = self._one_owner(owners)
            entry = self._walk_entry(owners, picked, picked_ids)
        if entry is None:
            members = self._met_members(node, picked_ids=picked_ids)
            order = [node] + [m for m in members if m is not node]
            if len(order) > 1:
                step_seen.update(m.block_id for m in order)
            return order, len(order), None, None
        idset = entry.idset
        bid = node.block_id
        res, infl = self._res_members, self.in_flight
        inside = bid in idset
        # The met block first, then ``act`` without it: list slices (C copies),
        # not a per-member filter, so a judgment of a large owner set costs no
        # Python work per member (swarm: a prefix every seat shares).
        act = entry.act
        at = self._walk_aggr(entry)[5].get(bid) if inside else None
        order = [node] + (act if at is None else act[:at] + act[at + 1:])
        n_order = len(entry.members) + (0 if inside else 1)
        if bid in res:
            key = res[bid]
        elif entry.res_first is not None:
            key = res[entry.members[entry.res_first].block_id]
        else:
            key = None
        agg = (
            entry.gpu_rows + (0 if inside else int(bid in infl or self._dirty(node))),
            key,
            entry.infl_any or (not inside and bid in infl),
        )
        if getattr(self, "shared_row_lone", False) and len(owners) > 1:
            # ``_met_members``' lone-row test (``_unit_rows`` of the owners).
            if len(entry.host_ids) + agg[0] > self._host_capacity():
                self._lone_owners.update(u.uid for u in owners)
                order, n_order = [node], 1
        if self._unit_memo_check:
            self._walk_check(node, order, n_order, entry, agg, picked_ids)
        if n_order > 1:
            # A duplicate copy of a page of owners that never start together
            # is refused with all of them: that judges none of them.
            if not entry.seen and not wide:
                step_seen.update(idset)
                entry.seen = True
            step_seen.add(bid)
        return order, n_order, entry, agg

    def _walk_entry(self, owners, picked: list, picked_ids: set):
        """The walk's ``_WalkUnit`` of ``owners``, caught up with the walk's
        picks and reservations (None: ``_walk_build``)."""
        units = self.units
        fp = (len(units.units), len(units._key_units))
        memo = self._walk_units
        if fp != self._walk_fp:
            memo.clear()
            self._walk_fp = fp
        ident = tuple(u.uid for u in owners)
        entry = memo.get(ident)
        if entry is None:
            entry = self._walk_build(owners, picked, picked_ids)
            if entry is None:
                return None
            memo[ident] = entry
            self.memo_builds += 1
        else:
            self.memo_hits += 1
        idset = entry.idset
        if entry.pk_cur < len(picked):
            new = {
                b.block_id for b in picked[entry.pk_cur:] if b.block_id in idset
            }
            entry.pk_cur = len(picked)
            if new:
                entry.act = [m for m in entry.act if m.block_id not in new]
                entry.act_ver += 1
        log = self._walk_res_log
        if entry.res_cur < len(log):
            for b in log[entry.res_cur:]:
                if b in idset:
                    p = entry.pos[b]
                    if entry.res_first is None or p < entry.res_first:
                        entry.res_first = p
            entry.res_cur = len(log)
        return entry

    def _walk_build(self, owners, picked: list, picked_ids: set):
        """The ``_WalkUnit`` of ``owners`` now (None: none of them has a GPU
        member, the caller takes the full path)."""
        units, tier = self.units, self.tier
        members, ids, host, ukeys = units.owner_set_view(owners, self._walk_gpu_of)
        if not members:
            return None
        hub = getattr(tier, "_index_hub", None)
        use_hub = self._walk_hub_dirty and hub is not None and hub.active
        if use_hub:
            if hub._has_pending or tier.acked_step != hub._last_acked_step:
                hub.flush()
            wd = hub._walker_dirty
            dirty = list(compress(members, map(wd.__getitem__, ids)))
            if _kts._STEPCOST_PARITY:
                tc = tier.counters
                saved = (tc.backing_unproven, tc.backing_foreign)
                ref_dirty = [
                    m for m in members if tier.state(m) is BlockState.DIRTY
                ]
                tc.backing_unproven, tc.backing_foreign = saved
                if [m.block_id for m in dirty] != [
                    m.block_id for m in ref_dirty
                ]:
                    raise AssertionError(
                        f"_walk_build hub-dirty parity diverged: "
                        f"got={[m.block_id for m in dirty]} "
                        f"ref={[m.block_id for m in ref_dirty]}"
                    )
        else:
            dirty = [m for m in members if tier.state(m) is BlockState.DIRTY]
        entry = _WalkUnit(
            owners, members, ids,
            dirty,
            host, ukeys,
        )
        infl = self.in_flight
        rows = infl.keys() & entry.idset
        entry.infl_any = bool(rows)
        if use_hub:
            rows.update(m.block_id for m in dirty)
        else:
            rows.update(m.block_id for m in entry.dirty if self._dirty(m))
        entry.gpu_rows = len(rows)
        entry.act = [
            m for m in entry.dirty
            if m.block_id not in picked_ids and m.block_id not in infl
        ]
        entry.pk_cur = len(picked)
        entry.res_first = min(
            map(entry.pos.__getitem__, self._res_members.keys() & entry.idset),
            default=None,
        )
        entry.res_cur = len(self._walk_res_log)
        return entry

    def _walk_aggr(self, entry):
        """``(copies, fresh, fresh_pos, free, ready, act_pos, sources)`` over
        ``entry.act``: how many members ``copies`` counts, the members
        ``_start_verdict``'s ``fresh`` holds (in ``act`` order) and their
        positions, how many of those pin a free GPU block (``free_members``),
        whether all of them are ready or a live frontier (``_issues_whole``),
        each ``act`` member's position, and how many of ``fresh`` the hold
        budget pays for (``_sources``).

        Every judgment of an owner set reads these over the same members: a
        duplicate-key twin of a prefix every seat shares maps to every seat's
        units, so the walk judged one owner set of tens of thousands of
        members once per twin and re-read every member's tier state each time
        (the 24-agent swarm's 50-500 s steps). In a walk ``act`` changes only
        with a pick (``act_ver``), ``fresh`` with a reservation (the walk's
        reservation log) and ``free`` with a hold (``_held_gpu`` only grows
        in a walk); a member's tier state only when a host row loses its key,
        which drops the entry (``_walk_forget``, ``room``)."""
        key = (entry.act_ver, len(self._walk_res_log), len(self._held_gpu))
        if entry.agg_key == key:
            return entry.agg
        tier = self.tier
        res, held = self._res_members, self._held_gpu
        ncopy = nfree = nheld = 0
        ready = True
        fresh: list = []
        for m in entry.act:
            if not self._dirty(m):
                continue
            ok = tier.is_ready(m)
            ncopy += ok
            if m.block_id in res:
                continue
            fresh.append(m)
            if m.block_id in held:
                nheld += m.ref_cnt <= 1
            elif m.ref_cnt == 0:
                nfree += 1
            if ready and not (ok or tier.is_frontier(m)):
                ready = False
        entry.agg = (
            ncopy, fresh, {m.block_id: i for i, m in enumerate(fresh)}, nfree,
            ready, {m.block_id: i for i, m in enumerate(entry.act)},
            nfree + nheld,
        )
        entry.agg_key = key
        return entry.agg

    def _walk_fresh(self, node, entry):
        """``(need, (fresh, free, ready))`` of the judgment of ``node`` against
        its memo ``entry``: ``copies(order)`` and ``_start_verdict``'s fresh
        members, free pins and readiness, from ``_walk_aggr`` and the met
        block's own state (it leads ``order``)."""
        tier = self.tier
        ncopy, fresh_a, fpos, nfree, ready, apos, _ = self._walk_aggr(entry)
        bid = node.block_id
        self._fresh_from = (bid, entry, entry.agg_key)
        if bid in apos:  # ``node`` is in ``act``: counted there
            need = ncopy
        else:
            need = ncopy + int(
                bid not in self.in_flight and self._dirty(node)
                and tier.is_ready(node)
            )
        at = fpos.get(bid)
        if at is not None:
            fresh = [node] + fresh_a[:at] + fresh_a[at + 1:]
        elif (
            bid not in self.in_flight and bid not in self._res_members
            and self._dirty(node)
        ):
            fresh = [node] + fresh_a
            nfree += int(node.ref_cnt == 0 and bid not in self._held_gpu)
            ready = ready and (tier.is_ready(node) or tier.is_frontier(node))
        else:
            fresh = list(fresh_a)
        return need, (fresh, nfree, ready)

    def _walk_check(self, node, order, n_order, entry, agg, picked_ids) -> None:
        """Tests: the memoized answer against the full computation."""
        tier = self.tier
        owners: list = []
        full = self._met_members(node, picked_ids=picked_ids, owners_out=owners)
        order_f = [node] + [m for m in full if m is not node]
        if n_order == 1 and len(order_f) == 1:
            return  # the lone-row branch (or a one-block unit)
        infl, res = self.in_flight, self._res_members
        bid = node.block_id
        want = [bid] + [
            m.block_id for m in order_f[1:]
            if tier.state(m) is BlockState.DIRTY
            and m.block_id not in picked_ids and m.block_id not in infl
        ]
        assert owners == entry.owners, (bid, len(owners), len(entry.owners))
        host: set[int] = set()
        for u in owners:
            host.update(b.block_id for b in self.units.host_members(u))
        rows = sum(1 for m in order_f if m.block_id in infl or self._dirty(m))
        key = next((res[m.block_id] for m in order_f if m.block_id in res), None)
        any_infl = any(m.block_id in infl for m in order_f)
        got = [m.block_id for m in order]
        assert (
            got == want and n_order == len(order_f) and host == entry.host_ids
            and agg == (rows, key, any_infl)
        ), (bid, got, want, n_order, len(order_f), agg, (rows, key, any_infl))

    def _walk_check_fresh(self, node, order, need, fresh_agg, need_f, picked_ids):
        """Tests: ``_walk_fresh`` against the full computation over ``order``."""
        tier = self.tier
        fresh = [
            m for m in order
            if m.block_id not in picked_ids and m.block_id not in self.in_flight
            and m.block_id not in self._res_members and self._dirty(m)
        ]
        free = sum(
            1 for m in fresh if m.ref_cnt == 0 and m.block_id not in self._held_gpu
        )
        ready = all(tier.is_ready(m) or tier.is_frontier(m) for m in fresh)
        got = ([m.block_id for m in fresh_agg[0]], fresh_agg[1], fresh_agg[2])
        assert need == need_f and got == ([m.block_id for m in fresh], free, ready), (
            node.block_id, need, need_f, got[1:], (free, ready)
        )

    def _walk_forget(self, keys) -> None:
        """Host rows holding ``keys`` are about to lose them: drop the memo
        entries whose members those keys back (a GPU block carrying one) or
        whose owners' host rows they are."""
        memo = self._walk_units
        if not memo or not keys:
            return
        keys = set(keys)
        gpu = self.gpu_pool.cached_block_hash_to_block
        hit = {b.block_id for k in keys for b in gpu.get_blocks(k)}
        for ident in [
            k for k, e in memo.items()
            if not e.ukeys.isdisjoint(keys) or not e.idset.isdisjoint(hit)
        ]:
            del memo[ident]

    def _dirty_ref(self, block: "KVCacheBlock") -> bool:
        """Full-scan reference ``_dirty`` predicate."""
        tier = self.tier
        return tier.is_dirty(block) and not tier.shadowed_twin(block)

    def _dirty(self, block: "KVCacheBlock") -> bool:
        """DIRTY and not a shadowed duplicate-key twin
        (``BlockTierState.shadowed_twin``): the walker's copy predicate and the
        gate's. A non-canonical twin's copy would only supersede the canonical
        twin's host copy and re-dirty it (an endless re-copy pair); the
        canonical twin keeps the key's restore point."""
        tier = self.tier
        hub = getattr(tier, "_index_hub", None)
        if hub is not None and hub.active:
            got = hub.is_walker_dirty(block)
            if _kts._STEPCOST_PARITY:
                tc = tier.counters
                saved = (tc.backing_unproven, tc.backing_foreign)
                ref = self._dirty_ref(block)
                tc.backing_unproven, tc.backing_foreign = saved
                if got != ref:
                    raise AssertionError(
                        f"dirty index parity diverged bid={block.block_id}: "
                        f"got={got} ref={ref}"
                    )
            return got
        return self._dirty_ref(block)

    def _protected(self, block: "KVCacheBlock") -> bool:
        """A reclaim destroys eligible content without current host backing
        (a shadowed duplicate-key twin destroys none, ``_dirty``)."""
        tier = self.tier
        # Hy4 must preserve a recorded dependency across a delayed writer ack.
        # Other layouts gate only content the walker can copy.
        return self._dirty(block) and (
            self._preserve_units or tier.is_ready(block)
        )

    # -- accounts ------------------------------------------
    def account_running(
        self,
        coordinator: Any,
        empty_blocks: Sequence[Sequence[Any]],
        running: Sequence["Request"],
        num_scheduled: "dict[str, int]",
        *,
        token_budget: int,
        max_model_len: int,
        num_spec_tokens: int = 0,
        num_lookahead_tokens: int = 0,
        sampled_per_step: int = 1,
        long_prefill_threshold: int = 0,
        input_budget: int | None = None,
        draft_slots: int = 0,
        kv_holders: Sequence["Request"] = (),
    ) -> int:
        """Exact ``H_run``: the blocks the running requests allocate in the
        NEXT scheduler step, in running order, from the allocator's own
        accounting (``coordinator.get_num_blocks_to_allocate``), taken after
        this step's allocation is in the block table and before
        ``_update_after_schedule`` advances the requests.

        Per request: ``projected`` = computed + scheduled now (tokens whose
        slots exist); the known length grows by the one token this step
        samples when it reaches the end of the known tokens; the next chunk
        is that length (+ drafts) less ``projected``, capped as the scheduler
        caps it (long-prefill threshold, input budget, model length) and by
        the step token budget shared in running order. Per-request
        alignment, spec/lookahead slots, CoW and recurrent rotation come from
        the group managers. It over-estimates only where the scheduler would
        shrink a chunk (mamba block-aligned split, encoder inputs) or drafts
        are rejected; it never under-estimates.
        """
        # Lane 1 (RUNNING) reads the running requests and
        # the coordinator of the step just scheduled (the ``running_ready``
        # input; the copy scheduler polls them at the next walk).
        self._running_reqs = tuple(running)
        self._coordinator = coordinator
        # This step's write frontiers, before any early return: the
        # running requests' and the KV-holding waiters' (a parked
        # streaming session resumes writing its own table in place). Lane 1
        # and H_run read ``running`` only.
        self.note_frontiers(coordinator, (*running, *kv_holders))
        # Exact H_run only matters when the free pool is near the bound: with
        # the free blocks above the conservative estimate plus every pin the
        # walker could make this step, the estimate and the exact value stop
        # nothing differently.
        if self.gpu_pool is not None:
            bound = self.reserve + len(running) * self.alignment_groups
            if (
                self.gpu_pool.get_num_free_blocks()
                >= bound + max(self.credits_d, 0) + 1
            ):
                self.counters.h_run_skipped += 1
                self.h_run = None
                self.headroom_now = bound
                return bound
        budget = token_budget
        # The NEXT step's budgets, shared across requests in running order as
        # the scheduler shares them: callers pass the full per-step
        # limits, never the remainder of the step that just finished
        # scheduling (that is 0 after a long prefill).
        inputs = input_budget
        total = 0
        for req in running:
            if budget <= 0 or (inputs is not None and inputs <= draft_slots):
                break
            scheduled = num_scheduled.get(req.request_id, 0)
            projected = req.num_computed_tokens + scheduled
            known = req.num_tokens + req.num_output_placeholders
            samples = int(
                sampled_per_step > 0 and scheduled > 0 and projected >= known
            )
            want = (
                known
                + samples * sampled_per_step
                + (num_spec_tokens if samples else 0)
                - projected
            )
            if 0 < long_prefill_threshold < want:
                want = long_prefill_threshold
            want = min(want, budget)
            if inputs is not None:
                want = min(want, inputs - draft_slots)
            want = min(want, max_model_len - projected - sampled_per_step)
            if want <= 0:
                continue
            budget -= want
            if inputs is not None:
                inputs -= want
            main = projected + want
            total += coordinator.get_num_blocks_to_allocate(
                request_id=req.request_id,
                num_tokens=min(main + num_lookahead_tokens, max_model_len),
                new_computed_blocks=empty_blocks,
                num_encoder_tokens=0,
                total_computed_tokens=projected,
                num_local_computed_tokens=projected,
                num_tokens_main_model=main,
                prefill_end=max(req.num_prompt_tokens, req.num_tokens - 1),
            )
        self.h_run = total
        self.headroom_now = total
        return total

    def note_frontiers(self, coordinator: Any, running: Sequence["Request"]) -> None:
        """The write frontiers of ``running`` (the running
        requests and the KV-holding waiters, which may resume writing their
        own tables), replaced every scheduler step
        (``account_running``), so a finished request, or a preempted one that
        gave up its table, leaves none behind. Per request and KV group: every
        non-null block from the first position not yet written on every rank
        (``num_computed_tokens`` less the in-flight tokens of an async step)
        on, and always the last non-null block (a recurrent state written in
        place). These are never copy sources (``BlockTierState.is_ready``):
        GRACE / PREEMPT offers and the reactive unit expansion inherit lane
        1's rule, and a unit's key resolves to a twin off the frontier
        (``UnitTable._gpu_block``). The set is small (the tail page, plus
        lookahead / speculative slots, per group and running request).

        A frontier needs its writer's reference: a block table always holds
        one, so a frontier member is referenced, outside the free queue and
        never a victim; it costs a waiting head nothing and starves no
        escape. ``BlockTierState.is_frontier`` (on the set AND referenced) is
        the one predicate for the copy gate (``is_ready``), the unit's twin
        pick (``UnitTable._gpu_block``) and this waiver. A unit whose only
        not-ready members are such referenced frontier members counts as
        whole for the head-floor waiver (``_issues_whole``): its
        free members issue now and the frontier member waits in the backlog
        behind a referenced (uncharged) hold until its writer moves on or the
        stall release gives the start up. A block released after the frontier
        was taken (a writer that finished without a grace; the admission gate
        runs before ``account_running`` rebuilds the set) is ref 0, no longer
        written and ready (``BlockTierState.is_ready``), so its unit keeps its
        gate protection for that step, and its key keeps
        resolving to it, not to a twin.

        Block tables are positional: index = position //
        block_size, with null blocks where a group dropped one (sliding
        window, Mamba align). Every keyed manager keeps that layout; a
        compacting manager would need its own frontier."""
        if self.gpu_pool is None or self.gpu_pool.tier is None:
            return
        live: set[int] = set()
        # RecoverSSM ring slots sit in the same tables with their own numbering (page x slots + slot): their ids name
        # no block of this pool, and their pages are never hashed, so never copied.
        own = getattr(self.gpu_pool, "_weak_self", None)
        managers = getattr(coordinator, "single_type_managers", ())
        sizes = []
        for m in managers:
            # Tokens per table entry (0 = unknown: the whole table is live).
            sizes.append(getattr(m, "block_size", None) or getattr(
                m, "group_block_size", 0
            ) or 0)
        for req in running:
            written = max(
                0,
                int(getattr(req, "num_computed_tokens", 0) or 0)
                - int(getattr(req, "num_in_flight_tokens", 0) or 0),
            )
            for g, blocks in enumerate(coordinator.get_blocks(req.request_id)):
                last = len(blocks) - 1
                while last >= 0 and blocks[last].is_null:
                    last -= 1
                if last < 0:
                    continue
                size = sizes[g] if g < len(sizes) else 0
                # A group of unknown page size: all of its blocks.
                start = written // size if size else 0
                for b in blocks[min(start, last):]:
                    pool = getattr(b, "pool", None)
                    if not b.is_null and (pool is None or own is None or pool is own):
                        live.add(b.block_id)
        self.gpu_pool.tier.live_ids = frozenset(live)

    def account_quarantine(self, abandoned_loads: int = 0) -> None:
        """Quarantined storage: copies of an older epoch still in flight plus
        abandoned loads' destinations; released as each completes."""
        stale = sum(
            len(t.tickets) for t in self.txns.values() if t.epoch != self.epoch
        )
        c = self.counters
        c.quarantine = stale + abandoned_loads
        c.quarantine_peak = max(c.quarantine_peak, c.quarantine)

    # -- walker -------------------------------------------------------------
    def select(self, step: int, num_running: int) -> list["KVCacheBlock"]:
        """Blocks to demote this step (touched and marked demoting through
        ``begin_demote``). The caller allocates their host blocks right after
        and must call ``issue`` with the store event."""
        t0 = time.perf_counter()
        self._note_episode(step)
        units = self.units
        scoped = units is not None and getattr(units, "_incr_candidates", False)
        if scoped:
            units.begin_incr_scope()
        try:
            picked = self._select(step, num_running)
        finally:
            if scoped:
                units.end_incr_scope()
        self.counters.select_us += int((time.perf_counter() - t0) * 1e6)
        # Only copies that can free a victim for a waiter
        # (reactive and repair: sources in the free queue) are a progress
        # source for the gate. A grace / preempt / lane-1 copy's source is
        # referenced and stays so: with nothing running it frees nothing, and
        # counting it held a waiter for as long as grace copies ran (a
        # replayed wait of 9 steps > IDLE_BREAK_STEPS + 1). Nor is a re-copy
        # of content already landed once (``_breaker_progress``).
        if (
            num_running == 0
            and not any(self._breaker_progress(b.block_id) for b in picked)
            and not any(self._breaker_progress(bid) for bid in self.in_flight)
            and not self.promote_dma
        ):
            self.idle_steps += 1
        else:
            self.idle_steps = 0
            self._idle_fresh.clear()
        return picked

    def _breaker_progress(self, block_id: int) -> bool:
        """A copy of ``block_id`` keeps the idle breaker from firing: it is
        gate-relevant (``_gate_relevant``) and not a re-copy. A re-copy is a
        copy of content whose earlier reactive / repair copy already landed and
        was displaced while the source stayed on the GPU: it frees nothing the
        head can use that the first landing did not, so it is not progress.
        Only a landing in the head's waiting episode counts
        (``_note_episode``), and only when it covered every key the block
        carries now (a copy that lands a new alias publishes a prefix the
        host never had: progress)."""
        if not self._gate_relevant(block_id):
            return False
        return not self._recopy(block_id, self._landed)

    def _recopy(self, block_id: int, memo: dict) -> bool:
        """A copy of ``block_id`` is a re-copy by landing memo ``memo``:
        its current content landed in the head's waiting episode under every
        key it carries now (``_breaker_progress``)."""
        rec = memo.get(block_id)
        if rec is None or rec[0] != self.tier.generation[block_id]:
            return False
        start = self._ep_start
        if start is None or rec[2] < start:
            return False  # landed before this head waited
        return self._gpu_keys(self.gpu_pool.blocks[block_id]) <= rec[1]

    def _note_episode(self, step: int) -> None:
        """The current blocked head's deficit episode, for the
        breaker's re-copy history. The head is the record that counted a
        demotion wait most recently (admission stops at the first request
        that cannot go), the oldest record on a tie: another waiter polled in
        the same pass, or coming and going, never takes it over.
        A stale record (a request no longer reached) keeps only its
        backstop: it stops counting waits, so it is not the head and never
        anchors another head's history (a stale oldest record
        made a new head's repair a re-copy). The episode starts with the
        head's current run of consecutive counted waits; the real-shortfall
        pass-through continues a run (the retry waits in the same pass), a
        gap of passes starts a new one (``_wait``'s run rule).

        Known limit (accepted): two waiters that
        count waits on alternate passes each restart their run every time, so
        every re-copy is progress and the re-copy breaker never fires for
        them. Each is still released by the total-wait backstop
        (``escape_after * batches * 2`` counted waits), no worse than the
        base; FCFS admission rarely alternates heads."""
        born = self._born
        waits = self._waits
        for rid, rec in waits.items():
            seen = born.get(rid)
            if seen is None or seen[0] is not rec:
                born[rid] = [rec, step, step, rec[1]]
            elif rec[1] != seen[3]:
                if rec[1] - seen[3] > 1:
                    seen[2] = step  # not consecutive: a new deficit episode
                seen[3] = rec[1]
        if len(born) > len(waits):
            for rid in [r for r in born if r not in waits]:
                del born[rid]
        head = None
        for seen in born.values():
            if step - seen[3] > 1:
                # It counted no wait on this pass or the one
                # before (``_waiting_now``'s rule): not the current blocked
                # head, even as the only record. No head: no re-copy history.
                continue
            if head is None or (seen[3], -seen[1]) > (head[3], -head[1]):
                head = seen
        self._ep_start = None if head is None else head[2]

    def _gpu_keys(self, block: "KVCacheBlock") -> set:
        """Every key GPU ``block`` carries now (primary and aliases)."""
        keys = set(self.gpu_pool.cached_block_hashes_by_block.get(block.block_id, ()))
        if block.block_hash is not None:
            keys.add(block.block_hash)
        return keys

    def _landed_keys(self, block: "KVCacheBlock", cid: int) -> frozenset:
        """The keys of GPU ``block`` the host holds in a copy of content
        ``cid`` (what its landing published, plus any older same-content
        copy's keys)."""
        host = self.cpu_pool.cached_block_hash_to_block
        src = self.tier.host_src
        return frozenset(
            k for k in self._gpu_keys(block)
            if any(src.get(h.block_id) == cid for h in host.get_blocks(k))
        )

    def _gate_relevant(self, block_id: int) -> bool:
        """A copy of ``block_id`` is gate progress: reactive (no copy-queue
        offer) or a REPAIR copy (its source is free, ref 0)."""
        offer = self._offer_of.get(block_id)
        if offer is None:
            return True
        from vllm.merlin.kv_host_tier_iface import CopyLane

        return offer.lane is CopyLane.REPAIR

    def gate_idle(self) -> bool:
        """No progress source for a demotion wait: nothing ran, the
        walker selected nothing and nothing is in flight for IDLE_BREAK_STEPS
        steps. Waiting then only holds the waiters' pins against each other
        (seen as Running 0, Waiting 18, GPU KV 93-96 % held for an hour)."""
        return (
            not (self._preserve_units and self._progress_in_flight())
            and self.idle_steps >= IDLE_BREAK_STEPS
        )

    def _progress_in_flight(self) -> bool:
        """A transfer in flight that is progress for a waiter: a
        restore DMA, or a demotion copy of any lane that is not a re-copy of
        content already landed in the head's waiting episode
        (``_recopy`` over ``_landed_any``). Hy4's preserve mode holds a
        demotion wait without a step bound only while one is in flight. A
        bare ``in_flight`` let a pure re-copy storm (duplicate-key twins
        superseding each other's host copies) hold the head forever:
        ``demoted`` == ``host_superseded``, the breaker and the escape count
        both bypassed. Every lane counts, not only the breaker's
        (``_gate_relevant``): a copy-queue GRACE copy of a still-referenced
        source can release the host row that saves the head's victim, so a
        slow ack of it must not let the head escape first."""
        if self.promote_dma:
            return True
        return any(
            not self._recopy(bid, self._landed_any) for bid in self.in_flight
        )

    def _gate_idle_for(
        self, rid: str, shortfall: int = 0, copyable=None
    ) -> bool:
        """Idle passes before this demand are not a stalled admission.

        Empty-engine or restore waits leave the engine with no running
        requests. Their idle history must not let a newly arriving draw
        (such as a restore allocating destination blocks) bypass demotion
        protection before that draw has supplied its demand hint to the
        walker.

        Off Hy4 (goal 4c) the fresh wait gets the reset only when it would
        have something to wait for: no shortfall, no other wait recorded (a
        churning waiter set must not renew a stalled head's breaker), the
        walker would copy one of its victims (``copyable``: the admission's
        mirror ``protected_victims``; a refused victim breaks at once), and
        once per request per idle stretch (``_idle_fresh``).
        """
        waited = self._waits.get(rid)
        if self._preserve_units:
            if waited is None or self.step - waited[1] > 1:
                self.idle_steps = 0
        elif (
            shortfall <= 0 and waited is None and not self._waits
            and rid not in self._idle_fresh and self.gate_idle()
            and copyable is not None and copyable()
        ):
            self._idle_fresh.add(rid)
            self.idle_steps = 0
        return self.gate_idle()

    def _select(self, step: int, num_running: int) -> list["KVCacheBlock"]:
        self.host_rows = None
        if self.gpu_pool is None:
            return []
        tier = self.tier
        self.account_reclaims()
        self.step = step
        if self.units is not None:
            self.units.step = step
        gcf = self.gc_freeze
        if gcf is not None and not gcf.filled:
            gcf.on_walk(
                step,
                self.units.counters.evict_exclusive_rows > 0
                if self.units is not None
                else self.cpu_pool is not None
                and self.cpu_pool.get_num_free_blocks() == 0,
            )
        self._members_memo.clear()
        self._walk_units = {}
        self._walk_gpu_of = {}
        self._walk_fp = None
        self._walk_res_log = []
        self._walk_abandoned_inflight = None
        self._prune_memos(tier)
        draws, self._demand_victims = self._demand_victims, {}
        self._release_detours = {
            rid: saved for rid, saved in self._release_detours.items()
            if self._waits.get(rid) is saved[0]
        }
        draw_victims = {
            bid: gen
            for victims, _exclude in draws.values()
            for bid, gen in victims.items()
            if tier.generation[bid] == gen
        }
        demanded = [
            self.gpu_pool.blocks[bid] for bid in draw_victims
            if self.gpu_pool.blocks[bid].ref_cnt == 0
            and self._dirty(self.gpu_pool.blocks[bid])
        ]
        demand_ids = {b.block_id for b in demanded}
        # Lookahead: the reserve (the step's reuse) plus per-request edges
        # plus the largest waiting admission. Headroom is
        # what running requests may allocate this step: none without them.
        reach = self.reserve + num_running * self.alignment_groups
        exact, self.h_run = self.h_run, None
        self.headroom_now = None
        if exact is None:
            headroom = reach if num_running > 0 else 0
        else:
            # Exact H_run (``account_running``), not the estimate.
            headroom = exact
            reach = max(reach, exact)
            self.counters.h_run = exact
            self.counters.h_run_peak = max(self.counters.h_run_peak, exact)
        window = reach + self.demand_hint
        demand = self.demand_hint
        self.demand_hint = 0
        if self.units is not None and getattr(self.units, "dup_first", False):
            # The walk's reclaim lookahead
            # (the window loop's ``cap`` below), for the host eviction order,
            # widened by the draws the window does not see: the larger of the
            # escapes' and restores' draws since this walk and the previous
            # one (the next scheduler pass draws as much again). Each dirty
            # block the lookahead meets widens it by one (up to +credits_d):
            # an unready one does not use up the window (the window loop's
            # own growth), and a ready one spends a demotion credit before
            # a twin behind it can be copied again, so the GPU may hand that
            # twin out first (the 3.0.2 ``+ credits_d`` padding, which
            # assumed the whole budget was spent ahead). Unhashed and clean
            # free blocks (``is_ready`` False) never widen it, so a clean
            # queue is not swallowed by a large budget (64 on 2x Qwen4).
            extra = max(self._draws, self._last_draws)
            self._last_draws, self._draws = self._draws, 0
            reach_n = window + extra
            cr = max(self.credits_d, 0)
            if reach_n > 0:
                if cr > 0:
                    q = self.gpu_pool.free_block_queue
                    hub = getattr(tier, "_index_hub", None)
                    got_reach = (
                        hub.free_queue_reach(reach_n, cr)
                        if hub is not None and hub.active
                        else None
                    )
                    if got_reach is not None and not _kts._STEPCOST_PARITY:
                        reach_n = got_reach
                    else:
                        tc = tier.counters
                        saved = (tc.backing_unproven, tc.backing_foreign)
                        limit = reach_n
                        cap = reach_n + cr
                        seen = 0
                        cur = q.fake_free_list_head.next_free_block
                        tail = q.fake_free_list_tail
                        while cur is not None and cur is not tail and seen < limit:
                            seen += 1
                            # At the cap a dirty block no longer widens it: no
                            # tier-state read (17 us a block on CPU) past it.
                            if limit < cap and self._dirty_ref(cur):
                                limit += 1
                            cur = cur.next_free_block
                        if got_reach is not None:
                            tc.backing_unproven, tc.backing_foreign = saved
                            hub.free_tree.verify(q)
                            if got_reach != limit:
                                raise AssertionError(
                                    f"free-queue reach parity diverged: "
                                    f"got={got_reach} ref={limit} "
                                    f"base={reach_n} credits={cr}"
                                )
                            reach_n = got_reach
                        else:
                            reach_n = limit
            elif cr > 0:
                free_n = self.gpu_pool.get_num_free_blocks()
                reach_n = min(cr, max(1, free_n // 4)) if free_n > 0 else 0
            for uid in self.units.note_reclaim_reach(step, reach_n):
                self._df_forced.setdefault(uid)
        # The admission gate judges starts against this walk's headroom.
        self._last_headroom = headroom
        # The waiting head's need since the last walk (the hold budget).
        self._last_head_need, self._head_need = self._head_need, 0
        self._last_stuck, self._stuck = self._stuck, {}

        # The demotion direction's own credits (rows, and
        # bytes per rank when ``bytes_d`` is set); restore DMA does not
        # share them.
        budget = self._d_budget()
        gpu_free = self.gpu_pool.get_num_free_blocks()
        picked: list[KVCacheBlock] = []
        picked_ids: set[int] = set()
        c = self.counters
        # Host rows. A started unit's members draw from its
        # reservation (``_res``). A lone victim's row is counted here
        # (``host_used``) and allocated after the walk; ``host_ok`` idle
        # ownerless rows are known to exist.
        host_used = 0
        host_ok = 0
        capped = False  # ``demote_copy_capped`` latch: once per walk
        # Unit-less picks this walk, the idle rows they may take (none
        # that backs a free GPU twin, ``_backs_free_twin``) known to exist,
        # and the count a scan last fell short of (until the host changes:
        # a plan, or a unit reservation taking rows, resets both).
        fresh_used = 0
        fresh_ok = 0
        fresh_short: int | None = None
        fresh_ids: set[int] = set()
        # An unsatisfied ``UnitTable.plan`` is the same answer until the table
        # moves (``plan_state``): (displace, units, state) -> the smallest
        # shortfall (rows wanted beyond the idle ones) it fell short of. A
        # full host with no row this lane may displace used to plan again for
        # every offer and lone victim of the walk (1024 a step, ~40 ms each:
        # steps of tens of seconds under a sustained fill). One walk, never
        # kept across steps.
        short_plans: dict[tuple, int] = {}
        # Room-plan cap (``MERLIN_KV_HOST_TIER__ROOM_PLAN_CAP``, 0 = off):
        # eviction plans this walk, and whether the last
        # ``room`` refused only because the cap was reached. A capped refusal
        # never drops a lone victim (``take`` stops instead, as out of
        # credits): the copy waits for the next walk, which plans again.
        plan_cap = self.room_plan_cap
        plans_done = 0
        room_capped = False
        # Room plan-ahead (``MERLIN_KV_HOST_TIER__ROOM_PLAN_AHEAD``, default
        # off): tried once per walk.
        plan_ahead = self.room_plan_ahead
        ahead_tried = False

        def room(
            n: int, evict: bool = True, src=None, units=(),
            displace: bool = True, blocks=(),
        ) -> bool:
            """Idle host rows for ``n`` more rows this step: ownerless rows,
            else (``evict``) the rows an ``UnitTable.plan`` frees, applied
            only when it meets the need (idle -> running-twin
            duplicates -> LRU -> imminent twins; exclusive rows only).
            ``units``: the unit ids this room is for (a constrained successor
            may take its own kept predecessor). ``displace``: whether the
            plan may take published host-only content (copy-queue lanes map
            ``may_displace`` here; False = idle rows and running-twin
            duplicates only).

            ``blocks``: the GPU pages the room is for (
            kvtier-near-last: a copy of pages reused no later stays).

            ``src``: a unit-less block (an intermediate checkpoint, a lookup-
            visible boundary of its own). Rule A, "complete units
            outrank fragments": its copy takes idle ownerless rows or evicts
            unpublished components by LRU, never a
            component with a published owner; otherwise it is dropped
            (host-full). The trade-off: an intermediate boundary may
            recompute on a host full of complete units; output identical."""
            nonlocal host_ok, fresh_ok, fresh_short, plans_done, room_capped
            nonlocal ahead_tried
            c.room_calls += 1
            room_capped = False
            want = host_used + n
            if want <= host_ok:
                return True
            if self.units is None:
                host_ok = self.cpu_pool.get_num_free_blocks()
                return want <= host_ok
            # Count as far as the walk's credits can still reach, not just to
            # ``want``: ``host_ok`` (the rows known idle, less those a
            # reservation took since) then answers the next picks without a
            # count. Counting to ``want`` alone re-counted on every pick, one
            # count per lone victim (INKSWARM24 r4: ~300 counts a copy step,
            # the connector_meta tail). The verdict is the same: a count
            # reaches ``want`` exactly when ``want`` rows are idle.
            look = want + max(budget, 0)
            if not evict:
                host_ok = self.units.idle_count(look)
                return want <= host_ok
            prev = None
            if src is not None:
                # Rule A: a unit-less copy never evicts a component
                # with a published owner.
                prev = self.units.lone_victims(True)
            try:
                # The idle check counts rows; it does not walk the queue.
                have = self.units.idle_count(look)
                if have < want:
                    near = self._near_args(blocks, spare=src is not None)
                    key = (displace, tuple(units), *near.values())
                    memo = (*key, self.units.plan_state())
                    if want - have >= short_plans.get(memo, want - have + 1):
                        c.room_short_memo += 1
                    elif plan_cap and plans_done >= plan_cap:
                        room_capped = True
                        c.room_plan_capped += 1
                    else:
                        plan = None
                        if (
                            plan_ahead and src is None and not ahead_tried
                            and look > want
                        ):
                            # Plan-ahead (default off): the walk's
                            # first short room for a unit copy frees rows
                            # for its credit look-ahead in one plan, so the
                            # next copies find idle rows instead of planning
                            # one copy at a time. Falls back to ``want``.
                            ahead_tried = True
                            plans_done += 1
                            c.room_plans += 1
                            c.room_plans_ahead += 1
                            # Rows wanted
                            # ahead take no near duplicate, whatever the need.
                            pa = self.units.plan(
                                look, self.step, displace_published=displace,
                                for_units=units,
                                **self._near_args(spare=True),
                            )
                            if pa.satisfied and not pa.empty:
                                plan = pa
                            else:
                                c.room_plans_ahead_short += 1
                        if plan is None:
                            plans_done += 1
                            c.room_plans += 1
                            plan = self.units.plan(
                                want, self.step, displace_published=displace,
                                for_units=units, **near,
                            )
                        if plan.satisfied and not plan.empty:
                            self.units.apply(plan)
                            self._walk_units.clear()  # rows un-keyed
                            self._walk_epoch += 1
                            # The plan freed rows and un-keyed others: rescan.
                            fresh_ok, fresh_short = 0, None
                        elif not plan.satisfied:
                            short_plans[memo] = min(
                                want - have, short_plans.get(memo, want - have)
                            )
                            # The plan caught its lease flags up (a
                            # ``_leased_version`` bump inside ``plan``): the
                            # state it answered short in is the one after it.
                            # Keyed there too, the walk's next room call does
                            # not re-run the same short plan (24-agent swarm
                            # test: every short plan of the bursts ran twice).
                            post = (*key, self.units.plan_state())
                            if post != memo:
                                short_plans[post] = min(
                                    want - have, short_plans.get(post, want - have)
                                )
                        have = self.units.idle_count(look)
            finally:
                if prev is not None:
                    self.units.lone_victims(prev)
            host_ok = have
            return want <= have

        def fresh_room() -> bool:
            """An idle row for one more unit-less copy that does not
            back a free GPU twin. Taking such a row only moves a dirty block
            (un-keying it re-dirties the twin, which the next walk copies
            back): with more dirty unit-less blocks than idle rows, the walker
            re-copied the same residue every step for as long as nothing ran.
            Without such a row the copy is not issued (a lone victim is
            reclaimed, never waited for), as on a full host. The admission
            mirror makes the same decision (``_unitless_row_ok``).

            One scan counts the rows for every unit-less pick
            the credits still allow, so a walk scans the guarded queue prefix
            once (O(S + P) guard evaluations for S guarded rows ahead of P
            picks), again only after the host changed under it (a plan or a
            unit reservation), not once per pick (O(P*S + P^2))."""
            nonlocal fresh_ok, fresh_short
            want = fresh_used + 1
            if want <= fresh_ok:
                return True
            if fresh_short is not None and want >= fresh_short:
                return False
            look = fresh_used + max(1, budget)
            fresh_ok = len(self._guarded_rows(look))
            if fresh_ok < look:
                fresh_short = fresh_ok + 1  # every such row was counted
            return want <= fresh_ok

        def admission(block: "KVCacheBlock") -> str | None:
            """Why a copy of ``block`` may not issue now, or None: out of
            credits (``"credits"``), at the store-pin cap (``"pins"``), short
            of running headroom (``"headroom"``) or of the waiting head's
            hold floor (``"head"``). No side effects: judged before any
            ``room`` call may evict a host row the copy would not use."""
            if budget <= 0:
                return "credits"
            if not self._store_pins_fit([block], picked_ids):
                return "pins"
            bid = block.block_id
            if block.ref_cnt == 0 and bid not in self._held_gpu:
                # The pin takes the block out of the free queue: never below
                # what running requests allocate this step. A held member was
                # charged when its hold was decided.
                urgent = self._preserve_units and self._last_head_need > 0
                if gpu_free - 1 < headroom and not urgent:
                    return "headroom"
                if bid not in whole and not urgent and (
                    gpu_free - 1 < headroom + self._last_head_need
                ):
                    # A new source pin obeys the hold budget's floor too, or
                    # rolling one-row copies re-take every block the waiting
                    # head needs. A started unit's member just waits (the
                    # stall release bounds it). Not for a unit started whole
                    # (``whole``), whose pins all issue now.
                    return "head"
            return None

        def take(block: "KVCacheBlock", lone: bool = True) -> bool:
            """Pick ``block`` if it needs and may get a copy; False stops the
            walk (out of credits, of running headroom, or of host rows for an
            unreserved unit member)."""
            nonlocal budget, host_used, gpu_free, capped, fresh_used
            bid = block.block_id
            if bid in picked_ids or bid in self.in_flight:
                return True
            if tier.state(block) is not BlockState.DIRTY:
                return True
            if not tier.is_ready(block):
                c.demote_not_ready += 1
                return True
            if (
                bid not in self._held_gpu
                and self._recopy_takes_short_head(block, gpu_free, headroom)
            ):
                # Skipped, not a stop: a first copy further on still pins.
                # A member of a unit started whole too: ``whole``
                # waives the head floor for the copies that save its victims,
                # and a re-copy saves none.
                if not capped:
                    capped = True
                    c.demote_copy_capped += 1
                return True
            refused = admission(block)
            if refused is not None:
                if refused == "head" and not capped:
                    # A non-atomic member loop may stop here once per offer;
                    # the walk counts one stop, not one per member.
                    capped = True
                    c.demote_copy_capped += 1
                return False
            reserved = bid in self._res_members
            unitless = self.units is not None and not self.units.has_unit(block)
            if not reserved and (
                not room(1, src=block if unitless else None, blocks=(block,))
                or (unitless and not fresh_room())
            ):
                if not lone:
                    return False  # a unit member waits for its row
                if room_capped:
                    # The walk's plan cap, not a full host: the copy waits
                    # for the next walk (never dropped for the cap).
                    return False
                # No host row is free or evictable (leases, in-flight
                # copies): a lone victim is reclaimed, never waited for.
                ident = (bid, tier.generation[bid])
                if ident not in self._dropped:
                    self._dropped.add(ident)
                    c.demote_dropped_host_full += 1
                if unitless and self.units is not None and self.units._published:
                    self._dropped_rule_a.add(ident)
                return True
            if block.ref_cnt == 0 and bid not in self._held_gpu:
                # Admitted above against the same GPU count (``room`` does
                # not change it): charge the pin.
                gpu_free -= 1
            picked.append(block)
            picked_ids.add(bid)
            budget -= 1
            if not reserved:
                host_used += 1
                if unitless:
                    fresh_used += 1
                    fresh_ids.add(bid)
            return True

        def copies(order: list["KVCacheBlock"]) -> int:
            return sum(
                1
                for m in order
                if m.block_id not in picked_ids
                and m.block_id not in self.in_flight
                and self._dirty(m)
                and tier.is_ready(m)
            )

        def dirty_of(node, entry) -> list:
            """The met block then every state-DIRTY member of its unit (the
            picked ones too), as the unmemoized ``order`` holds them where
            only those count."""
            return [node] + [m for m in entry.dirty if m is not node]

        def full_of(node, entry) -> list:
            return [node] + [m for m in entry.members if m is not node]

        def take_all(node, entry, order, stop_on_false: bool) -> bool:
            """``take`` each member of ``order``. A ``take`` may evict host
            rows (``room``), turning members dirty that the memo's ``order``
            does not hold: from then on the full order is walked, after the
            member just taken."""
            epoch0 = self._walk_epoch
            seq, i, ok = order, 0, True
            while i < len(seq):
                member = seq[i]
                i += 1
                if not take(member, lone=False):
                    ok = False
                    if stop_on_false:
                        break
                if entry is not None and seq is order and self._walk_epoch != epoch0:
                    seq = full_of(node, entry)
                    i = next(j for j, m in enumerate(seq) if m is member) + 1
            return ok

        stopped = False
        step_seen: set[int] = set()
        # Holds decided during the walk, pinned once it is over (``_hold``).
        pins: list[KVCacheBlock] = []
        # Holds decided this walk are ``ref_cnt == 0`` until ``touch``:
        # ``_charged`` does not see them, so the walk adds them itself.
        pending_charged = 0
        back0: list[bool] = []
        ahead_units = 0  # units judged past the credit stop (hold-ahead)

        def credits_back() -> bool:
            """Out of D credits only until copies in flight (or picked
            this walk) ack: the walk goes on holding units off the free
            queue head instead of stopping (goal 4b). Read once per walk:
            ``in_flight`` only grows by this walk's picks."""
            if budget > 0:
                return False
            if picked_ids:  # O(1): ``_credits_returning`` answers at once
                return self._credits_returning(picked_ids)
            if not back0:
                back0.append(self._credits_returning())
            return back0[0]
        # Members of units started whole this walk (``_issues_whole``):
        # their source pins are not charged the waiting head's need.
        whole: set[int] = set()
        # Preserve existing reservations while servicing exact draw victims.
        self._sweep_held(tier)
        self._sweep_reserved(tier)
        self._release_stalled()
        self._shed_holds(headroom)
        # Hold-ahead pins of earlier walks (``_ahead_held``): judged again
        # after this walk's window; rebuilt from what this walk holds ahead
        # or leaves unjudged.
        ahead_prev, self._ahead_held = self._ahead_held, {}
        ahead_final: set[int] = set()  # judged never_fit / stalled
        # Charged hold-ahead pins a window unit displaced this walk: released
        # once the walk is over (a release now would relink blocks into the
        # free queue the walk iterates).
        displaced: dict[int, KVCacheBlock] = {}
        self._sweep_offers()
        if self.copyq is not None:
            # Preempt-grace expiry / floor shedding runs every walk, credits
            # or not.
            self.copyq.sweep(step)
        # The host backing of every unit in progress is never
        # an eviction victim (kept until it publishes or is lost: it stays in
        # progress until then), so a reservation cannot evict the rows a
        # started unit depends on.
        protected: set[int] = set()
        active0: dict | None = None
        if self.units is not None:
            active0 = self._active_units()
            protected = self._host_rows_of(active0.values())
            self.units.protect(protected)

        def drain_backlog() -> None:
            nonlocal stopped
            if credits_back():
                return
            backlog = self.backlog
            keep: list[KVCacheBlock] = []
            if demand_ids:
                backlog = sorted(backlog, key=lambda b: b.block_id not in demand_ids)
            # Reserved members need no new row; one reservation for the rest.
            unreserved = [b for b in backlog if b.block_id not in self._res_members]
            if budget > 0 and unreserved:
                room(min(budget, copies(unreserved)), evict=False)
            for i, block in enumerate(backlog):
                lone = (
                    block.block_id not in self._res_members
                    and not self._in_unit(block)
                )
                if not take(block, lone=lone):
                    keep = backlog[i:]
                    if not credits_back():
                        stopped = True
                    break
            # Members still waiting to be ready stay (held) for the next step.
            waiting = [
                b for b in backlog[: len(backlog) - len(keep)]
                if (b.block_id in self._held_gpu or b.block_id in self._res_members)
                and b.block_id not in picked_ids
                and self._dirty(b) and not tier.is_ready(b)
            ]
            self.backlog = waiting + keep

        # Stage 5d (MERLIN_KV_TIER_EVENT_SELECT_SKIP, default off): exact
        # event-gated skip of the reactive walk (and of the whole walk when
        # copyq cannot run). Fires only under conditions proven bit-identical
        # to running the full walk (same victims, order, copies, counters).
        skip_reactive = False
        forced: list[KVCacheBlock] | None = None
        if self._event_select_skip and not demanded:
            hub_es = getattr(tier, "_index_hub", None)
            # Case D2: budget <= 0 with no returning credits.
            if budget <= 0 and not credits_back():
                if self.backlog:
                    b0 = self.backlog[0]
                    b0_id = b0.block_id
                    if (
                        b0_id not in self.in_flight
                        and self._dirty(b0)
                        and tier.is_ready(b0)
                        and not (
                            b0_id not in self._held_gpu
                            and self._recopy_takes_short_head(
                                b0, gpu_free, headroom
                            )
                        )
                    ):
                        if _kts._STEPCOST_PARITY:
                            tc = tier.counters
                            saved = (tc.backing_unproven, tc.backing_foreign)
                            is_d = tier.state(b0) is BlockState.DIRTY
                            tc.backing_unproven, tc.backing_foreign = saved
                            if not is_d or admission(b0) != "credits":
                                raise AssertionError(
                                    f"event-select-skip D2-backlog parity "
                                    f"diverged bid={b0_id} dirty={is_d} "
                                    f"adm={admission(b0)}"
                                )
                        stopped = True
                        skip_reactive = True
                elif window <= 0:
                    if _kts._STEPCOST_PARITY and (
                        budget > 0 or credits_back() or self.backlog or window > 0
                    ):
                        raise AssertionError(
                            "event-select-skip D2-window parity diverged"
                        )
                    skip_reactive = True
            # Case D1: quiet-window skip (no demand, no backlog, not forced,
            # no ahead_prev, and first dirty >= window).
            if not skip_reactive and not self.backlog and not ahead_prev:
                forced = self._dup_first_forced()
                if not forced:
                    window_clean = window <= 0
                    if (
                        not window_clean
                        and hub_es is not None
                        and hub_es.active
                        and hub_es._queue_hooked
                        and _plain_free_queue(tier.pool)
                    ):
                        hub_es.flush()
                        window_clean = (
                            hub_es.free_tree.first_dirty_pos(window) is None
                        )
                    if window_clean:
                        if _kts._STEPCOST_PARITY and window > 0:
                            hub_es.free_tree.verify(tier.pool.free_block_queue)
                            tc = tier.counters
                            saved = (tc.backing_unproven, tc.backing_foreign)
                            for vb, _k, dest in iter_pool_reclaims(
                                tier.pool, window
                            ):
                                if self._dirty_ref(vb) or any(
                                    self._dirty_ref(p) for p in dest
                                ):
                                    tc.backing_unproven, tc.backing_foreign = (
                                        saved
                                    )
                                    raise AssertionError(
                                        f"event-select-skip D1 parity diverged: "
                                        f"dirty bid={vb.block_id} in [0, {window})"
                                    )
                            tc.backing_unproven, tc.backing_foreign = saved
                        skip_reactive = True

        if not skip_reactive and not demanded:
            drain_backlog()
        elif not skip_reactive and num_running == 0:
            from vllm.merlin.kv_host_tier_iface import CopyLane

            exclude = frozenset(
                bid for _victims, adopted in draws.values() for bid in adopted
            )

            def returns_to_head(block) -> bool:
                offer = self._offer_of.get(block.block_id)
                return block.block_id not in exclude and (
                    offer is None or offer.lane is CopyLane.REACTIVE
                )

            def recyclable(block) -> bool:
                bid = block.block_id
                return (
                    bid in self._res_members and bid not in self.in_flight
                    and returns_to_head(block)
                    and block.ref_cnt == int(bid in self._held_gpu)
                    and self._dirty(block) and tier.is_ready(block)
                )

            # Snapshot once per wait record. New reservations and re-copies
            # must not keep financing detours for a head that cannot advance.
            detours = []
            for rid in draws:
                waited = self._waits.get(rid)
                if waited is None:
                    continue
                saved = self._release_detours.get(rid)
                if saved is None:
                    saved = (waited, {
                        b.block_id: tier.generation[b.block_id]
                        for b in self.backlog if recyclable(b)
                    })
                    self._release_detours[rid] = saved
                detours.append(saved)
            eligible = {
                bid: gen for _waited, todo in detours for bid, gen in todo.items()
            }
            pending = any(
                t.block.ref_cnt == 1 and returns_to_head(t.block)
                for t in self.in_flight.values()
            )
            for block in self.backlog:
                bid = block.block_id
                if eligible.get(bid) == tier.generation[bid] and recyclable(block):
                    if not take(block, lone=False):
                        break
            if picked:
                for waited, todo in detours:
                    used = picked_ids.intersection(todo)
                    if used:
                        for bid in used:
                            del todo[bid]
                        # These sources release usable allocation blocks.
                        # Raw dirty-victim counts can stay flat until enough
                        # CLEAN sources have landed to cover the whole draw.
                        # Grant a fresh bounded wait only for a new source in
                        # this finite snapshot, never for a pending transfer.
                        waited[0] = waited[4] = 0
            if picked or pending:
                self.backlog = [
                    b for b in self.backlog if b.block_id not in picked_ids
                ]
                # No new unit may evict host content before admission sees
                # these landings. Once the snapshot and DMA drain, an unmet
                # exact draw resumes R5d priority with a fresh wait allowance.
                stopped = True

        # Units in progress and the host rows they take once complete: a new
        # unit starts only beside fewer than MAX_ASSEMBLING of them and when
        # all of them fit the host cache together (exact with the unit-wide
        # reservation: a started unit owns its rows).
        committed: int | None
        if skip_reactive:
            active = active0 if active0 is not None else {}
            committed = None
            if _kts._STEPCOST_PARITY and self.units is not None:
                ref_active = self._active_units()
                if list(ref_active) != list(active):
                    raise AssertionError(
                        f"event-select-skip active-units parity diverged: "
                        f"got={list(active)} ref={list(ref_active)}"
                    )
        else:
            active = self._active_units()
            committed = self._committed_rows(active)
            if self.units is not None:
                protected |= self._host_rows_of(active.values())
                self.units.protect(protected)

        def drop_credits(blocks) -> None:
            for m in blocks:
                ident = (m.block_id, tier.generation[m.block_id])
                if self._dirty(m) and ident not in self._dropped_cr:
                    self._dropped_cr.add(ident)
                    c.demote_dropped_credits += 1

        if forced is None:
            forced = self._dup_first_forced()
        if not skip_reactive and not stopped and (window > 0 or demanded):
            # Unready victims do not use up the window: reach
            # past them, by at most P more victims.
            limit = window
            cap = window + max(self.credits_d, 0)
            seen = 0
            hub_dv = getattr(tier, "_index_hub", None)
            use_dirty_tree = (
                self._dirty_victims
                and hub_dv is not None
                and hub_dv.active
                and hub_dv._queue_hooked
                and _plain_free_queue(tier.pool)
            )
            skip_window_loop = False
            if (
                use_dirty_tree
                and not demanded
                and not forced
                and not ahead_prev
                and window > 0
            ):
                hub_dv.flush()
                if hub_dv.free_tree.first_dirty_pos(window) is None:
                    if _kts._STEPCOST_PARITY:
                        hub_dv.free_tree.verify(tier.pool.free_block_queue)
                        tc = tier.counters
                        saved = (tc.backing_unproven, tc.backing_foreign)
                        for vb, _k, dest in iter_pool_reclaims(
                            tier.pool, window
                        ):
                            if self._dirty_ref(vb) or any(
                                self._dirty_ref(p) for p in dest
                            ):
                                tc.backing_unproven, tc.backing_foreign = saved
                                raise AssertionError(
                                    f"dirty-victims first_dirty_pos parity "
                                    f"diverged: dirty bid={vb.block_id} in "
                                    f"[0, {window})"
                                )
                        tc.backing_unproven, tc.backing_foreign = saved
                    skip_window_loop = True

            def victims():
                """Window victims, each followed by the session peers its
                pop's destructive break would un-hash: they are
                destroyed by the same pop, so they are victims too. The
                exact waiting draws precede the backlog, then forced re-copies
                and the ordinary window. Exact draws and forced copies do not
                use up the window."""
                nonlocal seen
                yield from ((b, False) for b in demanded)
                if demanded:
                    # A newly threatened victim may not be in the backlog.
                    # Give it the same priority as a threatened queued member;
                    # unrelated copies must not spend its bounded wait.
                    drain_backlog()
                    if stopped:
                        return
                yield from ((f, False) for f in forced)
                if limit > 0:
                    if use_dirty_tree:
                        hub_dv.flush()
                        ft = hub_dv.free_tree
                        q = tier.pool.free_block_queue
                        parity = _kts._STEPCOST_PARITY
                        if parity:
                            ft.verify(q)
                            ref_cur = q.fake_free_list_head.next_free_block
                            ref_tail = q.fake_free_list_tail
                            ref_pos = 0

                            def _next_ref_dirty(
                                lim: int,
                            ) -> tuple[int, int] | None:
                                nonlocal ref_cur, ref_pos
                                tc = tier.counters
                                while (
                                    ref_cur is not None
                                    and ref_cur is not ref_tail
                                    and ref_pos < lim
                                ):
                                    blk = ref_cur
                                    cur_p = ref_pos
                                    ref_cur = ref_cur.next_free_block
                                    ref_pos += 1
                                    saved = (
                                        tc.backing_unproven,
                                        tc.backing_foreign,
                                    )
                                    is_d = self._dirty_ref(blk)
                                    tc.backing_unproven, tc.backing_foreign = (
                                        saved
                                    )
                                    if is_d:
                                        return cur_p, blk.block_id
                                return None

                        first_p = ft.first_dirty_pos(limit)
                        if first_p is not None:
                            pos = first_p
                            blocks = self.gpu_pool.blocks
                            while pos < limit:
                                # Restart from ``pos`` (never revisiting a
                                # passed position, as the live queue cursor
                                # would not) whenever the tree's dirty bits
                                # may have moved: the loop body's own
                                # ``_dirty`` reads flush the hub, which can
                                # mark dirty a subtree this lazy walk already
                                # skipped as clean.
                                hub_dv.flush()
                                snap_limit = limit
                                snap_epoch = self._walk_epoch
                                snap_seq = hub_dv.dirty_seq
                                restarted = False
                                for p, bid in ft.iter_dirty_positions_in_prefix(
                                    snap_limit, pos
                                ):
                                    if parity:
                                        ref_next = _next_ref_dirty(limit)
                                        if ref_next != (p, bid):
                                            raise AssertionError(
                                                f"dirty-victims parity "
                                                f"diverged: got={(p, bid)} "
                                                f"ref={ref_next} limit={limit}"
                                            )
                                    pos = p + 1
                                    yield blocks[bid], True
                                    if stopped:
                                        restarted = False
                                        break
                                    if (
                                        hub_dv._has_pending
                                        or tier.acked_step
                                        != hub_dv._last_acked_step
                                    ):
                                        hub_dv.flush()
                                    if (
                                        limit != snap_limit
                                        or self._walk_epoch != snap_epoch
                                        or hub_dv.dirty_seq != snap_seq
                                    ):
                                        restarted = True
                                        break
                                if not restarted or stopped:
                                    break
                        if parity and not stopped:
                            ref_rem = _next_ref_dirty(limit)
                            if ref_rem is not None:
                                raise AssertionError(
                                    f"dirty-victims missed tail block: "
                                    f"ref={ref_rem} limit={limit}"
                                )
                    else:
                        for victim, _keyed, destroyed in iter_pool_reclaims(
                            tier.pool, cap
                        ):
                            if seen >= limit:
                                break
                            seen += 1
                            yield victim, True
                            yield from ((p, False) for p in destroyed)
                # Units held ahead by earlier walks last: pinned, they are
                # off the free queue and safe from a reclaim, so the window's
                # unpinned victims get the credits first (the twins soak lost
                # units at the free-queue head while returned credits went to
                # pinned ones).
                for bid in list(ahead_prev):
                    held = self._held_gpu.get(bid)
                    if held is not None and bid not in displaced:
                        yield held, False

            for node, primary in (() if skip_window_loop else victims()):
                if stopped:
                    break
                if node.block_id in picked_ids or not self._dirty(node):
                    continue
                if node.block_id in step_seen:
                    continue  # its unit was already judged this step
                if primary and not tier.is_ready(node):
                    limit = min(limit + 1, cap)
                ahead = credits_back()
                if ahead:
                    # Goal 4b hold-ahead: out of D credits only until copies
                    # ack, so the walk goes on to hold the next units off
                    # the free queue head (a reserved one has nothing to
                    # add), bounded to ``max_assembling`` unit judgments.
                    if node.block_id in self._res_members:
                        continue
                    if ahead_units >= self.max_assembling:
                        break
                entry = agg = None
                owners: list = []
                epoch = self._walk_epoch
                if self._unit_memo and self.units is not None and not self._diag:
                    order, n_order, entry, agg = self._walk_order(
                        node, step_seen, picked, picked_ids
                    )
                else:
                    members = self._met_members(
                        node, picked_ids=picked_ids, owners_out=owners
                    )
                    # The met member first, then the rest of its unit.
                    order = [node] + [m for m in members if m is not node]
                    n_order = len(order)
                    if (
                        len(owners) > 1 and n_order > len(members)
                        and self._too_wide(self._sources(members, picked_ids))
                        and self._unit_rows(owners, members) <= self._host_capacity()
                    ):
                        step_seen.add(node.block_id)  # as ``_walk_order``
                    elif n_order > 1:
                        step_seen.update(m.block_id for m in order)
                if self._tiny(node):
                    # Too small to be worth a restore: the next eviction.
                    self._note_skip(node, "skipped_tiny")
                    for m in (order if entry is None else dirty_of(node, entry)):
                        ident = (m.block_id, tier.generation[m.block_id])
                        if self._dirty(m) and ident not in self._skipped:
                            self._skipped.add(ident)
                            c.demote_skipped_tiny += 1
                    continue
                fresh_agg = None
                if entry is not None and n_order > 1:
                    need, fresh_agg = self._walk_fresh(node, entry)
                    if self._unit_memo_check:
                        self._walk_check_fresh(
                            node, order, need, fresh_agg, copies(order), picked_ids
                        )
                else:
                    need = copies(order)
                lone = n_order == 1 or self.units is None
                if lone:
                    # A unit's only GPU member evicts for its row like any
                    # unit; a unit-less block's copy never evicts a
                    # published unit (rule A: ``room(src=...)`` in ``take``).
                    node_uids = [
                        u.uid for u in self.units.unit_of_block(node)
                    ] if self.units is not None else []
                    if need and node_uids and admission(node) is None:
                        # Make its row now, for its own unit (``take`` finds
                        # it idle; a full host is counted there). Only for a
                        # copy that may issue: a refused one (credits, pin
                        # cap, headroom) would leave the evicted row idle.
                        room(need, units=node_uids, blocks=(node,))
                    # A full host: ``take`` counts it host-full dropped.
                    if not take(node):
                        if budget <= 0 and tier.is_ready(node):
                            drop_credits([node])
                        if not credits_back():
                            stopped = True
                    continue
                verdict, start = self._start_verdict(
                    node, order, need, gpu_free=gpu_free, headroom=headroom,
                    budget=budget, active=active, committed=committed,
                    head_need=self._last_head_need,
                    charged=self._charged() + pending_charged,
                    picked_ids=picked_ids,
                    host=None if entry is None else entry.host_ids, agg=agg,
                    fresh_agg=fresh_agg, walk_cache=True,
                    credits_back=credits_back(),
                    owners=(entry.owners if entry is not None else owners) or None,
                )
                node_units, rows, key, owned, fresh, is_whole = start
                self._diag_verdict(
                    node_units, verdict, rows, committed, len(active)
                )
                if ahead_prev and verdict in ("never_fit", "stalled"):
                    # No start can come of these: their holds go.
                    ahead_final.update(m.block_id for m in order)
                if verdict == "held_capped" and not ahead and ahead_prev:
                    # A window unit, unpinned and next to be reclaimed, may
                    # take the hold budget of units held ahead (pinned, so
                    # safe; released to the free queue's tail after the walk).
                    took = self._displace_ahead(
                        ahead_prev, displaced, node, order, need, fresh,
                        gpu_free=gpu_free, headroom=headroom, budget=budget,
                        active=active, committed=committed,
                        charged=self._charged() + pending_charged,
                        picked_ids=picked_ids,
                        host=None if entry is None else entry.host_ids,
                        agg=agg, fresh_agg=fresh_agg, owners=node_units,
                    )
                    if took is not None:
                        start, n = took
                        verdict = None
                        gpu_free += n
                        pending_charged -= n
                        node_units, rows, key, owned, fresh, is_whole = start
                # A transient refusal of the unit of a dirty victim the next
                # allocation can reclaim (the window, or an exact draw): the
                # walk moves on, so hold the unit ahead now, whole, before
                # speculative hold-ahead pins (24-agent swarm test: four units
                # lost member 0 this way).
                threat = (
                    verdict in ("held_capped", "assembly")
                    and node.ref_cnt == 0
                    and (primary or node.block_id in demand_ids)
                )
                if threat:
                    gpu_free, pending_charged = self._protect_threatened(
                        node, order, fresh, ahead_prev, displaced, pins,
                        picked_ids, gpu_free=gpu_free, headroom=headroom,
                        pending_charged=pending_charged, entry=entry,
                    )
                if ahead:
                    ahead_units += 1
                    if verdict in ("held_capped", "gpu_tight", "assembly"):
                        # The hold-ahead's bound, not counted: before goal
                        # 4b the walk had stopped at the credit stop. A
                        # threatened victim does not stop it: one further in
                        # the window may need the same protection.
                        if not threat:
                            stopped = True
                        continue
                    if verdict is None:
                        # Hold ahead WITHOUT a start: pin the unit's GPU
                        # members off the free queue head, reserve no host
                        # rows (idle rows stay idle for an admission). The
                        # pins go when credits are back (``_ahead_held``).
                        rest = [m for m in fresh if m.block_id not in picked_ids]
                        before_free = gpu_free
                        gpu_free = self._hold(
                            rest, gpu_free, headroom, pins, picked_ids,
                            charged=self._charged() + pending_charged,
                        )
                        pending_charged += before_free - gpu_free
                        for m in rest:
                            bid = m.block_id
                            if bid in self._held_gpu:
                                self._ahead_held.setdefault(bid, self.step)
                        continue
                if verdict == "never_fit":
                    # Never start a unit the whole host cache cannot hold
                    # (against the cache, not today's free rows).
                    ident = (node.block_id, tier.generation[node.block_id])
                    if ident not in self._too_large:
                        self._too_large.add(ident)
                        c.demote_unit_too_large += 1
                        if self._diag:
                            self._diag_never_fit(node, node_units, order, rows)
                    self._note_skip(node, "never_fit")
                    continue
                if verdict == "credits":
                    # Every credit is taken: not started (no rows reserved,
                    # nothing pinned); a running allocation may reclaim it.
                    if entry is None:
                        drop_credits(order)
                    else:
                        # ``drop_credits`` counts each (block, generation)
                        # once: the unit's members once per memo state,
                        # the met block (a twin) every time.
                        drop_credits([node])
                        if entry.credits_ver != entry.act_ver:
                            entry.credits_ver = entry.act_ver
                            drop_credits(entry.dirty)
                    continue
                if verdict == "not_ready":
                    # Nothing copyable yet: not started, judged again when
                    # met (its unready members are counted).
                    take_all(node, entry, order, False)
                    continue
                if verdict == "assembly":
                    # Finish the units in progress first.
                    c.demote_assembly_waits += 1
                    continue
                if verdict in ("held_capped", "stalled"):
                    # The hold budget leaves the waiting head its blocks
                    # (the hold cap), or the unit gave up its start and a copy
                    # of it is still in flight: not started now.
                    if verdict == "held_capped":
                        c.demote_held_capped += 1
                    continue
                if verdict == "gpu_tight":
                    # Pinning every free member would take
                    # the running headroom. Not started (a wait); if a
                    # running allocation reclaims it, the loss is
                    # missed_copy, never a half copy.
                    c.demote_gpu_tight += 1
                    continue
                # ``is_whole`` is ``_start_verdict``'s own decision,
                # taken before ``room`` below reserves (an eviction it applies
                # would make the rows look idle).
                if fresh:
                    # The unit's own host backing (its predecessor's visible
                    # prefix included) is protected while it reserves.
                    own = self._host_rows_of(node_units)
                    self.units.protect(protected | own)
                    if not room(
                        len(fresh), units=[u.uid for u in node_units],
                        blocks=fresh,
                    ):
                        self.units.protect(protected)  # roll back
                        # Fits the cache, but its rows are pinned now.
                        c.demote_host_busy += 1
                        continue
                    # Belt and braces: the eviction must not have changed
                    # which members need a destination (a lost backing row
                    # turns its GPU twin dirty).
                    if self._walk_epoch != epoch and entry is not None:
                        # Rows left the host: members may have turned dirty
                        # that the memo's ``order`` does not hold.
                        order = full_of(node, entry)
                    again = [
                        m for m in order
                        if m.block_id not in picked_ids
                        and m.block_id not in self.in_flight
                        and m.block_id not in self._res_members
                        and self._dirty(m)
                    ]
                    if [m.block_id for m in again] != [m.block_id for m in fresh]:
                        self.units.protect(protected)
                        c.demote_host_busy += 1
                        continue
                    got = self._alloc_rows(len(fresh))
                    if len(got) < len(fresh):  # cannot happen: room() counted
                        self.cpu_pool.free_blocks(got)
                        self.units.protect(protected)
                        c.demote_host_busy += 1
                        continue
                    host_ok -= len(got)
                    fresh_ok, fresh_short = 0, None  # rows taken: rescan
                    if key is None:
                        key = min(u.uid for u in node_units)
                    self._reserve(key, fresh, got)
                    self._started.update(u.uid for u in node_units)
                    self._slot_work.update(u.uid for u in node_units)
                    for u in node_units:
                        self.units.resume(u.uid)
                    self._walk_abandoned_inflight = None
                    protected |= own
                    if not owned:
                        active.update((u.uid, u) for u in node_units)
                        committed += rows
                if is_whole:
                    # Started on ``_start_verdict``'s whole-unit rule;
                    # its pins skip the head floor in ``take`` as well.
                    whole.update(m.block_id for m in fresh)
                if self._walk_epoch != epoch and entry is not None:
                    order = full_of(node, entry)  # ``_alloc_rows`` ran
                if credits_back():
                    pass  # nothing issues now; ``rest`` below is held
                elif not take_all(node, entry, order, True):
                    if not credits_back():
                        stopped = True
                # The reserved members not issued now wait in the backlog,
                # pinned (the slack check above covered every free one).
                rest = [m for m in fresh if m.block_id not in picked_ids]
                if rest:
                    self.backlog.extend(rest)
                    before_free = gpu_free
                    gpu_free = self._hold(
                        rest, gpu_free, headroom, pins, picked_ids,
                        charged=self._charged() + pending_charged,
                    )
                    pending_charged += before_free - gpu_free
        self._walk_abandoned_inflight = None
        if displaced:
            c.demote_held_released += len(displaced)
            self._release_held(list(displaced.values()))
        if ahead_prev:
            # Earlier hold-ahead pins this walk neither held ahead again,
            # started (reserved: queued now), issued nor displaced: released
            # when judged ``never_fit`` or ``stalled`` or held
            # ``_hold_stall_steps``; kept otherwise (a transient refusal, or
            # not reached). The hold budget (``_shed_holds``) bounds them.
            limit_ahead = self._hold_stall_steps()
            drop = []
            for bid, since in ahead_prev.items():
                held = self._held_gpu.get(bid)
                if held is None or bid in self._ahead_held:
                    continue
                if bid in self._res_members or bid in picked_ids:
                    continue
                if bid in ahead_final or self.step - since >= limit_ahead:
                    drop.append(held)
                else:
                    self._ahead_held[bid] = since
            if drop:
                c.demote_held_released += len(drop)
                self._release_held(drop)

        # The copy scheduler's lanes (PREEMPT, GRACE,
        # REPAIR, RUNNING) after the reactive victims, within what is left of
        # the D credits. Every accepted member goes through ``take`` and
        # ``begin_demote`` like a reactive pick (the transfer-owned source
        # ref until all-rank quiescence; the demotion path is unchanged).
        copyq = self.copyq
        if (
            copyq is not None and copyq.manager is not None
            and self.units is not None and not stopped and budget > 0
        ):
            quiet = (
                not picked and not self._waiting_now(step) and not self.backlog
                and not self._res and demand == 0
                and self._last_head_need == 0 and self._head_need == 0
                and not self.promote_dma and not self.promote_reserved
            )
            if committed is None:
                # Stage 5d skipped the reactive walk: read the ledger here,
                # before any offer's ``take``/``room`` can move host rows or
                # tier state (the reference reads it before the window walk,
                # which the skip proved a no-op; nothing else ran since).
                committed = self._committed_rows(active)
            self._lane1_allow = self._lane1_budget(quiet)
            lane1_left = self._lane1_allow
            offers = copyq.offers(
                step, rows_budget=budget, bytes_budget=0, busy=picked_ids
            )
            gen = tier.generation
            from vllm.merlin.kv_host_tier_iface import CopyLane

            for offer in offers:
                if offer.lane is CopyLane.RUNNING:
                    # Lane 1 never takes the credits, idle rows or GPU slack
                    # of anything else: its own sub-budget, idle host rows
                    # beyond one restore unit's worth, never evicting.
                    if lane1_left <= 0 or stopped:
                        continue
                    # The byte cap
                    # counts every copy, also those this walk picked before
                    # this offer (issued only after the walk): lane 1's
                    # allowance was read from the copies in flight alone.
                    cap = lane1_left
                    if self.bytes_d > 0 and self.row_bytes > 0:
                        used = (len(self.in_flight) + len(picked_ids)) * self.row_bytes
                        cap = min(cap, max(0, (self.bytes_d - used) // self.row_bytes))
                    if cap <= 0:
                        continue
                    members = [
                        b for b, g in zip(offer.blocks, offer.generations)
                        if b.block_id not in picked_ids
                        and b.block_id not in self.in_flight
                        and gen[b.block_id] == g
                        and self._dirty(b) and tier.is_ready(b)
                        and b.ref_cnt > 0
                        and not self.units.has_unit(b)
                    ][:cap]
                    if not members:
                        continue
                    spare = self._hold_cap()
                    # The idle check is a count, not a queue walk.
                    idle = self.units.idle_count(host_used + len(members) + spare)
                    fit = max(0, idle - host_used - spare)
                    members = members[:fit]
                    if not members:
                        continue
                    host_ok = max(host_ok, host_used + len(members))
                    # ``take`` charges ``budget``: lane 1 is charged its own
                    # sub-budget instead, the D budget is left as it was.
                    saved, budget = budget, len(members)
                    for m in members:
                        if not take(m, lone=False):
                            break
                        if m.block_id in picked_ids:
                            self._offer_of[m.block_id] = offer
                            lane1_left -= 1
                    budget = saved
                    continue
                if budget <= 0 or stopped:
                    break
                members = [
                    b for b, g in zip(offer.blocks, offer.generations)
                    if b.block_id not in picked_ids
                    and b.block_id not in self.in_flight
                    and gen[b.block_id] == g
                    and self._dirty(b) and tier.is_ready(b)
                ]
                if not members:
                    continue
                displace = copyq.may_displace(offer)
                unit = (
                    self.units.units.get(offer.uid)
                    if offer.uid is not None else None
                )
                if offer.txn_atomic and unit is not None:
                    fresh = [
                        m for m in members if m.block_id not in self._res_members
                    ]
                    if fresh:
                        if not self._store_pins_fit(fresh, picked_ids):
                            c.copyq_offer_skipped += 1
                            continue
                        # Assembly ledger (unique rows): every unit in
                        # progress plus this one fits the host cache.
                        extra = 0 if unit.uid in active else len(fresh)
                        if self._over_host(active, committed, extra):
                            c.demote_assembly_waits += 1
                            c.copyq_offer_skipped += 1
                            continue
                        own = self._host_rows_of([unit])
                        self.units.protect(protected | own)
                        if not room(
                            len(fresh), units=[unit.uid], displace=displace,
                            blocks=fresh,
                        ):
                            self.units.protect(protected)
                            c.copyq_offer_skipped += 1
                            continue
                        got = self._alloc_rows(len(fresh))
                        if len(got) < len(fresh):  # cannot happen: room() counted
                            self.cpu_pool.free_blocks(got)
                            self.units.protect(protected)
                            c.copyq_offer_skipped += 1
                            continue
                        host_ok -= len(got)
                        fresh_ok, fresh_short = 0, None  # rows taken: rescan
                        self._reserve(unit.uid, fresh, got)
                        self._started.add(unit.uid)
                        self._slot_work.add(unit.uid)
                        self.units.resume(unit.uid)
                        protected |= own
                        if unit.uid not in active:
                            active[unit.uid] = unit
                            committed += len(fresh)
                    # Lane provenance for every member, issued now or
                    # queued in the backlog for a later chunk): a GRACE/PREEMPT
                    # source is never front-requeued.
                    for m in members:
                        self._offer_of[m.block_id] = offer
                    for m in members:
                        if not take(m, lone=False):
                            stopped = budget > 0
                            break
                    rest = [
                        m for m in members
                        if m.block_id in self._res_members
                        and m.block_id not in picked_ids
                    ]
                    if rest:
                        queued = {b.block_id for b in self.backlog}
                        self.backlog.extend(
                            m for m in rest if m.block_id not in queued
                        )
                        before_free = gpu_free
                        gpu_free = self._hold(
                            rest, gpu_free, headroom, pins, picked_ids,
                            charged=self._charged() + pending_charged,
                        )
                        pending_charged += before_free - gpu_free
                    continue
                # Non-atomic (REPAIR, RUNNING) or a unit no longer recorded:
                # idle rows or running-twin duplicates only, never published
                # content (``displace=False``); the rest waits for the next
                # offer.
                unreserved = sum(
                    1 for m in members if m.block_id not in self._res_members
                )
                fit = unreserved
                if unreserved and not room(unreserved, displace=False):
                    fit = max(0, host_ok - host_used)
                for m in members:
                    if m.block_id not in self._res_members:
                        if fit <= 0:
                            continue
                        fit -= 1
                    if not take(m, lone=False):
                        break
                    if m.block_id in picked_ids:
                        self._offer_of[m.block_id] = offer
            self._note_ledger()

        if pins:
            self.gpu_pool.touch(pins)
        if not picked:
            return []
        # Destinations: reserved members draw their unit's rows; lone victims
        # get exactly the idle rows ``room`` counted.
        # Unit-less copies first, into rows that back no free GPU twin
        # (``fresh_room`` counted them; a unit start since may have taken
        # one, so a shortfall drops the last of them, as host-full).
        lone_picks = [b for b in picked if b.block_id not in self._res_members]
        fresh_picks = [b for b in lone_picks if b.block_id in fresh_ids]
        other_picks = [b for b in lone_picks if b.block_id not in fresh_ids]
        fresh_rows = self._alloc_rows(len(fresh_picks), guarded=True)
        lone_rows = self._alloc_rows(len(other_picks))
        if len(fresh_rows) < len(fresh_picks):
            # Short: a pick that needs no copy any more (below) takes no row.
            fresh_picks = [
                b for b in fresh_picks if tier.state(b) is BlockState.DIRTY
            ]
        drop = {b.block_id for b in fresh_picks[len(fresh_rows):]}
        for bid in drop:
            ident = (bid, tier.generation[bid])
            if ident not in self._dropped:
                self._dropped.add(ident)
                c.demote_dropped_host_full += 1
        # The others cannot fall short: room() counted them.
        drop.update(b.block_id for b in other_picks[len(lone_rows):])
        if drop:
            picked = [b for b in picked if b.block_id not in drop]
        # Host rows were evicted since the
        # picks (``room``, ``_alloc_rows``), and a pick may have been DIRTY only
        # for one of them: an older copy under its key (``_host_holds_foreign``)
        # or a row of the one unit that retained it. No restore reads such a
        # page now and the host offers nothing under its keys, so it is CLEAN,
        # as any page outside every retained window: ``begin_demote`` passes
        # over it and it is unpicked.
        self._staged = tier.begin_demote(picked)
        if len(self._staged) < len(picked):
            staged = {t.block.block_id for t in self._staged}
            self._unpick([b for b in picked if b.block_id not in staged])
            picked = [b for b in picked if b.block_id in staged]
        fresh_rows.reverse()
        lone_rows.reverse()
        out: list[KVCacheBlock] = []
        for b in picked:
            if b.block_id in self._res_members:
                out.append(self._draw_row(b.block_id))
            elif b.block_id in fresh_ids:
                out.append(fresh_rows.pop())
            else:
                out.append(lone_rows.pop())
        if fresh_rows or lone_rows:
            self.cpu_pool.free_blocks(fresh_rows + lone_rows)  # unpicked
        self._note_reserved()
        if not picked:
            return []
        self.host_rows = out
        c.credits_d_issued += len(picked)
        c.copy_reactive_rows += sum(
            1 for b in picked if b.block_id not in self._offer_of
        )
        # The demotion pin now protects them: drop the hold.
        self._release_held([b for b in picked if b.block_id in self._held_gpu])
        return picked

    @property
    def bytes_d(self) -> int:
        """Opt-in D2H byte cap per rank (``COPY_BYTES_D_MIB``; 0 = rows
        only)."""
        return self._bytes_d

    @bytes_d.setter
    def bytes_d(self, value: int) -> None:
        self._check_byte_cap(int(value), self._row_bytes)
        self._bytes_d = int(value)

    @property
    def row_bytes(self) -> int:
        """Host row bytes per rank (set at bind by the runtime)."""
        return self._row_bytes

    @row_bytes.setter
    def row_bytes(self, value: int) -> None:
        self._check_byte_cap(self._bytes_d, int(value))
        self._row_bytes = int(value)
        self._apply_lane_defaults()

    @staticmethod
    def _check_byte_cap(bytes_d: int, row_bytes: int) -> None:
        """A nonzero byte cap smaller than one physical row would
        make every demotion budget 0 (``left // row_bytes`` == 0) and
        silently disable the walker. Refused as soon as both are known."""
        if bytes_d > 0 and row_bytes > 0 and bytes_d < row_bytes:
            raise ValueError(
                f"{BYTES_D_ENV}: a byte cap of {bytes_d} B per rank is smaller "
                f"than one host row ({row_bytes} B); set 0 (rows only) or at "
                f"least {-(-row_bytes // (1 << 20))} MiB"
            )

    @property
    def credits_d(self) -> int:
        """Demotion-direction row credits (``credits_cap`` unless the D env
        or an assignment set its own)."""
        return self.credits_cap if self._credits_d is None else self._credits_d

    @credits_d.setter
    def credits_d(self, value: int | None) -> None:
        self._credits_d_explicit = True
        self._credits_d = value

    def _d_capacity(self) -> int:
        """Sustainable demotion rows per batch, before transient deductions."""
        rows = self.credits_d
        if self.bytes_d > 0 and self.row_bytes > 0:
            rows = min(rows, self.bytes_d // self.row_bytes)
        return max(0, rows)

    def _d_budget(self) -> int:
        """Demotion credits left: rows (``credits_d``), and, with a byte cap
        per rank (``bytes_d``), the rows the bytes left still cover."""
        # Lane-1 (RUNNING) copies in flight have their own sub-budget
        # (``_lane1_budget``) and never reduce this one: a slack copy must
        # never delay a reactive copy (lane-1 copies in flight
        # held the D credits, so a zero-running waiter's victims could not be
        # copied until the gate escaped, max_idle_wait 9).
        rows = self._d_capacity()
        in_flight = len(self.in_flight) - self._lane1_in_flight()
        row_credits_left = self.credits_d - in_flight
        if not self.split_directions:
            # Shared credits until the restore side keeps its own
            # account (``plans.begin_tick``): restore DMA and the credits
            # reserved for a waiting restore batch still count here.
            row_credits_left -= self.promote_dma + self.promote_reserved
        # Restore DMA consumes shared row credits, not demotion bytes.
        rows = min(rows, row_credits_left)
        if self.bytes_d > 0 and self.row_bytes > 0:
            # The opt-in byte cap is ONE D2H budget per rank.
            # Every demotion copy in flight is charged, lane 1 included
            # (lane 1 rows have their own credit share, its bytes do not).
            left = self.bytes_d - len(self.in_flight) * self.row_bytes
            rows = min(rows, left // self.row_bytes)
        return rows

    def _credits_returning(self, picked_ids=()) -> bool:
        """Demotion credits are temporarily exhausted by in-flight or
        just-picked D2H copies and will return as those copies ack."""
        if self._d_capacity() <= 0:
            return False
        if picked_ids:
            return True
        if not self.in_flight:
            return False
        if self.bytes_d > 0 and self.row_bytes > 0:
            return True
        return len(self.in_flight) > self._lane1_in_flight()

    def _lane1_in_flight(self) -> int:
        if not self._offer_of:
            return 0
        from vllm.merlin.kv_host_tier_iface import CopyLane

        return sum(
            1 for bid in self.in_flight
            if (o := self._offer_of.get(bid)) is not None
            and o.lane is CopyLane.RUNNING
        )

    LANE1_CREDIT_SHARE = 4  # lane 1 may hold at most credits_d / 4 in flight

    def _lane1_budget(self, quiet: bool) -> int:
        """Rows lane 1 (RUNNING) may offer this walk: none unless the tier is
        quiet (no gate wait, no waiting head need, no demand hint, no restore
        DMA or reserved restore credits, no backlog or reservation, no
        reactive pick this walk), else up to its own sub-budget of
        ``credits_d / LANE1_CREDIT_SHARE`` rows in flight (at least one row
        while ``credits_d`` > 0, so a small P still makes progress), and,
        with a byte cap, never past ``bytes_d`` for all copies in flight."""
        if not quiet or self.credits_d <= 0:
            return 0
        share = max(1, self.credits_d // max(1, self.LANE1_CREDIT_SHARE))
        rows = max(0, share - self._lane1_in_flight())
        if self.bytes_d > 0 and self.row_bytes > 0:
            left = self.bytes_d - len(self.in_flight) * self.row_bytes
            rows = min(rows, max(0, left // self.row_bytes))
        return rows

    def _sweep_offers(self) -> None:
        """Forget offer membership of blocks no copy will issue any more
        (not in flight, queued or reserved)."""
        if not self._offer_of:
            return
        queued = {b.block_id for b in self.backlog}
        for bid in list(self._offer_of):
            if (
                bid not in self.in_flight and bid not in queued
                and bid not in self._res_members
            ):
                del self._offer_of[bid]

    def _note_ledger(self) -> None:
        """Assembly ledger peaks (unique host rows held for unpublished
        units, reserved or in flight)."""
        if self.copyq is None:
            return
        rows = self.copyq.assembly_rows()
        c = self.counters
        c.assembly_unique_rows_peak = max(c.assembly_unique_rows_peak, rows)
        if self.row_bytes > 0:
            c.assembly_unique_bytes_peak = max(
                c.assembly_unique_bytes_peak, rows * self.row_bytes
            )

    PRUNE_EVERY = 256

    def _prune_memos(self, tier) -> None:
        """Forget idents of content that no longer exists: the
        counted-once sets are keyed by (block id, generation) and a reused
        block's old generation can never come back."""
        if self.step - self._prune_step < self.PRUNE_EVERY:
            return
        self._prune_step = self.step
        gen = tier.generation
        for name in ("_dropped", "_dropped_cr", "_skipped", "_too_large"):
            ids = getattr(self, name)
            setattr(self, name, {i for i in ids if gen[i[0]] == i[1]})
        self._landed = {b: r for b, r in self._landed.items() if gen[b] == r[0]}
        self._landed_any = {
            b: r for b, r in self._landed_any.items() if gen[b] == r[0]
        }

    def issue(self, txn_id: int, gpu_block_ids: list[int]) -> None:
        tickets, self._staged = self._staged, []
        assert [t.block.block_id for t in tickets] == list(gpu_block_ids)
        self.txns[txn_id] = DemoteTxn(
            txn_id, self.epoch, tickets,
            acks=TxnAcks(self.epoch, txn_id, 0, self.world_size),
        )
        for ticket in tickets:
            self.in_flight[ticket.block.block_id] = ticket
        hub = (
            getattr(self.tier, "_index_hub", None) if self.gpu_pool is not None else None
        )
        if hub is not None and tickets:
            hub.on_inflight_changed([t.block.block_id for t in tickets])
        self._progress += sum(
            1 for t in tickets if self._gate_relevant(t.block.block_id)
        )
        self._update_credits()
        if self.copyq is not None and self._offer_of:
            # Per offer, the rows THIS transaction issues: a chunked offer
            # (credits, backlog) issues over several transactions and each
            # row is counted once, here (chunked grace).
            issued: dict[int, tuple[Any, int]] = {}
            for ticket in tickets:
                offer = self._offer_of.get(ticket.block.block_id)
                if offer is not None:
                    prev = issued.get(offer.offer_id)
                    issued[offer.offer_id] = (offer, (prev[1] if prev else 0) + 1)
            for offer, rows in issued.values():
                self.copyq.note_issued_rows(offer, rows)
                self.copyq.on_issued(offer, txn_id)

    def note_restore_issued(self, rows: int) -> None:
        """Restore (H2D) rows issued this tick (``credits_r_issued``; called
        by the plans tick)."""
        if rows > 0:
            self.counters.credits_r_issued += rows

    def set_promote_dma(self, blocks: int) -> None:
        """Restore (H2D) blocks issued and not completed, after loads issue.
        Called after the tick's walk, so a restore in flight
        voids the idle verdict that walk left (the breaker would otherwise
        release a waiter on the next admission with the restore, an
        opportunity per ``_victims_may_change``, in flight)."""
        self.promote_dma = blocks
        if blocks > 0:
            self.idle_steps = 0
            self._idle_fresh.clear()
        self._update_credits()

    def _update_credits(self) -> None:
        c = self.counters
        c.credits = len(self.in_flight) + self.promote_dma
        c.credits_peak = max(c.credits_peak, c.credits)
        if self.row_bytes > 0:
            c.bytes_d_inflight_peak = max(
                c.bytes_d_inflight_peak, len(self.in_flight) * self.row_bytes
            )
            c.bytes_r_inflight_peak = max(
                c.bytes_r_inflight_peak, self.promote_dma * self.row_bytes
            )

    # -- completion ---------------------------------------------------------
    def owns(self, txn_id: int) -> bool:
        return txn_id in self.txns

    def ack(self, txn_id: int, ranks: Iterable[int]) -> bool:
        """Record successful rank acks (idempotent per rank); True once all
        ranks acked and the transaction can commit."""
        return self.report(
            txn_id, [(rank, True, True) for rank in ranks]
        ) is TxnState.COMMIT

    def report(
        self, txn_id: int, reports: Iterable[tuple[int, bool, bool]]
    ) -> TxnState | None:
        """Record per-rank ``(rank, success, quiescent)`` reports of a
        demotion transaction; None when ``txn_id`` is not (or no longer) one.

        COMMIT: every rank succeeded and is quiescent (publish). UNWIND: a
        rank failed and every rank is quiescent (publish nothing; sources
        stay GPU-resident, the staged host blocks are released). PENDING: keep
        everything pinned."""
        txn = self.txns.get(txn_id)
        if txn is None or txn.acks is None:
            return None
        for rank, success, quiescent in reports:
            txn.acks.report(rank, success, quiescent)
            if success:
                txn.acked_ranks.add(rank)
        return txn.acks.state

    def take_txn(self, txn_id: int) -> DemoteTxn | None:
        return self.txns.pop(txn_id, None)

    def is_current(self, txn: DemoteTxn) -> bool:
        if txn.epoch == self.epoch:
            return True
        self.counters.stale_epoch_txns += 1
        return False

    def still_valid(self, gpu_block_id: int) -> bool:
        """The source of an in-flight demotion still holds the content the
        copy read (only then may its host copy be published)."""
        ticket = self.in_flight.get(gpu_block_id)
        return ticket is not None and self.tier.demote_still_valid(ticket)

    def finish(self, txn: DemoteTxn, landed: Sequence[bool]) -> None:
        """``txn``'s copies are over; ``landed[i]``: ticket i's host copy was
        published. Releases every source pin (published ones to the front of
        the free queue)."""
        # A finished copy is its units' progress, landed or not.
        self._note_unit_progress(t.block for t in txn.tickets)
        for ticket in txn.tickets:
            bid = ticket.block.block_id
            self.in_flight.pop(bid, None)
            key = self._res_issued.pop(bid, None)
            if key is not None and key in self._res:
                # A landing (or a finished copy) is the unit's progress: a
                # slow but healthy pipe never stall-releases.
                self._res_progress[key] = self.step
        hub = (
            getattr(self.tier, "_index_hub", None) if self.gpu_pool is not None else None
        )
        if hub is not None and txn.tickets:
            hub.on_inflight_changed([t.block.block_id for t in txn.tickets])
        # Release order: only a reactive copy's published source
        # goes to the front of the free queue; a copy-queue lane's source was
        # copied ahead of eviction and keeps its place (tail on a free).
        front_ok = None
        acked: dict[int, tuple[Any, list[bool]]] = {}
        relevant = [self._gate_relevant(t.block.block_id) for t in txn.tickets]
        if self._offer_of:
            from vllm.merlin.kv_host_tier_iface import CopyLane

            front_ok = []
            for ticket, ok in zip(txn.tickets, landed, strict=True):
                offer = self._offer_of.pop(ticket.block.block_id, None)
                front_ok.append(offer is None or offer.lane is CopyLane.REACTIVE)
                if offer is not None:
                    acked.setdefault(offer.offer_id, (offer, []))[1].append(bool(ok))
        done = self.tier.end_demote(txn.tickets, landed, front_ok)
        # What this batch's landings published, before a later
        # same-key landing of the batch superseded it.
        published = self.tier.take_published()
        # An old epoch's copy (kept lane identity across reset) is no
        # lane outcome: the copy queue it was offered by was reset.
        if self.copyq is not None and txn.epoch == self.epoch:
            for offer, oks in acked.values():
                self.copyq.on_acked(offer, oks)
        c = self.counters
        done_ids = {id(t) for t in done}
        self._progress += sum(
            1 for t, r in zip(txn.tickets, relevant) if r and id(t) in done_ids
        )
        for t, r in zip(txn.tickets, relevant):
            if id(t) in done_ids:
                # Re-copy memo, with the keys it covered (every
                # lane in ``_landed_any``). The keys this landing published
                # count even when a later landing of the same batch already
                # superseded them: three same-key twins copied two
                # at a time otherwise each looked like a first copy again.
                rec = (
                    t.gen,
                    self._landed_keys(t.block, t.cid)
                    | (self._gpu_keys(t.block) & published.get(t.cid, set())),
                    self.step,
                )
                self._landed_any[t.block.block_id] = rec
                if r:
                    self._landed[t.block.block_id] = rec
        c.demoted += len(done)
        c.demote_discarded += len(txn.tickets) - len(done)
        self._update_credits()
        if self.units is not None:
            c.demoted_units = self.units.counters.units_host_registered

    def release_stale(self, txn: DemoteTxn) -> None:
        """A transaction of an older epoch (reset) drained: nothing is
        published, the sources are released normally and stay dirty."""
        self.finish(txn, [False] * len(txn.tickets))

    # -- cache_thrash HostTierEviction -------------------
    def is_host_backed(self, blocks: Sequence["KVCacheBlock"]) -> bool:
        """Reusing ``blocks`` loses no restore dependency: each is CLEAN by
        the tier-state relation (host twin under every key it carries, revalidated
        now; or not worth keeping). A demotion in flight is not backing."""
        tier = self.tier
        return all(tier.state(b) is BlockState.CLEAN for b in blocks)

    def demote(self, blocks: Sequence["KVCacheBlock"]) -> None:
        self.counters.thrash_demoted += 1

    def unit_lost(self, blocks: Sequence["KVCacheBlock"]) -> None:
        if any(self._dirty(b) for b in blocks):
            self.counters.thrash_unit_lost += 1

    # -- reclaim accounting --------------------------------------------------
    def _reclaim_escaping(self) -> bool:
        """The dirty GPU reclaim being booked now is charged to an escaping
        admission, by ``account_reclaims``'s rule: the dirty reclaims since
        the last walk (this one included) do not exceed the escapes'
        protected victims (``_escape_pending``)."""
        pending = self._escape_pending
        if pending <= 0 or self.gpu_pool is None or self.gpu_pool.tier is None:
            return False
        delta = self.gpu_pool.tier.counters.reclaimed_dirty - self._dirty_seen
        return delta <= pending

    def account_reclaims(self) -> None:
        """Attribute dirty reclaims since the last call (``BlockTierState``
        counts them at the pop): to escaped admissions first, the rest to
        running allocations."""
        if self.gpu_pool is None or self.gpu_pool.tier is None:
            return
        tc = self.tier.counters
        delta = tc.reclaimed_dirty - self._dirty_seen
        self._dirty_seen = tc.reclaimed_dirty
        c = self.counters
        escaped = min(delta, self._escape_pending)
        c.demote_missed_escape += escaped
        c.demote_missed_running += delta - escaped
        self._escape_pending = 0
        c.demote_redemoted = tc.reclaimed_backed
        c.reclaimed_unretained = tc.reclaimed_unretained
        if self.units is not None:
            c.unit_lost = self.units.counters.units_lost
            c.demoted_units = self.units.counters.units_host_registered
            by_kind = getattr(self.units, "missed_by_kind", None)
            if by_kind is not None:
                c.demote_missed_fa = by_kind.get("full", 0)
                c.demote_missed_recurrent = by_kind.get("recurrent", 0)
                c.demote_missed_sw = by_kind.get("sliding", 0)
                c.demote_missed_other = by_kind.get("other", 0)
                c.demote_missed_units = self.units.missed_units

    # -- admission gate -----------------------------------------------------
    def _soon_free(self) -> int:
        """In-flight sources that return to the free queue on completion."""
        return sum(1 for t in self.in_flight.values() if t.block.ref_cnt == 1)

    def _victims_may_change(self) -> bool:
        """A pending transfer could change an admission's victims
        or free a host row. It errs to waiting: any demotion
        copy in flight, of any lane, whatever its source's references (one
        returning to the free queue lands CLEAN, a reactive one at the front;
        a source another request also pins still releases its destination
        row, which then backs no free twin), or restore DMA in flight (its
        completion releases the host rows it reads). Restore DMA that frees
        no row a unit-less copy may take makes a futile wait: an accepted
        cost, bounded by the escape count. Without any, a victim the
        walker refuses stays refused.

        Known limit (bounded class): the check does not prove the
        transfer can spare this victim (a landing row the guard protects, a
        copy whose source stays pinned by a running request): such waits are
        futile but end at the escape count, charged as escapes."""
        # ``in_flight`` holds exactly the demotion copies issued and not yet
        # finished (``issue`` / ``finish``), every lane: a
        # GRACE / PREEMPT / RUNNING copy releases its destination row too.
        return bool(self.promote_dma or self.in_flight)

    def _dup_first_forced(self) -> list["KVCacheBlock"]:
        """The free, dirty GPU twins of the units to copy first: units evicted
        early whose twin a draw or the walk's lookahead met, until settled."""
        forced = self._df_forced
        if not forced or self.units is None:
            return []
        pending = self.units._dup_first_pending
        for uid in [u for u in forced if u not in pending]:
            del forced[uid]
        return [
            b for b in self.units.dup_first_twins(forced)
            if b.ref_cnt == 0 and self._dirty(b)
        ]

    def _dup_first_hold(
        self, request: "Request", num_new_blocks: int, adopted
    ) -> bool:
        """the exact draw check. True holds
        this admission for a walk: its ``num_new_blocks`` pops (after
        adopting ``adopted``; a restore's destinations and tails are in the
        count) would reclaim every GPU block of a key whose host copy an
        early eviction dropped, or (``MERLIN_KV_HOST_TIER__GUARD_REQUIRED_KEYS``
        on, the default) of any required key of such a unit that only the
        GPU holds. The unit is copied first by the next walk
        (its twin then leaves the free queue, transfer-pinned, and lands
        backed). After ``DUP_FIRST_DRAW_WAIT_WALKS`` walks, or at once when
        no copy can progress, the hold is vetoed: the draw goes ahead."""
        units = self.units
        rid = request.request_id
        held = self._df_holds.get(rid)
        if held is not None and held[2]:
            return False  # vetoed: this admission draws as it is
        if not units._dup_first_pending:
            self._df_holds.pop(rid, None)
            return False
        exclude = frozenset(
            b.block_id for group in adopted for b in group if not b.is_null
        )
        drawn: list[KVCacheBlock] = []
        for n, (block, _keyed, destroyed) in enumerate(
            iter_pool_reclaims(self.tier.pool, num_new_blocks, exclude), 1
        ):
            drawn.append(block)
            drawn.extend(p for p in destroyed if p.block_id not in exclude)
            if n >= num_new_blocks:
                break
        uids = units.dup_first_draw_hits(drawn)
        if not uids:
            self._df_holds.pop(rid, None)
            return False
        dfc = units.dup_first_counters
        if held is None:
            if not self.can_progress():
                dfc.dup_first_draw_vetoes += 1
                self._df_holds[rid] = [self.step, 0, True]
                return False
            held = self._df_holds[rid] = [self.step, 1, False]
            dfc.dup_first_draw_waits += 1
            dfc.dup_first_draw_wait_steps += 1
        elif held[0] != self.step:
            if held[1] >= DUP_FIRST_DRAW_WAIT_WALKS or not self.can_progress():
                dfc.dup_first_draw_vetoes += 1
                held[2] = True
                return False
            held[0] = self.step
            held[1] += 1
            dfc.dup_first_draw_wait_steps += 1
        dfc.dup_first_draw_wait_max = max(dfc.dup_first_draw_wait_max, held[1])
        for uid in uids:
            self._df_forced.setdefault(uid)
        if not (self.gate_running and _is_running_request(request)):
            self._head_need = num_new_blocks
            self._stuck.pop(rid, None)
        # The walk's window covers this draw too.
        self.demand_hint = max(self.demand_hint, num_new_blocks)
        return True

    def _charge_escape(
        self, request: "Request", num_new_blocks: int, exclude: frozenset[int]
    ) -> None:
        """An admission escapes: its reclaims of protected content are this
        escape's loss (``demote_missed_escape``). Every escape path
        charges the raw protected victims (``mirror=False``),
        not only those the walker would copy, so a refused unit-less victim is
        never a running miss. ``demote_escapes`` counts the escaping
        admission once (a request polled again before it
        allocates escapes again; the reclaim attribution is per poll, as
        ``account_reclaims`` clears it every walk)."""
        raw = self.protected_victims(num_new_blocks, exclude, mirror=False)
        if raw:
            self._escape_pending += raw
            rid = request.request_id
            npre = getattr(request, "num_preemptions", 0)
            if self._escaped.get(rid) != npre:
                self._escaped[rid] = npre
                self.counters.demote_escapes += 1

    def note_draws(self, num_blocks: int) -> None:
        """``num_blocks`` GPU blocks an admission drew from the free pool
        (its restore destinations and tails included): the next walk's
        duplicates-first reach covers as many more reclaims, so a unit whose
        twins a draw of that size would reach is not evicted early (it
        would only hold the next such admission for its re-copy).
        Recorded only with duplicates first on (nothing else reads it)."""
        if num_blocks > 0 and self.units is not None and getattr(
            self.units, "dup_first", False
        ):
            self._draws += num_blocks

    def can_progress(self) -> bool:
        """A demotion is in flight or can be issued (credits come back as
        restores complete); False only when nothing will free a victim.
        Any demotion in flight counts, copy-queue lanes included: its landing
        can release a host row for a refused unit-less victim even when the host
        is full. Known limit: a slow copy-queue copy is not breaker progress, so
        the idle breaker can still release a refused victim before it lands."""
        if self.promote_dma or self.in_flight:
            return True
        return self.credits_cap > 0 and self.cpu_pool.get_num_free_blocks() > 0

    def _abandoned_in_flight(self, node_units, *, cached: bool = False) -> bool:
        """True only when an abandoned unit in ``node_units`` still has an
        in-flight copy whose owners are all abandoned. A shared-prefix copy
        in flight for a live co-owner (or a live co-owner's private copy)
        must not starve an abandoned unit from restarting."""
        units = self.units
        if units is None or not self.in_flight:
            return False
        if not any(units.is_abandoned(u.uid) for u in node_units):
            return False
        stalled = self._walk_abandoned_inflight if cached else None
        if stalled is None:
            stalled = set()
            for ticket in self.in_flight.values():
                owners = units.unit_of_block(ticket.block)
                if owners and all(units.is_abandoned(o.uid) for o in owners):
                    stalled.update(o.uid for o in owners)
            if cached:
                self._walk_abandoned_inflight = stalled
        return any(u.uid in stalled for u in node_units)

    def hold_recorded(self, uid) -> int:
        """Pin the free members of a unit just recorded at finish or
        preemption (goal 4; the g4 parity soak lost uid 28 this way).

        A member its request no longer references (freed during the turn)
        is CLEAN while no unit depends on it (``retains_fn``), so no walk
        copied or held it; the record makes it DIRTY where it sits in the
        GPU free queue, and the next step's running allocation pops the
        queue head BEFORE the next walk meets the unit. The pins are
        hold-ahead pins (``_ahead_held``): the next walk judges them after
        its window, and the hold budget, the running headroom floor and the
        store-pin cap apply as to every hold (``_hold``). Returns the pins."""
        if self.gpu_pool is None or self.units is None:
            return 0
        unit = self.units.units.get(uid)
        if unit is None:
            return 0
        free = {
            b.block_id: b for b in self.units.gpu_members(unit)
            if b.ref_cnt == 0 and not b.is_null
        }
        if not free:
            return 0
        headroom = (
            self.headroom_now if self.headroom_now is not None
            else self._last_headroom
        )
        # Only a unit with a member the next step's running allocation can
        # reach: the first H_run blocks of the free queue (H_run never
        # under-estimates it; a waiting admission is gated by
        # ``protected_victims``, which counts the now-DIRTY members). A unit
        # whose free members all sit deeper is met by the next walk before
        # any allocation reaches it, as every unit is. A reached unit has all
        # its free members pinned, never a part: a part-pinned unit took
        # hold budget the walk then refused its other members for
        # (``held_capped`` stalls, twins soak).
        if not self._free_queue_prefix(free, headroom):
            return 0
        free = list(free.values())
        pins: list[KVCacheBlock] = []
        # A refusal here (hold budget, floor) is no walk's refusal: the next
        # walk judges the unit and counts its own (``demote_held_capped`` is
        # the walk's stall signal).
        capped = self.counters.demote_held_capped
        self._hold(free, self.gpu_pool.get_num_free_blocks(), headroom, pins)
        self.counters.demote_held_capped = capped
        if pins:
            self.gpu_pool.touch(pins)
            for b in pins:
                self._ahead_held.setdefault(b.block_id, self.step)
            self.counters.demote_held_at_record += len(pins)
        return len(pins)

    def _free_queue_prefix(self, wanted: dict, reach: int) -> list:
        """The blocks of ``wanted`` (block id -> block) among the first
        ``reach`` blocks of the GPU free queue, in queue order. O(reach)."""
        queue = self.gpu_pool.free_block_queue
        tail = queue.fake_free_list_tail
        block = queue.fake_free_list_head.next_free_block
        out = []
        left = len(wanted)
        for _ in range(max(reach, 0)):
            if block is None or block is tail:
                break
            if block.block_id in wanted and wanted[block.block_id] is block:
                out.append(block)
                left -= 1
                if not left:
                    break
            block = block.next_free_block
        return out

    def _protect_threatened(
        self, node, order, fresh, ahead_prev: dict, displaced: dict,
        pins: list, picked_ids, *, gpu_free: int, headroom: int,
        pending_charged: int, entry=None,
    ) -> tuple[int, int]:
        """Hold ahead the unit of a threatened dirty reclaim victim ``node``
        (a window victim or an exact draw's) that the walk refused for now
        (``held_capped`` or ``assembly``): every free dirty member of its
        owners is pinned as a hold-ahead pin (``_ahead_held``), as the
        hold-ahead branch pins a unit it may not start yet. Without this the
        walk moved on (in the hold-ahead branch it stopped) and the next
        allocation reclaimed the victim (24-agent swarm test: missed_copy x3,
        stall x1, each member 0 of a nearly backed unit). The next walk judges
        the pins again (the unit then starts when its slot or budget allows);
        the existing aging (``_hold_stall_steps``), the hold budget
        (``_shed_holds``) and ``_sweep_held`` release them.

        Whole or not at all, like ``hold_recorded``: a part-pinned unit takes
        hold budget its own start then lacks, and starves other starts. When
        the budget is short, earlier walks' speculative hold-ahead pins give
        their charge back first (pinned, so off the free queue; released to its
        tail after the walk, as ``_displace_ahead``), never one of this unit's
        members nor another threatened unit's pin; every other limit is
        ``_hold``'s (the running headroom, the waiting head's floor, the
        store-pin cap). A unit with more copy sources than the store-pin cap
        is never held (it can never start). Nothing is copied or reserved. A
        victim left unpinned is counted (``demote_threat_unprotected``).
        Returns ``(gpu_free, pending_charged)``.

        ``entry``: the walk's memo of the owner set (``_walk_order``) when
        ``fresh`` came from its aggregate (``_walk_fresh``). A duplicate-key
        twin of a prefix every seat shares maps to every seat's units, so the
        walk met the same owner set once per twin in the window and scanned
        its thousands of ``fresh`` members each time, mostly to find the hold
        budget short (24 seats on the engine defaults: 677 calls and
        2 million member tests per walk, 5.5 s a step). The members a hold
        would pin are read once per aggregate state and unit-table version
        (``_WalkUnit.thr``); the list is built only when the budget allows
        the hold. ``_unit_memo_check`` compares every answer with the scan."""
        c = self.counters
        if self.max_store_pins and len(fresh) > self.max_store_pins:
            # More copy sources than the store-pin cap: ``_start_verdict``
            # refuses it for good, not for now; holding it only takes budget.
            c.demote_threat_unprotected += 1
            return gpu_free, pending_charged
        held = self._held_gpu

        def wanted(m) -> bool:
            bid = m.block_id
            return (
                m.ref_cnt == 0 and bid not in held
                and bid not in self.in_flight and bid not in picked_ids
                and self._dirty(m) and self._in_unit(m)
            )

        def scan() -> tuple[list, set[int]]:
            out = []
            seen: set[int] = set()
            for m in [node, *fresh]:
                bid = m.block_id
                if bid in seen:
                    continue
                seen.add(bid)
                if wanted(m):
                    out.append(m)
            return out, seen

        node_id = node.block_id
        tail = None
        if (
            entry is not None
            and self._fresh_from is not None
            and self._fresh_from[0] == node_id
            and self._fresh_from[1] is entry
        ):
            agg = self._walk_aggr(entry)
            if entry.agg_key == self._fresh_from[2]:
                if not wanted(node):
                    if self._unit_memo_check:
                        ref = scan()[0]
                        assert not ref or ref[0] is not node, node_id
                    return gpu_free, pending_charged
                key = (
                    entry.agg_key,
                    getattr(self.units, "_struct_version", None),
                )
                if entry.thr_key != key:
                    pin = [m for m in agg[1] if wanted(m)]
                    entry.thr = (pin, {m.block_id for m in pin})
                    entry.thr_key = key
                tail, tail_ids = entry.thr
                n_want = len(tail) + (0 if node_id in tail_ids else 1)
                act_pos = agg[5]
                if self._unit_memo_check:
                    ref, ref_seen = scan()
                    ref_own = {m.block_id for m in order} | ref_seen
                    got = [node] + [m for m in tail if m is not node]
                    assert [m.block_id for m in ref] == [
                        m.block_id for m in got
                    ] and len(ref) == n_want, (node_id, len(ref), n_want)
                    assert ref_own == set(act_pos) | {node_id}, node_id
        if tail is None:
            want, seen = scan()
            if not want or want[0] is not node:
                return gpu_free, pending_charged
            n_want = len(want)
        charged = self._charged() + pending_charged
        over = charged + n_want - self._hold_cap()
        took: list[int] = []
        if over > 0:
            if tail is None:
                own = {m.block_id for m in order}
                own.update(seen)
            else:  # ``order`` is the met block and ``act``; ``fresh`` is in it
                own = act_pos
            for bid in reversed(ahead_prev):
                if len(took) >= over:
                    break
                b = held.get(bid)
                if (
                    b is None or bid in displaced or bid in own
                    or bid == node_id
                    or bid in self._threat_held
                    or b.ref_cnt != 1 or bid in self.in_flight
                    # ``act`` leaves out the unit's members picked this walk.
                    or (tail is not None and bid in picked_ids
                        and bid in entry.idset)
                ):
                    continue
                took.append(bid)
            if len(took) < over:
                c.demote_threat_unprotected += 1
                return gpu_free, pending_charged
        n = len(took)
        if tail is not None:
            want = [node] + [m for m in tail if m is not node]
        # ``_hold``'s refusals here are not the walk's stall signal (the
        # unit's own verdict was counted), as in ``hold_recorded``.
        capped, held_n = c.demote_held_capped, c.demote_held
        n_pins = len(pins)
        after = self._hold(
            want, gpu_free + n, headroom, pins, picked_ids, charged=charged - n,
        )
        c.demote_held_capped = capped
        new = pins[n_pins:]
        if len(new) < len(want):
            # A part only (headroom, floor, store pins): roll it back.
            for b in new:
                del self._held_gpu[b.block_id]
            del pins[n_pins:]
            c.demote_held = held_n
            c.demote_threat_unprotected += 1
            return gpu_free, pending_charged
        for bid in took:
            displaced[bid] = self._held_gpu[bid]
        c.demote_threat_displaced += n
        for b in new:
            self._ahead_held.setdefault(b.block_id, self.step)
            self._threat_held.add(b.block_id)
        c.demote_threat_held += len(new)
        return after, pending_charged - n + (gpu_free + n - after)

    def _displace_ahead(
        self, ahead_prev: dict, displaced: dict, node, order, need: int,
        fresh, *, gpu_free: int, headroom: int, charged: int, **kw,
    ):
        """A window unit refused ``held_capped`` takes the hold budget of
        earlier hold-ahead pins (goal 4b): the fewest charged ones (most
        recent first, none of its own members) that let it start. Returns
        ``(start, n)`` with the n pins marked in ``displaced`` (released
        after the walk), or None (the refusal stands)."""
        own = {m.block_id for m in order}
        cands = []
        for bid in reversed(list(ahead_prev)):
            b = self._held_gpu.get(bid)
            if (
                b is not None and bid not in displaced and bid not in own
                and b.ref_cnt == 1 and bid not in self.in_flight
            ):
                cands.append(b)
        free_members = sum(
            1 for m in fresh
            if m.ref_cnt == 0 and m.block_id not in self._held_gpu
        )
        floor = headroom + self._last_head_need
        n = max(
            charged + free_members - self._hold_cap(),
            floor - (gpu_free - free_members),
            0,
        )
        if not 0 < n <= len(cands):
            return None
        verdict, start = self._start_verdict(
            node, order, need, gpu_free=gpu_free + n, headroom=headroom,
            charged=charged - n, head_need=self._last_head_need,
            walk_cache=True, credits_back=False, **kw,
        )
        if verdict is not None:
            return None
        for b in cands[:n]:
            displaced[b.block_id] = b
        return start, n

    def _start_verdict(
        self, node, order, need: int, *, gpu_free: int, headroom: int,
        budget: int, active: dict, committed: int, picked_ids=frozenset(),
        head_need: int = 0, charged: int | None = None, host=None, agg=None,
        fresh_agg=None, walk_cache: bool = False,
        credits_back: bool | None = None, owners: list | None = None,
    ):
        """Whether the walker starts (or continues) the multi-member unit it
        meets at ``node`` now, before host rows: the ONE predicate the walk
        and the admission gate's mirror share. ``owners``: the owners ``node``
        is met with (``_met_members``; None: all of its owners). Returns
        ``(verdict, (node_units, rows, key, owned, fresh, whole))``; ``verdict``
        is
        None (go on to host rows) or why not: ``never_fit`` (larger than the
        cache), ``credits`` (every DMA credit taken), ``not_ready`` (nothing
        copyable yet), ``assembly`` (MAX_ASSEMBLING units in progress, or
        they and this one exceed the cache), ``gpu_tight`` (pinning its free
        members would take the running headroom), ``held_capped`` (or the
        waiting head's need, unless the unit issues whole this walk
        ``_issues_whole``; or exceed the hold cap),
        ``stalled`` (it gave up its start and a copy is still in flight).
        ``whole``: the head floor was waived for this unit (
        ``_issues_whole``), so the walk's ``take`` skips it for these pins;
        False whenever the floor does not bind."""
        tier = self.tier
        units = self.units
        node_units = units.unit_of_block(node) if owners is None else owners
        if agg is None:
            rows = self._unit_rows(node_units, order, host)
            key = next(
                (self._res_members[m.block_id] for m in order
                 if m.block_id in self._res_members),
                None,
            )
        else:  # the memoized walk (``_walk_order``) read the unit's members
            rows, key = len(host) + agg[0], agg[1]
        owned = key is not None or any(u.uid in active for u in node_units)
        if fresh_agg is None:
            fresh = [
                m for m in order
                if m.block_id not in picked_ids
                and m.block_id not in self.in_flight
                and m.block_id not in self._res_members
                and self._dirty(m)
            ]
            free_members = ready = None
        else:  # the memoized walk read them once per owner set (``_walk_fresh``)
            fresh, free_members, ready = fresh_agg
        whole = False
        start = (node_units, rows, key, owned, fresh, whole)
        if charged is None:
            charged = self._charged()
        if rows > self._host_capacity():
            return "never_fit", start
        if self._abandoned_in_flight(node_units, cached=walk_cache):
            return "stalled", start
        if not owned:
            if need and budget <= 0 and not (
                self._credits_returning(picked_ids)
                if credits_back is None else credits_back
            ):
                return "credits", start
            if not need:
                return "not_ready", start
            if (
                self._slots_taken(active) >= self.max_assembling
                or self._over_host(
                    active, committed, rows, order, host, node_units
                )
            ):
                return "assembly", start
        if fresh:
            urgent = (
                self._preserve_units and head_need > 0 and need > 0 and budget > 0
            )
            # Under pressure reserve the complete host manifest, but pin only
            # the members the bounded copy/hold paths can accept this pass.
            # Shared-prefix owners may have a union larger than one hold cap.
            fits = self._store_pins_fit(fresh, picked_ids)
            if not fits and not (
                urgent and any(
                    tier.is_ready(m) and self._store_pins_fit([m], picked_ids)
                    for m in fresh
                )
            ):
                return "held_capped", start
            if free_members is None:
                free_members = sum(
                    1 for m in fresh
                    if m.ref_cnt == 0 and m.block_id not in self._held_gpu
                )
            if gpu_free - free_members < headroom and not urgent:
                return "gpu_tight", start
            # On the Hy4 lane every allocator checks dependency destruction.
            # An urgent copy may temporarily borrow H_run; DMA releases its source
            # refs, so preserving a unit is possible even when it fills the
            # entire free queue. Holds below remain bounded by hold_cap.
            floor = 0 if urgent else headroom + head_need
            if urgent:
                whole = True  # waive only the allocation floor, not credits
                start = (node_units, rows, key, owned, fresh, whole)
            if gpu_free - free_members < floor and self._issues_whole(
                fresh, need, budget, node_units=node_units, ready=ready
            ):
                # The head waits for preservation, including a multi-batch
                # unit. Reserve its host rows and allow bounded source holds;
                # keeping the head's allocation floor here prevents the very
                # copy that would make its draw safe. H_run and hold_cap remain.
                floor = headroom
                whole = True
                start = (node_units, rows, key, owned, fresh, whole)
            if not urgent and (
                gpu_free - free_members < floor
                or charged + free_members > self._hold_cap()
            ):
                return "held_capped", start
        return None, start

    # Units listed in full per line, at
    # most (``uids`` lists every one). ``_diag`` is set in ``__init__``; the
    # class default covers an instance built without it.
    _DIAG_NEVER_FIT_UNITS = 32
    _diag = False

    def _diag_never_fit(self, node, node_units, order, rows: int) -> None:
        """MERLIN_KV_TIER_DIAG=1: the ``never_fit`` verdict the walk met at
        ``node`` (once per block generation, with ``demote_unit_too_large``):
        the owning units, the rows ``_unit_rows`` summed for them (their host
        rows plus the GPU members not backed there) against the host's rows,
        and the met block's keys (group, short hash, primary or alias, owner
        count) and position (tokens, and its page in each owner's chain).
        Reads only; the verdict and the walk are unchanged."""
        from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id

        units, tier = self.units, self.tier
        host: set[int] = set()
        for u in node_units:
            host.update(b.block_id for b in units.host_members(u))
        gpu = sum(
            1 for m in order if m.block_id in self.in_flight or self._dirty(m)
        )
        keys = list(units._keys_of(self.gpu_pool, node))
        key_parts = [
            f"g{get_group_id(k)}:{bytes(get_block_hash(k))[:6].hex()}"
            f":{'primary' if i == 0 else 'alias'}"
            f":owners={len(units._key_units.get(k, ()))}"
            for i, k in enumerate(keys)
        ]
        owned = sorted(node_units, key=lambda u: u.uid)
        unit_parts = []
        for u in owned[: self._DIAG_NEVER_FIT_UNITS]:
            chain = units.ordered(u)
            where = "none"
            for k in keys:
                if k in u.keys:
                    g = get_group_id(k)
                    page = sum(
                        1 for x in chain[: chain.index(k)] if get_group_id(x) == g
                    )
                    where = f"g{g}:page={page}"
                    break
            unit_parts.append(
                f"{u.uid}:tokens={u.boundary}:{where}"
                f":host={len(units.host_members(u))}"
            )
        more = len(owned) - len(unit_parts)
        if more > 0:
            unit_parts.append(f"+{more}")
        logger.info(
            "KV tier diag: never_fit step=%d block=%d gen=%d tokens=%s "
            "units=%d rows=%d host_part=%d gpu_part=%d host_rows=%d "
            "members=%d keys=[%s] uids=[%s] owners=[%s]",
            self.step, node.block_id, tier.generation[node.block_id],
            getattr(node, "block_hash_num_tokens", None), len(owned), rows,
            len(host), gpu, self._host_capacity(), len(order),
            " ".join(key_parts), ",".join(str(u.uid) for u in owned),
            " ".join(unit_parts),
        )

    def _issues_whole(
        self, fresh, need: int, budget: int, *, node_units=(), ready=None
    ) -> bool:
        """Whether every fresh member of the unit issues its copy in this walk
        (all ready, and the credits cover every copy the unit needs), so its
        pins are transfer refs that return to the front of the free queue CLEAN
        when the copies land, never holds left to later walks. The waiting
        head's need is then not a reason to refuse the start: that head is the
        admission about to reclaim these very members, so the floor would make
        the walker refuse them, leave the gate's mirror nothing to protect, and
        let the admission destroy them uncopied. The running headroom
        (``gpu_tight``), the hold cap, ``_hold``'s floor for members left to
        later walks and the lone-block floor are unchanged. Walker and gate
        mirror share it through ``_start_verdict``; the walk's ``take`` skips
        the head floor for exactly these members.

        Not when the unit's host rows would come from evicting a unit whose free
        GPU twin (ref 0) loses its last host copy. Un-keying it turns the twin
        DIRTY again, so the copy only moves a dirty block into the head's
        reclaims. The caller asks only when the head floor binds, i.e. when
        ``gpu_free < headroom + head_need + free members``: the head's path is
        then the whole free queue, so every free twin is in it. A twin counts
        only when EVERY host row holding one of its keys is a row the plan
        frees; a row shared with a surviving unit keeps it CLEAN, and refusing
        in that case would reopen a lost-copy case. ``_backs_free_twin`` is not
        reused for this check: it does not flag a unit victim's re-dirtied
        twins. A twin already DIRTY (e.g. the same tokens
        recomputed into a new generation under the same keys) loses nothing and
        is skipped, and only host rows holding the twin's own content
        (``host_src == content_id``) count as its backing, so a foreign copy
        under the same key neither vetoes nor masks.

        A member that is a live write frontier
        (``BlockTierState.is_frontier``: on ``live_ids`` and referenced, its
        writer's table) does not make the unit "not whole". It is not
        copyable now (``is_ready``), but it is never a free-queue victim and
        the walk never pins it from the free pool, so it costs the head
        nothing: the unit's free members issue now as for a whole unit, and
        the frontier member waits in the backlog (a referenced hold,
        uncharged) until its writer moves on or the stall release gives the
        start up. A not-ready member that is not a referenced frontier
        (unacked or masked content, a ref-0 block in a stale set included)
        still refuses the waiver.

        Known limits:
        * The gate's mirror judges ``need <= budget`` against the full
          ``_d_budget()``, while the walk spends credits on the backlog and
          earlier victims first, so it may refuse a unit the mirror counted.
          The head then waits on a copy that is not issued until the escape
          count (ESCAPE_STEPS consecutive waits without progress) releases it;
          the unit is lost (charged as an escape, not a running miss).
        * A whole unit's copy that never lands keeps its sources
          transfer-pinned, so a head with no other free room stays short of
          blocks for as long as the DMA is outstanding (as for any copy in
          flight; the stall release does not fire while a copy is in flight).
        * The walk calls this before ``room``, with rows its earlier lone
          picks counted but not yet allocated; the mirror cannot see those,
          so on a full host a walk whose lone picks take the last idle rows
          may evict where this probe saw idle rows (rare).
        * Head size: a plain-mode head (``note_head``) registers its
          full-sequence need, a coherent one (``admit``) only the chunk's fresh
          blocks, so a long plain head charges a larger floor and
          ``_shed_holds`` releases more holds. This is not starvation (the full
          sequence is the plain head's real admission requirement), but that
          head misses more copies."""
        tier = self.tier
        if ready is None:  # ``ready``: the memoized walk's answer (``_walk_aggr``)
            ready = all(tier.is_ready(m) or tier.is_frontier(m) for m in fresh)
        if not (need <= budget and ready):
            return False
        units = self.units
        # The idle check is a count, not a queue walk.
        if units is not None and units.idle_count(len(fresh)) < len(fresh):
            # The rows would come from an eviction: probe it as the walk's
            # ``room`` would (the unit's own backing, its predecessor's
            # visible prefix included, protected while it reserves).
            prev = units.protect(
                units._protected_rows | self._host_rows_of(node_units)
            )
            try:
                plan = units.plan(
                    len(fresh), self.step,
                    for_units=[u.uid for u in node_units], count=False,
                    **self._near_args(fresh),
                )
            finally:
                units.protect(prev)
            gone = frozenset(plan.rows)
            host = self.cpu_pool.cached_block_hash_to_block
            for uid in plan.victims:
                u = units.units.get(uid)
                if u is None:
                    continue
                for m in units.gpu_members(u):
                    if m.ref_cnt != 0 or tier.is_dirty(m):
                        # An already-DIRTY twin (e.g. a recomputed
                        # generation under the same key) loses nothing.
                        continue
                    cid = tier.content_id(m)
                    if cid is None:
                        continue  # unstamped: no host copy can back it
                    for key in self._gpu_keys(m):
                        backing = [
                            h for h in host.get_blocks(key)
                            if tier.host_src.get(h.block_id) == cid
                        ]
                        if backing and all(h.block_id in gone for h in backing):
                            return False
        return True

    def _gate_context(self) -> dict:
        """The walker's start inputs as the next walk will see them if the
        waiter waits (no allocation): free GPU blocks now, the last walk's
        headroom, the credits left, the units in progress and their rows."""
        active = self._active_units()
        return dict(
            gpu_free=self.gpu_pool.get_num_free_blocks(),
            headroom=self._last_headroom,
            head_need=max(self._head_need, self._last_head_need),
            budget=self._d_budget(),
            active=active,
            committed=self._committed_rows(active),
        )

    def _unitless_row_ok(self) -> bool:
        """Whether the walker's ``take`` finds a row for one unit-less copy
        (``room(1, src=...)`` then ``fresh_room``), without side effects; the
        caller sets ``lone_victims`` as the walk does. It is the one
        guarded capacity decision the admission mirror shares with the walk.
        An idle row the guard passes; else, with no idle row at all, the row
        ``room``'s plan would free (un-keyed: it backs nothing); idle rows
        that all back a free twin make ``room`` content without a plan and
        ``fresh_room`` refuse."""
        if self._guarded_rows(1):
            return True
        if self.units.idle_count(1):
            return False
        return self.units.can_reserve(
            1, self.step, **self._near_args(spare=True)
        )

    def _is_rule_a_unitless_drop(self, block: "KVCacheBlock") -> bool:
        """True when ``block`` is a unit-less intermediate block refused by
        Rule A so published host units are not evicted for it. False when no
        published unit occupies the host (unit-less full-host tests), when
        ``block`` belongs to a recorded unit, or when an unguarded idle host
        row is available for it."""
        units = self.units
        if units is None or not units._published or block.block_hash is None:
            return False
        if units.has_unit(block):
            return False
        ident = (block.block_id, self.tier.generation[block.block_id])
        if ident in self._dropped_rule_a:
            return True
        prev = units.lone_victims(True)
        try:
            return not self._unitless_row_ok()
        finally:
            units.lone_victims(prev)

    def _effective_copies(
        self, block: "KVCacheBlock", ctx: dict | None = None, why=None,
        wait_transient: bool = False, row_ok: list | None = None,
    ) -> list["KVCacheBlock"]:
        """The members the walker would copy when it meets ``block`` (its
        selection, without side effects): the unit's ready dirty members, or
        nothing when the unit is tiny, the walk would stop at it (credits,
        running headroom), or its rows cannot be reserved now. ``why``: a
        list that gets ``"host_full"`` when a unit-less block's copy is
        refused for want of a row it may take (``_unitless_row_ok``).
        ``wait_transient``: an admission gate that may wait (a WAITING /
        PREEMPTED allocation: waiting never stalls a running request) treats
        a unit the walker defers for a transient reason as a reason to wait,
        as a ``gate_running`` lane does (see below). ``row_ok``: a one-slot
        list that holds ``_unitless_row_ok`` for a caller that judges many
        blocks against one unchanged state (``protected_victims``): the
        verdict is read from the host once, not once per victim."""
        tier = self.tier

        def copyable(m: "KVCacheBlock") -> bool:
            return (
                m.block_id not in self.in_flight
                and self._dirty(m)
                and tier.is_ready(m)
            )

        if self._tiny(block):
            return []
        owners: list = []
        members = self._met_members(block, cached=False, owners_out=owners)
        order = [block] + [m for m in members if m is not block]
        copies = [m for m in order if copyable(m)]
        if self.units is None:
            if len(copies) > self.cpu_pool.get_num_free_blocks():
                return []
            return copies
        if len(order) == 1:
            # A lone block: the walker's ``take``. A unit-less one never evicts
            # a published unit (rule A, the same rule as ``room(src=...)``).
            if not copies:
                return []
            unitless = not self.units.has_unit(block)
            if unitless:
                # The walker's guarded decision, not any
                # free row. Judged before the transient stops below (a spent
                # credit or the pin floor hid the refusal, so
                # the victim was neither waited for nor charged as an escape);
                # ``admit`` then waits on it while a transfer is pending.
                prev = self.units.lone_victims(True)  # rule A, as the walk
                try:
                    if row_ok is None:
                        fits = self._unitless_row_ok()
                    else:
                        if not row_ok:
                            row_ok.append(self._unitless_row_ok())
                        fits = row_ok[0]
                    if not fits:
                        if why is not None and not self.units._published:
                            why.append("host_full")
                        return []
                finally:
                    self.units.lone_victims(prev)
            if ctx is None:
                ctx = self._gate_context()
            if not self._store_pins_fit([block]) or ctx["budget"] <= 0:
                # The walk stops: the store-pin cap, or no credits. An owned
                # victim (a unit's last GPU member) on a gate that may wait
                # is waited for like a multi-member unit's deferral
                # (``_start_verdict`` "credits" / "held_capped"), bounded by
                # ESCAPE_STEPS and the idle breaker, since the draw would
                # un-key the unit. Otherwise a copyable victim is admitted
                # silently (a running miss: pre-existing).
                if (
                    not unitless
                    and (self.gate_running or wait_transient)
                    and (self.backlog or self.in_flight)
                ):
                    return copies
                return []
            if block.ref_cnt == 0 and ctx["gpu_free"] - 1 < (
                ctx["headroom"] + ctx.get("head_need", 0)
            ):
                # The walk stops: its pin would take the headroom or the
                # waiting head's blocks (as ``take``).
                return []
            if not unitless and not self.units.can_reserve(
                1, self.step, **self._near_args((block,))
            ):
                return []
            return copies
        if ctx is None:
            ctx = self._gate_context()
        verdict, (node_units, _rows, _key, _owned, fresh, _whole) = self._start_verdict(
            block, order, len(copies), owners=owners or None, **ctx
        )
        if verdict is not None:
            # A running-gated lane waits briefly for in-flight or backlog copies
            # that will release holds and return CLEAN blocks to the queue front.
            # Bounded by ESCAPE_STEPS and the idle breaker (_preserve_units=False).
            if (
                (self.gate_running or wait_transient)
                and verdict in ("credits", "held_capped", "assembly")
                and (self.backlog or self.in_flight)
            ):
                return copies
            # The walker will not start it now: not a reason to wait.
            return []
        if fresh:
            # The walker's ``room``: its own backing protected while it
            # reserves (no side effects here).
            prev = self.units.protect(
                self.units._protected_rows | self._host_rows_of(node_units)
            )
            try:
                if not self.units.can_reserve(
                    len(fresh), self.step, **self._near_args(fresh)
                ):
                    return []  # its rows are pinned: it waits
            finally:
                self.units.protect(prev)
        return copies

    def protected_victims(
        self,
        num_new_blocks: int,
        exclude: frozenset[int] = frozenset(),
        *,
        mirror: bool = True,
        wait_transient: bool = False,
        refused: list[int] | None = None,
        victims: list["KVCacheBlock"] | None = None,
    ) -> int:
        """Protected blocks among the ``num_new_blocks`` reclaims an
        allocation makes after adopting ``exclude`` (allocation simulation in
        the allocator's pop order). ``mirror``: count only the
        members the walker would copy (``_effective_copies``); False counts
        every protected victim (what an escape is charged with).
        ``refused`` (mirror only): ``refused[0]`` is raised by the protected
        victims the walker refuses for want of a host row they may take
        (lost on admission as on a full host). ``victims`` collects the counted
        blocks so a waiting draw can tell the walker exactly what to save."""
        if num_new_blocks <= 0:
            return 0
        n = 0
        protected = 0
        counted: set[int] = set()
        # One decision per restore unit, as the walker makes it: the members
        # it would copy (``_effective_copies``), and whether it refused them
        # for host rows.
        decided: dict[tuple, frozenset[int]] = {}
        host_full: set[tuple] = set()
        # Owner sets judged by a duplicate copy of one of their pages while
        # they are too wide to start together: that decides for duplicates
        # only, the page itself is met with one owner (``_met_members``).
        by_duplicate: set[tuple] = set()
        # The walker's start inputs, read once per call (``_gate_context``).
        ctx_box: list = [None]
        row_ok: list[bool] = []  # ``_unitless_row_ok``, once per call

        def judge(block: "KVCacheBlock") -> int:
            if block.block_id in counted or not self._protected(block):
                return 0
            counted.add(block.block_id)
            if self.units is None or not mirror:
                if self.units is not None and self._is_rule_a_unitless_drop(block):
                    return 0
                if victims is not None:
                    victims.append(block)
                return 1
            owners = tuple(sorted(u.uid for u in self.units.unit_of_block(block)))
            ident = owners or ("block", block.block_id)
            if ident in by_duplicate and self._is_unit_page(block):
                ident = ("page", *owners)
            chosen = decided.get(ident)
            if chosen is None:
                if ctx_box[0] is None and self.units is not None:
                    ctx_box[0] = self._gate_context()
                why: list[str] = []
                chosen = decided[ident] = frozenset(
                    m.block_id
                    for m in self._effective_copies(
                        block, ctx_box[0], why, wait_transient, row_ok
                    )
                )
                if why:
                    host_full.add(ident)
                if (
                    not chosen and len(owners) > 1 and ident == owners
                    and not self._preserve_units
                    and not self._is_unit_page(block)
                ):
                    by_duplicate.add(ident)
            if block.block_id in chosen:
                if victims is not None:
                    victims.append(block)
                return 1
            if refused is not None and ident in host_full:
                refused[0] += 1
            return 0

        # Adoption happens before any pop: the adopted hits leave the
        # queue and their groups in the shadow first, never as reclaims.
        hub = getattr(self.tier, "_index_hub", None)
        if (
            self._dirty_victims
            and hub is not None
            and hub.active
            and hub._queue_hooked
            and _plain_free_queue(self.tier.pool)
        ):
            hub.flush()
            ft = hub.free_tree
            blocks = self.tier.pool.blocks
            dirty_bids: list[int] = []
            if ft.first_dirty_pos(num_new_blocks + len(exclude)) is not None:
                eff_limit = (
                    ft.prefix_limit_excluding(num_new_blocks, exclude)
                    if exclude
                    else num_new_blocks
                )
                if ft.first_dirty_pos(eff_limit) is not None:
                    for bid in ft.iter_dirty_in_prefix(eff_limit):
                        if exclude and bid in exclude:
                            continue
                        dirty_bids.append(bid)
                        protected += judge(blocks[bid])
            if _kts._STEPCOST_PARITY:
                ft.verify(self.tier.pool.free_block_queue)
                tc = self.tier.counters
                saved = (tc.backing_unproven, tc.backing_foreign)
                ref_dirty_bids: list[int] = []
                ref_n = 0
                for blk, _keyed, dest in iter_pool_reclaims(
                    self.tier.pool, num_new_blocks, exclude
                ):
                    if self._dirty_ref(blk):
                        ref_dirty_bids.append(blk.block_id)
                    for peer in dest:
                        if peer.block_id not in exclude and self._dirty_ref(
                            peer
                        ):
                            ref_dirty_bids.append(peer.block_id)
                    ref_n += 1
                    if ref_n >= num_new_blocks:
                        break
                tc.backing_unproven, tc.backing_foreign = saved
                if dirty_bids != ref_dirty_bids:
                    raise AssertionError(
                        f"protected_victims dirty-tree parity diverged: "
                        f"got={dirty_bids} ref={ref_dirty_bids} "
                        f"n={num_new_blocks} exclude={len(exclude)}"
                    )
            return protected
        for block, _keyed, destroyed in iter_pool_reclaims(
            self.tier.pool, num_new_blocks, exclude
        ):
            protected += judge(block)
            # The full destructive effect of the pop: a session break
            # un-hashes its peers whether or not they are reclaimed next.
            for peer in destroyed:
                if peer.block_id not in exclude:
                    protected += judge(peer)
            n += 1
            if n >= num_new_blocks:
                break
        return protected

    def note_head(
        self, request: "Request", num_new_blocks: int, shortfall: int
    ) -> None:
        """A WAITING / PREEMPTED admission refused before the gate
        (``allocate_slots``' non-coherent full-sequence check). Its need sets
        the next walk's head floor, as ``admit`` does, and a shortfall the
        in-flight copy sources cover is a shortfall wait counted as ``admit``'s
        real-shortfall branch counts it in coherent mode, so the refusal does
        not break the head's run of consecutive waits. No new state: every walk
        resets ``_head_need`` and the next admission overwrites it. The idle
        breaker is checked first, as in ``admit``. The need registered is the
        full sequence's (see ``_issues_whole``'s known limits, head size)."""
        self._demand_victims.pop(request.request_id, None)
        if (
            self.gpu_pool is None
            or num_new_blocks <= 0
            or num_new_blocks > self.gpu_pool.num_gpu_blocks
        ):
            # A same-step CoW deferral is not a demand demotion can satisfy.
            return
        self._head_need = num_new_blocks
        rid = request.request_id
        if self._gate_idle_for(rid, shortfall, lambda: self.protected_victims(
            num_new_blocks, mirror=self.can_progress(), wait_transient=True,
        ) > 0):
            # The idle breaker first, as ``admit``: no wait
            # can make progress, so the record goes and the break is counted.
            self._waits.pop(rid, None)
            self.counters.gate_idle_breaks += 1
            self._note_short(request, num_new_blocks, shortfall, held=False)
            return
        held = 0 < shortfall <= self._soon_free() and not self._escaping(rid)
        if held:
            self._wait(rid, num_new_blocks, scope=shortfall)
        self._note_short(request, num_new_blocks, shortfall, held=held)

    def _note_short(
        self, request: "Request", num_new_blocks: int, shortfall: int,
        held: bool,
    ) -> None:
        """The head poll's short-release history
        (``_recopy_takes_short_head``). A poll short of free blocks that asks
        at least the need of this request's last released short poll is
        stuck: the release did not let it fit (a fixed need, not a plan that
        lowers). A poll that fits and is not held forgets the history.

        So is a poll that the gate holds with no shortfall (its
        dirty victims) asking at least that need: a stuck head alternated
        between a short poll (protected) and a held one at the pin's release
        (not), so every other walk re-pinned the block, and the alternation
        restarted its wait's run before the escape bound. Kept per request
        until the walk: a later poll in the same pass (another request, a
        running decode drawing nothing) does not clear it."""
        if self.gate_running and _is_running_request(request):
            return
        rid = request.request_id
        if shortfall <= 0 and not held:
            self._stuck.pop(rid, None)
            self._short_released.pop(rid, None)
            return
        last = self._short_released.get(rid)
        if last is not None and num_new_blocks >= last:
            # The allocator's floor: it refuses until the free count reaches
            # the free blocks now plus the shortfall.
            self._stuck[rid] = (
                self.gpu_pool.get_num_free_blocks() + max(0, shortfall),
                num_new_blocks,
            )
        else:
            self._stuck.pop(rid, None)
        if shortfall > 0 and not held:
            self._short_released[rid] = num_new_blocks

    def admit(
        self,
        request: "Request",
        num_new_blocks: int,
        shortfall: int,
        adopted: Sequence[Sequence["KVCacheBlock"]],
    ) -> tuple[int, bool]:
        """``(shortfall, demotion_wait)`` for a WAITING / PREEMPTED request's
        allocation of ``num_new_blocks`` fresh blocks.

        ``shortfall`` is the allocator's real shortfall; ``adopted`` the
        blocks the allocation adopts (they leave the free queue before the
        fresh blocks are popped, so they are not reclaims).

        With duplicates first on, the draw is checked first
        (``_dup_first_hold``) and an admission that draws is recorded
        (``note_draws``).
        """
        # Only this poll's blocked draw may survive until the next walk.
        # A successful retry (including a zero-block draw) invalidates the old
        # prediction even when its blocks still have the same generation.
        self._demand_victims.pop(request.request_id, None)
        df = (
            self.units is not None and getattr(self.units, "dup_first", False)
            and self.gpu_pool is not None and shortfall <= 0
            and 0 < num_new_blocks <= self.gpu_pool.num_gpu_blocks
        )
        if df and self._dup_first_hold(request, num_new_blocks, adopted):
            return 0, True
        got = self._admit(request, num_new_blocks, shortfall, adopted)
        if (
            self.gpu_pool is not None
            and 0 < num_new_blocks <= self.gpu_pool.num_gpu_blocks
        ):
            self._note_short(request, num_new_blocks, shortfall, held=got[1])
        if df and got[0] <= 0 and not got[1]:
            self._df_holds.pop(request.request_id, None)
            self.note_draws(num_new_blocks)
        return got

    def _admit(
        self,
        request: "Request",
        num_new_blocks: int,
        shortfall: int,
        adopted: Sequence[Sequence["KVCacheBlock"]],
    ) -> tuple[int, bool]:
        if (
            self.gpu_pool is None
            or num_new_blocks > self.gpu_pool.num_gpu_blocks
        ):
            # Preserve the allocator refusal without installing a head floor.
            return shortfall, False
        rid = request.request_id
        # The waiting queue's head as of this admission pass: the
        # latest admission since the last walk; admission is
        # in queue order and stops at the first request that cannot go.
        if not (self.gate_running and _is_running_request(request)):
            self._head_need = num_new_blocks
        if self._gate_idle_for(rid, shortfall, lambda: self.protected_victims(
            num_new_blocks, frozenset(
                b.block_id for group in adopted for b in group if not b.is_null
            ), mirror=self.can_progress(), wait_transient=True,
        ) > 0):
            # Idle breaker: no wait can make progress. Release this
            # request's wait and let the allocator (and the scheduler's pin
            # yield, which a demotion wait suppresses) act on the real
            # shortfall; dirty victims are reclaimed as an escape.
            self._waits.pop(rid, None)
            if shortfall <= 0 and num_new_blocks > 0:
                exclude = frozenset(
                    b.block_id for group in adopted for b in group if not b.is_null
                )
                self._charge_escape(request, num_new_blocks, exclude)
            self.counters.gate_idle_breaks += 1
            return shortfall, False
        if shortfall > 0:
            # Soon-free only for the real-shortfall test.
            if (
                shortfall <= self._soon_free()
                or (self._preserve_units and self._progress_in_flight())
            ) and not self._escaping(rid):
                # A multi-batch unit may hold sources beyond this DMA batch.
                # Completion plus the next hold sweep can satisfy the deficit;
                # it need not all become free in this one acknowledgement.
                return 0, self._wait(rid, num_new_blocks, scope=shortfall)
            # The wait record stays (an admission, an escape, the idle
            # breaker or the request's end drops it). The scheduler yields a
            # pin for this shortfall and retries in the same pass; a retry
            # that becomes a demotion wait continues this record. Dropping it
            # here restarted the count every pass when the yielded waiter
            # re-pinned at the end of it, so neither ESCAPE_STEPS nor the
            # backstop ever fired.
            return shortfall, False
        if num_new_blocks <= 0:
            self._waits.pop(rid, None)
            return 0, False
        exclude = frozenset(
            b.block_id for group in adopted for b in group if not b.is_null
        )
        # Hy4 judges the raw destructive draw even when this pass has no
        # credits. Other layouts mirror the walker's feasibility and keep the
        # bounded refusal/escape policy (including destroyed peers).
        refused = [0]
        victims = [] if self._preserve_units else None
        dirty = self.protected_victims(
            num_new_blocks, exclude,
            mirror=not self._preserve_units and self.can_progress(),
            refused=refused, victims=victims, wait_transient=True,
        )
        # A unit-less victim the walker refuses
        # (no row it may take) waits like any demotion wait, but only
        # while a pending transfer could change the victims or free a row
        # (``_victims_may_change``: a landing source goes CLEAN to the front
        # and is popped instead). The wait is counted by ``_wait`` and bound
        # by the escape count. With no such transfer it escapes at once.
        waitable = bool(refused[0]) and self._victims_may_change()
        if dirty == 0 and not waitable:
            self._waits.pop(rid, None)
            if refused[0]:
                # Nothing to wait for: the loss is this admission's, as on a
                # full host (``can_progress`` false), not a running miss.
                self._charge_escape(request, num_new_blocks, exclude)
            return 0, False
        if self._escaping(rid):
            self._waits.pop(rid, None)
            self._charge_escape(request, num_new_blocks, exclude)
            return 0, False
        # The progress scope keeps the refused
        # victims whenever the request waits (a copyable victim or an
        # opportunity justifies it), so it drops only when a victim is saved
        # or taken, never because an opportunity went away (that was a new
        # low and reset the stalled count).
        if victims is not None:
            self._demand_victims[rid] = (
                {b.block_id: self.tier.generation[b.block_id] for b in victims},
                exclude,
            )
        return 0, self._wait(rid, num_new_blocks, scope=dirty + refused[0])

    def _escaping(self, rid: str) -> bool:
        """Escape on NO PROGRESS: ``escape_after`` consecutive counted
        waiting steps without progress on the request's own deficit
        (``_wait``); unscoped waits use demotions issued or completed.
        A total-wait bound scaled by the batches the demand needs
        (``cdiv(need, P)``, doubled) is the backstop. Also escapes when
        ``can_progress`` is false."""
        # Scheduler passes are not a DMA deadline. A transfer keeps its
        # sources and destinations leased until every rank has quiesced.
        if self._preserve_units and self._progress_in_flight():
            return False
        capacity = self._d_capacity()
        if capacity <= 0:
            return True
        waited = self._waits.get(rid)
        if waited is not None and waited[1] != self.step:
            batches = max(1, -(-waited[2] // capacity))
            # Only consecutive waits count; a stretch of passes
            # without one (a real shortfall) ages the stalled count out.
            stalled = waited[4] if self.step - waited[1] <= 1 else 0
            if stalled >= self.escape_after or waited[0] >= (
                self.escape_after * batches * 2
            ):
                return True
        return not self.can_progress()

    def _waiting_now(self, step: int) -> bool:
        """A request counted a demotion wait on the pass before walk
        ``step``: a record kept across a real shortfall, or left by a request
        the scan no longer reaches, is not one."""
        return any(step - waited[1] <= 1 for waited in self._waits.values())

    def _wait(self, rid: str, num_new_blocks: int, scope: int | None = None) -> bool:
        """Count one waiting step. ``scope``: the request's protected victims
        still to save or real shortfall. Only a new low
        of the scope in the current run of consecutive waits resets the
        escape counter, so progress on other units, or a scope swinging back
        down to a level it already reached, cannot extend a
        stalled wait past ESCAPE_STEPS. A pass without a counted wait starts
        a new run (the total-wait backstop keeps counting). The idle
        reserved-release detour separately restarts both bounds once per
        source in its fixed snapshot. Without a scope, any demotion issued or
        completed counts as progress."""
        self.demand_hint = max(self.demand_hint, num_new_blocks)
        self._escaped.pop(rid, None)  # a later escape is a new one
        cur = self._progress if scope is None else scope
        waited = self._waits.setdefault(rid, [0, -1, num_new_blocks, cur, 0])
        if self._preserve_units and self._progress_in_flight():
            # Do not bank a timeout during healthy async work, then spend it
            # on the first allocation after the final completion.
            waited[0], waited[3], waited[4] = 0, cur, 0
        waited[2] = max(waited[2], num_new_blocks)
        if waited[1] != self.step:
            if self.step - waited[1] > 1:
                waited[3], waited[4] = cur, 0  # not consecutive: a new run
            waited[1] = self.step
            waited[0] += 1
            if scope is None:
                moved = cur != waited[3]
                waited[3] = cur
            else:
                moved = cur < waited[3]
                waited[3] = min(waited[3], cur)
            if moved:
                waited[4] = 0  # the request's own demand moved
            else:
                waited[4] += 1
            c = self.counters
            c.demote_wait_steps += 1
            c.demote_wait_max = max(c.demote_wait_max, waited[0])
        return True

    def forget_request(self, rid: str) -> None:
        self._demand_victims.pop(rid, None)
        self._release_detours.pop(rid, None)
        self._waits.pop(rid, None)
        self._escaped.pop(rid, None)
        self._df_holds.pop(rid, None)
        self._short_released.pop(rid, None)
        self._stuck.pop(rid, None)

    # -- reset --------------------------------------------------------------
    def reset(self) -> None:
        """New cache epoch: in-flight transactions drain but never publish."""
        self.epoch += 1
        if self.gpu_pool is not None and self.gpu_pool.tier is not None:
            self.gpu_pool.tier.live_ids = frozenset()
        self.backlog = []
        if self.gpu_pool is not None:
            self._release_held(list(self._held_gpu.values()))
        self._ahead_held.clear()
        self._threat_held.clear()
        self._release_reserved_all()
        self.idle_steps = 0
        self._idle_fresh.clear()
        self.demand_hint = 0
        self._waits.clear()
        self._demand_victims.clear()
        self._release_detours.clear()
        self._escape_pending = 0
        self._escaped.clear()
        self._dropped.clear()
        self._dropped_rule_a.clear()
        self._dropped_cr.clear()
        self._landed.clear()  # host keys are gone: any copy is a first one
        self._landed_any.clear()
        self._born.clear()  # the wait records are gone too
        self._ep_start = None
        self._started.clear()
        self._cap_step = -1
        self._head_need = 0
        self._last_head_need = 0
        self._short_released.clear()
        self._stuck.clear()
        self._last_stuck = {}
        self._df_holds.clear()
        self._df_forced.clear()
        self._lone_owners.clear()
        self._draws = 0
        self._last_draws = 0
        if self.units is not None:
            self.units.protect(())
        self._skipped.clear()
        self._unit_progress.clear()
        self._walk_abandoned_inflight = None
        # Copies still in flight keep their lane: lane 1's
        # sub-budget and the gate's progress test classify them until they
        # drain; the rest of the offer map belongs to the old epoch.
        self._offer_of = {
            bid: o for bid, o in self._offer_of.items() if bid in self.in_flight
        }
        if self.copyq is not None:
            self.copyq.reset()
        if self.gpu_pool is not None and self.gpu_pool.tier is not None:
            hub = getattr(self.gpu_pool.tier, "_index_hub", None)
            if hub is not None:
                hub.on_writeback_reset()

    def snapshot_counters(self) -> WritebackCounters:
        self.account_reclaims()
        c = self.counters
        c.held_gpu_now = len(self._held_gpu)
        c.held_units_now = len({
            u.uid for b in self._held_gpu.values()
            for u in self.units.unit_of_block(b)
        }) if self.units is not None else 0
        return replace(c)


__all__ = [
    "CREDITS_ENV",
    "ESCAPE_ENV",
    "GATE_ENVS",
    "DemoteTxn",
    "WriteBack",
    "WritebackCounters",
    "copy_credits",
    "default_copy_credits_d",
    "scaled_copy_credits_d",
    "derive_reserve",
    "escape_steps",
]
