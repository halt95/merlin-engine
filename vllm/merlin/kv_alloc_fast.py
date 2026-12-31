# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling allocation fast paths.

Four independent default-off fast paths preserving exact physical block IDs,
block tables, free-queue ordering, and tier events:

1. ``MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES``:
   Compute ``replay_boundaries`` and the SConv prefix-boundary set once per
   equivalence class instead of 48 times per ``allocate_slots`` call, sharing
   an immutable ``frozenset`` (and pre-sorted tuple) across all family members
   and skipping redundant re-assignment when a request's positions are
   unchanged.
2. ``MERLIN_KV_TIER_SCONV_ALLOC_PLAN``:
   Replace ``InklingSconvTailManager._backed_indices`` set construction with an
   arithmetic sparse plan ``(end, lo, early, count)`` computed once in
   ``get_num_blocks_to_allocate`` and reused by ``allocate_new_blocks``, with
   zero-block exits that skip ``BlockPool.get_new_blocks(0)`` and a contiguous
   suffix fast path when ``lo <= start``.
3. ``MERLIN_KV_TIER_RELEASE_FAST``:
   Add local empty-range and empty-free exits on SConv and DFlash managers,
   skip ``FullAttentionManager`` groups (always zero skipped tokens) in
   ``remove_skipped_blocks``, compute SWA / SConv / DFlash class cuts once per
   family, and skip unchanged proven release frontiers while preserving exact
   ascending global group-ID release order whenever any group frees blocks.
4. ``MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC``:
   Narrow running-request class-level prediction and allocation for uniform
   families (target FA, target SWA, SConv tail, DFlash SWA, draft FA) on a
   single ordinary pool with empty incoming hits and no external tokens,
   skipping unchanged families completely and executing changed groups in
   ascending global group-ID order (returning the shared empty blocks tuple
   when no group grows).

Under ``MERLIN_KV_TIER_STEPCOST_PARITY=1``, every active fast path
cross-checks against the reference calculation and raises ``AssertionError``
on any mismatch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core import kv_tier_state as _kts

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

SCONV_SHARED_BOUNDARIES_ENV = "MERLIN_KV_TIER_SCONV_SHARED_BOUNDARIES"
SCONV_ALLOC_PLAN_ENV = "MERLIN_KV_TIER_SCONV_ALLOC_PLAN"
RELEASE_FAST_ENV = "MERLIN_KV_TIER_RELEASE_FAST"
RUNNING_FAMILY_ALLOC_ENV = "MERLIN_KV_TIER_RUNNING_FAMILY_ALLOC"

_EMPTY_FROZENSET: frozenset[int] = frozenset()

_REL_SCONV = 0
_REL_DFLASH = 1
_REL_SWA = 2

_FAM_FA = 0
_FAM_SWA = 1
_FAM_DFLASH = 2
_FAM_SCONV = 3


def _alloc_switch(name: str) -> bool:
    from vllm.merlin.stand_down import switch_on

    return switch_on(name)


def sconv_shared_boundaries_on() -> bool:
    return _alloc_switch(SCONV_SHARED_BOUNDARIES_ENV)


def sconv_alloc_plan_on() -> bool:
    return _alloc_switch(SCONV_ALLOC_PLAN_ENV)


def release_fast_on() -> bool:
    return _alloc_switch(RELEASE_FAST_ENV)


def running_family_alloc_on() -> bool:
    return _alloc_switch(RUNNING_FAMILY_ALLOC_ENV)


def alloc_parity_init_on() -> bool:
    from vllm.merlin.stand_down import debug_switch_on

    return debug_switch_on("MERLIN_KV_TIER_STEPCOST_PARITY")


# ---------------------------------------------------------------------------
# Piece 2: SConv arithmetic sparse allocation plan
# ---------------------------------------------------------------------------


def _get_sorted_boundaries(
    mgr: Any, request_id: str
) -> tuple[Any, int, tuple[int, ...]]:
    """Return ``(raw_obj, len_raw, sorted_tuple)`` for ``request_id``."""
    b_obj = mgr._boundaries.get(request_id)
    if not b_obj:
        return b_obj, 0, ()
    b_len = len(b_obj)
    pair = mgr._boundaries_sorted.get(request_id)
    if (
        pair is not None
        and pair[0] is b_obj
        and (type(b_obj) is frozenset or len(pair[1]) == b_len)
    ):
        return b_obj, b_len, pair[1]
    bsorted = tuple(sorted(b_obj))
    mgr._boundaries_sorted[request_id] = (b_obj, bsorted)
    return b_obj, b_len, bsorted


def sconv_compute_plan(
    start: int,
    num_tokens: int,
    target_end: int,
    block_size: int,
    num_retained_tokens: int,
    rollback: int,
    sorted_boundaries: tuple[int, ...],
) -> tuple[int, int, tuple[int, ...], int]:
    """Return ``(end, lo, early, count)`` matching ``_backed_indices`` exactly.

    ``end = cdiv(num_tokens, block_size)``
    ``tail = max(0, target_end - num_retained_tokens - rollback) // block_size``
    ``lo = max(start, tail)``
    ``early = tuple(i for i in sorted_boundaries if start <= i < min(end, lo))``
    ``count = len(early) + max(0, end - lo)``
    """
    end = cdiv(num_tokens, block_size)
    if end <= start:
        return end, start, (), 0
    tail_tok = target_end - num_retained_tokens - rollback
    tail = (tail_tok // block_size) if tail_tok > 0 else 0
    lo = tail if tail > start else start
    if lo <= start:
        return end, start, (), end - start
    if sorted_boundaries:
        hi = end if end < lo else lo
        early = tuple(i for i in sorted_boundaries if start <= i < hi)
    else:
        early = ()
    suffix = end - lo if end > lo else 0
    return end, lo, early, len(early) + suffix


def _verify_sconv_plan(
    mgr: Any,
    request_id: str,
    start: int,
    num_tokens: int,
    target_end: int,
    end: int,
    lo: int,
    early: tuple[int, ...],
    count: int,
) -> set[int]:
    ref_backed = mgr._backed_indices(request_id, start, num_tokens, target_end)
    plan_set = set(early)
    if end > start and lo < end:
        plan_set.update(range(lo, end))
    if count != len(ref_backed) or plan_set != ref_backed:
        raise AssertionError(
            f"SConv alloc plan parity mismatch (gid={mgr.kv_cache_group_id}, "
            f"req={request_id}, start={start}, num_tokens={num_tokens}, "
            f"target_end={target_end}): plan=({end}, {lo}, {early}, {count}) "
            f"plan_set={sorted(plan_set)} ref={sorted(ref_backed)}"
        )
    return ref_backed


def sconv_plan_and_count(
    mgr: Any,
    request_id: str,
    start: int,
    num_tokens: int,
    target_end: int,
) -> int:
    """Compute SConv sparse plan once, cache for ``allocate_new_blocks``, return count."""
    b_obj, b_len, bsorted = _get_sorted_boundaries(mgr, request_id)
    end, lo, early, count = sconv_compute_plan(
        start,
        num_tokens,
        target_end,
        mgr.block_size,
        mgr.num_retained_tokens,
        mgr.rollback,
        bsorted,
    )
    if mgr._alloc_parity_init or _kts._STEPCOST_PARITY:
        _verify_sconv_plan(
            mgr,
            request_id,
            start,
            num_tokens,
            target_end,
            end,
            lo,
            early,
            count,
        )
    mgr._last_alloc_plan = (
        request_id,
        start,
        num_tokens,
        target_end,
        b_obj,
        b_len,
        end,
        lo,
        early,
        count,
    )
    return count


def sconv_execute_plan(
    mgr: Any,
    request_id: str,
    blocks: list[Any],
    start: int,
    end: int,
    lo: int,
    early: tuple[int, ...],
    count: int,
    *,
    num_tokens: int,
    target_end: int,
    parity: bool,
) -> list[Any]:
    """Execute a precomputed SConv sparse allocation plan on ``mgr``."""
    mgr._last_alloc_plan = None
    ref_backed: set[int] | None = None
    if parity:
        ref_backed = _verify_sconv_plan(
            mgr,
            request_id,
            start,
            num_tokens,
            target_end,
            end,
            lo,
            early,
            count,
        )
    if end <= start:
        return []
    if count == 0:
        new_blocks = [mgr._null_block] * (end - start)
        blocks.extend(new_blocks)
        if ref_backed is not None and ref_backed:
            raise AssertionError(
                f"SConv zero-count alloc mismatch (gid={mgr.kv_cache_group_id}): "
                f"ref_backed={sorted(ref_backed)}"
            )
        return new_blocks
    if lo <= start:
        new_blocks = mgr.block_pool.get_new_blocks(count)
        blocks.extend(new_blocks)
        if mgr._record_new_block_ids:
            mgr.new_block_ids.extend(b.block_id for b in new_blocks)
    else:
        fresh = mgr.block_pool.get_new_blocks(count)
        new_blocks = [mgr._null_block] * (end - start)
        idx = 0
        for b_idx in early:
            new_blocks[b_idx - start] = fresh[idx]
            idx += 1
        if lo < end:
            new_blocks[lo - start :] = fresh[idx:]
        blocks.extend(new_blocks)
        if mgr._record_new_block_ids:
            mgr.new_block_ids.extend(b.block_id for b in fresh)
    if ref_backed is not None:
        if len(new_blocks) != end - start:
            raise AssertionError(
                f"SConv alloc length mismatch (gid={mgr.kv_cache_group_id}): "
                f"got={len(new_blocks)} expected={end - start}"
            )
        for off, blk in enumerate(new_blocks):
            in_ref = (start + off) in ref_backed
            if (not blk.is_null) != in_ref:
                raise AssertionError(
                    f"SConv alloc layout mismatch at col {start + off} "
                    f"(gid={mgr.kv_cache_group_id}): is_null={blk.is_null} "
                    f"in_ref={in_ref}"
                )
    return new_blocks


def sconv_allocate_new_blocks(
    mgr: Any,
    request_id: str,
    num_tokens: int,
    num_tokens_main_model: int,
) -> list[Any]:
    """Fast ``InklingSconvTailManager.allocate_new_blocks`` reusing cached plan."""
    blocks = mgr.req_to_blocks[request_id]
    start = len(blocks)
    b_obj = mgr._boundaries.get(request_id)
    b_len = len(b_obj) if b_obj else 0
    plan = mgr._last_alloc_plan
    mgr._last_alloc_plan = None
    if (
        plan is not None
        and plan[0] == request_id
        and plan[1] == start
        and plan[2] == num_tokens
        and plan[3] == num_tokens_main_model
        and plan[4] is b_obj
        and (type(b_obj) is frozenset or plan[5] == b_len)
    ):
        end, lo, early, count = plan[6], plan[7], plan[8], plan[9]
    else:
        _, _, bsorted = _get_sorted_boundaries(mgr, request_id)
        end, lo, early, count = sconv_compute_plan(
            start,
            num_tokens,
            num_tokens_main_model,
            mgr.block_size,
            mgr.num_retained_tokens,
            mgr.rollback,
            bsorted,
        )
    parity = mgr._alloc_parity_init or _kts._STEPCOST_PARITY
    return sconv_execute_plan(
        mgr,
        request_id,
        blocks,
        start,
        end,
        lo,
        early,
        count,
        num_tokens=num_tokens,
        target_end=num_tokens_main_model,
        parity=parity,
    )


# ---------------------------------------------------------------------------
# Coordinator-level equivalence families (Pieces 1, 3, 4)
# ---------------------------------------------------------------------------


class _SconvBoundaryFamily:
    __slots__ = (
        "block_size",
        "align",
        "num_retained_tokens",
        "need",
        "enable_caching",
        "members",
        "req_cache",
    )

    def __init__(
        self,
        block_size: int,
        align: int,
        num_retained_tokens: int,
        enable_caching: bool,
        members: tuple[Any, ...],
    ) -> None:
        self.block_size = block_size
        self.align = align
        self.num_retained_tokens = num_retained_tokens
        self.need = cdiv(num_retained_tokens, block_size)
        self.enable_caching = enable_caching
        self.members = members
        self.req_cache: dict[str, tuple[tuple[int, ...], frozenset[int], tuple[int, ...]]] = {}


class _ReleaseFamily:
    __slots__ = (
        "kind",
        "block_size",
        "num_retained_tokens",
        "gids",
        "members",
        "ncb_dicts",
        "proven_cut",
        "swa_proven",
    )

    def __init__(
        self,
        kind: int,
        block_size: int,
        num_retained_tokens: int,
        gids: tuple[int, ...],
        members: tuple[Any, ...],
    ) -> None:
        self.kind = kind
        self.block_size = block_size
        self.num_retained_tokens = num_retained_tokens
        self.gids = gids
        self.members = members
        self.ncb_dicts = tuple(m.num_cached_block for m in members)
        self.proven_cut: dict[str, int] = {}
        self.swa_proven: dict[str, tuple[int, int]] = {}


class _RunningFamily:
    __slots__ = (
        "kind",
        "block_size",
        "num_retained_tokens",
        "rollback",
        "tail_tokens",
        "align",
        "enable_caching",
        "block_pool",
        "gids",
        "members",
        "gids_members",
        "r2b_dicts",
        "ncb_dicts",
        "phr_dicts",
        "bnd_dicts",
    )

    def __init__(
        self,
        kind: int,
        block_size: int,
        num_retained_tokens: int,
        rollback: int,
        tail_tokens: int,
        align: int,
        enable_caching: bool,
        block_pool: Any,
        gids: tuple[int, ...],
        members: tuple[Any, ...],
    ) -> None:
        self.kind = kind
        self.block_size = block_size
        self.num_retained_tokens = num_retained_tokens
        self.rollback = rollback
        self.tail_tokens = tail_tokens
        self.align = align
        self.enable_caching = enable_caching
        self.block_pool = block_pool
        self.gids = gids
        self.members = members
        self.gids_members = tuple(zip(gids, members))
        self.r2b_dicts = tuple(m.req_to_blocks for m in members)
        self.ncb_dicts = tuple(m.num_cached_block for m in members)
        self.phr_dicts = tuple(m._partial_hit_reqs for m in members)
        self.bnd_dicts = (
            tuple(m._boundaries for m in members) if kind == _FAM_SCONV else ()
        )


class _FamilyPlan:
    __slots__ = (
        "fam",
        "start",
        "changed",
        "end",
        "lo",
        "early",
        "count",
        "bnd_ref",
        "bnd_len",
    )

    def __init__(
        self,
        fam: _RunningFamily,
        start: int,
        changed: bool,
        end: int,
        lo: int,
        early: tuple[int, ...],
        count: int,
        bnd_ref: Any = None,
        bnd_len: int = 0,
    ) -> None:
        self.fam = fam
        self.start = start
        self.changed = changed
        self.end = end
        self.lo = lo
        self.early = early
        self.count = count
        self.bnd_ref = bnd_ref
        self.bnd_len = bnd_len


class _RunningPlan:
    __slots__ = (
        "request_id",
        "num_tokens",
        "num_tokens_main_model",
        "total_blocks",
        "family_plans",
    )

    def __init__(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        total_blocks: int,
        family_plans: tuple[_FamilyPlan, ...],
    ) -> None:
        self.request_id = request_id
        self.num_tokens = num_tokens
        self.num_tokens_main_model = num_tokens_main_model
        self.total_blocks = total_blocks
        self.family_plans = family_plans


class AllocFastState:
    """Coordinator-scoped fast-path state for Pieces 1, 3, and 4."""

    def __init__(self, coordinator: KVCacheCoordinator) -> None:
        self._coordinator = coordinator
        self.sconv_shared_boundaries = sconv_shared_boundaries_on()
        self.sconv_alloc_plan = sconv_alloc_plan_on()
        self.release_fast = release_fast_on()
        self.running_family_alloc = running_family_alloc_on()
        self._parity_init = alloc_parity_init_on()

        self._empty_blocks_tuple: tuple[Sequence[KVCacheBlock], ...] = tuple(
            () for _ in range(len(coordinator.single_type_managers))
        )
        self.sconv_families: tuple[_SconvBoundaryFamily, ...] = ()
        self.release_families: tuple[_ReleaseFamily, ...] = ()
        self.other_release_managers: tuple[tuple[int, Any], ...] = ()
        self._rel_ordered: tuple[tuple[int, _ReleaseFamily | None, Any], ...] = ()
        self.running_families: tuple[_RunningFamily, ...] = ()
        self._running_by_gid: tuple[tuple[int, _RunningFamily, Any], ...] = ()
        self.running_families_supported = False
        self._last_running_plan: _RunningPlan | None = None
        self._replay_boundaries_fn: Any = None
        self.rebuild()

    def set_empty_blocks_tuple(
        self, empty_tuple: tuple[Sequence[KVCacheBlock], ...]
    ) -> None:
        self._empty_blocks_tuple = empty_tuple

    def rebuild(self) -> None:
        """Build equivalence classes from the coordinator's managers."""
        from vllm.v1.core.kv_cache_coordinator import replay_boundaries
        from vllm.v1.core.single_type_kv_cache_manager import (
            DFlashSlidingWindowManager,
            FullAttentionManager,
            InklingSconvTailManager,
            SlidingWindowManager,
        )

        self._replay_boundaries_fn = replay_boundaries
        self._last_running_plan = None
        managers = self._coordinator.single_type_managers

        # Piece 1: SConv boundary families
        sconv_buckets: dict[tuple[int, int, int, bool], list[Any]] = {}
        for mgr in managers:
            if isinstance(mgr, InklingSconvTailManager):
                key = (
                    mgr.block_size,
                    mgr.cache_hit_alignment_tokens,
                    mgr.num_retained_tokens,
                    mgr.enable_caching,
                )
                sconv_buckets.setdefault(key, []).append(mgr)
        self.sconv_families = tuple(
            _SconvBoundaryFamily(bs, align, ret, enc, tuple(ms))
            for (bs, align, ret, enc), ms in sconv_buckets.items()
        )

        # Piece 3: release families (skipping exact FullAttentionManager)
        rel_buckets: dict[tuple[int, int, int], tuple[list[int], list[Any]]] = {}
        other_rel: list[tuple[int, Any]] = []
        rel_slot_map: list[tuple[int, tuple[int, int, int] | None, Any]] = []
        for gid, mgr in enumerate(managers):
            cls = type(mgr)
            if cls is FullAttentionManager:
                continue
            if cls is InklingSconvTailManager:
                rkey = (_REL_SCONV, mgr.block_size, mgr.num_retained_tokens)
            elif cls is DFlashSlidingWindowManager:
                rkey = (_REL_DFLASH, mgr.block_size, mgr.num_retained_tokens)
            elif cls is SlidingWindowManager:
                rkey = (_REL_SWA, mgr.block_size, mgr.num_retained_tokens)
            else:
                other_rel.append((gid, mgr))
                rel_slot_map.append((gid, None, mgr))
                continue
            gids_l, mgrs_l = rel_buckets.setdefault(rkey, ([], []))
            gids_l.append(gid)
            mgrs_l.append(mgr)
            rel_slot_map.append((gid, rkey, mgr))
        rel_fam_by_key = {
            rkey: _ReleaseFamily(rkey[0], rkey[1], rkey[2], tuple(gids_l), tuple(mgrs_l))
            for rkey, (gids_l, mgrs_l) in rel_buckets.items()
        }
        self.release_families = tuple(rel_fam_by_key.values())
        self.other_release_managers = tuple(other_rel)
        self._rel_ordered = tuple(
            (gid, None if rkey is None else rel_fam_by_key[rkey], mgr)
            for gid, rkey, mgr in rel_slot_map
        )

        # Piece 4: narrow running-request allocation families
        pool0 = self._coordinator.block_pool
        supported = (
            len(managers) > 0
            and getattr(self._coordinator, "merlin_pool_of_group", None) is None
        )
        run_buckets: dict[tuple, tuple[list[int], list[Any], tuple]] = {}
        run_slot_keys: list[tuple[int, tuple, Any]] = []
        if supported:
            for gid, mgr in enumerate(managers):
                if mgr.block_pool is not pool0:
                    supported = False
                    break
                cls = type(mgr)
                if cls is FullAttentionManager:
                    fkey = (_FAM_FA, mgr.block_size)
                    meta = (_FAM_FA, mgr.block_size, 0, 0, 0, 0, False, pool0)
                elif cls is SlidingWindowManager:
                    fkey = (_FAM_SWA, mgr.block_size)
                    meta = (_FAM_SWA, mgr.block_size, 0, 0, 0, 0, False, pool0)
                elif cls is DFlashSlidingWindowManager:
                    fkey = (_FAM_DFLASH, mgr.block_size, mgr.tail_tokens)
                    meta = (
                        _FAM_DFLASH,
                        mgr.block_size,
                        0,
                        0,
                        mgr.tail_tokens,
                        0,
                        False,
                        pool0,
                    )
                elif cls is InklingSconvTailManager:
                    fkey = (
                        _FAM_SCONV,
                        mgr.block_size,
                        mgr.num_retained_tokens,
                        mgr.rollback,
                        mgr.cache_hit_alignment_tokens,
                        mgr.enable_caching,
                    )
                    meta = (
                        _FAM_SCONV,
                        mgr.block_size,
                        mgr.num_retained_tokens,
                        mgr.rollback,
                        0,
                        mgr.cache_hit_alignment_tokens,
                        mgr.enable_caching,
                        pool0,
                    )
                else:
                    supported = False
                    break
                entry = run_buckets.get(fkey)
                if entry is None:
                    run_buckets[fkey] = ([gid], [mgr], meta)
                else:
                    entry[0].append(gid)
                    entry[1].append(mgr)
                run_slot_keys.append((gid, fkey, mgr))
        self.running_families_supported = supported
        if supported:
            fam_by_key = {
                fkey: _RunningFamily(*meta, tuple(gids_l), tuple(mgrs_l))
                for fkey, (gids_l, mgrs_l, meta) in run_buckets.items()
            }
            self.running_families = tuple(fam_by_key.values())
            self._running_by_gid = tuple(
                (gid, fam_by_key[fkey], mgr) for gid, fkey, mgr in run_slot_keys
            )
        else:
            self.running_families = ()
            self._running_by_gid = ()

    # -- Lifecycle hooks -----------------------------------------------------

    def on_request_admitting(self, request_id: str) -> None:
        """Clear release / running-plan state when a fresh admission populates tables."""
        for fam in self.release_families:
            fam.proven_cut.pop(request_id, None)
            fam.swa_proven.pop(request_id, None)
        if (
            self._last_running_plan is not None
            and self._last_running_plan.request_id == request_id
        ):
            self._last_running_plan = None

    def on_request_freed(self, request_id: str) -> None:
        """Clear all per-request cached fast-path state on free or deferred free."""
        for fam in self.sconv_families:
            fam.req_cache.pop(request_id, None)
        for fam in self.release_families:
            fam.proven_cut.pop(request_id, None)
            fam.swa_proven.pop(request_id, None)
        if (
            self._last_running_plan is not None
            and self._last_running_plan.request_id == request_id
        ):
            self._last_running_plan = None

    def on_reset(self) -> None:
        """Clear all cached fast-path state on prefix-cache reset."""
        for fam in self.sconv_families:
            fam.req_cache.clear()
        for fam in self.release_families:
            fam.proven_cut.clear()
            fam.swa_proven.clear()
        self._last_running_plan = None

    # -- Piece 1: Shared SConv prefix boundaries -----------------------------

    def set_sconv_boundaries(self, request: Request) -> None:
        """Compute SConv prefix boundaries once per family and share immutably."""
        families = self.sconv_families
        if not families:
            if self._parity_init or _kts._STEPCOST_PARITY:
                self._verify_sconv_boundaries_parity(request)
            return
        # Guard against post-init alignment or caching mode changes in tests.
        for fam in families:
            m0 = fam.members[0]
            if (
                m0.cache_hit_alignment_tokens != fam.align
                or m0.enable_caching != fam.enable_caching
            ):
                self.rebuild()
                families = self.sconv_families
                break

        positions = (
            *self._replay_boundaries_fn(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=(
                    self._coordinator.block_pool.num_hash_lookahead_tokens
                ),
            ),
            request.shared_prefix_boundary,
            *self._coordinator.prompt_tail_boundaries(request.num_prompt_tokens),
        )
        rid = request.request_id
        for fam in families:
            cached = fam.req_cache.get(rid)
            m0 = fam.members[0]
            if (
                cached is not None
                and cached[0] == positions
                and m0._boundaries.get(rid) is cached[1]
            ):
                continue
            align = fam.align
            bs = fam.block_size
            assert align % bs == 0
            if fam.enable_caching:
                tmp: set[int] = set()
                need = fam.need
                for pos in positions:
                    end = (pos // align * align // bs) if pos > 0 else 0
                    if end > 0:
                        tmp.update(range(max(0, end - need), end))
                bset = frozenset(tmp) if tmp else _EMPTY_FROZENSET
                bsorted = tuple(sorted(tmp)) if tmp else ()
            else:
                bset = _EMPTY_FROZENSET
                bsorted = ()
            pair = (bset, bsorted)
            for mgr in fam.members:
                mgr._boundaries[rid] = bset
                mgr._boundaries_sorted[rid] = pair
                if mgr._last_alloc_plan is not None and mgr._last_alloc_plan[0] == rid:
                    mgr._last_alloc_plan = None
            fam.req_cache[rid] = (positions, bset, bsorted)

        if self._parity_init or _kts._STEPCOST_PARITY:
            self._verify_sconv_boundaries_parity(request)

    def _verify_sconv_boundaries_parity(self, request: Request) -> None:
        from vllm.v1.core.single_type_kv_cache_manager import InklingSconvTailManager

        rid = request.request_id
        ref_positions = (
            *self._replay_boundaries_fn(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=(
                    self._coordinator.block_pool.num_hash_lookahead_tokens
                ),
            ),
            request.shared_prefix_boundary,
            *self._coordinator.prompt_tail_boundaries(request.num_prompt_tokens),
        )
        for mgr in self._coordinator.single_type_managers:
            if not isinstance(mgr, InklingSconvTailManager):
                continue
            align = mgr.cache_hit_alignment_tokens
            assert align % mgr.block_size == 0
            need = cdiv(mgr.num_retained_tokens, mgr.block_size)
            ref_set: set[int] = set()
            if mgr.enable_caching:
                for pos in ref_positions:
                    end = max(0, pos) // align * align // mgr.block_size
                    ref_set.update(range(max(0, end - need), end))
            got = mgr._boundaries.get(rid)
            if got is None or got != ref_set:
                raise AssertionError(
                    f"SConv shared boundary parity mismatch "
                    f"(gid={mgr.kv_cache_group_id}, req={rid}): "
                    f"got={got} ref={ref_set}"
                )
            pair = mgr._boundaries_sorted.get(rid)
            if pair is not None and pair[1] != tuple(sorted(ref_set)):
                raise AssertionError(
                    f"SConv sorted boundary parity mismatch "
                    f"(gid={mgr.kv_cache_group_id}, req={rid}): "
                    f"got={pair[1]} ref={tuple(sorted(ref_set))}"
                )

    # -- Piece 3: Release fast exits and class cuts --------------------------

    @staticmethod
    def _release_member_sconv(mgr: Any, rid: str, cut: int) -> int:
        blocks = mgr.req_to_blocks.get(rid)
        if blocks is None:
            start = mgr._released.get(rid, 0)
            mgr._released.setdefault(rid, start)
            return 0
        blen = len(blocks)
        end = cut if cut < blen else blen
        start = mgr._released.get(rid, 0)
        if end <= start:
            mgr._released.setdefault(rid, start)
            return blen
        freed = []
        null_blk = mgr._null_block
        for i in range(start, end):
            if not blocks[i].is_null:
                freed.append(blocks[i])
                blocks[i] = null_blk
        mgr._released[rid] = end
        if freed:
            mgr.block_pool.free_blocks(reversed(freed))
        return blen

    @staticmethod
    def _release_member_dflash(mgr: Any, rid: str, cut: int) -> int:
        blocks = mgr.req_to_blocks.get(rid)
        if blocks is None:
            start = mgr._num_null_prefix_blocks.get(rid, 0)
            mgr._num_null_prefix_blocks.setdefault(rid, start)
            return 0
        blen = len(blocks)
        end = cut if cut < blen else blen
        start = mgr._num_null_prefix_blocks.get(rid, 0)
        if end <= start:
            mgr._num_null_prefix_blocks.setdefault(rid, start)
            return blen
        freed = []
        null_blk = mgr._null_block
        for i in range(end - 1, start - 1, -1):
            if not blocks[i].is_null:
                freed.append(blocks[i])
                blocks[i] = null_blk
        if freed:
            mgr.block_pool.free_blocks(freed)
        mgr._num_null_prefix_blocks[rid] = end
        return blen

    @staticmethod
    def _release_member_swa(
        mgr: Any, rid: str, cut: int, prev_clean: int
    ) -> tuple[int, bool]:
        blocks = mgr.req_to_blocks.get(rid)
        if blocks is None:
            return 0, False
        blen = len(blocks)
        end = cut if cut < blen else blen
        if end <= 0:
            return blen, False
        null_blk = mgr._null_block
        freed = []
        stop_i = -1
        for i in range(end - 1, -1, -1):
            if blocks[i] == null_blk:
                stop_i = i
                break
            freed.append(blocks[i])
            blocks[i] = null_blk
        if freed:
            mgr.block_pool.free_blocks(freed)
        return blen, (stop_i < prev_clean)

    @staticmethod
    def _commit_release_frontier(
        fam: _ReleaseFamily,
        rid: str,
        cut: int,
        min_len: int,
        all_clean: bool,
        prev_clean: int,
    ) -> None:
        if not all(rid in ncb for ncb in fam.ncb_dicts):
            return
        if fam.kind == _REL_SWA:
            if min_len >= cut and cut > 0:
                new_clean = cut if (all_clean and cut > prev_clean) else prev_clean
                fam.swa_proven[rid] = (cut, new_clean)
        else:
            eff = cut if cut < min_len else min_len
            prev = fam.proven_cut.get(rid, 0)
            fam.proven_cut[rid] = eff if eff > prev else prev

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Class-level release fast path preserving ascending global group order."""
        active: list[tuple[_ReleaseFamily, int]] = []
        for fam in self.release_families:
            skipped = processed_computed_tokens - fam.num_retained_tokens
            if skipped <= 0:
                continue
            cut = skipped // fam.block_size
            if fam.kind == _REL_SWA:
                if cut <= 0:
                    continue
                entry = fam.swa_proven.get(request_id)
                if entry is not None and (cut == entry[0] or cut <= entry[1]):
                    continue
                active.append((fam, cut))
            else:
                prev = fam.proven_cut.get(request_id)
                if prev is not None and cut <= prev:
                    continue
                active.append((fam, cut))

        if not active and not self.other_release_managers:
            if self._parity_init or _kts._STEPCOST_PARITY:
                self._verify_release_parity(request_id, processed_computed_tokens)
            return

        if len(active) == 1 and not self.other_release_managers:
            fam, cut = active[0]
            min_len = 1 << 60
            all_clean = True
            prev_clean = 0
            if fam.kind == _REL_SCONV:
                for mgr in fam.members:
                    blen = self._release_member_sconv(mgr, request_id, cut)
                    if blen < min_len:
                        min_len = blen
            elif fam.kind == _REL_DFLASH:
                for mgr in fam.members:
                    blen = self._release_member_dflash(mgr, request_id, cut)
                    if blen < min_len:
                        min_len = blen
            else:
                entry = fam.swa_proven.get(request_id)
                prev_clean = entry[1] if entry is not None else 0
                for mgr in fam.members:
                    blen, clean = self._release_member_swa(
                        mgr, request_id, cut, prev_clean
                    )
                    if blen < min_len:
                        min_len = blen
                    if not clean:
                        all_clean = False
            self._commit_release_frontier(
                fam, request_id, cut, min_len, all_clean, prev_clean
            )
        else:
            # Multiple active families or custom managers: execute in strict
            # ascending global group-ID order.
            active_state: dict[int, list[Any]] = {}
            for fam, cut in active:
                prev_clean = (
                    fam.swa_proven[request_id][1]
                    if fam.kind == _REL_SWA and request_id in fam.swa_proven
                    else 0
                )
                active_state[id(fam)] = [fam, cut, 1 << 60, True, prev_clean]
            for _, fam_opt, mgr in self._rel_ordered:
                if fam_opt is None:
                    mgr.remove_skipped_blocks(
                        request_id, processed_computed_tokens, num_prompt_tokens
                    )
                    continue
                st = active_state.get(id(fam_opt))
                if st is None:
                    continue
                cut = st[1]
                if fam_opt.kind == _REL_SCONV:
                    blen = self._release_member_sconv(mgr, request_id, cut)
                    if blen < st[2]:
                        st[2] = blen
                elif fam_opt.kind == _REL_DFLASH:
                    blen = self._release_member_dflash(mgr, request_id, cut)
                    if blen < st[2]:
                        st[2] = blen
                else:
                    blen, clean = self._release_member_swa(
                        mgr, request_id, cut, st[4]
                    )
                    if blen < st[2]:
                        st[2] = blen
                    if not clean:
                        st[3] = False
            for st in active_state.values():
                self._commit_release_frontier(
                    st[0], request_id, st[1], st[2], st[3], st[4]
                )

        if self._parity_init or _kts._STEPCOST_PARITY:
            self._verify_release_parity(request_id, processed_computed_tokens)

    def _verify_release_parity(
        self, request_id: str, processed_computed_tokens: int
    ) -> None:
        from vllm.v1.core.single_type_kv_cache_manager import (
            DFlashSlidingWindowManager,
            FullAttentionManager,
            InklingSconvTailManager,
            SlidingWindowManager,
        )

        for mgr in self._coordinator.single_type_managers:
            cls = type(mgr)
            ref_skipped = mgr.get_num_skipped_tokens(processed_computed_tokens)
            if cls is FullAttentionManager:
                if ref_skipped != 0:
                    raise AssertionError(
                        f"FullAttention skip parity mismatch (gid={mgr.kv_cache_group_id}): "
                        f"ref_skipped={ref_skipped}"
                    )
                continue
            if ref_skipped <= 0:
                continue
            blks = mgr.req_to_blocks.get(request_id, ())
            ref_cut = min(ref_skipped // mgr.block_size, len(blks))
            if cls is InklingSconvTailManager:
                cur = mgr._released.get(request_id, -1)
                if cur < ref_cut:
                    raise AssertionError(
                        f"SConv release cursor parity mismatch "
                        f"(gid={mgr.kv_cache_group_id}, req={request_id}): "
                        f"cursor={cur} < ref_cut={ref_cut}"
                    )
                for i in range(ref_cut):
                    if not blks[i].is_null:
                        raise AssertionError(
                            f"SConv unreleased block at idx {i} "
                            f"(gid={mgr.kv_cache_group_id}, req={request_id}, "
                            f"ref_cut={ref_cut})"
                        )
            elif cls is DFlashSlidingWindowManager:
                cur = mgr._num_null_prefix_blocks.get(request_id, -1)
                if cur < ref_cut:
                    raise AssertionError(
                        f"DFlash release cursor parity mismatch "
                        f"(gid={mgr.kv_cache_group_id}, req={request_id}): "
                        f"cursor={cur} < ref_cut={ref_cut}"
                    )
                for i in range(ref_cut):
                    if not blks[i].is_null:
                        raise AssertionError(
                            f"DFlash unreleased block at idx {i} "
                            f"(gid={mgr.kv_cache_group_id}, req={request_id}, "
                            f"ref_cut={ref_cut})"
                        )
            elif cls is SlidingWindowManager:
                if ref_cut > 0 and not blks[ref_cut - 1].is_null:
                    raise AssertionError(
                        f"SWA unreleased block at cut-1={ref_cut - 1} "
                        f"(gid={mgr.kv_cache_group_id}, req={request_id})"
                    )

    # -- Piece 4: Narrow running-request class prediction & allocation -------

    def _build_running_plan(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> _RunningPlan | None:
        total = 0
        fplans: list[_FamilyPlan] = []
        for fam in self.running_families:
            r2b_dicts = fam.r2b_dicts
            ncb_dicts = fam.ncb_dicts
            phr_dicts = fam.phr_dicts
            members = fam.members
            pool = fam.block_pool
            if request_id not in ncb_dicts[0]:
                return None
            b0_list = r2b_dicts[0].get(request_id)
            if b0_list is None:
                return None
            fam_len = len(b0_list)
            if phr_dicts[0] and request_id in phr_dicts[0]:
                return None
            if members[0].block_pool is not pool:
                return None
            n_members = len(r2b_dicts)
            for idx in range(1, n_members):
                if request_id not in ncb_dicts[idx]:
                    return None
                bl = r2b_dicts[idx].get(request_id)
                if bl is None or len(bl) != fam_len:
                    return None
                if phr_dicts[idx] and request_id in phr_dicts[idx]:
                    return None
                if members[idx].block_pool is not pool:
                    return None

            kind = fam.kind
            if kind == _FAM_FA or kind == _FAM_SWA:
                req = cdiv(num_tokens, fam.block_size)
                count = req - fam_len if req > fam_len else 0
                changed = count > 0
                total += count * n_members
                fplans.append(
                    _FamilyPlan(fam, fam_len, changed, req, fam_len, (), count)
                )
            elif kind == _FAM_DFLASH:
                req = cdiv(num_tokens, fam.block_size)
                unbacked_tok = num_tokens_main_model - fam.tail_tokens
                unbacked = (
                    (unbacked_tok // fam.block_size) if unbacked_tok > 0 else 0
                )
                base = unbacked if unbacked > fam_len else fam_len
                count = req - base if req > base else 0
                changed = (req > fam_len) or (unbacked > fam_len)
                total += count * n_members
                fplans.append(
                    _FamilyPlan(fam, fam_len, changed, req, base, (), count)
                )
            else:  # _FAM_SCONV
                m0 = members[0]
                if (
                    m0.cache_hit_alignment_tokens != fam.align
                    or m0.enable_caching != fam.enable_caching
                ):
                    return None
                bnd_dicts = fam.bnd_dicts
                bnd0 = bnd_dicts[0].get(request_id)
                for idx in range(1, n_members):
                    mi = members[idx]
                    if (
                        mi.cache_hit_alignment_tokens != fam.align
                        or mi.enable_caching != fam.enable_caching
                    ):
                        return None
                    bndi = bnd_dicts[idx].get(request_id)
                    if bndi is not bnd0 and bndi != bnd0:
                        return None
                _, b_len, bsorted = _get_sorted_boundaries(m0, request_id)
                end, lo, early, count = sconv_compute_plan(
                    fam_len,
                    num_tokens,
                    num_tokens_main_model,
                    fam.block_size,
                    fam.num_retained_tokens,
                    fam.rollback,
                    bsorted,
                )
                changed = end > fam_len
                total += count * n_members
                fplans.append(
                    _FamilyPlan(
                        fam, fam_len, changed, end, lo, early, count, bnd0, b_len
                    )
                )
        return _RunningPlan(
            request_id, num_tokens, num_tokens_main_model, total, tuple(fplans)
        )

    @staticmethod
    def _reverify_running_plan(plan: _RunningPlan) -> bool:
        """Confirm no member was perturbed between predict and allocate."""
        rid = plan.request_id
        for fp in plan.family_plans:
            fam = fp.fam
            start = fp.start
            r2b_dicts = fam.r2b_dicts
            ncb_dicts = fam.ncb_dicts
            phr_dicts = fam.phr_dicts
            members = fam.members
            pool = fam.block_pool
            n_members = len(r2b_dicts)
            for idx in range(n_members):
                if rid not in ncb_dicts[idx]:
                    return False
                bl = r2b_dicts[idx].get(rid)
                if bl is None or len(bl) != start:
                    return False
                if phr_dicts[idx] and rid in phr_dicts[idx]:
                    return False
                if members[idx].block_pool is not pool:
                    return False
            if fam.kind == _FAM_SCONV:
                bnd_dicts = fam.bnd_dicts
                bnd_ref = fp.bnd_ref
                bnd_len = fp.bnd_len
                for idx in range(n_members):
                    mi = members[idx]
                    if (
                        mi.cache_hit_alignment_tokens != fam.align
                        or mi.enable_caching != fam.enable_caching
                    ):
                        return False
                    bndi = bnd_dicts[idx].get(rid)
                    if bndi is bnd_ref:
                        if (
                            bndi is not None
                            and type(bndi) is not frozenset
                            and len(bndi) != bnd_len
                        ):
                            return False
                    elif bndi != bnd_ref:
                        return False
        return True

    def try_predict_running(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool,
        prefill_end: int,
        pool: int,
    ) -> int | None:
        """Predict blocks once per family for an eligible running request."""
        del num_encoder_tokens
        self._last_running_plan = None
        if (
            not self.running_families_supported
            or apply_admission_cap
            or pool != 0
            or getattr(self._coordinator, "merlin_pool_of_group", None) is not None
            or total_computed_tokens != num_local_computed_tokens
        ):
            return None
        if new_computed_blocks is not self._empty_blocks_tuple and any(
            new_computed_blocks
        ):
            return None

        plan = self._build_running_plan(
            request_id, num_tokens, num_tokens_main_model
        )
        if plan is None:
            return None

        if self._parity_init or _kts._STEPCOST_PARITY:
            eff_prefill_end = (
                0 if self._coordinator.retention_interval != 0 else prefill_end
            )
            ref_total = sum(
                mgr.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=False,
                    prefill_end=eff_prefill_end,
                )
                for i, mgr in enumerate(self._coordinator.single_type_managers)
            )
            if plan.total_blocks != ref_total:
                raise AssertionError(
                    f"Running family predict parity mismatch "
                    f"(req={request_id}, num_tokens={num_tokens}, "
                    f"main={num_tokens_main_model}): "
                    f"fast={plan.total_blocks} ref={ref_total}"
                )

        self._last_running_plan = plan
        return plan.total_blocks

    def try_allocate_running(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> tuple[Sequence[KVCacheBlock], ...] | None:
        """Allocate changed families in ascending global group-ID order."""
        plan = self._last_running_plan
        self._last_running_plan = None
        if (
            not self.running_families_supported
            or getattr(self._coordinator, "merlin_pool_of_group", None) is not None
        ):
            return None
        if (
            plan is not None
            and plan.request_id == request_id
            and plan.num_tokens == num_tokens
            and plan.num_tokens_main_model == num_tokens_main_model
        ):
            if not self._reverify_running_plan(plan):
                return None
        else:
            plan = self._build_running_plan(
                request_id, num_tokens, num_tokens_main_model
            )
            if plan is None:
                return None

        parity = self._parity_init or _kts._STEPCOST_PARITY
        changed_fplans = [fp for fp in plan.family_plans if fp.changed]

        if parity:
            for fp in plan.family_plans:
                if fp.changed:
                    continue
                for mgr in fp.fam.members:
                    if request_id in mgr._partial_hit_reqs:
                        raise AssertionError(
                            f"Running alloc parity: skipped group {mgr.kv_cache_group_id} "
                            f"has pending partial hit for {request_id}"
                        )
                    cur_len = len(mgr.req_to_blocks[request_id])
                    if cdiv(num_tokens, mgr.block_size) > cur_len:
                        raise AssertionError(
                            f"Running alloc parity: skipped group {mgr.kv_cache_group_id} "
                            f"needs growth ({cdiv(num_tokens, mgr.block_size)} > {cur_len})"
                        )
                    if mgr._num_unbacked_leading_blocks(num_tokens_main_model) > cur_len:
                        raise AssertionError(
                            f"Running alloc parity: skipped group {mgr.kv_cache_group_id} "
                            f"needs unbacked nulls"
                        )
                    if fp.fam.kind == _FAM_SCONV:
                        ref_b = mgr._backed_indices(
                            request_id, cur_len, num_tokens, num_tokens_main_model
                        )
                        if ref_b:
                            raise AssertionError(
                                f"Running alloc parity: skipped SConv group "
                                f"{mgr.kv_cache_group_id} has non-empty backed {ref_b}"
                            )

        if not changed_fplans:
            return self._empty_blocks_tuple

        out: list[Sequence[Any]] = list(self._empty_blocks_tuple)
        use_sconv_plan = self.sconv_alloc_plan
        if len(changed_fplans) == 1:
            fp = changed_fplans[0]
            if fp.fam.kind == _FAM_SCONV and use_sconv_plan:
                for gid, mgr in fp.fam.gids_members:
                    out[gid] = sconv_execute_plan(
                        mgr,
                        request_id,
                        mgr.req_to_blocks[request_id],
                        fp.start,
                        fp.end,
                        fp.lo,
                        fp.early,
                        fp.count,
                        num_tokens=num_tokens,
                        target_end=num_tokens_main_model,
                        parity=parity,
                    )
            else:
                for gid, mgr in fp.fam.gids_members:
                    out[gid] = mgr.allocate_new_blocks(
                        request_id, num_tokens, num_tokens_main_model
                    )
        else:
            changed_by_fam = {id(fp.fam): fp for fp in changed_fplans}
            for gid, fam, mgr in self._running_by_gid:
                fp = changed_by_fam.get(id(fam))
                if fp is None:
                    continue
                if fam.kind == _FAM_SCONV and use_sconv_plan:
                    out[gid] = sconv_execute_plan(
                        mgr,
                        request_id,
                        mgr.req_to_blocks[request_id],
                        fp.start,
                        fp.end,
                        fp.lo,
                        fp.early,
                        fp.count,
                        num_tokens=num_tokens,
                        target_end=num_tokens_main_model,
                        parity=parity,
                    )
                else:
                    out[gid] = mgr.allocate_new_blocks(
                        request_id, num_tokens, num_tokens_main_model
                    )
        return tuple(out)


__all__ = [
    "AllocFastState",
    "RELEASE_FAST_ENV",
    "RUNNING_FAMILY_ALLOC_ENV",
    "SCONV_ALLOC_PLAN_ENV",
    "SCONV_SHARED_BOUNDARIES_ENV",
    "alloc_parity_init_on",
    "release_fast_on",
    "running_family_alloc_on",
    "sconv_alloc_plan_on",
    "sconv_allocate_new_blocks",
    "sconv_compute_plan",
    "sconv_execute_plan",
    "sconv_plan_and_count",
    "sconv_shared_boundaries_on",
]
