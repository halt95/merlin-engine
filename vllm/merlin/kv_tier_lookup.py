# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Read-only two-tier prefix resolution and the leases consumed by promotion.

Sources are typed handles, never GPU block-table entries. The allocation and
transaction owners consume the absolute slots in PrefixHitPlan; a scalar
local-prefix/external-suffix split cannot represent this result.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from typing import TYPE_CHECKING, cast

from vllm.merlin.kv_host_tier_index import (
    SparseGroupLayout,
    assert_plan_parity,
)
from vllm.v1.core import kv_tier_state as _kts
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    InklingSconvTailManager,
    SlidingWindowManager,
)

if TYPE_CHECKING:
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.core.kv_cache_utils import KVCacheBlock


class Tier(Enum):
    GPU = "gpu"
    HOST = "host"


@dataclass(frozen=True)
class SourceVersion:
    """Both generations must change before storage or published bytes change."""

    allocation: int
    readiness: int


# None means unpublished, uncommitted, masked, or otherwise unreadable.
# The provider must check all-rank readiness even for referenced GPU blocks.
VersionReader = Callable[
    ["BlockPool", "KVCacheBlock", int, BlockHash], SourceVersion | None
]


def tier_version(
    pool: BlockPool, block: KVCacheBlock, group_id: int, key: BlockHash
) -> SourceVersion | None:
    """The VersionReader of the unified tier (``BlockTierState``).

    GPU pool with the tier: the content generation and its ready step, or
    None while a writer is pending on some rank or a commit was masked
    (readiness is a lookup predicate). Enforced from binding: the
    frontier starts at 0, so content no rank has acknowledged is a miss
    (there is no fail-open window before the first rank report). Host
    pool, or no tier: a key is published only once its copy completed, so a
    published block is ready.
    """
    tier = getattr(pool, "tier", None)
    if tier is None:
        return SourceVersion(0, 0)
    stamp = tier.stamp_of(block)
    if stamp is None:
        return None
    if tier.is_masked(block):
        return None
    if not tier.is_content_ready(block):  # Frontiers stay hittable
        return None
    return SourceVersion(stamp.gen, stamp.ready_step)


@dataclass(frozen=True, eq=False)
class PrefixSource:
    tier: Tier
    pool: BlockPool
    block: KVCacheBlock
    group_id: int
    key: BlockHash
    primary: Hashable
    version: SourceVersion
    coverage_start: int
    coverage_end: int

    @property
    def is_null(self) -> bool:
        return False


@dataclass(frozen=True)
class _NullSource:
    is_null: bool = True


_NULL = _NullSource()


def _sparse_tuple(layout) -> tuple[PrefixSource | None, ...]:
    """A finder's layout with null entries as None. 24-agent swarm test: a
    type test per position, the ``is_null`` property only for a non-source
    (the dense layouts of the sliding-window and recurrent groups are mostly
    null: ~158k positions an admission)."""
    src = PrefixSource
    return tuple([
        s if type(s) is src else (None if s.is_null else s) for s in layout
    ])


def _present(group):
    """``(index, source)`` for the non-None positions of a sparse group, in
    order (O(present) for ``SparseGroupLayout``; C-level ``compress`` for
    dense tuples)."""
    if isinstance(group, SparseGroupLayout):
        yield from group.items
        return
    from itertools import compress

    for idx in compress(range(len(group)), group):
        yield idx, group[idx]


def _sources(group):
    """Non-None ``PrefixSource``s of a group layout (O(present) for sparse)."""
    if isinstance(group, SparseGroupLayout):
        return group.sources
    return filter(None, group)


@dataclass(frozen=True)
class PrefixSlot:
    group_id: int
    block_index: int
    source: PrefixSource
    valid_tokens: int
    # Continuation must use the manager's private-tail/CoW path.
    private_tail: bool


@dataclass(frozen=True)
class PrefixHitPlan:
    epoch: int
    boundary: int
    gpu_boundary: int
    shared_prefix_boundary: int
    # None is legitimate sparse padding, never an unresolved host hole.
    groups: tuple[tuple[PrefixSource | None, ...] | SparseGroupLayout, ...]
    block_sizes: tuple[int, ...]
    gpu_pools: tuple[BlockPool, ...]
    proof_sources: tuple[PrefixSource, ...] = ()
    request_hashes: tuple[BlockHash, ...] = ()
    max_length: int = 0
    # Some probe met a keyed source it could not use for a reason that ends
    # by itself (not ready on every rank, a staged assembly member, this
    # step's CoW/publication exclusion): the plan may lengthen without any
    # new key, so it is never reused across passes.
    provisional: bool = False

    @property
    def union_gain(self) -> int:
        return max(0, self.boundary - self.gpu_boundary)

    # Built once per plan: validation, admission, the restore
    # slots and accounting read them repeatedly. The plan is frozen.
    @cached_property
    def slots(self) -> tuple[PrefixSlot, ...]:
        return tuple(
            PrefixSlot(
                gid,
                idx,
                source,
                min(size, self.boundary - idx * size),
                bool(self.boundary % size and idx == self.boundary // size),
            )
            for gid, group in enumerate(self.groups)
            for idx, source in _present(group)
            for size in (self.block_sizes[gid],)
        )

    @cached_property
    def dependencies(self) -> tuple[PrefixSource, ...]:
        # Keep distinct keys even when they share storage: every proof must
        # survive revalidation. Physical leases are deduplicated separately.
        return tuple(dict.fromkeys(
            [slot.source for slot in self.slots] + list(self.proof_sources)
        ))


class _UnionView:
    """The read-only subset used by the existing group-specific finders."""

    null_block = _NULL

    def __init__(
        self,
        coordinator: KVCacheCoordinator,
        host_pool: BlockPool | None,
        block_hashes: Sequence[BlockHash],
        version: VersionReader,
        union: _UnionView | None = None,
    ):
        self.coordinator = coordinator
        self.host_pool = host_pool
        self.hashes = block_hashes
        self.hash_block_size = coordinator.block_pool.hash_block_size
        self.version = version
        self.indices = {key: i for i, key in enumerate(block_hashes)}
        self.cache: dict[tuple[int, int], PrefixSource | None] = {}
        self.used: list[PrefixSource] = []
        self.blocked = False
        # The finder's current max_length (tokens): no boundary it accepts
        # lies past it (GPU preference for sliding-window tails).
        self.bound: int | None = None
        # A GPU-only view beside a union view over the same hashes: the union
        # probes the GPU first, so its cached answer gives this view's (a
        # GPU source, else none) without probing again.
        self.union = union

    def _exact(self, gid: int, index: int) -> PrefixSource | None:
        cache_key = (gid, index)
        if (
            cache_key not in self.cache
            and self.union is not None
            and cache_key in self.union.cache
        ):
            shared = self.union.cache[cache_key]
            self.cache[cache_key] = (
                shared if shared is not None and shared.tier is Tier.GPU else None
            )
        if cache_key not in self.cache:
            self.cache[cache_key] = None
            manager = self.coordinator.single_type_managers[gid]
            key = self.hashes[index]
            pools = [(Tier.GPU, manager.block_pool)]
            if self.host_pool is not None:
                pools.append((Tier.HOST, self.host_pool))
            for tier, pool in pools:
                group_key = make_block_hash_with_group_id(key, gid)
                for block in pool.cached_block_hash_to_block.get_blocks(group_key):
                    # Preserve same-step CoW/publication restrictions in addition
                    # to all-rank content-generation readiness.
                    if tier is Tier.GPU and (
                        block.block_id in manager.published_block_ids_this_step
                        or block.block_hash in getattr(
                            manager, "cached_blocks_this_step", ()
                        )
                    ):
                        self.blocked = True
                        continue
                    stamp = self.version(pool, block, gid, key)
                    if stamp is None or block.is_null or block.block_hash is None:
                        self.blocked = True
                        continue
                    end = (index + 1) * self.hash_block_size
                    if (
                        block.block_hash_num_tokens is not None
                        and block.block_hash_num_tokens < end
                    ):
                        continue
                    size = manager.block_size
                    self.cache[cache_key] = PrefixSource(
                        tier, pool, block, gid, key, block.block_hash, stamp,
                        (end - 1) // size * size, end,
                    )
                    break
                if self.cache[cache_key] is not None:
                    break
        return self.cache[cache_key]

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[PrefixSource] | None:
        index = self.indices[block_hash]
        result = []
        for gid in kv_cache_group_ids:
            source = self._exact(gid, index)
            manager = self.coordinator.single_type_managers[gid]
            # FA is append-only within a page. A later matching key covers an
            # earlier partial boundary, including differently keyed groups.
            # Recurrent states MUST NOT use this substitution. (vllm#61452:
            # the group kind is its manager, not a spec class.)
            if isinstance(manager, FullAttentionManager) and (
                source is None or source.tier is Tier.HOST
            ):
                size = manager.block_size
                end = (index + 1) * self.hash_block_size
                top = min(
                    ((end - 1) // size + 1) * size // self.hash_block_size,
                    len(self.hashes),
                )
                for later in range(top - 1, index, -1):
                    later_source = self._exact(gid, later)
                    if later_source is not None:
                        if source is None or later_source.tier is Tier.GPU:
                            source = later_source
                        if source.tier is Tier.GPU:
                            break
            # A sliding-window tail page keyed later on the host but
            # earlier on the GPU. Every boundary the finder can accept is at
            # most ``bound``, so a ready GPU key at or past it inside the
            # same page covers it: prefer it to a restore. Window pages
            # (wholly below ``bound``) never qualify.
            if (
                isinstance(manager, SlidingWindowManager)
                and source is not None
                and source.tier is Tier.HOST
                and self.bound is not None
            ):
                size = manager.block_size
                page_start = index * self.hash_block_size // size * size
                lowest = max(
                    page_start // self.hash_block_size,
                    -(-self.bound // self.hash_block_size) - 1,
                )
                for earlier in range(index - 1, lowest - 1, -1):
                    gpu = self._exact(gid, earlier)
                    if gpu is not None and gpu.tier is Tier.GPU:
                        source = gpu
                        break
            if source is None:
                return None
            result.append(source)
        self.used.extend(result)
        return result

    def _get_cached_single(self, gid: int, index: int) -> PrefixSource | None:
        """Single-group fast path of ``get_cached_block(hashes[index], [gid])``.

        Produces the exact same ``PrefixSource`` (or ``None``) and updates
        ``self.cache``, ``self.blocked`` and ``self.used`` identically without
        per-probe list allocation.
        """
        if len(self.indices) != len(self.hashes):
            index = self.indices[self.hashes[index]]
        source = self._exact(gid, index)
        manager = self.coordinator.single_type_managers[gid]
        if isinstance(manager, FullAttentionManager) and (
            source is None or source.tier is Tier.HOST
        ):
            size = manager.block_size
            end = (index + 1) * self.hash_block_size
            top = min(
                ((end - 1) // size + 1) * size // self.hash_block_size,
                len(self.hashes),
            )
            for later in range(top - 1, index, -1):
                later_source = self._exact(gid, later)
                if later_source is not None:
                    if source is None or later_source.tier is Tier.GPU:
                        source = later_source
                    if source.tier is Tier.GPU:
                        break
        if (
            isinstance(manager, SlidingWindowManager)
            and source is not None
            and source.tier is Tier.HOST
            and self.bound is not None
        ):
            size = manager.block_size
            page_start = index * self.hash_block_size // size * size
            lowest = max(
                page_start // self.hash_block_size,
                -(-self.bound // self.hash_block_size) - 1,
            )
            for earlier in range(index - 1, lowest - 1, -1):
                gpu = self._exact(gid, earlier)
                if gpu is not None and gpu.tier is Tier.GPU:
                    source = gpu
                    break
        if source is None:
            return None
        self.used.append(source)
        return source


def closure_alignment(coordinator: KVCacheCoordinator, alignment: int) -> int:
    """The boundary grid that closes every compression group:
    lcm of the hit alignment and each prefix-cacheable spec's integer
    ``tokens_per_state`` (QSA compressed key/index, MLA indexers).

    ``resolve_kv_cache_block_sizes`` already refuses a config whose hit
    alignment does not close every ratio, so on a validated engine this is
    ``alignment`` itself; the resolver still enforces it, so a boundary
    that cannot close is lowered (replayed) and never restored.
    """
    from math import lcm

    grid = alignment
    for group in coordinator.kv_cache_config.kv_cache_groups:
        if not group.prefix_cacheable:
            continue
        # Every stage's layouts, as on the unprojected group.
        for spec in group.distinct_specs:
            ratio = getattr(spec, "tokens_per_state", 1)
            if isinstance(ratio, int) and ratio > 1:
                grid = lcm(grid, ratio)
    return grid


def _run_group_finder(
    manager,
    gid: int,
    view: _UnionView,
    bound: int,
    alignment: int,
    num_request_tokens: int | None,
) -> tuple[tuple[PrefixSource | None, ...], int, list[PrefixSource]]:
    """Run ``manager.find_longest_cache_hit`` at ``bound`` with the block-
    granular SW extra-retention descent loop."""
    descents = 0
    while True:
        view.used = []
        view.bound = min(bound, len(view.hashes) * view.hash_block_size)
        blocks, length = manager.find_longest_cache_hit(
            block_hashes=view.hashes,
            max_length=view.bound,
            kv_cache_group_ids=[gid],
            block_pool=cast("BlockPool", view),
            block_size=manager.group_block_size,
            manager_config=manager.manager_config,
            alignment_tokens=alignment,
            dcp_world_size=manager.dcp_world_size,
            # The request length L, as the GPU lookup passes it: a
            # DFlash/DSpark drafter's sliding-window groups back only the
            # tail, so a hit at h needs [L - window + 1, h), not the
            # window below every candidate h (vllm#64109).
            num_request_tokens=num_request_tokens,
        )
        if not 0 <= length <= bound:
            raise ValueError("group finder exceeded the candidate boundary")
        if not length:
            break
        # The block-granular SW finder omits extra_retained_tokens. Every page
        # the GPU-hit table retains below the hit goes into the layout as data
        # (restored like the rest); if one is missing this candidate is not a
        # restore point and the search descends to the next lower candidate,
        # it does not end at zero.
        layout = _sw_retained_layout(
            view, manager, gid, length, alignment, blocks[0]
        )
        if not isinstance(layout, int):
            blocks = [layout]
            break
        # Every candidate that still needs the missing page fails too, so the
        # next search ends below it; and the number of descents is capped (each
        # re-runs the finder at O(bound)), a group past the cap takes a miss.
        bound = min(length - alignment, layout)
        descents += 1
        if bound <= 0 or descents > MAX_SW_DESCENTS:
            blocks, length = ([[]], 0)
            break
    return _sparse_tuple(blocks[0]), length, list(view.used)


def _resolve(
    coordinator: KVCacheCoordinator,
    view: _UnionView,
    max_length: int,
    num_request_tokens: int | None = None,
) -> tuple[tuple[tuple[PrefixSource | None, ...], ...], int, int,
           tuple[PrefixSource, ...]]:
    managers = coordinator.single_type_managers
    alignment = (
        view.hash_block_size
        if coordinator.enable_partial_hash_hits
        else coordinator.scheduler_block_size
    )
    active = [
        gid for gid, manager in enumerate(managers)
        if manager.prefix_cacheable(manager.manager_config)
    ]
    # FA first tightens the bound, but same-spec groups are deliberately
    # independent: their matching keys and residency need not coincide.
    active.sort(key=lambda gid: not isinstance(managers[gid], FullAttentionManager))
    cap = min(max(0, max_length), len(view.hashes) * view.hash_block_size)
    # The boundary closes every compression group (QSA target/MTP).
    closure = closure_alignment(coordinator, alignment)
    # Re-run every finder at the lower candidate: slicing a previous layout
    # would retain the wrong SWA window or omit an EAGLE witness.
    chunk = coordinator.block_pool.prefill_chunk_size
    if chunk:
        if chunk % closure:
            raise ValueError("prefill chunk does not close restore dependencies")
        closure = chunk
    cap -= cap % closure
    longest = 0
    groups: list[tuple[PrefixSource | None, ...]] = [()] * len(managers)
    if not active:
        cap = 0
    # A fresh verification at each reduced bound re-establishes sparse
    # endpoints and SW witnesses; no simple-hybrid early exit.
    while cap > 0:
        lengths = []
        dependencies = []
        # Within a pass each group is bounded by the lowest length an
        # earlier group returned (FA first), so a cold FA miss ends the pass
        # instead of running every recurrent group's backward scan from the
        # cap. The pass still returns only when every group reached ``cap``.
        run = cap
        for gid in active:
            if run <= 0:
                groups[gid] = ()
                lengths.append(0)
                continue
            manager = managers[gid]
            # No EAGLE margin or drop since vllm#66234: lookahead hashes cover
            # the tokens a drafter reads past a boundary, as on the GPU lookup.
            layout, length, used = _run_group_finder(
                manager, gid, view, run, alignment, num_request_tokens
            )
            groups[gid] = layout
            lengths.append(length)
            dependencies.extend(used)
            longest = max(longest, length)
            run = min(run, length - length % closure)
        next_cap = min(lengths)
        next_cap -= next_cap % closure
        if next_cap == cap:
            # 24-agent swarm test: set.update per group (C), not a Python
            # step per dense position (99 groups x ~1.6k positions).
            data: set = set()
            for group in groups:
                data.update(_sources(group))
            proofs = tuple(dict.fromkeys(
                source for source in dependencies if source not in data
            ))
            return tuple(groups), cap, longest, proofs
        cap = next_cap
    return tuple(() for _ in managers), 0, longest, ()


def _family_lookup_on() -> bool:
    """``MERLIN_KV_TIER_FAMILY_LOOKUP`` (default off): group prefix-cacheable
    managers into spec families, lock ``cap`` on one representative per family,
    and verify siblings directly at ``cap`` (falling back to the group finder
    on any mismatch)."""
    try:
        from vllm.merlin.envs import read_registered

        return bool(read_registered("MERLIN_KV_TIER_FAMILY_LOOKUP"))
    except Exception:
        return False


def _family_key(manager) -> tuple:
    """Equivalence key for coalesced admission lookup (Inkling 99 groups -> 5
    families: target FA, draft FA, target SWA, target sconv tail, draft
    DFlash SWA)."""
    params = getattr(manager.manager_config, "params", None)
    return (
        type(manager),
        manager.group_block_size,
        getattr(params, "sliding_window", 0),
        getattr(params, "extra_retained_tokens", 0),
        getattr(params, "sconv_tail", None),
        getattr(manager, "dcp_world_size", 1),
        getattr(params, "attention_chunk_size", 0),
    )


def _fill_sw_extra_retained(
    view: _UnionView,
    manager,
    gid: int,
    cap: int,
    block_size: int,
    hbs: int,
    by_idx: dict[int, PrefixSource],
) -> bool:
    """Fill extra retained pages for block-granular sliding-window groups,
    matching ``_sw_retained_layout`` at ``length == cap``."""
    from vllm.merlin.kv_restore_dependencies import group_dependency_pages

    data, _ = group_dependency_pages(
        "sliding",
        cap,
        block_size,
        sliding_window=manager.sliding_window,
        extra_retained_tokens=manager.extra_retained_tokens,
    )
    count = (cap + block_size - 1) // block_size
    for page in data:
        if page >= count or page in by_idx:
            continue
        end = min((page + 1) * block_size, cap)
        if end % hbs:
            return False
        src = view._get_cached_single(gid, end // hbs - 1)
        if src is None:
            return False
        by_idx[page] = src
    return True


def _verify_sibling_at_cap(
    manager,
    gid: int,
    view: _UnionView,
    cap: int,
    alignment: int,
    num_request_tokens: int | None,
) -> tuple[
    tuple[PrefixSource | None, ...] | SparseGroupLayout, list[PrefixSource]
] | None:
    """Directly verify that sibling ``gid`` achieves ``length == cap``.

    Probes only the pages required at ``cap`` (1 tail block for Inkling sconv,
    ~8-9 window blocks for SWA, full pages for FA, tail window for DFlash SWA)
    and returns a ``SparseGroupLayout`` for sparse families without allocating
    dense null padding. Returns ``None`` on any miss or unsupported geometry so
    the caller falls back to ``_run_group_finder``.
    """
    if manager.dcp_world_size != 1:
        return None
    hbs = view.hash_block_size
    block_size = manager.group_block_size
    if block_size % hbs != 0:
        return None
    hashes_len = len(view.hashes)
    if cap <= 0 or cap > hashes_len * hbs or cap % alignment != 0:
        return None
    scale = block_size // hbs
    mtype = type(manager)
    view.used = []
    view.bound = cap

    # 1. FullAttentionManager (exact class or subclass sharing finder)
    if mtype.find_longest_cache_hit is FullAttentionManager.find_longest_cache_hit:
        num_full, rem = divmod(cap, block_size)
        if rem:
            fine_grained = (
                alignment < block_size
                and block_size % alignment == 0
                and alignment == hbs
            )
            if not fine_grained:
                return None
        out: list[PrefixSource] = []
        for p in range(num_full):
            src = view._get_cached_single(gid, (p + 1) * scale - 1)
            if src is None:
                return None
            out.append(src)
        if rem:
            src = view._get_cached_single(gid, cap // hbs - 1)
            if src is None:
                return None
            out.append(src)
        return tuple(out), list(view.used)

    # 2. DFlashSlidingWindowManager (subclass of SlidingWindowManager)
    if mtype is DFlashSlidingWindowManager:
        fine_grained = (
            alignment < block_size
            and block_size % alignment == 0
            and hbs == alignment
        )
        req_tokens = cap if num_request_tokens is None else num_request_tokens
        num_retained = manager.num_retained_tokens
        first_block = max(req_tokens - num_retained, 0) // block_size
        if fine_grained:
            units = cap // hbs
            window_units = first_block * scale
            num_blocks = (cap + block_size - 1) // block_size
            if units <= window_units:
                return (
                    SparseGroupLayout(num_blocks, (), has_host=False),
                    list(view.used),
                )
            tail_idx = (units - 1) // scale
            top = min((tail_idx + 1) * scale, hashes_len)
            cached_tail = None
            for keyed_units in range(top, units - 1, -1):
                src = view._get_cached_single(gid, keyed_units - 1)
                if src is not None:
                    cached_tail = src
                    break
            if cached_tail is None:
                return None
            full_map: dict[int, PrefixSource] = {}
            for i in range(tail_idx - 1, first_block - 1, -1):
                src = view._get_cached_single(gid, (i + 1) * scale - 1)
                if src is None:
                    return None
                full_map[i] = src
            items = [(i, full_map[i]) for i in range(first_block, tail_idx)]
            items.append((tail_idx, cached_tail))
            return SparseGroupLayout(num_blocks, tuple(items)), list(view.used)
        if cap % block_size != 0 or alignment % block_size != 0:
            return None
        max_num_blocks = cap // block_size
        by_idx: dict[int, PrefixSource] = {}
        for i in range(first_block, max_num_blocks):
            src = view._get_cached_single(gid, (i + 1) * scale - 1)
            if src is None:
                return None
            by_idx[i] = src
        if manager.extra_retained_tokens > 0 and not _fill_sw_extra_retained(
            view, manager, gid, cap, block_size, hbs, by_idx
        ):
            return None
        return (
            SparseGroupLayout(max_num_blocks, tuple(sorted(by_idx.items()))),
            list(view.used),
        )

    # 3. SlidingWindowManager and InklingSconvTailManager
    if mtype is SlidingWindowManager or mtype is InklingSconvTailManager:
        fine_grained = (
            alignment < block_size
            and block_size % alignment == 0
            and hbs == alignment
        )
        if fine_grained:
            units = cap // hbs
            tail_idx = (units - 1) // scale
            top = min((tail_idx + 1) * scale, hashes_len)
            cached_tail = None
            for keyed_units in range(top, units - 1, -1):
                src = view._get_cached_single(gid, keyed_units - 1)
                if src is not None:
                    cached_tail = src
                    break
            if cached_tail is None:
                return None
            num_retained = manager.num_retained_tokens
            first_idx = max(0, cap - num_retained) // block_size
            if first_idx > tail_idx:
                return None
            items = []
            for i in range(first_idx, tail_idx):
                src = view._get_cached_single(gid, (i + 1) * scale - 1)
                if src is None:
                    return None
                items.append((i, src))
            items.append((tail_idx, cached_tail))
            return SparseGroupLayout(tail_idx + 1, tuple(items)), list(view.used)
        if cap % block_size != 0:
            return None
        max_num_blocks = cap // block_size
        need = max(1, (manager.sliding_window - 1 + block_size - 1) // block_size)
        first_idx = max(0, max_num_blocks - need)
        by_idx = {}
        for i in range(max_num_blocks - 1, first_idx - 1, -1):
            src = view._get_cached_single(gid, (i + 1) * scale - 1)
            if src is None:
                return None
            by_idx[i] = src
        if manager.extra_retained_tokens > 0 and not _fill_sw_extra_retained(
            view, manager, gid, cap, block_size, hbs, by_idx
        ):
            return None
        return (
            SparseGroupLayout(max_num_blocks, tuple(sorted(by_idx.items()))),
            list(view.used),
        )

    return None


def _resolve_coalesced(
    coordinator: KVCacheCoordinator,
    view: _UnionView,
    max_length: int,
    num_request_tokens: int | None = None,
) -> tuple[
    tuple[tuple[PrefixSource | None, ...] | SparseGroupLayout, ...],
    int,
    int,
    tuple[PrefixSource, ...],
]:
    """5-family coalesced prefix resolution (exact).

    Groups active managers by ``_family_key`` (preserving ``active`` first-
    appearance order so ``families[0][0] == active[0]`` locks the exact same
    ``longest`` / ``shared_prefix_boundary`` as ``_resolve``). Runs the full
    finders on one representative per family until the representatives agree on
    ``cap``, then verifies each family's siblings directly at ``cap`` (falling
    back to the group finder and lowering ``cap`` on any mismatch).
    """
    managers = coordinator.single_type_managers
    alignment = (
        view.hash_block_size
        if coordinator.enable_partial_hash_hits
        else coordinator.scheduler_block_size
    )
    active = [
        gid for gid, manager in enumerate(managers)
        if manager.prefix_cacheable(manager.manager_config)
    ]
    active.sort(key=lambda gid: not isinstance(managers[gid], FullAttentionManager))
    fam_map: dict[tuple, list[int]] = {}
    families: list[list[int]] = []
    for gid in active:
        fk = _family_key(managers[gid])
        bucket = fam_map.get(fk)
        if bucket is None:
            bucket = [gid]
            fam_map[fk] = bucket
            families.append(bucket)
        else:
            bucket.append(gid)
    # No multi-group family: reference path avoids any overhead.
    if len(families) == len(active):
        return _resolve(coordinator, view, max_length, num_request_tokens)

    cap = min(max(0, max_length), len(view.hashes) * view.hash_block_size)
    closure = closure_alignment(coordinator, alignment)
    chunk = coordinator.block_pool.prefill_chunk_size
    if chunk:
        if chunk % closure:
            raise ValueError("prefill chunk does not close restore dependencies")
        closure = chunk
    cap -= cap % closure
    longest = 0
    groups: list[tuple[PrefixSource | None, ...] | SparseGroupLayout] = [
        ()
    ] * len(managers)
    deps_by_gid: list[Sequence[PrefixSource]] = [()] * len(managers)
    if not active:
        cap = 0

    while cap > 0:
        # Phase A: lock cap across the family representatives (e.g. 5 of 99).
        run = cap
        rep_lengths: list[int] = []
        for fam in families:
            rep = fam[0]
            if run <= 0:
                groups[rep] = ()
                deps_by_gid[rep] = ()
                rep_lengths.append(0)
                continue
            layout, length, used = _run_group_finder(
                managers[rep], rep, view, run, alignment, num_request_tokens
            )
            groups[rep] = layout
            deps_by_gid[rep] = used
            rep_lengths.append(length)
            longest = max(longest, length)
            run = min(run, length - length % closure)
        next_cap = min(rep_lengths)
        next_cap -= next_cap % closure
        if next_cap != cap:
            cap = next_cap
            continue

        # Phase B: verify siblings directly at the locked cap.
        mismatch = False
        run = cap
        for fam in families:
            for gid in fam[1:]:
                manager = managers[gid]
                verified = _verify_sibling_at_cap(
                    manager, gid, view, cap, alignment, num_request_tokens
                )
                if verified is not None:
                    layout, used = verified
                    groups[gid] = layout
                    deps_by_gid[gid] = used
                    continue
                layout, length, used = _run_group_finder(
                    manager, gid, view, run, alignment, num_request_tokens
                )
                groups[gid] = layout
                deps_by_gid[gid] = used
                longest = max(longest, length)
                run = min(run, length - length % closure)
                if length < cap:
                    mismatch = True
                    break
            if mismatch:
                break
        if mismatch:
            cap = run
            continue

        data: set = set()
        for group in groups:
            data.update(_sources(group))
        proofs = tuple(dict.fromkeys(
            source
            for gid in active
            for source in deps_by_gid[gid]
            if source not in data
        ))
        return tuple(groups), cap, longest, proofs
    return tuple(() for _ in managers), 0, longest, ()


# Lower-boundary searches one block-granular sliding-window group may run in
# a resolve before it takes a miss.
MAX_SW_DESCENTS = 8


def _sw_retained_layout(view, manager, gid: int, length: int, alignment: int,
                        layout):
    """The group's restore layout at ``length``: the finder's own, except for
    a block-granular sliding-window group with extra retention, whose every
    data page the manifest requires (``group_dependency_pages``, the GPU-hit
    table's retained pages) is filled in from the union view. When such a
    page cannot be laid out, an int: the largest bound below which a
    candidate no longer needs it (``length - alignment`` when the page end is
    not hash-aligned). Fine-grained groups prove and lay out their retained
    pages inside their own finder."""
    from vllm.merlin.kv_restore_dependencies import group_dependency_pages

    if not isinstance(manager, SlidingWindowManager):
        return layout
    extra = manager.extra_retained_tokens
    if extra <= 0:
        return layout
    size, hbs = manager.block_size, view.hash_block_size
    if size > alignment and size % alignment == 0 and hbs == alignment:
        return layout  # fine-grained finder
    data, _ = group_dependency_pages(
        "sliding", length, size,
        sliding_window=manager.sliding_window, extra_retained_tokens=extra,
    )
    count = -(-length // size)
    out = list(layout[:count]) + [view.null_block] * max(0, count - len(layout))
    for page in data:
        if page >= count or not out[page].is_null:
            continue
        end = min((page + 1) * size, length)
        if end % hbs:
            return length - alignment
        found = view.get_cached_block(view.hashes[end // hbs - 1], [gid])
        if not found:
            # Cached in neither tier: every candidate above page * size
            # requires it (the required range only moves down with length).
            return page * size
        out[page] = found[0]
    return out


def _find_longest_union_hit_ref(
    coordinator: KVCacheCoordinator,
    hashes: tuple[BlockHash, ...],
    max_length: int,
    host_pool: BlockPool | None,
    *,
    version: VersionReader,
    epoch: int,
    num_request_tokens: int,
) -> PrefixHitPlan:
    """Uncached reference two-tier prefix resolution."""
    if host_pool is None:
        gpu_view = _UnionView(coordinator, None, hashes, version)
        groups, boundary, longest, proofs = _resolve(
            coordinator, gpu_view, max_length, num_request_tokens
        )
        gpu_boundary = boundary
        provisional = gpu_view.blocked
    else:
        view = _UnionView(coordinator, host_pool, hashes, version)
        groups, boundary, longest, proofs = _resolve(
            coordinator, view, max_length, num_request_tokens
        )
        provisional = view.blocked
        if not any(
            source.tier is Tier.HOST
            for group in groups for source in _sources(group)
        ) and not any(source.tier is Tier.HOST for source in proofs):
            # Every source is on the GPU: the GPU tier alone resolves the
            # same boundary (no second resolve).
            gpu_boundary = boundary
        else:
            # The GPU-only bound, sharing the union view's GPU probes.
            gpu_view = _UnionView(coordinator, None, hashes, version, union=view)
            _, gpu_boundary, _, _ = _resolve(
                coordinator, gpu_view, boundary, num_request_tokens
            )
            provisional = provisional or gpu_view.blocked
    return PrefixHitPlan(
        epoch, boundary, gpu_boundary,
        longest if longest > boundary else 0,
        groups, tuple(m.block_size for m in coordinator.single_type_managers),
        tuple(m.block_pool for m in coordinator.single_type_managers),
        proofs, hashes, max_length, provisional,
    )


def _find_longest_union_hit_family(
    coordinator: KVCacheCoordinator,
    hashes: tuple[BlockHash, ...],
    max_length: int,
    host_pool: BlockPool | None,
    *,
    version: VersionReader,
    epoch: int,
    num_request_tokens: int,
) -> PrefixHitPlan:
    """Two-tier prefix resolution using 5-family coalesced lookup."""
    if host_pool is None:
        gpu_view = _UnionView(coordinator, None, hashes, version)
        groups, boundary, longest, proofs = _resolve_coalesced(
            coordinator, gpu_view, max_length, num_request_tokens
        )
        gpu_boundary = boundary
        provisional = gpu_view.blocked
    else:
        view = _UnionView(coordinator, host_pool, hashes, version)
        groups, boundary, longest, proofs = _resolve_coalesced(
            coordinator, view, max_length, num_request_tokens
        )
        provisional = view.blocked
        if not any(
            (group.has_host if isinstance(group, SparseGroupLayout)
             else any(s.tier is Tier.HOST for s in _sources(group)))
            for group in groups
        ) and not any(source.tier is Tier.HOST for source in proofs):
            gpu_boundary = boundary
        else:
            gpu_view = _UnionView(coordinator, None, hashes, version, union=view)
            _, gpu_boundary, _, _ = _resolve_coalesced(
                coordinator, gpu_view, boundary, num_request_tokens
            )
            provisional = provisional or gpu_view.blocked
    return PrefixHitPlan(
        epoch, boundary, gpu_boundary,
        longest if longest > boundary else 0,
        groups, tuple(m.block_size for m in coordinator.single_type_managers),
        tuple(m.block_pool for m in coordinator.single_type_managers),
        proofs, hashes, max_length, provisional,
    )


def _assert_family_plan_parity(got: PrefixHitPlan, ref: PrefixHitPlan) -> None:
    """Assert exact structural parity between family-coalesced and reference
    ``PrefixHitPlan`` (used under ``MERLIN_KV_TIER_STEPCOST_PARITY=1``)."""
    from vllm.merlin.kv_host_tier_index import _src_key

    if (
        got.epoch != ref.epoch
        or got.boundary != ref.boundary
        or got.gpu_boundary != ref.gpu_boundary
        or got.shared_prefix_boundary != ref.shared_prefix_boundary
    ):
        raise AssertionError(
            f"family lookup scalar parity: got=({got.epoch},{got.boundary},"
            f"{got.gpu_boundary},{got.shared_prefix_boundary}) vs "
            f"ref=({ref.epoch},{ref.boundary},{ref.gpu_boundary},"
            f"{ref.shared_prefix_boundary})"
        )
    if got.boundary == got.max_length and got.provisional != ref.provisional:
        raise AssertionError(
            f"family lookup provisional parity at full boundary: "
            f"got={got.provisional} vs ref={ref.provisional}"
        )
    if len(got.groups) != len(ref.groups):
        raise AssertionError("family lookup group count diverged")
    for gid, (gg, rg) in enumerate(zip(got.groups, ref.groups)):
        if len(gg) != len(rg):
            raise AssertionError(
                f"family lookup group {gid} len {len(gg)} != {len(rg)}"
            )
        for idx, (gs, rs) in enumerate(zip(gg, rg)):
            if _src_key(gs) != _src_key(rs):
                raise AssertionError(
                    f"family lookup group {gid}[{idx}] diverged: "
                    f"{_src_key(gs)} != {_src_key(rs)}"
                )
    gp = [_src_key(s) for s in got.proof_sources]
    rp = [_src_key(s) for s in ref.proof_sources]
    if gp != rp:
        raise AssertionError(f"family lookup proofs diverged: {gp} != {rp}")
    gs = [
        (s.group_id, s.block_index, _src_key(s.source), s.valid_tokens, s.private_tail)
        for s in got.slots
    ]
    rs = [
        (s.group_id, s.block_index, _src_key(s.source), s.valid_tokens, s.private_tail)
        for s in ref.slots
    ]
    if gs != rs:
        raise AssertionError("family lookup slots diverged")


def _index_use_staged(
    version: VersionReader, host_pool: BlockPool | None, hub
) -> bool | None:
    """Whether ``version`` matches the standard indexable predicates.

    Returns ``False`` for plain ``tier_version``, ``True`` for ``TierPlans.version``
    with empty ``_fused_rows``, and ``None`` for custom/request-local readers
    (bypassing the shared admission index).
    """
    if version is tier_version:
        return False
    owner = getattr(version, "__self__", None)
    if (
        owner is not None
        and type(owner).__name__ == "TierPlans"
        and getattr(version, "__name__", None) == "version"
    ):
        if getattr(owner, "_fused_rows", ()):
            return None
        sched = getattr(owner, "sched", None)
        if sched is not None and host_pool in (None, sched.cpu_block_pool):
            rt = getattr(sched, "tier_runtime", None)
            units = rt.units if rt is not None else None
            if units is hub.units:
                return True
    return None


def find_longest_union_hit(
    coordinator: KVCacheCoordinator,
    block_hashes: Sequence[BlockHash],
    max_length: int,
    host_pool: BlockPool | None,
    *,
    version: VersionReader,
    epoch: int,
    num_request_tokens: int | None = None,
) -> PrefixHitPlan:
    """Resolve the greatest valid boundary across both tiers, from token zero.

    Callers enforce prefix_cache_lookup_enabled and pass num_tokens - 1.
    Resolution does not pin, allocate, publish, or count an admitted hit.
    ``host_pool=None`` resolves the GPU tier alone (the admission fallback
    when a restore cannot be materialized).
    """
    hashes = tuple(block_hashes)
    if num_request_tokens is None:
        # Callers pass num_tokens - 1, so this is the request length L the GPU
        # lookup would pass; never the shrinking candidate bound.
        num_request_tokens = max_length + 1
    if (
        host_pool is not None
        and host_pool.hash_block_size != coordinator.block_pool.hash_block_size
    ):
        raise ValueError("GPU and host hash units differ")
    tier = getattr(coordinator.block_pool, "tier", None)
    hub = getattr(tier, "_index_hub", None) if tier is not None else None
    if (
        hub is not None
        and hub.admission is not None
        and hub.gpu_pool is coordinator.block_pool
        and (host_pool is None or host_pool is hub.host_pool)
    ):
        use_staged = _index_use_staged(version, host_pool, hub)
        if use_staged is not None:
            plan = hub.admission.resolve(
                coordinator,
                hashes,
                max_length,
                host_pool,
                version,
                epoch,
                num_request_tokens,
                use_staged=use_staged,
            )
            if _kts._STEPCOST_PARITY:
                ref = _find_longest_union_hit_ref(
                    coordinator,
                    hashes,
                    max_length,
                    host_pool,
                    version=version,
                    epoch=epoch,
                    num_request_tokens=num_request_tokens,
                )
                assert_plan_parity(plan, ref)
            return plan
    if _family_lookup_on():
        plan = _find_longest_union_hit_family(
            coordinator,
            hashes,
            max_length,
            host_pool,
            version=version,
            epoch=epoch,
            num_request_tokens=num_request_tokens,
        )
        if _kts._STEPCOST_PARITY:
            ref = _find_longest_union_hit_ref(
                coordinator,
                hashes,
                max_length,
                host_pool,
                version=version,
                epoch=epoch,
                num_request_tokens=num_request_tokens,
            )
            _assert_family_plan_parity(plan, ref)
        return plan
    return _find_longest_union_hit_ref(
        coordinator,
        hashes,
        max_length,
        host_pool,
        version=version,
        epoch=epoch,
        num_request_tokens=num_request_tokens,
    )


class KeyLog:
    """Keys a pool inserted, in order (``BlockPool.key_log``). Bounded: a
    reader whose position fell off the front re-resolves."""

    LIMIT = 1 << 16

    def __init__(self) -> None:
        self.base = 0
        self.keys: list = []

    @property
    def end(self) -> int:
        return self.base + len(self.keys)

    def append(self, key) -> None:
        self.keys.append(key)
        if len(self.keys) > 2 * self.LIMIT:
            drop = len(self.keys) - self.LIMIT
            del self.keys[:drop]
            self.base += drop

    def since(self, position: int):
        """Keys inserted at or after ``position``; None if no longer known."""
        if position < self.base:
            return None
        return self.keys[position - self.base:]

    @staticmethod
    def holds_any(keys, hashes) -> bool:
        """Whether any of ``keys`` carries one of ``hashes`` (a request's
        block hashes). A reader that finds none moves its position to the log's
        end: a key that is not the request's own never lengthens its hit, so a
        long wait costs the keys inserted since its last check, not since its
        first."""
        from vllm.v1.core.kv_cache_utils import get_block_hash

        return any(get_block_hash(k) in hashes for k in keys)


class PrefixLease:
    """Whole-plan retention, separate from the bounded in-flight DMA credits.

    Used unchanged by waiter protection and admission. After issue, ownership
    passes to the transaction; cancellation cannot release it before quiescence.
    """

    def __init__(
        self,
        plan: PrefixHitPlan,
        version: VersionReader,
        current_epoch: Callable[[], int],
    ):
        self.plan = plan
        self.version = version
        self.current_epoch = current_epoch
        self._held: list[tuple[BlockPool, KVCacheBlock]] = []
        self.closed = False

    def valid(self) -> bool:
        if self.closed or self.current_epoch() != self.plan.epoch:
            return False
        for source in self.plan.dependencies:
            key = make_block_hash_with_group_id(source.key, source.group_id)
            if (
                source.pool.blocks[source.block.block_id] is not source.block
                or not source.pool.cached_block_hash_to_block.contain(
                    key, source.block.block_id
                )
                or source.block.block_hash != source.primary
                or self.version(
                    source.pool, source.block, source.group_id, source.key
                ) != source.version
            ):
                return False
        return True

    def acquire(self) -> bool:
        if self.closed:
            return False
        if self._held:
            valid = self.valid()
            if not valid:
                self.release()
            return valid
        if not self.valid():
            self.release()
            return False
        seen = set()
        try:
            for source in self.plan.dependencies:
                identity = (id(source.pool), id(source.block))
                if identity not in seen:
                    seen.add(identity)
                    source.pool.touch([source.block])
                    self._held.append((source.pool, source.block))
            if self.valid():
                return True
        except BaseException:
            self.release()
            raise
        self.release()
        return False

    def release(self) -> None:
        if self.closed:
            return
        for pool, block in reversed(self._held):
            pool.free_blocks([block])
        self._held.clear()
        self.closed = True


@dataclass
class PrefixHitAccounting:
    """Logical admission and successful transfer are different events."""

    union_hit_tokens: int = 0
    gpu_hit_tokens: int = 0
    union_gain_tokens: int = 0
    restored_requests: int = 0
    restored_host_blocks: int = 0
    _admitted: dict[Hashable, PrefixHitPlan] = field(default_factory=dict)
    _completed: set[Hashable] = field(default_factory=set)

    def admit(self, admission: Hashable, plan: PrefixHitPlan) -> None:
        # admission is (epoch, request_id, admission_generation), not a lookup.
        if admission in self._admitted:
            return
        self._admitted[admission] = plan
        self.union_hit_tokens += plan.boundary
        self.gpu_hit_tokens += plan.gpu_boundary
        self.union_gain_tokens += plan.union_gain

    def complete(self, admission: Hashable, *, success: bool) -> None:
        plan = self._admitted.get(admission)
        if plan is None or admission in self._completed:
            return
        self._completed.add(admission)
        if success:
            hosts = {
                (id(s.source.pool), id(s.source.block))
                for s in plan.slots if s.source.tier is Tier.HOST
            }
            if hosts:
                self.restored_requests += 1
                self.restored_host_blocks += len(hosts)

    def forget(self, admission: Hashable) -> None:
        """Retire bookkeeping after the owner has drained all callbacks."""
        self._admitted.pop(admission, None)
        self._completed.discard(admission)


def place_restore_destinations(
    coordinator: KVCacheCoordinator,
    request_id: str,
    restore_slots: Sequence[tuple[int, int]],
    num_computed_tokens: int,
    skip_zeroing_group_ids: Sequence[int] = (),
) -> None:
    """Materialize the host holes of a mixed two-tier hit.

    ``add_local_computed_blocks`` has adopted every leased GPU source and put
    a null placeholder at each host slot; this replaces each placeholder with
    a private, unhashed destination block (one pool draw each, already in the
    admission count). It runs after every group's GPU sources are touched,
    so a draw cannot evict a later group's source.

    A destination that holds the partial page at the boundary is private, so
    no CoW is needed (``_has_partial_local_hit`` sees the placeholder); its
    table index is left uncached so the page is cached once it fills.
    """
    if not restore_slots:
        return
    managers = coordinator.single_type_managers
    pool = coordinator.block_pool
    destinations = pool.get_new_blocks(len(restore_slots))
    tier = getattr(pool, "tier", None)
    hub = getattr(tier, "_index_hub", None) if tier is not None else None
    lane1 = hub.lane1 if hub is not None else None
    for (gid, index), block in zip(restore_slots, destinations):
        manager = managers[gid]
        table = manager.req_to_blocks[request_id]
        if index >= len(table) or not table[index].is_null:
            raise RuntimeError(
                "host-tier restore slot has no placeholder in the block table"
            )
        old = table[index]
        table[index] = block
        if lane1 is not None:
            lane1.on_table_replaced(gid, request_id, index, old, block)
        if num_computed_tokens % manager.block_size and (
            index == num_computed_tokens // manager.block_size
        ):
            manager.num_cached_block[request_id] = min(
                manager.num_cached_block.get(request_id, index), index
            )
        # The async load writes the block; zeroing would race it.
        if manager._record_new_block_ids and gid not in skip_zeroing_group_ids:
            manager.new_block_ids.append(block.block_id)


def adopted_draws(
    coordinator: KVCacheCoordinator,
    new_computed_blocks: Sequence[Sequence[KVCacheBlock]],
    total_computed_tokens: int,
) -> int:
    """The cached-free hit blocks an admission takes off the free queue by
    adoption, counted exactly as each manager's ``get_num_blocks_to_allocate``
    counts them. They are draws, but not reclaims from the queue
    head, so the write-back gate's victim simulation must not pop them again.
    """
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    total = 0
    for manager, blocks in zip(coordinator.single_type_managers, new_computed_blocks):
        if not blocks:
            continue
        if isinstance(manager, MambaManager) and manager.prefix_caching:
            window = blocks
        else:
            skipped = manager.get_num_skipped_tokens(total_computed_tokens)
            window = blocks[skipped // manager.block_size :]
        total += manager._get_num_evictable_blocks(window)
    return total
