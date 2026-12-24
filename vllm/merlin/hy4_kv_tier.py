# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Complete-tail alignment for Hy4, including DFly2 target-KV aliases."""

from math import lcm

from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

logger = init_logger(__name__)

# 0.35 (vllm#61452): ring and sliding window are the group's manager policy
# (CircularBufferManager / SlidingWindowManager), no longer spec types
# (CircularBufferSpec / SlidingWindowMLASpec). A group is one manager policy.
RING, INDEXER, SWA, LATENT = "ring", "indexer", "swa", "latent"


def _group_kind(group):
    """``ring``/``indexer``/``swa``/``latent`` for a Hy4 group, else None."""
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        SlidingWindowManager,
    )

    specs = group.distinct_specs
    if not specs:
        return None
    if issubclass(group.manager_cls, CircularBufferManager):
        return RING if all(type(s) is AttentionSpec for s in specs) else None
    if not all(type(s) is MLAAttentionSpec for s in specs):
        return None
    if issubclass(group.manager_cls, SlidingWindowManager):
        return SWA
    if not issubclass(group.manager_cls, FullAttentionManager):
        return None
    roles = {s.cache_role == SparseCacheRole.INDEXER for s in specs}
    if roles == {True}:
        return INDEXER
    if roles == {False}:
        return LATENT
    return None


def sparse_output_rows(vllm_config, chunk):
    """Rows of the startup Hy4 sparse output/LSE reservation; 0 = none.

    The reservation is part of the hardware-tested tier path (without it a
    tier-on run ran out of memory). With the tier off the default rows keep
    allocating per call.
    """
    from vllm.merlin.kv_host_tier import is_active

    return int(chunk) if is_active(vllm_config) else 0


def _mismatch(groups, kinds):
    """Why the restore points below do not fit a Hy4 cache layout, or None."""
    of = {kind: [g for g, k in zip(groups, kinds) if k == kind] for kind in set(kinds)}
    if any(g.host_resident or g.slots_per_block != 1 for g in groups):
        return "a cache group is host-resident or packs several slots per block"
    # ratio 4; K=0/3/5 gives 4/8/16 slots, and the supported K<=16
    # needs at most 32. These remain per-request scratch, not unit members.
    if any(g.block_size not in (4, 8, 16, 32) or g.dcp_sharded for g in of[RING]):
        return "the IndexPool tail ring has another size"
    if any(
        s.tokens_per_state != 4 or s.head_size != 132
        for g in of[INDEXER] for s in g.distinct_specs
    ):
        return "the IndexPool rows have another layout"
    if any(
        s.state_content_bytes != 656
        for g in [*of[SWA], *of[LATENT]] for s in g.distinct_specs
    ):
        return "the K/V rows are not packed FP8"
    if any(
        g.manager_config.params.sliding_window != 512 or g.dcp_sharded
        for g in of[SWA]
    ):
        return "the sliding window is not 512 or is split over cards"
    return None


def restore_alignment(config, sizes):
    groups = config.kv_cache_groups
    kinds = [_group_kind(g) for g in groups]
    rings = [g for g, k in zip(groups, kinds) if k == RING]
    indexers = [g for g, k in zip(groups, kinds) if k == INDEXER]
    if not rings or not indexers:
        return None
    if len(sizes) != len(groups):
        raise ValueError("Hy4 restore sizes must cover every group")
    if set(kinds) != {RING, INDEXER, SWA, LATENT}:
        return None  # not a Hy4 cache
    reason = _mismatch(groups, kinds)
    if reason is not None:
        stand_down(
            logger, "MERLIN_KV_HOST_TIER_GIB (Hy4 restore points)", reason,
            "the general restore rules",
        )
        return None
    required = config.prefix_cacheable_group_ids
    expected = tuple(i for i, k in enumerate(kinds) if k != RING)
    if tuple(required) != expected:
        raise ValueError("Hy4 restore requires every latent, indexer and SWA group")
    if any(sizes[i] <= 0 for i in required):
        raise ValueError("Hy4 restore block sizes must be positive")
    alignment = lcm(*(sizes[i] for i in required))
    if any(alignment % g.block_size for g in rings):
        raise ValueError("Hy4 restore boundary must close every compression group")
    return alignment


def configure_chunk_grid(coordinator, scheduler_config, *, tier_active):
    """Use the fixed c1 cold-prefill grid for GPU and host prefix reuse.

    Matching shapes additionally requires the same scheduler budgets and batch
    composition. Adaptive/mixed batches are outside the bitwise c1 contract.
    Only with the host-RAM KV tier on (the hardware-tested path): with the
    tier off a Hy4 row keeps the stock tails, lookup and CHUNK handling.
    """
    if not tier_active or not coordinator._hy4_layout:
        return
    coordinator._hy4_complete_tails = True
    from vllm.merlin.kv_tier_lookup import closure_alignment

    chunk = scheduler_config.max_num_batched_tokens
    legal = closure_alignment(coordinator, coordinator.scheduler_block_size)
    if chunk <= 0 or chunk % legal:
        raise ValueError(
            f"Hy4 CHUNK={chunk} must be a positive multiple of restore "
            f"alignment {legal}; otherwise grid rounding can cost >= CHUNK."
        )
    coordinator.block_pool.prefill_chunk_size = chunk
