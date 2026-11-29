# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Complete-tail alignment for Hy4, including DFly2 target-KV aliases."""

from math import lcm

from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SparseCacheRole,
)


def sparse_output_rows(vllm_config, chunk):
    """Rows of the startup Hy4 sparse output/LSE reservation; 0 = none.

    The reservation is part of the hardware-tested tier path (without it a
    tier-on run ran out of memory). With the tier off the default rows keep
    allocating per call.
    """
    from vllm.merlin.kv_host_tier import is_active

    return int(chunk) if is_active(vllm_config) else 0


def restore_alignment(config, sizes):
    groups = config.kv_cache_groups
    specs = [group.kv_cache_spec for group in groups]
    rings = [s for s in specs if type(s) is CircularBufferSpec]
    indexers = [
        s for s in specs
        if type(s) is MLAAttentionSpec
        and s.cache_role == SparseCacheRole.INDEXER
    ]
    if not rings or not indexers:
        return None
    if len(sizes) != len(groups):
        raise ValueError("Hy4 restore sizes must cover every group")
    if any(g.host_resident or g.slots_per_block != 1 for g in groups):
        return None
    # ratio 4; K=0/3/5 gives 4/8/16 slots, and the supported K<=16
    # needs at most 32. These remain per-request scratch, not unit members.
    if any(s.block_size not in (4, 8, 16, 32) or s.dcp_sharded for s in rings):
        return None
    if any(s.tokens_per_state != 4 or s.head_size != 132 for s in indexers):
        return None
    allowed = (CircularBufferSpec, MLAAttentionSpec, SlidingWindowMLASpec)
    if any(type(s) not in allowed for s in specs):
        return None
    sliding = [s for s in specs if type(s) is SlidingWindowMLASpec]
    latent = [
        s for s in specs
        if type(s) is MLAAttentionSpec
        and s.cache_role != SparseCacheRole.INDEXER
    ]
    if not sliding or not latent:
        return None
    if any(s.state_content_bytes != 656 for s in [*sliding, *latent]):
        return None
    if any(s.sliding_window != 512 or s.dcp_sharded for s in sliding):
        return None
    required = config.prefix_cacheable_group_ids
    expected = tuple(i for i, s in enumerate(specs)
                     if type(s) is not CircularBufferSpec)
    if tuple(required) != expected:
        raise ValueError("Hy4 restore requires every latent, indexer and SWA group")
    if any(sizes[i] <= 0 for i in required):
        raise ValueError("Hy4 restore block sizes must be positive")
    alignment = lcm(*(sizes[i] for i in required))
    if any(alignment % s.block_size for s in rings):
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
