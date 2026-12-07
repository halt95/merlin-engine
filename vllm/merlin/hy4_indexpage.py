# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""HY4-INDEXPAGE step 2: the Hy4 Flash IndexPool group in its own device pool.

With ``MERLIN_HY4_INDEXPAGE=1`` the IndexPool KV group (8,448 B real page per
layer) leaves the shared 251,904 B row and gets its own backing at a 50,688 B
row (step 1: ``indexpool_cache.plan_indexpool_backing``). This module is the
rest of the lane, every piece keyed on ``KVCacheConfig.merlin_pool_of_group``
(``None`` = one pool, the stock path everywhere):

- planning: one ``(main, index)`` block pair per rank from its pin, split by
  the per-request demand of a ``max_model_len`` request, converged as the
  minimum of each count over ranks (``plan_kv_cache_configs``);
- capacity: the minimum over pools of usable rows / rows per request
  (``two_pool_concurrency``), logged with both pools;
- scheduler: one ``BlockPool`` per pool (``make_block_pools``), admission only
  when every pool fits (``admission_gate``), dead-end per pool
  (``kv_dead_end``), block ids handed to the worker tagged with their pool's
  offset (``tag_ids`` / ``tag_copies``), both pools' use printed at intervals
  and at shutdown (``PoolReport``);
- worker: one backing per pool (``allocate_split_kv_cache``), zeroing and
  copy-on-write routed by pool (``SplitKVBlockZeroer``,
  ``copy_split_kv_cache_blocks``): a main id never touches the index backing.

Block ids stay local to their pool in every group's block table (the kernels
index the group's own view). Only the flat lists that mix groups (zeroing,
block copies, ring tag clears) carry a pool offset: a global id
``offset[pool] + local`` with ``offset = (0, main_blocks)``.
"""

from __future__ import annotations

import time
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

logger = init_logger(__name__)

WORD = "MERLIN_HY4_INDEXPAGE"
MAIN, INDEX = 0, 1
# Seconds between two pool-use lines (the stranding read).
REPORT_INTERVAL_S = 60.0


def enabled() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(WORD))


def is_split(kv_cache_config: Any) -> bool:
    return getattr(kv_cache_config, "merlin_pool_of_group", None) is not None


# ---------------------------------------------------------------- refusals
def check_supported(vllm_config: VllmConfig, *, at_plan: bool = False) -> None:
    """Refuse every combination the two-pool lane does not route (item 7).

    Config time (``hy4flash_pp.verify_and_update_hy4flash_config``) and plan
    time (``plan_kv_cache_configs``) both call it; ``at_plan`` adds the checks
    that need resolved values."""
    from vllm.merlin import kv_host_tier

    problems = []
    if kv_host_tier.tier_gib() > 0:
        problems.append("the host-RAM KV tier (MERLIN_KV_HOST_TIER_GIB)")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        problems.append("a KV connector (kv_transfer_config)")
    if vllm_config.attention_config.hisparse_config is not None:
        problems.append("HiSparse")
    cache_config = vllm_config.cache_config
    if cache_config.num_gpu_blocks_override is not None:
        problems.append("a scalar --num-gpu-blocks-override (two pools need two counts)")
    # Unresolved at config time unless the user set it; resolved at plan time.
    if at_plan or getattr(cache_config, "kv_cache_layout", None) is not None:
        from vllm.v1.kv_cache_interface import KVCacheLayout

        resolved = cache_config.get_resolved_kv_cache_layout()
        if resolved != KVCacheLayout.BLHNC:
            problems.append(f"the {resolved.name} KV cache layout (BLHNC only)")
    if at_plan and vllm_config.model_config.original_max_model_len == -1:
        problems.append("an auto-fit max_model_len (-1)")
    if not at_plan and not vllm_config.use_v2_model_runner:
        problems.append("Model Runner V1 (the split pools are wired in V2 only)")
    if problems:
        raise ValueError(
            f"{WORD}=1 (two KV pools) cannot be combined with "
            + "; ".join(problems)
            + f". Unset {WORD} or remove them."
        )


# ---------------------------------------------------------------- planning
def classify_groups(groups: Sequence[KVCacheGroupSpec]) -> tuple[int, ...]:
    """The pool of each group: INDEX for the IndexPool-only group, else MAIN.

    The same rule as ``plan_indexpool_backing``; a mixed group (indexer and
    other layers) or a second index group is refused there."""
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        MLAAttentionSpec,
        SparseCacheRole,
        iter_layer_specs,
    )

    pools = []
    for group in groups:
        specs = tuple(iter_layer_specs(group.kv_cache_spec))
        index = bool(specs) and all(
            isinstance(spec, MLAAttentionSpec)
            and spec.cache_role == SparseCacheRole.INDEXER
            for spec in specs
        )
        if index and any(isinstance(s, CircularBufferSpec) for s in specs):
            raise ValueError("the IndexPool pool cannot hold a ring group")
        pools.append(INDEX if index else MAIN)
    if pools.count(INDEX) != 1 or MAIN not in pools:
        raise ValueError(
            f"{WORD}=1 needs exactly one IndexPool-only group and a main pool, "
            f"got pools {pools}"
        )
    return tuple(pools)


def pool_demand_blocks(
    vllm_config: VllmConfig,
    groups: Sequence[KVCacheGroupSpec],
    pool_of_group: Sequence[int],
) -> tuple[int, int]:
    """Rows of each pool one ``max_model_len`` request takes: the same per-group
    count as ``get_max_concurrency_for_kv_cache_config`` (cdiv of the group's
    max memory by its page), summed by pool."""
    demand = [0, 0]
    for group, pool in zip(groups, pool_of_group):
        if group.host_resident or group.slots_per_block != 1:
            raise ValueError(f"{WORD}=1 needs ordinary device groups")
        demand[pool] += cdiv(
            group.kv_cache_spec.max_memory_usage_bytes(vllm_config),
            group.kv_cache_spec.page_size_bytes,
        )
    return demand[MAIN], demand[INDEX]


def split_budget(
    budget: int, widths: tuple[int, int], demand: tuple[int, int]
) -> tuple[int, int]:
    """Block counts ``(main, index)`` for one rank, null rows included.

    The usable rows of each pool ``n - 1`` are split in the demand ratio of a
    ``max_model_len`` request (the largest equal concurrency both pools can
    give), then whole rows go one at a time to the pool whose usable rows per
    request are lowest while one still fits: the leftover never buys a row the
    binding pool cannot use. 1.6e9 B, rows (251,904, 50,688), demand
    (2,220, 512) -> (6,069, 1,401), 1,599,819,264 B (the measured block arithmetic)."""
    wm, wi = widths
    dm, di = demand
    if min(wm, wi, dm, di) <= 0:
        raise ValueError(f"bad split inputs widths={widths} demand={demand}")
    usable = budget - wm - wi
    if usable <= 0:
        raise ValueError(f"{budget} B cannot hold the two null rows")
    denom = dm * wm + di * wi
    counts = [usable * dm // denom + 1, usable * di // denom + 1]
    w = (wm, wi)

    def spent() -> int:
        return counts[0] * wm + counts[1] * wi

    assert spent() <= budget
    while True:
        # The binding pool, compared without floats: (n0-1)/d0 <= (n1-1)/d1.
        binding = MAIN if (counts[0] - 1) * di <= (counts[1] - 1) * dm else INDEX
        if spent() + w[binding] > budget:
            break
        counts[binding] += 1
    return counts[0], counts[1]


def plan_kv_cache_configs(
    builder: Any,
    vllm_config: VllmConfig,
    projected_groups_per_worker: Sequence[list[KVCacheGroupSpec]],
    available_memory: Sequence[int],
) -> list[KVCacheConfig] | None:
    """The two-pool worker configs, or None (the word off: the stock plan).

    Called from ``kv_cache_planning.get_kv_cache_configs`` before the stock
    auto-fit, memory check and per-rank loop; it does its own check (each pool
    holds one ``max_model_len`` request) and the stock tail (TP replicas,
    zeroing)."""
    if not enabled():
        return None
    check_supported(vllm_config, at_plan=True)
    from vllm.models.hy_v4_flash.nvidia.indexpool_cache import plan_indexpool_backing
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        kv_cache_groups_tp_replicas,
    )

    del builder  # placement is plan_indexpool_backing's (module-level builder)
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    ranks = []
    for groups, budget in zip(projected_groups_per_worker, available_memory):
        if not groups:
            raise ValueError(f"{WORD}=1 needs KV on every rank")
        pool_of_group = classify_groups(groups)
        widths = tuple(
            _get_kv_cache_bytes_per_block(
                [g for g, p in zip(groups, pool_of_group) if p == pool], layout
            )
            for pool in (MAIN, INDEX)
        )
        demand = pool_demand_blocks(vllm_config, groups, pool_of_group)
        counts = split_budget(budget, widths, demand)  # type: ignore[arg-type]
        ranks.append((groups, pool_of_group, budget, widths, demand, counts))
    if len({r[1] for r in ranks}) != 1:
        raise ValueError(f"{WORD}=1 needs the same groups on every rank")
    main = min(r[5][MAIN] for r in ranks)
    index = min(r[5][INDEX] for r in ranks)
    max_model_len = vllm_config.model_config.max_model_len
    for _, _, budget, widths, demand, _ in ranks:
        for name, n, d in (("main", main, demand[MAIN]), ("index", index, demand[INDEX])):
            if n - 1 < d:
                raise ValueError(
                    f"{WORD}=1: the {name} KV pool has {n - 1} usable rows but "
                    f"one {max_model_len}-token request needs {d} "
                    f"(pin {budget} B, rows {widths} B). Raise the KV bytes or "
                    "lower max_model_len."
                )
    configs: list[KVCacheConfig] = []
    for groups, pool_of_group, budget, _, _, _ in ranks:
        planned = plan_indexpool_backing(vllm_config, list(groups), main, index, budget)
        assert planned is not None
        configs.append(merge_pool_configs(groups, pool_of_group, *planned))
    tp = vllm_config.parallel_config.tensor_parallel_size
    dcp = vllm_config.parallel_config.decode_context_parallel_size
    for cfg in configs:
        cfg.kv_tp_replicas = kv_cache_groups_tp_replicas(cfg.kv_cache_groups, tp, dcp)
    needs_zeroing = any(cfg.needs_kv_cache_zeroing for cfg in configs)
    for cfg in configs:
        cfg.needs_kv_cache_zeroing = needs_zeroing
    _, _, budget, widths, demand, _ = ranks[0]
    logger.info(
        "%s=1: two KV pools per rank: main %d x %d B + index %d x %d B = %d B "
        "(pin %d B); rows per %d-token request main %d, index %d",
        WORD, main, widths[MAIN], index, widths[INDEX],
        main * widths[MAIN] + index * widths[INDEX], budget,
        max_model_len, demand[MAIN], demand[INDEX],
    )
    return configs


def merge_pool_configs(
    groups: Sequence[KVCacheGroupSpec],
    pool_of_group: tuple[int, ...],
    main_cfg: KVCacheConfig,
    index_cfg: KVCacheConfig,
) -> KVCacheConfig:
    """One worker config over both backings, the groups in their global order."""
    from vllm.v1.kv_cache_interface import KVCacheConfig

    tensors = list(main_cfg.kv_cache_tensors) + list(index_cfg.kv_cache_tensors)
    return KVCacheConfig(
        num_blocks=main_cfg.num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=list(groups),
        prefix_cache_retention_interval=main_cfg.prefix_cache_retention_interval,
        merlin_pool_of_group=tuple(pool_of_group),
        merlin_pool_num_blocks=(main_cfg.num_blocks, index_cfg.num_blocks),
    )


# ---------------------------------------------------------------- capacity
def pool_capacity(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> dict:
    groups = kv_cache_config.kv_cache_groups
    pool_of_group = kv_cache_config.merlin_pool_of_group
    counts = kv_cache_config.merlin_pool_num_blocks
    assert pool_of_group is not None and counts is not None
    demand = pool_demand_blocks(vllm_config, groups, pool_of_group)
    limits = tuple((n - 1) / d for n, d in zip(counts, demand))
    return {"counts": tuple(counts), "demand": demand, "limits": limits}


def two_pool_concurrency(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> float:
    """Max concurrency of ``max_model_len`` requests: the smaller pool limit,
    each pool's null row excluded (716,526 at 1.6e9 B, measured arithmetic)."""
    cap = pool_capacity(vllm_config, kv_cache_config)
    max_model_len = vllm_config.model_config.max_model_len
    logger.info_once(
        "%s=1 KV pools: main %d rows (%d per %d-token request, %.4fx), "
        "index %d rows (%d per request, %.4fx); capacity %s tokens (the "
        "smaller pool; null rows excluded)",
        WORD, cap["counts"][MAIN], cap["demand"][MAIN], max_model_len,
        cap["limits"][MAIN], cap["counts"][INDEX], cap["demand"][INDEX],
        cap["limits"][INDEX], f"{int(min(cap['limits']) * max_model_len):,}",
    )
    return min(cap["limits"])


# ---------------------------------------------------------------- scheduler
def make_block_pools(
    main_pool: BlockPool,
    kv_cache_config: KVCacheConfig,
    *,
    enable_caching: bool,
    hash_block_size: int,
    enable_kv_cache_events: bool,
    metrics_collector: Any,
    num_hash_lookahead_tokens: int,
) -> tuple[BlockPool, ...]:
    """The coordinator's pools: ``(main_pool,)`` with one pool, else the main
    pool plus one ``BlockPool`` per further pool, each with its own null block,
    free queue, hash map and (block-id keyed) metrics collector."""
    counts = kv_cache_config.merlin_pool_num_blocks
    if kv_cache_config.merlin_pool_of_group is None or counts is None:
        return (main_pool,)
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector

    assert counts[MAIN] == kv_cache_config.num_blocks == main_pool.num_gpu_blocks
    pools = [main_pool]
    for n in counts[1:]:
        pools.append(
            BlockPool(
                num_gpu_blocks=n,
                enable_caching=enable_caching,
                hash_block_size=hash_block_size,
                enable_kv_cache_events=enable_kv_cache_events,
                metrics_collector=(
                    KVCacheMetricsCollector(metrics_collector.sample_rate)
                    if metrics_collector is not None
                    else None
                ),
                num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            )
        )
    return tuple(pools)


def pool_offsets(kv_cache_config: Any) -> tuple[int, ...]:
    counts = kv_cache_config.merlin_pool_num_blocks
    offsets = [0]
    for n in counts[:-1]:
        offsets.append(offsets[-1] + n)
    return tuple(offsets)


def tag_ids(coordinator: KVCacheCoordinator, take: str) -> list[int]:
    """``take`` (a manager method returning block ids) over every manager, each
    id offset by its pool's start: one flat list the worker splits back."""
    cfg = coordinator.kv_cache_config
    offsets = pool_offsets(cfg)
    pool_of_group = cfg.merlin_pool_of_group
    ids: list[int] = []
    for manager in coordinator.single_type_managers:
        offset = offsets[pool_of_group[manager.kv_cache_group_id]]
        ids.extend(offset + block_id for block_id in getattr(manager, take)())
    return ids


def tag_ring_ids(coordinator: KVCacheCoordinator, request_id: str) -> list[int]:
    cfg = coordinator.kv_cache_config
    offsets = pool_offsets(cfg)
    ids: list[int] = []
    for manager in coordinator.single_type_managers:
        offset = offsets[cfg.merlin_pool_of_group[manager.kv_cache_group_id]]
        ids.extend(offset + i for i in manager.get_ring_block_ids(request_id))
    return ids


def take_tagged_copies(coordinator: KVCacheCoordinator) -> tuple[list, list]:
    """``KVCacheManager.take_kv_cache_block_copies`` with pool-tagged ids."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    cfg = coordinator.kv_cache_config
    offsets = pool_offsets(cfg)
    copies = []
    retained = []
    for manager in coordinator.single_type_managers:
        offset = offsets[cfg.merlin_pool_of_group[manager.kv_cache_group_id]]
        for source, cow in manager.take_pending_cow_copies():
            assert source.pool is cow.pool is manager.block_pool
            copies.append(
                KVCacheBlockCopy(offset + source.block_id, offset + cow.block_id)
            )
            retained.extend((source, cow))
    return copies, retained


def split_ids(
    ids: Iterable[int], kv_cache_config: Any
) -> dict[int, list[int]]:
    """Global (tagged) ids -> {pool: local ids}; an id outside every pool
    raises (never wraps into another pool)."""
    counts = kv_cache_config.merlin_pool_num_blocks
    offsets = pool_offsets(kv_cache_config)
    out: dict[int, list[int]] = defaultdict(list)
    for block_id in ids:
        block_id = int(block_id)
        pool = bisect_right(offsets, block_id) - 1
        local = block_id - offsets[pool] if pool >= 0 else -1
        if pool < 0 or local >= counts[pool]:
            raise ValueError(f"block id {block_id} is outside every KV pool {counts}")
        out[pool].append(local)
    return out


def admission_gate(
    manager: Any,
    request: Any,
    shortfall: int,
    *,
    new_computed_blocks: Any,
    num_encoder_tokens: int,
    num_local_computed_tokens: int,
    num_external_computed_tokens: int,
    total_computed_tokens: int,
    num_tokens_need_slot: int,
    num_tokens_main_model: int,
    num_lookahead_tokens: int,
    full_sequence_must_fit: bool,
    full_sequence_lookahead_tokens: int | None,
    prefill_end: int,
    has_scheduled_reqs: bool,
) -> int:
    """``KVCacheManager.allocate_slots``' gates for every pool but the main one
    (whose gates ran stock, over the main pool's groups only): the full
    sequence (when asked) and this chunk, each against the pool's free blocks
    less its watermark. Returns the combined shortfall (0 = every pool fits)
    and records each pool's in ``manager.merlin_pool_shortfalls``; nothing is
    allocated before every pool has passed."""
    from vllm.v1.request import RequestStatus

    coordinator = manager.coordinator
    pools = coordinator.merlin_block_pools
    shortfalls = [max(shortfall, 0)] + [0] * (len(pools) - 1)
    max_model_len = manager.max_model_len
    # The stock rule: waiting / preempted admissions keep a watermark free
    # when something is already scheduled.
    watermark_applies = has_scheduled_reqs and request.status in (
        RequestStatus.WAITING,
        RequestStatus.PREEMPTED,
    )
    for pool_id in range(1, len(pools)):
        pool = pools[pool_id]
        free = pool.get_num_free_blocks()
        watermark = (
            int(manager.merlin_watermark * pool.num_gpu_blocks)
            if watermark_applies
            else 0
        )
        if full_sequence_must_fit:
            full_num_tokens = min(request.num_tokens, max_model_len)
            lookahead = (
                num_lookahead_tokens
                if full_sequence_lookahead_tokens is None
                else full_sequence_lookahead_tokens
            )
            full_need = coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(full_num_tokens + lookahead, max_model_len),
                new_computed_blocks=new_computed_blocks,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
                prefill_end=prefill_end,
                pool=pool_id,
            )
            shortfalls[pool_id] = max(0, full_need + watermark - free)
        chunk_need = coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
            prefill_end=prefill_end,
            pool=pool_id,
        )
        shortfalls[pool_id] = max(shortfalls[pool_id], chunk_need + watermark - free)
    manager.merlin_pool_shortfalls = tuple(shortfalls)
    return max(shortfalls)


def kv_dead_end(scheduler: Any, request: Any, reserved_blocks: int = 0) -> bool:
    """``Scheduler._kv_dead_end`` with split pools: the stock test per pool (a
    shortfall larger than every block of that pool that is neither free nor
    the request's own can never be covered), and the stock marking (finish
    with an error, not resumable) when any pool is a dead end."""
    detail = kv_dead_end_pools(scheduler, request, reserved_blocks)
    if detail is None:
        return False
    if request.request_id not in scheduler.kv_dead_end_reqs:
        request.stop_reason = (
            f"KV cache capacity exceeded: the request {detail}. "
            "Reduce the request length."
        )
        logger.error(
            "Request %s can never be scheduled: it %s. Finishing it with an "
            "error instead of waiting forever. Raise --kv-cache-memory-bytes, "
            "or lower max_model_len or the request's length.",
            request.request_id,
            detail,
        )
    request.resumable = False
    scheduler.kv_dead_end_reqs.add(request.request_id)
    return True


def kv_dead_end_pools(scheduler: Any, request: Any, reserved_blocks: int) -> str | None:
    """Per pool, the stock ``Scheduler._kv_dead_end`` test. Returns the detail
    of the first pool that is a dead end, else None."""
    manager = scheduler.kv_cache_manager
    coordinator = manager.coordinator
    shortfalls = getattr(manager, "merlin_pool_shortfalls", None)
    if shortfalls is None:
        # The main pool's full-sequence gate refused before any other pool
        # was measured: the shortfall is the main pool's.
        shortfalls = (manager.last_alloc_shortfall,) + (0,) * (
            len(coordinator.merlin_block_pools) - 1
        )
    names = ("main", "index")
    for pool_id, pool in enumerate(coordinator.merlin_block_pools):
        shortfall = shortfalls[pool_id] - (reserved_blocks if pool_id == MAIN else 0)
        if shortfall <= 0:
            continue
        usable = pool.num_gpu_blocks - 1
        own: set[int] = set()
        for group in coordinator.get_blocks(request.request_id):
            own.update(id(b) for b in group if not b.is_null and b.pool is pool)
        own.update(
            id(b)
            for b in manager.pinned_hit_blocks(request.request_id)
            if b.pool is pool
        )
        free = pool.get_num_free_blocks()
        held_by_others = usable - free - len(own)
        if shortfall > held_by_others:
            return (
                f"needs {len(own) + free + shortfall} {names[pool_id]}-pool KV "
                f"cache blocks at once ({len(own)} held + {free + shortfall} new) "
                f"but at most {usable - held_by_others} of the {usable} usable "
                "blocks can ever be free for it"
            )
    return None


class PoolReport:
    """Both pools' used / free blocks: a line every ``REPORT_INTERVAL_S``
    (scheduler steps drive it) and one at shutdown with the peaks and the
    stranding counts (steps where one pool was >= 95 % used while the other
    was <= 50 % used). The capacity figure is a ``max_model_len``-profile
    figure; this is the mixed-traffic read."""

    def __init__(self, coordinator: KVCacheCoordinator, interval_s: float = REPORT_INTERVAL_S):
        self.pools = coordinator.merlin_block_pools
        self.interval_s = interval_s
        self.last = time.monotonic()
        self.steps = 0
        self.peak = [0] * len(self.pools)
        self.stranded = [0] * len(self.pools)  # pool i full, another pool idle
        self.closed = False

    def used(self) -> list[int]:
        return [p.num_gpu_blocks - 1 - p.get_num_free_blocks() for p in self.pools]

    def snapshot(self) -> dict:
        used = self.used()
        usable = [p.num_gpu_blocks - 1 for p in self.pools]
        return {
            "used": used,
            "free": [p.get_num_free_blocks() for p in self.pools],
            "usable": usable,
            "peak": list(self.peak),
            "stranded_steps": list(self.stranded),
            "steps": self.steps,
        }

    def tick(self) -> None:
        self.steps += 1
        used = self.used()
        frac = []
        for i, (u, p) in enumerate(zip(used, self.pools)):
            self.peak[i] = max(self.peak[i], u)
            frac.append(u / max(p.num_gpu_blocks - 1, 1))
        for i, f in enumerate(frac):
            if f >= 0.95 and any(g <= 0.5 for j, g in enumerate(frac) if j != i):
                self.stranded[i] += 1
        now = time.monotonic()
        if now - self.last >= self.interval_s:
            self.last = now
            self.log("interval")

    def log(self, when: str) -> None:
        s = self.snapshot()
        logger.info(
            "%s=1 KV pools (%s): main used %d free %d of %d (peak %d), index "
            "used %d free %d of %d (peak %d); steps %d, stranded steps main-full "
            "%d index-full %d",
            WORD, when, s["used"][MAIN], s["free"][MAIN], s["usable"][MAIN],
            s["peak"][MAIN], s["used"][INDEX], s["free"][INDEX],
            s["usable"][INDEX], s["peak"][INDEX], s["steps"],
            s["stranded_steps"][MAIN], s["stranded_steps"][INDEX],
        )

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.log("shutdown")


# ---------------------------------------------------------------- worker
def tensor_pool(kv_cache_config: Any, tensor: Any) -> int:
    """The device pool a ``KVCacheTensor`` lives in: its layers' group's pool
    (``plan_indexpool_backing`` places each pool on its own, so a tensor never
    spans two). MAIN with one pool."""
    pool_of_group = getattr(kv_cache_config, "merlin_pool_of_group", None)
    if pool_of_group is None:
        return MAIN
    layers = set(tensor.layers)
    pools = {
        pool_of_group[gid]
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
        if not layers.isdisjoint(group.layer_names)
    }
    if len(pools) != 1:
        raise ValueError(
            f"KV tensor {tensor.layers[:2]} is in no cache group or spans pools {pools}"
        )
    return pools.pop()


def group_block_counts(kv_cache_config: Any) -> int | tuple[int, ...]:
    """Blocks addressable by each group's table: ``num_blocks`` (one int) with
    one pool, else one count per group (its pool's). For the dummy block tables
    of profiling and DCP graph capture, which must stay inside each view."""
    pool_of_group = getattr(kv_cache_config, "merlin_pool_of_group", None)
    if pool_of_group is None:
        return kv_cache_config.num_blocks
    counts = kv_cache_config.merlin_pool_num_blocks
    return tuple(counts[pool] for pool in pool_of_group)


def split_warmup_allocator(kv_cache_config: Any, alloc: Any) -> Any:
    """The warmups' ``_alloc_blocks`` (``vllm/v1/worker/gpu/warmup.py``) with
    split pools. Every call site there asks for one count per group, groups in
    order, so call ``k`` is group ``k % G``; its ids come from that group's
    pool, wrapping inside ``[1, n)`` (warmup only needs valid, non-null ids;
    the stock allocator's ids run past the smaller pool). ``alloc`` itself is
    returned with one pool."""
    pool_of_group = getattr(kv_cache_config, "merlin_pool_of_group", None)
    if pool_of_group is None:
        return alloc
    counts = kv_cache_config.merlin_pool_num_blocks
    next_id = [0] * len(counts)
    calls = [0]

    def alloc_split(num_blocks: int) -> list[int]:
        pool = pool_of_group[calls[0] % len(pool_of_group)]
        calls[0] += 1
        usable = counts[pool] - 1
        ids = [1 + (next_id[pool] + k) % usable for k in range(num_blocks)]
        next_id[pool] += num_blocks
        return ids

    return alloc_split


def pool_sub_config(kv_cache_config: KVCacheConfig, pool: int) -> KVCacheConfig:
    """One pool's backing as a one-pool config: that pool's tensors and count,
    every group kept (allocation looks groups up by global id)."""
    counts = kv_cache_config.merlin_pool_num_blocks
    assert counts is not None
    return replace(
        kv_cache_config,
        num_blocks=counts[pool],
        kv_cache_tensors=[
            t
            for t in kv_cache_config.kv_cache_tensors
            if tensor_pool(kv_cache_config, t) == pool
        ],
        merlin_pool_of_group=None,
        merlin_pool_num_blocks=None,
    )


def allocate_split_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: Any,
    layout: Any,
    kernel_block_sizes: list[int] | None = None,
) -> dict:
    """``allocate_kv_cache`` once per pool: one backing each, the same views."""
    from vllm.v1.worker.utils import allocate_kv_cache

    counts = kv_cache_config.merlin_pool_num_blocks
    assert counts is not None
    kv_caches: dict = {}
    for pool in range(len(counts)):
        kv_caches.update(
            allocate_kv_cache(
                pool_sub_config(kv_cache_config, pool),
                device,
                layout,
                kernel_block_sizes,
            )
        )
    return kv_caches


class SplitKVBlockZeroer:
    """One ``KVBlockZeroer`` per pool, each built from that pool's groups only
    (so its segments are that backing's) with that pool's block count as its
    bounds guard; ``zero_block_ids`` splits the tagged ids by pool."""

    def __init__(
        self,
        device: Any,
        attn_groups_iter: Iterable[Any],
        kernel_block_sizes: list[int],
        static_forward_context: dict[str, Any],
        kv_cache_config: KVCacheConfig,
        runner_only_attn_layers: set[str] | None = None,
        skip_kv_cache_group_ids: Iterable[int] = (),
    ) -> None:
        from vllm.v1.worker.utils import KVBlockZeroer

        self.kv_cache_config = kv_cache_config
        counts = kv_cache_config.merlin_pool_num_blocks
        pool_of_group = kv_cache_config.merlin_pool_of_group
        assert counts is not None and pool_of_group is not None
        groups = list(attn_groups_iter)
        skip = tuple(skip_kv_cache_group_ids)
        self.zeroers = tuple(
            KVBlockZeroer(
                device,
                attn_groups_iter=(
                    g
                    for g in groups
                    if g.kv_cache_group_id < len(pool_of_group)
                    and pool_of_group[g.kv_cache_group_id] == pool
                ),
                kernel_block_sizes=kernel_block_sizes,
                static_forward_context=static_forward_context,
                num_blocks=counts[pool],
                runner_only_attn_layers=runner_only_attn_layers,
                skip_kv_cache_group_ids=skip,
            )
            for pool in range(len(counts))
        )

    def zero_block_ids(self, block_ids: list[int]) -> None:
        for pool, local in split_ids(block_ids, self.kv_cache_config).items():
            self.zeroers[pool].zero_block_ids(local)

    def warmup(self, num_kv_blocks: int) -> None:
        del num_kv_blocks
        counts = self.kv_cache_config.merlin_pool_num_blocks
        for zeroer, n in zip(self.zeroers, counts):
            zeroer.warmup(n)


def caches_by_pool(
    kv_caches: Iterable[Any], kv_cache_config: KVCacheConfig
) -> dict[int, list]:
    """The runner's flat cache list split by backing. A backing is recognised
    by its exact storage size (each pool's ``KVCacheTensor.size``); equal sizes
    are ambiguous and refused rather than guessed."""
    sizes: dict[int, int] = {}
    for tensor in kv_cache_config.kv_cache_tensors:
        pool = tensor_pool(kv_cache_config, tensor)
        if sizes.setdefault(tensor.size, pool) != pool:
            raise ValueError("two KV pools of the same byte size cannot be told apart")
    out: dict[int, list] = defaultdict(list)
    for cache in kv_caches:
        nbytes = cache.untyped_storage().nbytes()
        if nbytes not in sizes:
            raise ValueError(f"a KV cache of {nbytes} B matches no pool backing")
        out[sizes[nbytes]].append(cache)
    return out


def copy_split_kv_cache_blocks(
    kv_caches: Iterable[Any],
    kv_cache_config: KVCacheConfig,
    kv_cache_block_copies: Sequence[Any],
) -> None:
    """``copy_kv_cache_blocks_inplace`` per pool: a pair is split back to its
    pool's local ids and copied inside that backing only; a pair whose ends
    lie in different pools is refused."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import copy_kv_cache_blocks_inplace

    counts = kv_cache_config.merlin_pool_num_blocks
    by_pool: dict[int, list] = defaultdict(list)
    for src, dst in kv_cache_block_copies:
        (src_pool, (local_src,)), = split_ids([src], kv_cache_config).items()
        (dst_pool, (local_dst,)), = split_ids([dst], kv_cache_config).items()
        if src_pool != dst_pool:
            raise ValueError(f"block copy {src}->{dst} crosses KV pools")
        by_pool[src_pool].append(KVCacheBlockCopy(local_src, local_dst))
    caches = caches_by_pool(kv_caches, kv_cache_config)
    for pool, pairs in by_pool.items():
        copy_kv_cache_blocks_inplace(caches[pool], counts[pool], pairs)
