# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
from abc import ABC, abstractmethod
from collections.abc import Sequence

from vllm.merlin.kv_prompt_tail import (
    prompt_tail_boundaries,
    scheduler_prompt_tail,
)
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    partial_hash_hits_enabled,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)
from vllm.v1.request import Request


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None:
        return

    # Retention sparsifies sliding-window and Mamba (linear-attention)
    # checkpoints; full-attention and chunked-local groups cache densely and
    # ignore it (their hit granularity must stay fine).
    if not any(
        issubclass(g.manager_cls, (SlidingWindowManager, MambaManager))
        for g in kv_cache_config.kv_cache_groups
    ):
        if retention_interval == 0:
            return
        raise ValueError(
            "prefix_cache_retention_interval is set but this model has "
            "no sliding-window or Mamba KV cache group, so retention has no "
            "effect. Set it to 0 (it only applies to sliding-window and Mamba "
            "attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


def replay_boundaries(
    num_prompt_tokens: int,
    num_hash_lookahead_tokens: int,
    *,
    # Optional chunk-grid tails (Hy4 host tier)
    prefill_chunk_size: int = 0,
) -> tuple[int, ...]:
    """Prompt positions that sparse retention keeps reachable.

    - Resend of the same prompt: `get_reusable_prefix_length`, which leaves
      the last token for logits and the lookahead tokens for the hash.
    - Request extending the prompt (e.g. the next turn): the full prompt. With
      Mamba and L >= 2 this adds nothing: the state is freed before its
      lookahead hash exists.

    `reachable_block_mask` floors both to the hit alignment, so they keep
    different tails only when a boundary falls in the prompt's last
    `max(1, num_hash_lookahead_tokens)` tokens.
    """
    resend = get_reusable_prefix_length(
        num_prompt_tokens, num_hash_lookahead_tokens=num_hash_lookahead_tokens
    )
    # With the Hy4 tier on, both tails sit on the
    # chunk grid (restore units are recorded at exactly these boundaries).
    if prefill_chunk_size:
        grid = prefill_chunk_size
        return tuple(sorted({resend // grid * grid, num_prompt_tokens // grid * grid}))
    return resend, num_prompt_tokens


class KVCacheCoordinator(ABC):
    """Coordinate the KV cache of different KV cache groups."""

    enable_partial_hash_hits = False

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        keep_eagle_tail_unit: bool = False,
    ):
        self.kv_cache_config = kv_cache_config
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size

        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        # One BlockPool per device pool (each its
        # own null block, free queue and hash map); (block_pool,) with one.
        from vllm.merlin.hy4_indexpage import make_block_pools

        self.merlin_pool_of_group = kv_cache_config.merlin_pool_of_group
        self.merlin_block_pools = make_block_pools(
            self.block_pool,
            kv_cache_config,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )

        # 0.35 has no EAGLE
        # last-block drop (vllm#66234: lookahead hashes instead), and DFlash
        # has no hash lookahead, so its lookups already keep the trailing unit.
        # Kept as a recorded flag so the scheduler/manager plumbing stays.
        self.keep_eagle_tail_unit = keep_eagle_tail_unit

        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                # The group's own pool.
                block_pool=self.block_pool
                if self.merlin_pool_of_group is None
                else self.merlin_block_pools[self.merlin_pool_of_group[i]],
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
                needs_kv_cache_zeroing=self.kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=kv_cache_config.prefix_cache_retention_interval,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        # A slot-packed ring group shares each
        # pool block between several requests (kv_cache_planning._choose_ring_slots).
        for kv_cache_group, manager in zip(
            self.kv_cache_config.kv_cache_groups, self.single_type_managers
        ):
            if kv_cache_group.slots_per_block > 1:
                assert type(manager) is CircularBufferManager, (
                    f"slot packing is only defined for the QSA ring, got "
                    f"{type(manager).__name__}"
                )
                manager.enable_slot_packing(kv_cache_group.slots_per_block)
        self.group_block_sizes = tuple(
            manager.block_size for manager in self.single_type_managers
        )
        # Only tier setup enables aligned replay tails.
        self._hy4_complete_tails = False

        # A positive retention interval must be a multiple of the base hit granularity
        # (``scheduler_block_size``) to land on real cache-hit boundaries.
        # 0 = keep only the latest replay boundary; None = dense;
        self.retention_interval = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )
        # Default-off kept end points.
        self._prompt_tail = scheduler_prompt_tail(
            kv_cache_config.kv_cache_groups, self.scheduler_block_size
        )
        # Default-off Inkling allocation fast paths.
        from vllm.merlin.kv_alloc_fast import AllocFastState

        self._alloc_fast = AllocFastState(self)


    def find_longest_union_hit(
        self, block_hashes, max_cache_hit_length, host_pool, *, version, epoch,
        num_request_tokens=None,
    ):
        """Return typed absolute slots for the allocator's promotion plan."""
        from vllm.merlin.kv_tier_lookup import find_longest_union_hit

        return find_longest_union_hit(
            self, block_hashes, max_cache_hit_length, host_pool,
            version=version, epoch=epoch, num_request_tokens=num_request_tokens,
        )

    # Check restore geometry only when requested.
    @property
    def _hy4_layout(self) -> bool:
        from vllm.merlin.hy4_kv_tier import restore_alignment

        return restore_alignment(self.kv_cache_config, self.group_block_sizes) is not None

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        pool: int = 0,  # the device pool counted
    ) -> int:
        """Get the number of device blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_local_computed_tokens: The number of local prefix-cache computed
                tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.
            prefill_end: The token index the request's prefill ends at, the
                same value the scheduler splits chunks against. Under sparse
                retention Mamba reserves a prefill checkpoint only on the chunk
                reaching it; under dense retention every chunk publishes a
                state, so it is ignored (0).

        Returns:
            The number of blocks to allocate.

        """
        # Class-level running-request prediction.
        if self._alloc_fast.running_family_alloc:
            fast = self._alloc_fast.try_predict_running(
                request_id,
                num_tokens,
                new_computed_blocks,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap,
                prefill_end,
                pool,
            )
            if fast is not None:
                return fast
        num_blocks_to_allocate = 0
        if self.retention_interval != 0:
            prefill_end = 0
        for i, manager in enumerate(self.single_type_managers):
            # Split pools: only ``pool``'s groups.
            split = getattr(self, "merlin_pool_of_group", None)
            if split is not None and split[i] != pool:
                continue
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
            else:
                if apply_admission_cap:
                    reservation = manager.get_num_blocks_to_reserve(
                        request_id, num_tokens
                    )
                    if reservation is not None:
                        num_blocks_to_allocate += reservation
                        continue
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                    prefill_end=prefill_end,
                )
                if apply_admission_cap:
                    num_blocks_to_allocate += (
                        manager.get_num_retained_checkpoint_blocks_to_reserve(
                            request_id,
                            num_tokens_main_model,
                            new_computed_blocks[i],
                            num_local_computed_tokens,
                        )
                    )
        return num_blocks_to_allocate

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        # (group, table index) of a mixed
        # two-tier hit whose entry is a null placeholder: each gets a private
        # destination block for its host restore.
        restore_slots: Sequence[tuple[int, int]] = (),
    ) -> None:
        """Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
            num_tokens_main_model: The target-token end of this step.
            skip_zeroing_group_ids: Groups whose external-token blocks are
                written by an async load and must not be zeroed.

        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return
        # Fresh admission clears any stale fast state.
        self._alloc_fast.on_request_admitting(request_id)

        # Two-phase allocation (issue #33775): first touch every group's local
        # cache-hit blocks, then allocate external blocks for every group. This
        # ensures an earlier group's external `get_new_blocks` cannot evict a
        # later group's not-yet-touched cache-hit blocks.
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        # Second phase, after every group's
        # GPU hits are touched (same rule as the external blocks below).
        if restore_slots:
            from vllm.merlin.kv_tier_lookup import place_restore_destinations

            place_restore_destinations(
                self, request_id, restore_slots, num_local_computed_tokens,
                skip_zeroing_group_ids,
            )
        if num_external_computed_tokens > 0:
            for i, manager in enumerate(self.single_type_managers):
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                    record_for_zeroing=i not in skip_zeroing_group_ids,
                    num_tokens_main_model=num_tokens_main_model,
                )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        """Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.

        Returns:
            The new allocated blocks.

        """
        # Class-level running-request allocation.
        if self._alloc_fast.running_family_alloc:
            fast = self._alloc_fast.try_allocate_running(
                request_id, num_tokens, num_tokens_main_model
            )
            if fast is not None:
                return fast
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
            )
            for manager in self.single_type_managers
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Return the prefix eligible for hashing."""
        return num_computed_tokens

    # The pages of an Inkling convolution
    # group must be backed before the step that fills them (allocate_slots).
    def prompt_tail_boundaries(self, num_prompt_tokens: int) -> tuple[int, ...]:
        return prompt_tail_boundaries(num_prompt_tokens, *self._prompt_tail)

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).

        """
        boundaries = replay_boundaries(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,

            prefill_chunk_size=(
                self.block_pool.prefill_chunk_size if self._hy4_complete_tails else 0
            ),
        )
        num_cacheable_tokens = self.get_num_cacheable_tokens(num_computed_tokens)
        # Decode grid tails (switch on).
        if self.block_pool.tier is not None:
            from vllm.merlin import kv_host_tier_answer

            boundaries += kv_host_tier_answer.decode_boundaries(
                self.block_pool, request, num_cacheable_tokens
            )
        # The tier's records below keep
        # the boundaries without it.
        kept = boundaries + self.prompt_tail_boundaries(request.num_prompt_tokens)
        for manager in self.single_type_managers:
            if not manager.enable_caching:
                continue
            manager.cache_blocks(
                request,
                num_cacheable_tokens,
                retention_interval=self.retention_interval,
                replay_boundaries=kept,
            )
        # Record both reachable tails while their
        # table/checkpoint references still exist. Hashing alone does not
        # give a SWA page a tier owner.
        tier = self.block_pool.tier
        if self.block_pool.prefill_chunk_size and tier is not None:
            units = tier.listener
            if units is not None:
                units.record_replay_tails(request, boundaries, num_computed_tokens)

    def emit_cached_block_events(
        self,
        request: Request,
        computed_blocks: tuple[list[KVCacheBlock], ...],
        num_cached_tokens: int,
    ) -> None:
        for group_idx, group_blocks in enumerate(computed_blocks):
            if group_blocks:
                manager = self.single_type_managers[group_idx]
                # A partial tail occupies a block but cannot be reported
                # under the hash at that block's full boundary.
                num_cached_blocks = min(
                    len(group_blocks),
                    num_cached_tokens // manager.block_size,
                )
                manager.block_pool.emit_cached_block_events(
                    request,
                    num_cached_blocks,
                    manager.block_size,
                    group_idx,
                )

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        if not all([pool.reset_prefix_cache() for pool in pools]):
            return False
        for manager in self.single_type_managers:
            manager.reset_prefix_cache()
        # Clear cached fast-path state on reset.
        self._alloc_fast.on_reset()
        return True

    def free(self, request: Request) -> None:
        """Free the blocks for the request.

        Args:
            request: The request.

        """
        # Drop this request's replay records
        tier = self.block_pool.tier
        if tier is not None and tier.listener is not None:
            tier.listener.replay_records.pop(request.request_id, None)
        # Clear per-request fast-path caches.
        self._alloc_fast.on_request_freed(request.request_id)
        retained: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            # Retained Mamba checkpoints free last.
            retained.extend(manager.pop_retained_checkpoints(request.request_id))
            manager.free(request.request_id)
        if retained:
            self.block_pool.free_blocks(retained)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Pop the request's bookkeeping from all single-type managers and
        return its blocks without returning them to the block pool. The
        caller must eventually pass the returned blocks to
        `block_pool.free_blocks` as-is: they are already ordered so that
        tail blocks are evicted first, within each KV cache group.

        Args:
            request: The request.

        Returns:
            The request's blocks in eviction order (each group's blocks
            reversed, then concatenated group by group).

        """
        # Clear per-request fast-path caches.
        self._alloc_fast.on_request_freed(request.request_id)
        blocks: list[KVCacheBlock] = []
        retained: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            retained.extend(manager.pop_retained_checkpoints(request.request_id))
            blocks.extend(reversed(manager.pop_blocks_for_free(request.request_id)))
        # Retained checkpoints last, as in `free()`.
        blocks.extend(retained)
        return blocks

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length. R-SWA managers use this to
                free gap blocks between the prefill tail and decode window; other
                manager types ignore it.

        """
        # Skip unchanged sliding-window/SConv releases.
        if self._alloc_fast.release_fast:
            self._alloc_fast.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
            return
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """Get the blocks for the request."""
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Returns the per-group hit blocks, the hit length, and the number of
        `num_uncached_common_prefix_tokens` (a shared prefix that a
        sparse-retention group has not cached yet; 0 unless hybrid).

        `num_request_tokens` is the request length in the coordinates of
        `block_hashes`. `None` means `max_cache_hit_length + 1`, which is
        at most the request length: an underestimate only asks for more blocks,
        while an overestimate could skip blocks a draft reads.
        """
        pass

    def new_step_starts(self) -> None:
        """Notify each manager that a new step is starting."""
        for manager in self.single_type_managers:
            manager.new_step_starts()

    def defers_hit(
        self, new_computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> bool:
        """Whether any group must wait a step to take this hit."""
        return any(
            manager.defers_hit(blocks)
            for manager, blocks in zip(
                self.single_type_managers, new_computed_blocks, strict=True
            )
        )

    def invalidate_step_publications(self, request_id: str) -> None:
        """Evict what ``request_id`` published this step, in every group."""
        for manager in self.single_type_managers:
            manager.invalidate_step_publications(request_id)


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_size = self.kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = self.kv_cache_config.kv_cache_groups[0].manager_config
        self.dcp_world_size = self.single_type_managers[0].dcp_world_size
        self.block_size = self.single_type_managers[0].block_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            num_request_tokens=num_request_tokens,
        )
        # Single group: nothing "uncached common" -- no other group to lag it.
        return hit_blocks, hit_length, 0


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        allow_partial_hash_hits: bool = True,
        *,
        causal_sliding_window_kv: bool,
        keep_eagle_tail_unit: bool = False,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            keep_eagle_tail_unit=keep_eagle_tail_unit,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        self.dcp_world_size = dcp_world_size
        # Only groups that participate in prefix caching must satisfy the
        # divisibility constraint; groups that opt out (e.g. circular buffers
        # such as the GLM-5.3-Flash indexer tail) are scratch and excluded.
        cacheable_block_sizes = [
            manager.block_size
            for manager, group in zip(
                self.single_type_managers, kv_cache_config.kv_cache_groups
            )
            if group.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0 for block_size in cacheable_block_sizes
        ), (
            "Each KV cache group's real block_size must be divisible by "
            f"hash_block_size. block_sizes={cacheable_block_sizes}, "
            f"hash_block_size={hash_block_size}"
        )
        if dcp_world_size > 1:
            for g in kv_cache_config.kv_cache_groups:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    not g.dcp_sharded
                ), (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )
        # Fine-grained hash hits require compatible cache managers in every
        # group. TP needs hashing finer than the Mamba block;
        # DCP accepts equality because it scales the effective full-attention
        # block instead.
        self.enable_partial_hash_hits = (
            allow_partial_hash_hits
            and partial_hash_hits_enabled(
                kv_cache_config.kv_cache_groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
                causal_sliding_window_kv=causal_sliding_window_kv,
            )
        )
        cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        self.verify_and_split_kv_cache_groups()
        # Rebuild families after final hit alignment.
        self._alloc_fast.rebuild()

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        # Fine-grained partial hits may return hash-block-aligned lengths;
        # otherwise it must stay scheduler-block-aligned.
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )

    def verify_and_split_kv_cache_groups(self) -> None:
        """Groups KV cache groups by their manager policy for efficient batch processing
        during cache hit lookup.
        """
        # Groups that opt out of prefix caching (e.g. circular buffers) hold
        # per-request scratch and never take part in hit lookup; their slot in
        # the per-group hit tuple stays empty.
        groups = self.kv_cache_config.kv_cache_groups
        self.attention_groups = prefix_lookup_groups(groups)

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )

        # Dense reference group for per-group lookups (None when the model
        # has no full-attention layers): full attention is downward-closed,
        # so any group reporting a longer per-group hit implies the union of
        # per-group hits is not consistent at a single boundary (#46453).
        first = self.attention_groups[0]
        self.full_attention_group_id: int | None = (
            first.group_ids[0]
            if issubclass(first.manager_cls, FullAttentionManager)
            else None
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Largest finalized prefix a future cache hit could match."""
        # Hits are scheduler-block aligned, except partial hits: their sub-block
        # Mamba tails publish only at the exact chunk end, so keep it unrounded.
        if self.enable_partial_hash_hits:
            return num_computed_tokens
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.
            num_request_tokens: The request length; see the base class.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the reconciled (combined) cache hit.
                - `num_uncached_common_prefix_tokens`: a shared prefix that a
                  sparse-retention group has not cached yet (0 unless hybrid).

        """
        # Chunk-grid union lookup for the Hy4 host tier
        if self.block_pool.prefill_chunk_size:
            from vllm.merlin.kv_tier_lookup import (
                find_longest_union_hit, tier_version,
            )

            plan = find_longest_union_hit(
                self, block_hashes, max_cache_hit_length, None,
                version=tier_version, epoch=0,
            )
            blocks = tuple([
                source.block if source is not None else self.block_pool.null_block
                for source in group
            ] for group in plan.groups)
            return (
                blocks, plan.boundary,
                max(0, plan.shared_prefix_boundary - plan.boundary),
            )
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached_blocks = hit_blocks_by_group[first_group_id]
                if (
                    issubclass(manager_cls, FullAttentionManager)
                    and cached_blocks is not None
                ):
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    continue

                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,
                    max_length=curr_hit_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.single_type_managers[first_group_id].block_pool,
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=self._cache_hit_alignment_tokens,
                    dcp_world_size=self.single_type_managers[
                        first_group_id
                    ].dcp_world_size,
                    num_request_tokens=num_request_tokens,
                )
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate every full-attention group (target and draft) blocks
        # to final hit_length.
        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            manager = self.single_type_managers[group.group_ids[0]]
            if manager.retains_longer_hit:
                continue
            group_block_size = manager.block_size
            num_blocks = cdiv(hit_length, group_block_size)
            for group_id in group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]

        # Uncached shared prefix detection: if any attn. group cached a longer
        # prefix than the reconciled hit, it is an uncached common prefix across
        # requests that a sparse-retention group hasn't cached yet.
        num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        cache_hit_blocks = tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        )
        return cache_hit_blocks, hit_length, num_uncached_common_prefix_tokens

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)

        """
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups

        for manager_config, block_size, group_ids in self.attention_groups:
            manager_cls = manager_config.manager_cls
            manager = self.single_type_managers[group_ids[0]]
            blocks, group_hit = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=manager.block_pool,
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=self._cache_hit_alignment_tokens,
                dcp_world_size=manager.dcp_world_size,
                num_request_tokens=num_request_tokens,
            )
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
    allow_partial_hash_hits: bool = True,
    *,
    causal_sliding_window_kv: bool,
    # Hybrid lookups only; a
    # single-group or uncached coordinator keeps the drop.
    keep_eagle_tail_unit: bool = False,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
        causal_sliding_window_kv=causal_sliding_window_kv,
        keep_eagle_tail_unit=keep_eagle_tail_unit,
    )
