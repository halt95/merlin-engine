# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
import itertools
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import replace
from math import lcm
from typing import Any

import vllm.envs as envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import KVEventsConfig, VllmConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputSchedulerConnector,
    retained_objects,
)
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.ec_transfer.ec_connector.metrics import ECConnectorStats
from vllm.distributed.ec_transfer.ec_connector.utils import PlaceholderMetadataResolver
from vllm.distributed.ec_transfer.ec_events import ECCacheEvent, ECEventBatch
from vllm.distributed.kv_events import EventPublisherFactory, KVEventBatch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.utils import MROPE_POSITION_DELTA_KEY
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.logger import init_logger
from vllm.merlin import decode_first
from vllm.merlin import kv_host_tier
from vllm.merlin import prefill_runs
from vllm.merlin import strict_stall_guard
from vllm.merlin import streaming_idle
from vllm.merlin.prompt_logprobs import (
    host_score_budget_from_config,
)
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.multimodal.encoder_budget import MultiModalBudget
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.outputs import RequestError
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core import cache_thrash
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    owner_pool,
    sliding_window_context_kv_is_causal,
)
from vllm.v1.core.sched.interface import PauseState, SchedulerInterface
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    IterationDetails,
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.pp_utils import PPMicrobatchCap
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.utils import check_stop, remove_all
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    MambaManager,
)
from vllm.v1.engine import (
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.metrics.iteration_workload import (
    QueuedWorkloadTally,
    make_scheduled_workload,
)
from vllm.v1.metrics.perf import ModelMetrics, PerfStats
from vllm.v1.metrics.stats import (
    KV_FETCH_COMPLETED_WAITING,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_STAGES,
    KV_FETCH_WAITING_TO_START,
    PrefixCacheStats,
    RequestSpecDecodeMetrics,
    SchedulerStats,
)
from vllm.v1.outputs import DraftTokenIds, KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.spec_decode.dynamic.utils import build_dynamic_sd_schedule_lookup
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.token_buffer import extend_from_slice
from vllm.v1.utils import record_function_or_nullcontext

logger = init_logger(__name__)


def configure_recoverssm_pp_checkpoints(managers) -> int:
    """Publish only prompt-produced Mamba checkpoints (RecoverSSM + PP > 1).
    Returns the number of Mamba managers changed.

    Deliberately global: every MambaManager, so GDN (Flash-Next, 27B) as well as
    Mamba-2 (Nemotron 3.5 Super VL). GDN defers its RecoverSSM commit under PP the same way, so
    a decode-crossed GDN checkpoint could be advertised before (or, on cancel,
    without) its commit. Cost: decode-produced
    checkpoints are not reused across turns under pipeline parallelism."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    changed = 0
    for manager in managers:
        if isinstance(manager, MambaManager):
            manager.publish_decode_checkpoints = False
            changed += 1
    if changed:
        logger.info(
            "RecoverSSM + pipeline parallel: Mamba prefix checkpoints are "
            "published for prompt positions only (%d groups)",
            changed,
        )
    return changed


class Scheduler(SchedulerInterface):
    _encoder_cache_epoch: int = 0

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        collect_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.model_uses_mrope = vllm_config.model_config.uses_mrope
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.ec_events_config = vllm_config.ec_events_config
        self.parallel_config = vllm_config.parallel_config
        self.collect_stats = collect_stats
        self.observability_config = vllm_config.observability_config
        self.spec_decode_metrics_level = (
            self.observability_config.per_request_spec_decode_metrics
        )
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.is_mm_encoder_only = vllm_config.is_mm_encoder_only

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        # Admission into RUNNING. Separate from max_num_running_reqs, which
        # is the model-runner slot count.
        self.max_num_active_reqs = (
            self.scheduler_config.max_num_active_seqs
            if self.scheduler_config.max_num_active_seqs is not None
            else self.max_num_running_reqs
        )
        self.max_num_scheduled_tokens = (
            self.scheduler_config.max_num_scheduled_tokens
            if self.scheduler_config.max_num_scheduled_tokens is not None
            else self.scheduler_config.max_num_batched_tokens
        )
        self.adaptive_long_prefill_threshold = (
            self.scheduler_config.long_prefill_token_threshold_adaptive
        )
        # VLLM_MERLIN_DECODE_FIRST: reserve running decoders' tokens before
        # prefill chunks are sized (None = off, the default).
        self.decode_first = decode_first.state()
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )
        # Pooling and diffusion models do not append a sampled token after
        # prefill, so they should not reserve one context slot while scheduling.
        self.num_sampled_tokens_per_step = (
            0
            if (
                vllm_config.model_config.runner_type == "pooling"
                or vllm_config.model_config.is_diffusion
            )
            else 1
        )

        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        self.defer_block_free = False
        self.defer_async_loads = False
        # Whether a preempted request's in-flight output must be dropped; see
        # KVConnectorBase_V1.requires_kv_delivery.
        self.requires_kv_delivery = False
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None:
            assert not self.is_encoder_decoder, (
                "Encoder-decoder models are not currently supported with KV connectors"
            )
            self.connector = KVConnectorFactory.create_connector(
                config=self.vllm_config,
                role=KVConnectorRole.SCHEDULER,
                kv_cache_config=self.kv_cache_config,
            )
            if self.collect_stats:
                self.connector_prefix_cache_stats = PrefixCacheStats()
            kv_load_failure_policy = kv_transfer_config.kv_load_failure_policy
            self.recompute_kv_load_failures = kv_load_failure_policy == "recompute"

            # With overlapping batches (async scheduling or PP), a step may
            # still be writing a freed request's KV blocks. A consumer KV
            # Connector can reallocate and fill those blocks via a load that
            # isn't ordered against that write, so defer freeing them.
            multiple_inflight_batches = self.vllm_config.max_concurrent_batches > 1
            if multiple_inflight_batches and kv_transfer_config.is_kv_consumer:
                self.defer_block_free = True
            # HiSparse keeps reading a released page until the pool reuses it,
            # so a load into a reused page must also wait for in-flight steps.
            self.defer_async_loads = (
                self.defer_block_free
                and kv_cache_config.hisparse_host_num_blocks is not None
            )

            self.requires_kv_delivery = self.connector.requires_kv_delivery

        # Prefix-cache pins stay on with the
        # host-RAM KV tier (kv_host_tier.keeps_prefix_pins), off with any
        # other connector.
        self.prefix_pins = self.connector is None or kv_host_tier.keeps_prefix_pins(
            self.vllm_config
        )

        if (
            not self.defer_block_free
            and self.vllm_config.max_concurrent_batches > 1
            and any(
                issubclass(group.manager_cls, CircularBufferManager)
                for group in kv_cache_config.kv_cache_groups
            )
        ):
            self.defer_block_free = True

        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_event_publisher = EventPublisherFactory.create(
            self.ec_events_config,
            self.parallel_config.data_parallel_index,
        )
        self.ec_connector = None
        if self.vllm_config.ec_transfer_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = block_size
        self.dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size

        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Running summary of the waiting requests, read by make_stats().
        self.queued_workload_tally: QueuedWorkloadTally | None = None
        if collect_stats and self.observability_config.enable_logging_iteration_details:
            self.queued_workload_tally = QueuedWorkloadTally()
        tally = self.queued_workload_tally
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy, tally)
        # Waiting requests that hold KV blocks are always drained before
        # self.waiting: a block-holder must never sit behind a request whose
        # failed allocation would stop the scheduling scan.
        self.kv_holding_waiting = create_request_queue(self.policy, tally)
        # With either async-load limit, keep requests that may load KV async
        # separate so throttling their loads doesn't block local requests.
        self.async_kv_waiting = create_request_queue(self.policy, tally)
        # Waiting requests that are deferred, i.e. were skipped by the scheduling
        # scan or enqueued in a blocked status.
        self.deferred_waiting: set[Request] = set()
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # IDs of requests preempted since the last call to schedule().
        self.reset_preempted_req_ids: set[str] = set()

        # Preemptions since the last make_stats(), for the preemption counter.
        self._num_preempted_reqs = 0

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0
        # Sessions whose streaming update was dropped for exceeding max_model_len.
        self.dropped_streaming_updates: list[Request] = []
        # Parked sessions' idle clocks.
        self.idle_streaming = streaming_idle.IdleStreamingSessions.from_env()
        # A closed session takes no grace.
        self.streaming_close_release = streaming_idle.close_release_enabled()

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Grammar compilation failures to finish as per-request errors in
        # update_from_output.
        self.grammar_compile_error_reqs: dict[str, RequestError] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()
        self.kv_capacity_error_reqs: set[str] = set()
        # Requests that can never get the KV blocks they need, to finish as
        # errors in update_from_output (see _kv_dead_end).
        self.kv_dead_end_reqs: set[str] = set()
        self._ec_metadata_resolver: PlaceholderMetadataResolver | None = None

        # Host bytes of retained prompt scores;
        # None when VLLM_MERLIN_PROMPT_LOGPROBS_HOST_BUDGET_MIB is 0 (off).
        self.score_host_budget = host_score_budget_from_config(vllm_config)

        # Encoder-related.
        # Calculate encoder cache size if applicable
        supports_mm_inputs = vllm_config.model_config.supports_multimodal_inputs
        mm_budget = (
            MultiModalBudget(vllm_config, mm_registry) if supports_mm_inputs else None
        )

        # NOTE: Text-only encoder-decoder models are implemented as
        # multi-modal models for convenience
        # Example: https://github.com/vllm-project/bart-plugin
        if self.is_encoder_decoder:
            assert mm_budget and len(mm_budget.mm_max_toks_per_item) <= 1, (
                "Encoder-decoder models are expected to implement the "
                "multimodal interface with at most one modality."
            )

        self.max_num_encoder_input_tokens = (
            mm_budget.encoder_compute_budget if mm_budget else 0
        )
        encoder_cache_size = mm_budget.encoder_cache_size if mm_budget else 0
        manager_cls_obj = vllm_config.ec_manager_config.get_encoder_cache_manager_obj()
        if manager_cls_obj is None:
            manager_cls_obj = (
                EncoderDecoderCacheManager
                if self.is_encoder_decoder
                else EncoderCacheManager
            )
        self.encoder_cache_manager = manager_cls_obj.create_manager(
            cache_size=encoder_cache_size, vllm_config=vllm_config
        )
        # Without chunked prefill, all of a prompt's multimodal items are
        # encoded in the step that prefills it, so must fit the cache together.
        # Reported to frontends, which reject requests exceeding it.
        self.max_mm_embeds_per_request = (
            encoder_cache_size
            if mm_budget
            and not self.scheduler_config.enable_chunked_prefill
            and not self.is_encoder_decoder
            and not self.is_mm_encoder_only
            else None
        )
        if self.ec_connector is not None and not self.is_encoder_decoder:
            self.ec_connector.bind_encoder_cache_query(
                self.encoder_cache_manager.get_cached_num_encoder_embeds
            )
        speculative_config = vllm_config.speculative_config
        self.num_spec_tokens = vllm_config.num_scheduled_spec_tokens
        self.dflash_keep_tail_unit = False
        self.num_lookahead_tokens = vllm_config.num_lookahead_tokens
        # DSV41 SWA bounded replay: groups that declare a replay window are rebuilt
        # after a prefix hit by recomputing its trailing tokens. One window
        # for all such groups, so the rewind matches every group's allocation.
        self.prefix_replay_group_ids = tuple(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.prefix_replay_tokens > 0
        )
        replay_windows = {
            kv_cache_config.kv_cache_groups[group_id].prefix_replay_tokens
            for group_id in self.prefix_replay_group_ids
        }
        assert len(replay_windows) <= 1, (
            f"Prefix replay windows should agree: {sorted(replay_windows)}"
        )
        self.prefix_replay_tokens = replay_windows.pop() if replay_windows else 0
        self.num_prefill_lookahead = vllm_config.num_prefill_lookahead_tokens
        # The model runner skips drafting in steps where no scheduled request
        # can use the drafts. Only drafters with their own forward pass reserve
        # lookahead slots.
        self.can_skip_drafts = self.num_lookahead_tokens > 0
        self.dynamic_sd_lookup: list[int] | None = None
        # Picks suffix vs DFlash2 steps.
        # Bounded-row adaptive verify width for Hy4.1 DFly.
        from vllm.merlin import hy41_adaptive_k, qwen4_suffix_draft

        self.suffix_gate = qwen4_suffix_draft.make_gate(vllm_config)
        self.hy41_adaptive_k = hy41_adaptive_k.make_controller(vllm_config)
        if speculative_config is not None:
            if speculative_config.num_speculative_tokens_per_batch_size:
                self.dynamic_sd_lookup = build_dynamic_sd_schedule_lookup(
                    speculative_config.num_speculative_tokens_per_batch_size,
                    vllm_max_batch_size=self.scheduler_config.max_num_seqs,
                    vllm_num_speculative_tokens=self.num_spec_tokens,
                )
            self.dflash_keep_tail_unit = speculative_config.dflash_no_block_drop()
            if self.dflash_keep_tail_unit:
                logger.info(
                    "MERLIN_DFLASH_NO_BLOCK_DROP on: DFlash prefix-cache hits keep "
                    "the trailing hash unit (no EAGLE drop; upstream #54163); "
                    "prefill splits and Mamba checkpoints keep the EAGLE geometry."
                )

        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

        # Create the KV cache manager.
        if hash_block_size is None:
            hash_block_size = block_size
        self.hash_block_size = hash_block_size
        self.kv_cache_manager = KVCacheManager(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            enable_caching=self.cache_config.enable_prefix_caching,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            collect_stats=self.collect_stats,
            enable_kv_cache_events=self.enable_kv_cache_events,
            dcp_world_size=self.dcp_world_size,
            scheduler_block_size=self.block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.kv_metrics_collector,
            watermark=self.scheduler_config.watermark,
            enable_mamba_shared_prefix_checkpoint=(
                self.cache_config.enable_mamba_shared_prefix_checkpoint
            ),
            causal_sliding_window_kv=sliding_window_context_kv_is_causal(
                vllm_config.speculative_config
            ),
            keep_eagle_tail_unit=self.dflash_keep_tail_unit,
        )
        # The tier's chunk grid (tier on only)
        from vllm.merlin.hy4_kv_tier import configure_chunk_grid
        from vllm.merlin.kv_host_tier import is_active as _kv_tier_active

        configure_chunk_grid(
            self.kv_cache_manager.coordinator, self.scheduler_config,
            tier_active=_kv_tier_active(vllm_config),
        )
        # See
        # MambaManager.publish_decode_checkpoints.
        if (
            self.cache_config.use_recoverssm
            and self.parallel_config.pipeline_parallel_size > 1
        ):
            configure_recoverssm_pp_checkpoints(
                self.kv_cache_manager.coordinator.single_type_managers
            )
        # Mamba managers already account for their speculative state blocks.
        num_spec_decode_tokens = (
            1 + self.num_spec_tokens + self.num_lookahead_tokens
            if self.num_spec_tokens
            else 0
        )
        self._spec_decode_step_blocks = sum(
            cdiv(num_spec_decode_tokens, manager.block_size)
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if not isinstance(manager, MambaManager)
        )
        # Bind after construction so connectors can access the cache manager.
        if self.connector is not None:
            self.connector.bind_kv_cache_manager(self.kv_cache_manager)
        # The host tier admits through one
        # two-tier PrefixHitPlan (vllm/merlin/kv_host_tier_plans.py); the tier is refused
        # with bounded prefix replay (kv_host_tier.refuse_prefix_replay).
        self.tier_plans = (
            getattr(
                getattr(self.connector, "scheduler_manager", None), "tier_plans", None
            )
            if self.connector is not None
            else None
        )
        # MERLIN_KV_TIER_DIAG's restore lifecycle
        # lines read the blocks admissions leave parked loads (off: no life).
        if getattr(self.tier_plans, "life", None) is not None:
            self.tier_plans.life.parked_reserved = lambda: (
                self._inflight_prefill_reserved_blocks(parked_only=True)
            )
        # Finished turns' grace pins are off with a
        # connector, as waiter pins are (_pin_waiting_hits); the host-RAM KV
        # tier keeps both.
        if not self.prefix_pins:
            self.kv_cache_manager.enable_grace_pins = False

        self.thrash = cache_thrash.Admission(self)

        self._log_prefix_cache_features()

        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        # PP, not with DP, whose busy loop runs a dummy batch on idle steps.
        self.skip_idle_steps = (
            self.use_pp and self.parallel_config.data_parallel_size == 1
        )
        # In-flight empty step that no request needs; blocks should_schedule().
        self._idle_step: SchedulerOutput | None = None
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # Scheduler iteration counter. Drives the PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0
        # The PP decode cadence applies to
        # synchronous PP decoding too (worker sampled-token relay depth); async
        # scheduling keeps its cadence unchanged.
        self.decode_stagger = 0
        if self.scheduler_config.async_scheduling or (
            self.use_pp and self.num_sampled_tokens_per_step > 0
        ):
            self.decode_stagger = self.parallel_config.pipeline_parallel_size
            # Only XPU can disable PP decode microbatching via
            # VLLM_XPU_PP_MICROBATCH.
            if current_platform.is_xpu() and not envs.VLLM_XPU_PP_MICROBATCH:
                self.decode_stagger = 1
        # DP prefill balancing: Flag to track whether the last cadence-aligned
        # prefill batch fully drained the waiting queue. Prefill throttling
        # is disabled in this case.
        self.prefill_capacity_bound = False
        self.scheduler_reserve_full_isl = (
            self.scheduler_config.scheduler_reserve_full_isl
        )
        # Cache-aware admission needs a prefix cache to consult, and reorders by
        # position, which only a FCFS queue has.
        self.cache_aware_window = (
            self.scheduler_config.cache_aware_admission_window
            if self.policy == SchedulingPolicy.FCFS
            and self.cache_config.enable_prefix_caching
            else 0
        )
        self.cache_aware_threshold = (
            self.scheduler_config.cache_aware_admission_threshold
        )

        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        # Request-private state a stopped session cannot rewind in place: the
        # recurrent state of every Mamba/GDN/linear-attention mode and cache
        # mode, and ring buffers (e.g. the Qwen4Exp QSA key ring).
        self.resume_state_is_private = self.has_mamba_layers or any(
            issubclass(group.manager_cls, CircularBufferManager)
            for group in kv_cache_config.kv_cache_groups
        )
        self.needs_kv_cache_zeroing = kv_cache_config.needs_kv_cache_zeroing
        self._skip_ring_clear_block_ids: set[int] = set()
        self.need_mamba_block_aligned_split = (
            self.has_mamba_layers and self.cache_config.enable_prefix_caching
        )
        self.pp_microbatch_cap = PPMicrobatchCap.create(
            self, self.parallel_config.pipeline_parallel_size
        )
        # Refuse the known nonconverging combination.
        from vllm.merlin.qwen4_contract import check_prefill_lookahead

        check_prefill_lookahead(
            self.num_prefill_lookahead, self.need_mamba_block_aligned_split
        )
        # Mamba boundary geometry is in mamba blocks. cache_config.block_size
        # is the min over prefix-cacheable groups and can sit below it.
        self.mamba_block_size: int = next(
            (
                group.block_size
                for group in kv_cache_config.kv_cache_groups
                if issubclass(group.manager_cls, MambaManager)
            ),
            self.cache_config.block_size,
        )
        mamba_params = [
            group.manager_config.params
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.manager_config.params, MambaManager.Params)
        ]
        self.mamba_has_prefill_checkpoint_blocks = bool(mamba_params) and all(
            p.num_prefill_checkpoint_blocks > 0 for p in mamba_params
        )
        mamba_alignments = [
            p.prefill_checkpoint_alignment
            for p in mamba_params
            if p.prefill_checkpoint_alignment is not None
        ]
        self.mamba_prefill_checkpoint_alignment = (
            lcm(*mamba_alignments)
            if self.mamba_has_prefill_checkpoint_blocks
            and len(mamba_alignments) == len(mamba_params)
            else None
        )
        # Fine-grained hits reuse the prompt's hash-aligned Mamba checkpoint.
        # Split there only if the backend cannot save it within the final chunk.
        self.mamba_partial_cache_hit = (
            self.need_mamba_block_aligned_split
            and self.hash_block_size < self.block_size
            and self.kv_cache_manager.coordinator.enable_partial_hash_hits
        )
        # Only split at shared-prefix junctions the manager can publish.
        self.mamba_shared_prefix_checkpoint = (
            self.mamba_partial_cache_hit
            and self.kv_cache_manager.mamba_shared_prefix_checkpoint
        )
        # Opt-in prompt-length ceiling
        # (0 = off) below which _mamba_block_aligned_split skips the
        # partial-tail stop.
        self.mamba_skip_short_tail_tokens = envs.MERLIN_MAMBA_SKIP_SHORT_TAIL_TOKENS
        # VLLM_MERLIN_PREFILL_RUNS: a long prefill
        # advances in runs of full chunks between decode-only windows (None =
        # off, the default; refuses inconsistent settings here).
        self.prefill_runs = prefill_runs.state(self)
        # Independent of the host tier and logs.
        from vllm.merlin.scheduler_telemetry import PolicyCounterDeltas

        self.policy_counter_deltas = PolicyCounterDeltas()

        # Counts of non-empty steps scheduled / processed. update_from_output
        # is called once per scheduled step in FIFO order, so these stay in sync.
        self.sched_step_seq = 0
        self.processed_step_seq = 0
        # FIFO of (fence_seq, blocks): blocks become safe to free once
        # processed_step_seq >= fence_seq.
        self.deferred_frees: deque[tuple[int, list[KVCacheBlock]]] = deque()
        # Request id -> (fence_seq, num_external_tokens, connector prefix cache
        # queries, hits): async KV loads started once processed_step_seq >=
        # fence_seq.
        self.deferred_loads: dict[str, tuple[int, int, int, int]] = {}

        self.perf_metrics: ModelMetrics | None = None
        if self.collect_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        self.aux_output_connector = (
            AuxOutputSchedulerConnector(
                self.kv_cache_manager,
                retained_objects(vllm_config, self.kv_cache_manager.kv_cache_config)[0],
            )
            if vllm_config.aux_output_config.enabled
            else None
        )
        self.return_sampling_mask = vllm_config.model_config.return_sampling_mask

        self._pause_state: PauseState = PauseState.UNPAUSED

        # In-flight requests still prefilling (prefill chunks + in-progress
        # async KV loads). Their remaining-block reservation
        # gates admissions and the growth of resumable sessions.
        self._inflight_prefills: set[Request] = set()
        # Per landed load, the blocks
        # its failed next chunk needed beyond its estimated remainder.
        self._parked_extra: dict[Request, int] = {}
        # Without the host tier
        # (tier_plans is None) parked async KV loads are cached as vllm#65285
        # has them: thousands can be parked, so their reservations are
        # summed once, not per step. Empty with the host tier.
        self._parked_reservations: dict[Request, int] = {}
        self._parked_reserved_blocks = 0

        # Requests with an async KV load, by stage (KV_FETCH_STAGES).
        # None when not tracked (no KV connector, or no stats or load cap).
        self._kv_fetch_stages: dict[Request, str] | None = (
            {}
            if self.connector is not None
            and (self.collect_stats or self.scheduler_config.max_num_inflight_kv_loads)
            else None
        )
        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)
        self._aborted_kv_loads: set[str] = set()
        # Requests with an async KV load in progress or blocks held for a send.
        # Workers poll for finished transfers while it is non-empty.
        self._kv_transfer_req_ids: set[str] = set()

    def _drafts_unused(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> bool:
        """Whether the drafts proposed for `request` after this step are sure to
        go unused.

        Drafts proposed after a step are verified in the request's next decode
        step. They go unused when no such step follows, in two cases:

        1. This step is a non-final prefill chunk. It samples no token, and the
           scheduler drops drafts proposed after a prefill chunk.
        2. This step samples the request's last output token: even if every
           draft is rejected, the request reaches `max_tokens` and finishes.

        Stop tokens and stop strings also end requests, but they cannot be known
        in advance. This returns True only when it is sure.

        The model runner proposes no drafts (K=0) in a step where this is True
        for every scheduled request on every DP rank.

        Args:
            request: A request scheduled in this step.
            num_computed_tokens: Tokens computed before this step, including
                prefix-cache and KV-connector hits for a newly admitted request.
            num_new_tokens: Tokens scheduled for this step.

        """
        # Case 1: a non-final prefill chunk stops before the request's last
        # known token, so this step samples nothing.
        if num_computed_tokens + num_new_tokens < request.num_tokens:
            return True

        # Case 2: this step samples the request's last output token. Drafts may
        # all be rejected, so count only the output tokens the request is sure
        # to have once this step finishes: the verified ones, plus one from each
        # step that samples. This step samples one.
        min_num_output_tokens = request.num_output_tokens + 1
        if request.num_output_placeholders > 0:
            # Async scheduling: steps that sample are still in flight.
            min_num_output_tokens += self._min_in_flight_output_tokens(request)
        # Reaching max_tokens or max_model_len
        # finishes the request, so no step verifies the drafts.
        return (
            min_num_output_tokens >= request.max_tokens
            or request.num_prompt_tokens + min_num_output_tokens >= self.max_model_len
        )

    def _min_in_flight_output_tokens(self, request: Request) -> int:
        """Min output tokens added by in-flight steps, even if all drafts are
        rejected. At least one, for diffusion (no bonus token per step)."""
        return max(
            1, request.num_output_placeholder_steps * self.num_sampled_tokens_per_step
        )

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        """Clip a prefill chunk so it ends where Mamba state must be cached.

        With prefix caching, reusable SSM states are materialized at block
        boundaries, plus mandatory early stops (the prompt's partial-tail hash
        boundary, a detected shared-prefix junction). If a block is larger
        than the configured prefill chunk limit, intermediate chunks keep
        private running state until they reach the next cacheable position.
        """
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        # Split only during prefill: `request.num_tokens - 1` extends this to
        # resumed requests replaying their output tokens.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if start >= prefill_end:
            return num_new_tokens

        # Boundaries in Mamba blocks.
        block_size = self.mamba_block_size
        ckpt_block_size = (
            self.hash_block_size if self.mamba_partial_cache_hit else self.block_size
        )
        last_cache_position = get_reusable_prefix_length(
            request.num_tokens,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=block_size,
        )

        end = start + num_new_tokens
        checkpoint_position = get_reusable_prefix_length(
            prefill_end,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=ckpt_block_size,
        )
        use_internal_checkpoint = (
            self.mamba_has_prefill_checkpoint_blocks
            and end >= prefill_end
            and is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=checkpoint_position,
                hash_block_size=self.hash_block_size,
                mamba_block_size=block_size,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            )
        )
        if use_internal_checkpoint:
            last_cache_position = 0
        # Invariant: slot p holds the state after exactly (p + 1) * block_size
        # tokens. State is written at chunk ends, so chunk ends must be block
        # aligned. Exempt: the prompt's last chunk, whose slot decode advances
        # to the boundary. A block too wide for one chunk advances sub-block
        # and re-aligns at the next boundary.
        if end < prefill_end:
            max_prefill_tokens = self.max_num_scheduled_tokens
            long_prefill_threshold = self.scheduler_config.long_prefill_token_threshold
            if long_prefill_threshold > 0:
                max_prefill_tokens = min(max_prefill_tokens, long_prefill_threshold)
            runs = getattr(self, "prefill_runs", None)
            if runs is not None:
                max_prefill_tokens = min(max_prefill_tokens, runs.cfg.chunk)
            aligned_end = end // block_size * block_size
            if aligned_end > start or block_size <= max_prefill_tokens:
                end = aligned_end

        next_block_boundary = (start // block_size + 1) * block_size
        tail_boundary = (
            get_reusable_prefix_length(
                request.num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
                alignment_tokens=self.hash_block_size,
            )
            if self.mamba_partial_cache_hit and not use_internal_checkpoint
            else 0
        )
        # A short prompt runs without the
        # partial-tail stop when opted in; block boundaries and shared-prefix
        # junctions stay active.
        short_limit = getattr(self, "mamba_skip_short_tail_tokens", 0)
        if request.num_prompt_tokens <= short_limit:
            tail_boundary = 0
        junction = request.shared_prefix_boundary
        # Floored to the block grid: a sub-block junction's state is not
        # separately cacheable, and a chunk starting mid-block must still stop
        # at the block boundary.
        block_floored = junction // block_size * block_size
        # Past the prompt the manager writes nothing, so fall back to the
        # block-floored stop rather than dropping it: a resumed request replaying
        # output tokens can still observe a junction there.
        junction_stop = (
            junction
            if self.mamba_shared_prefix_checkpoint
            and junction <= request.num_prompt_tokens
            else block_floored
        )
        stops = (
            # Same invariant: a chunk starting mid-block stops at the boundary
            # rather than running past it.
            next_block_boundary
            if start % block_size != 0 and not use_internal_checkpoint
            else 0,
            # Never run past the last cacheable block boundary mid-chunk.
            last_cache_position,
            # Stop at the prompt checkpoint unless the backend saves it internally.
            tail_boundary
            if last_cache_position < tail_boundary < request.num_prompt_tokens
            else 0,
            # Marconi shared-prefix junction: cache its state so sibling
            # requests sharing the prefix can reuse it.
            junction_stop if start < junction < end else 0,
        )
        # Stop at the earliest mandatory position strictly inside the chunk.
        end = min((s for s in stops if start < s < end), default=end)
        return max(end - start, 0)

    def _log_prefix_cache_features(self) -> None:
        """One startup line per prefix-cache retention feature that is active
        (nothing when it is off)."""
        manager = self.kv_cache_manager
        if manager.enable_caching and self.prefix_pins:
            logger.info(
                "Prefix cache: waiting requests' cached prefixes are pinned "
                "until admission (up to %d waiters; hash unit %d, block %d)",
                manager.MAX_PINNED_WAITERS,
                self.hash_block_size,
                self.block_size,
            )
        if manager.enable_grace_pins:
            logger.info(
                "Prefix cache: a finished turn's cached prefix stays referenced "
                "until its next turn is admitted (up to %d turns; hash unit %d, "
                "block %d)",
                manager.MAX_GRACE_PINS,
                self.hash_block_size,
                self.block_size,
            )


    def _score_request_scheduled(self, request_id: str) -> bool:
        """Whether an admission pass scheduled the request (it runs, loads KV
        or holds blocks); finished or unknown requests count as scheduled."""
        request = self.requests.get(request_id)
        return (
            request is None
            or request.status not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            or self._holds_kv_blocks(request)
        )

    def _pin_waiting_hits(self, max_requests: int | None = None) -> None:
        """Pin the prefix-cache hits of the requests at the front of the
        waiting queue (arrival order, bounded by the manager) so the
        admissions and decode growth of other requests cannot evict them
        while they wait -- also while the running set is full, when they are
        not even looked up. Released on admission, free, and whenever a
        running request would otherwise fail to allocate.
        """
        manager = self.kv_cache_manager
        if (
            not manager.enable_caching
            or not self.prefix_pins
            or manager.num_pinned_waiters >= manager.MAX_PINNED_WAITERS
        ):
            return
        # A bounded front of the queue.
        limit = getattr(manager, "MAX_INSPECTED_WAITERS", None)
        if max_requests is not None:
            limit = max_requests if limit is None else min(limit, max_requests)
        for request in itertools.islice(self.waiting, limit):
            if manager.num_pinned_waiters >= manager.MAX_PINNED_WAITERS:
                break
            if (
                request.num_computed_tokens != 0
                or request.status
                not in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            ):
                continue
            if (
                self.score_host_budget is not None
                and self.score_host_budget.is_waiting(request.request_id)
            ):
                continue
            manager.pin_waiting_hit(request)

    def _get_local_prefix_cache_hit(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        connector = self.connector
        if connector is not None and connector.supports_divergent_local_hybrid_hits:
            return self.kv_cache_manager.get_computed_blocks_for_connector(
                request, max_cache_hit_length
            )

        blocks, num_local, shared_prefix_boundary = (
            self.kv_cache_manager.get_computed_blocks(request, max_cache_hit_length)
        )
        return blocks, num_local, shared_prefix_boundary, False

    def _admit_prefix_plan(
        self, request: Request
    ) -> tuple[KVCacheBlocks, int, int, bool, int] | None:
        """(adopted blocks, B, shared-prefix boundary, async restore, GPU-only
        boundary) of the request's leased PrefixHitPlan; None = wait. After a
        plan failed to fit with nothing to wait for, the GPU tier alone, then
        cold."""
        plans = self.tier_plans
        assert plans is not None
        if plans.use_cold(request):
            return self.kv_cache_manager.empty_kv_cache_blocks, 0, 0, False, 0
        # The auxiliary-output history
        # limits the union hit as it limits the ordinary lookup.
        hit = plans.admit(
            request,
            self.aux_output_connector.max_cache_hit(request)
            if self.aux_output_connector is not None
            else None,
        )
        if hit is None:
            return None
        return (
            self.kv_cache_manager.create_kv_cache_blocks(hit.blocks),
            hit.boundary,
            hit.shared_prefix_boundary,
            hit.restore,
            hit.gpu_boundary,
        )

    def _reserve_prefill_lookahead(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
    ) -> int:
        """Never end a prefill chunk within num_prefill_lookahead of the
        prefill end.

        At a chunked-prefill boundary, the multi-module MTP drafter consumes
        the next num_prefill_lookahead known prefill tokens as draft inputs. A
        boundary closer to the end than that would make it fall back to
        sampled drafts, permanently polluting the trailing modules' KV caches.
        Either finish the prefill or leave at least num_prefill_lookahead for
        the next chunk. No-op for eagle-family drafters (lookahead 1).
        """
        remaining = request.num_tokens - num_computed_tokens - num_new_tokens
        if 0 < remaining < self.num_prefill_lookahead:
            num_new_tokens -= self.num_prefill_lookahead - remaining
        return max(num_new_tokens, 0)

    pp_decode_deferred_rows = 0  # decode rows the cap moved to a later step
    pp_decode_rows_scheduled = 0  # decode rows of the latest step (PP decode trace)

    def _pp_decode_cap(self) -> int | None:
        """Max decode rows one step may schedule, or None for no cap.
        Only the AsyncScheduler's V2 + PP decode cadence has microbatches to
        balance; see AsyncScheduler._pp_decode_cap."""
        return None

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        self.current_step += 1
        self.idle_streaming.evict_expired(self)
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        iteration_details = None
        if (
            self.collect_stats
            and self.observability_config.enable_logging_iteration_details
        ) or self.vllm_config.profiler_config.profiler is not None:
            iteration_details = IterationDetails()

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        spec = self.vllm_config.speculative_config
        draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        input_budget = self.scheduler_config.max_num_batched_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0
        if self.pp_microbatch_cap is not None and token_budget > 0:
            token_budget = self.pp_microbatch_cap.apply(token_budget)

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        num_scheduled_encoder_inputs = 0
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # (getattr: tests build bare schedulers)
        suffix_gate = getattr(self, "suffix_gate", None)
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        num_eligible_reqs = num_running + num_waiting
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the input budget so it never
            # cuts a request below max_num_batched_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold, input_budget // num_eligible_reqs
            )
        runs_step = (  # per-step prefill cap and runs
            self.prefill_runs.begin_step(self) if self.prefill_runs is not None else None
        )
        if runs_step is not None and runs_step.active:
            # The runs replace the long-prefill threshold while they are active.
            long_prefill_token_threshold = 0
        elif runs_step is not None and long_prefill_token_threshold > 0:
            # The adaptive floor is a share of the step's prefill, which is the
            # chunk here (the budget above it is decode headroom).
            long_prefill_token_threshold = self.scheduler_config.long_prefill_token_threshold
            if self.adaptive_long_prefill_threshold:
                long_prefill_token_threshold = max(
                    long_prefill_token_threshold,
                    min(input_budget, self.prefill_runs.cfg.chunk) // num_eligible_reqs,
                )
            # Prompts share a wide step
            long_prefill_token_threshold = self.prefill_runs.wide_threshold(
                runs_step, long_prefill_token_threshold, num_eligible_reqs
            )

        # VLLM_MERLIN_PP_DECODE_BALANCE: at most ceil(decoding / pp_size)
        # decode rows per step, so the pp_size decode microbatches even out.
        decode_cap = self._pp_decode_cap()
        num_decodes_scheduled = 0
        decode_reserve = (
            decode_first.reservations(self, decode_cap, long_prefill_token_threshold)
            if self.decode_first is not None
            else None
        )

        # A running request that can
        # park holding its blocks (a resumable session) leaves parked async
        # loads (in flight or landed) the blocks they still need: parked, it
        # would hold them until its client acts. Any other running request
        # grows as before and frees its blocks when it finishes. The parked
        # set does not change during the running loop.
        parked_reserved_blocks = self._inflight_prefill_reserved_blocks(
            parked_only=True
        )

        # First, schedule the RUNNING requests.
        req_index = 0
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]
            if input_budget <= draft_slots:
                break

            if self._needs_no_more_steps(request):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the in-flight steps reach request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            # Over this step's share of decode rows: it stays eligible and
            # decodes next step instead (its cadence is not advanced).
            if (
                decode_cap is not None
                and not request.is_prefill_chunk
                and num_decodes_scheduled >= decode_cap
            ):
                self.pp_decode_deferred_rows += 1
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue
            if (  # a long prefill waits whole steps
                runs_step is not None
                and request.is_prefill_chunk
                and self.prefill_runs.defers(
                    runs_step, request, min(token_budget, input_budget - draft_slots)
                )
            ):
                req_index += 1
                continue

            if self._ec_transfer_pending(
                request, request.num_computed_tokens - request.num_output_placeholders
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            # One draft kind per verify batch;
            # a request whose drafts are of the other kind decodes one token
            # (its drafts are cleared below only if it is scheduled).
            if (
                suffix_gate is not None
                and request.spec_token_ids
                and not suffix_gate.admit_drafts(
                    request, scheduled_spec_decode_tokens, self.requests
                )
            ):
                num_new_tokens -= len(request.spec_token_ids)
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            num_new_tokens = min(
                num_new_tokens, token_budget, input_budget - draft_slots
            )

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )
            if runs_step is not None and request.is_prefill_chunk:
                num_new_tokens = min(num_new_tokens, runs_step.prefill_budget)
            if decode_reserve and request.is_prefill_chunk:
                num_new_tokens = decode_first.cap_prefill(
                    self, decode_reserve, req_index, request, num_new_tokens,
                    token_budget, input_budget - draft_slots, draft_slots,
                )

            # Apply Mamba alignment before encoder caps.
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            duplicate_encoder_inputs: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    shift_computed_tokens=self.num_prefill_lookahead,
                )

            # Multi-module MTP: avoid ending a prefill chunk within
            # num_prefill_lookahead of the prefill end.
            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with Mamba prefix caching.
                # 5. Insufficient budget to keep a multi-module MTP prefill
                #    chunk out of the prefill-lookahead window.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            growth_reserved_blocks = parked_reserved_blocks if request.resumable else 0
            reservation_self_preempt = False
            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                        reserved_blocks=growth_reserved_blocks,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # A preservation wait is not a capacity
                    # failure. Leave the request running and let the connector's
                    # idle tick copy.
                    if self.kv_cache_manager.last_alloc_demotion_wait:
                        break
                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break

                    self.thrash.site("grow", request, request.num_computed_tokens)
                    if self.kv_cache_manager.yield_pinned_hits(limit=1):
                        continue

                    # Replaying a lone request cannot create capacity. Wait for
                    # outstanding work first, then shed its optional checkpoints
                    # before deciding that its next step cannot fit.
                    if len(self.running) == 1 and not any(
                        other is not request and self._holds_kv_blocks(other)
                        for other in self.requests.values()
                    ):
                        if self.deferred_frees or any(
                            other.num_in_flight_tokens
                            for other in self.requests.values()
                        ):
                            break
                        released_checkpoint = False
                        for manager in (
                            self.kv_cache_manager.coordinator.single_type_managers
                        ):
                            held = manager.pop_retained_checkpoints(request.request_id)
                            if held:
                                manager.block_pool.free_blocks(held)
                                released_checkpoint = True
                        if released_checkpoint:
                            continue

                        pool = self.kv_cache_manager.block_pool
                        capacity_cause = (
                            "KV cache capacity exhausted: the lone running request "
                            f"cannot allocate its next {num_new_tokens} token(s) "
                            f"with {self.num_lookahead_tokens} lookahead token(s) "
                            f"after {request.num_computed_tokens} computed tokens "
                            f"({pool.get_num_free_blocks()} free blocks, "
                            f"{pool.num_gpu_blocks} total blocks)."
                        )

                        # The client text has no server-side advice; the log keeps it.
                        request.stop_reason = (
                            f"{capacity_cause} Reduce the request length."
                        )
                        logger.error(
                            "Request %s failed: %s Increase KV cache memory or "
                            "reduce the request length.",
                            request.request_id,
                            capacity_cause,
                        )
                        self.kv_capacity_error_reqs.add(request.request_id)
                        break

                    # The request cannot be scheduled.
                    # Preempting cannot help a request that would not fit even
                    # with every other block back (in-flight steps may still
                    # free its own, so only once none is in flight).
                    # Judged without the
                    # parked loads' reservations, which they give back.
                    if not request.num_in_flight_tokens and self._kv_dead_end(
                        request, reserved_blocks=growth_reserved_blocks
                    ):
                        break
                    # A session short
                    # only by a parked load's reservation preempts itself:
                    # another runner is never the victim of that reservation.
                    reservation_self_preempt = (
                        0
                        < self.kv_cache_manager.last_alloc_shortfall
                        <= growth_reserved_blocks
                    )
                    # Preempt the lowest-priority request.
                    if reservation_self_preempt:
                        preempted_req = request
                    elif self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    # Removed by index.
                    if (
                        self.policy == SchedulingPolicy.PRIORITY
                        or reservation_self_preempt
                    ):
                        preempted_encoder_inputs = scheduled_encoder_inputs.get(
                            preempted_req.request_id
                        )
                        if (
                            preempted_encoder_inputs
                            and not self.is_encoder_decoder
                            and not self.encoder_cache_manager.try_rollback_allocations(
                                preempted_req, preempted_encoder_inputs
                            )
                        ):
                            # Let the scheduled encode run if another request
                            # in this step is relying on its output.
                            break
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            # Its allocate_slots this step already keyed blocks
                            # for a forward that will not run: withdraw them
                            # before the free leaves them hittable.
                            self.kv_cache_manager.invalidate_step_publications(
                                preempted_req
                            )
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            num_decodes_scheduled -= not preempted_req.is_prefill_chunk
                            restored = num_scheduled_tokens.pop(preempted_req_id)
                            if runs_step is not None:
                                runs_step.note(
                                    preempted_req,
                                    -restored,
                                    preempted_req.is_prefill_chunk,
                                )
                            token_budget += restored
                            input_budget += restored + draft_slots
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            if preempted_encoder_inputs:
                                del scheduled_encoder_inputs[preempted_req_id]
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                                if iteration_details is not None:
                                    num_scheduled_encoder_inputs -= len(
                                        preempted_encoder_inputs
                                    )
                    else:
                        preempted_req = self.running.pop()

                    if reservation_self_preempt:
                        self._note_reservation_preemption(preempted_req)
                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if (
                    self.policy == SchedulingPolicy.PRIORITY
                    # Also after a session
                    # preempted itself for a reservation.
                    or reservation_self_preempt
                ) and request.status == RequestStatus.PREEMPTED:
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            prefill_scheduled |= request.is_prefill_chunk
            num_decodes_scheduled += not request.is_prefill_chunk
            if runs_step is not None:
                runs_step.note(request, num_new_tokens, request.is_prefill_chunk)
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            input_budget -= num_new_tokens + draft_slots
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                if iteration_details is not None:
                    num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                encoder_compute_budget = new_encoder_compute_budget
            if encoder_inputs_to_schedule or external_load_encoder_input:
                self._allocate_encoder_inputs(
                    request,
                    (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                    duplicate_encoder_inputs,
                )

        # The step's decode rows, for the
        # VLLM_MERLIN_PP_DECODE_TRACE line (vllm/merlin/pp_decode_trace.py).
        self.pp_decode_rows_scheduled = num_decodes_scheduled

        # Record the LoRAs of all running requests, including those not
        # scheduled in this step, which can join a later batch.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in self.running
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state != PauseState.PAUSED_ALL:
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            # With every running seat taken,
            # MERLIN_KV_HOST_TIER__RESTORE_START_ANY_STEP keeps scanning the
            # waiting queue only to start restore copies (seatless), for at
            # most ``seatless_window`` requests in seat order; the loads it
            # starts queue behind the KV holders, in arrival order.
            seatless, seatless_window = False, 0
            seatless_started: list[Request] = []
            # True until the pass skips a
            # request: the request it looks at heads the seat queue.
            at_head = True
            self.thrash.pin_arrivals()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []
            # Waiters are rebuilt every pass from
            # the requests that reach the budget gate.
            if self.score_host_budget is not None:
                self.score_host_budget.begin_pass()

            def skip_request(from_queue: RequestQueue) -> None:
                nonlocal at_head
                at_head = False
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                holds_blocks = self._holds_kv_blocks(request_to_skip)
                if holds_blocks and seatless:
                    # Behind every holder.
                    seatless_started.append(request_to_skip)
                elif holds_blocks and from_queue is not self.kv_holding_waiting:
                    # Async loads started this step: newer than any block-holder.
                    step_started_kv_loads.append(request_to_skip)
                elif holds_blocks:
                    step_skipped_kv_holding.appendleft(request_to_skip)
                elif from_queue is self.async_kv_waiting:
                    step_skipped_async_kv.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            # The head just skipped keeps
            # one free seat (``held_seat``): later arrivals take only the
            # others, and with none left the pass only starts restore copies
            # within the seatless window, as with every seat taken.
            held_seat = 0

            def seat_held(request_id: str, cap_wait: bool = False) -> None:
                nonlocal held_seat
                plans = self.tier_plans
                if head and not held_seat:
                    held_seat = int(plans.hold_seat(request_id, cap_wait=cap_wait))

            num_async_kv_loads = 0
            max_async_kv_loads = (
                self.scheduler_config.max_async_kv_loads_per_step or float("inf")
            )
            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            # The loads-only pass of vllm#65319
            # (--max-num-inflight-kv-loads: start async loads while every seat
            # is taken or the token budget is spent) runs without the host tier
            # (tier_plans is None), as upstream has it. With the host tier a full
            # running set ends the scan unless the seatless pass below starts
            # host-tier restores instead. Its in-flight load cap and the
            # per-step load cap (#61725) apply to both.
            loads_only = False
            while True:
                # Upstream's loop condition.
                if self.tier_plans is None:
                    loads_only = (
                        len(self.running)
                        + self.num_waiting_for_streaming_input
                        - len(self.idle_streaming.seat_released)
                        >= self.max_num_active_reqs
                        or token_budget <= 0
                    )
                elif token_budget <= 0:
                    break
                # Bytes a scoring request took
                # in the previous iteration go back if a later gate skipped it,
                # before the next request is judged against the budget.
                if self.score_host_budget is not None:
                    self.score_host_budget.settle(self._score_request_scheduled)
                if loads_only:
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    if not (
                        take_async_kv
                        and self.scheduler_config.max_num_inflight_kv_loads
                        and self._pause_state == PauseState.UNPAUSED
                    ):
                        break
                    request_queue = self.async_kv_waiting
                else:
                    # The order without the pass.
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if (  # seatless: waiting only.
                        seatless or not request_queue
                    ) and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(
                            take_async_kv and not seatless
                        )
                if not request_queue or (not loads_only and input_budget <= draft_slots):
                    break
                # Scan for zero-compute work after Q.
                # Transfer eligibility and remaining work need prefix lookup.
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                # A released session's slot
                # was reset: it owns no seat until its next chunk arrives.
                num_running -= len(self.idle_streaming.seat_released)
                # A full running set ends the
                # scan unless restore copies may start seatless (0: switch off).
                # A held seat counts as taken.
                if (
                    num_running + held_seat >= self.max_num_active_reqs
                    and not seatless
                    and not loads_only
                ):
                    plans = self.tier_plans
                    seatless_window = (
                        plans.seatless_window(self._num_parked_loads())
                        if plans is not None
                        and plans.start_any_step
                        and self._pause_state == PauseState.UNPAUSED
                        else 0
                    )
                    if seatless_window <= 0:
                        break
                    seatless = self.tier_plans.seatless_pass = True
                    continue
                if seatless and (
                    seatless_window <= 0 or not self.tier_plans.restore_slot_free()
                ):
                    break

                request = request_queue.peek_request()
                request_id = request.request_id
                # With a seat free, a head
                # whose restore copy is in flight or waits for a slot keeps
                # the seat (TierPlans.hold_seat): no later arrival takes it.
                head = at_head and not seatless and self.tier_plans is not None
                if head and self.tier_plans.life is not None:
                    self.tier_plans.life.seat_head(request_id)

                ready_to_schedule = self._handle_blocked_waiting_request(request)
                if not ready_to_schedule:
                    skip_request(request_queue)
                    seat_held(request_id)
                    continue
                if seatless:  # one seat-order place.
                    seatless_window -= 1
                    if request.num_computed_tokens:
                        skip_request(request_queue)
                        continue

                if request.num_stale_output_tokens and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                # A scoring request whose
                # retained scores do not fit the host budget waits its turn.
                # The reservation is tentative: it is returned below, after the
                # loop, for every request a later gate kept out of this pass.
                if self.score_host_budget is not None and (
                    not self.score_host_budget.try_admit(request)
                ):
                    # A budget waiter keeps no prefix pin while it waits.
                    if self.kv_cache_manager.pinned_hit_blocks(request.request_id):
                        self.kv_cache_manager.release_pinned_hit(request.request_id)
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False

                # The plan gives the computed
                # tokens (B), the adopted GPU pages and the host restore slots.
                plan_hit = None
                if request.num_computed_tokens == 0 and self.tier_plans is not None:
                    plan_hit = self._admit_prefix_plan(request)
                    if plan_hit is None:
                        skip_request(request_queue)

                        seat_held(request_id, cap_wait=True)
                        continue
                if seatless and (plan_hit is None or not plan_hit[3]):
                    # No restore, no seatless start.
                    skip_request(request_queue)
                    continue
                if plan_hit is not None:
                    did_prefix_cache_lookup = True
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        load_kv_async,
                        gpu_boundary,
                    ) = plan_hit
                    num_computed_tokens = num_new_local_computed_tokens
                    window_loaded = False
                    # As below: the computed tokens after a replay rewind.
                    effective_computed_tokens = max(
                        0, num_computed_tokens - self.prefix_replay_tokens
                    )
                    connector_prefix_cache_queries = request.num_tokens - gpu_boundary
                    connector_prefix_cache_hits = num_computed_tokens - gpu_boundary
                    if self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue
                    if request.prefill_stats and request.num_preemptions <= 0:
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=gpu_boundary,
                            num_external_cached_tokens=connector_prefix_cache_hits,
                        )
                    self._set_kv_fetch_stage(
                        request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                    )
                # Get already-cached tokens.
                elif request.num_computed_tokens == 0:
                    if request.resumable and self.num_hash_lookahead_tokens:
                        # Resident KV can retain a discarded streaming token's
                        # hash. Recomputing KV must use the current token sequence.
                        request.block_hashes.clear()
                        request.update_block_hashes()
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = (
                        self.aux_output_connector.max_cache_hit(request)
                        if self.aux_output_connector is not None
                        else None
                    )
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size
                        block_aligned_local = (
                            num_new_local_computed_tokens - partial_tail
                        )
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, block_aligned_local
                            )
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        if self.prefix_replay_tokens and not (
                            ext_tokens and self._load_restores_replay_window(request)
                        ):
                            # DSV41 SWA bounded replay recomputes the hit's last
                            # window, from the block holding its first
                            # token; the sliding-window groups retire
                            # whole blocks below the window of the hit's
                            # next token. Hits end on a block boundary, or
                            # a hit ending one token short of one would
                            # retire the block the replay starts in. A load
                            # that carries the window replays nothing.
                            ext_tokens -= ext_tokens % self.block_size
                            load_kv_async = load_kv_async and ext_tokens > 0

                        if partial_tail and ext_tokens > partial_tail:
                            # Remote strictly exceeds the full local hit: drop the
                            # sub-block tail so no CoW is needed, and let the load
                            # cover it. Trim the partial block out of the local
                            # computed blocks so it is not adopted from the cache.
                            new_computed_blocks = (
                                self.kv_cache_manager.truncate_computed_blocks(
                                    new_computed_blocks, block_aligned_local
                                )
                            )
                            num_new_local_computed_tokens = block_aligned_local
                            num_external_computed_tokens = ext_tokens
                        elif partial_tail:
                            # Remote does not exceed the full local hit: keep the
                            # local sub-block tail and load nothing external.
                            num_external_computed_tokens = 0
                            # Nothing to load remotely -> not an async-load step;
                            # clearing avoids the `load_kv_async` assert below.
                            load_kv_async = False
                        else:
                            num_external_computed_tokens = ext_tokens

                        if self.aux_output_connector is not None:
                            num_external_computed_tokens = (
                                self.aux_output_connector.cap_external_hit(
                                    request,
                                    num_new_local_computed_tokens,
                                    num_external_computed_tokens,
                                )
                            )
                            load_kv_async &= num_external_computed_tokens > 0

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No external tokens back the deeper local hit, so its
                            # resume boundary would have no valid Mamba state.
                            # Reconcile to the boundary every group agrees on.
                            (
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                request.shared_prefix_boundary,
                            ) = self.kv_cache_manager.get_computed_blocks(
                                request, max_cache_hit_length
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens
                    # DSV41 SWA bounded replay: a KV load that carries the
                    # window is taken as is; any other hit no longer than the
                    # replayed window would be recomputed in full and save
                    # nothing.
                    window_loaded = bool(
                        num_external_computed_tokens
                    ) and self._load_restores_replay_window(request)
                    if (
                        not window_loaded
                        and 0 < num_computed_tokens <= self.prefix_replay_tokens
                    ):
                        new_computed_blocks = (
                            self.kv_cache_manager.empty_kv_cache_blocks
                        )
                        num_new_local_computed_tokens = 0
                        num_external_computed_tokens = 0
                        connector_prefix_cache_hits = 0
                        num_computed_tokens = 0
                        load_kv_async = False

                    # Computed tokens after the replay rewind applied later by
                    # _mark_prefix_replay; must match its calculation.
                    # Used for the encoder-input and prefill-deferral checks.
                    effective_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        effective_computed_tokens = max(
                            0, num_computed_tokens - self.prefix_replay_tokens
                        )
                    # Upstream #70473: a
                    # local hit on a block this step's forward is still filling
                    # waits a step. Skip only this request, before the budget
                    # and allocation checks, so independent requests behind it
                    # are still admitted.
                    if num_new_local_computed_tokens > 0 and (
                        self.kv_cache_manager.defers_hit(new_computed_blocks)
                    ):
                        pool = self.kv_cache_manager.block_pool
                        pool.same_step_deferrals = (
                            getattr(pool, "same_step_deferrals", 0) + 1
                        )
                        skip_request(request_queue)
                        continue
                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats and request.num_preemptions <= 0:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            num_local_cached_tokens=num_new_local_computed_tokens,
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                    self._set_kv_fetch_stage(
                        request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens
                    effective_computed_tokens = num_computed_tokens

                    if self._ec_transfer_pending(request, effective_computed_tokens):
                        skip_request(request_queue)
                        continue

                # Async loads and fully computed
                # returns may pass a spent budget; one-token returns still compute.
                if (
                    runs_step is not None
                    and not runs_step.active
                    and runs_step.prefill_budget <= 0
                    and not load_kv_async
                    and (  # exclude replay compute.
                        num_computed_tokens < request.num_tokens
                        or (
                            did_prefix_cache_lookup
                            and self.prefix_replay_tokens > 0
                            and not window_loaded
                        )
                    )
                ):
                    skip_request(request_queue)
                    continue

                # cost-aware admission: a young miss
                # behind protected pinned waiters is admitted only if it fits
                # without yielding a pin or un-hashing a block they need.
                young_miss = did_prefix_cache_lookup and self.thrash.is_young_miss(
                    request, num_computed_tokens
                )
                protected = (
                    self.thrash.protected_waiters(request) if young_miss else []
                )

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget
                pad_spec_decode = False

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if (
                    load_kv_async
                    and (
                        num_async_kv_loads >= max_async_kv_loads
                        or not self._admits_inflight_kv_load()
                    )
                ) or (loads_only and not load_kv_async):
                    # Past an async KV load limit, or needs a running slot while none
                    # is free. It waits at the head of its queue; others may admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    # Or a plan's host slots.
                    assert num_external_computed_tokens > 0 or plan_hit is not None
                    num_new_tokens = 0
                elif runs_step is not None and self.prefill_runs.defers_admission(
                    runs_step,
                    request,
                    request.num_tokens - num_computed_tokens,
                    min(token_budget, input_budget - draft_slots),
                ):
                    skip_request(request_queue)
                    continue
                elif (
                    defer_prefills
                    and effective_computed_tokens < request.num_tokens - 1
                ):
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    request_token_budget = min(token_budget, input_budget - draft_slots)
                    if did_prefix_cache_lookup:
                        # Fresh admission: local and/or sync external hit.
                        num_replay_tokens = self._mark_prefix_replay(
                            request, num_computed_tokens, window_loaded
                        )
                        num_computed_tokens -= num_replay_tokens
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    # A fully computed return has
                    # no model work yet; retain its KV and keep scanning.
                    if num_new_tokens == 0:
                        # Diagnose a stalled return once.
                        logger.warning_once(
                            "Request %s has no tokens to schedule "
                            "(state=%s, num_tokens=%d, num_computed_tokens=%d); "
                            "keeping it waiting with its KV.",
                            request.request_id,
                            request.status.name,
                            request.num_tokens,
                            num_computed_tokens,
                        )
                        skip_request(request_queue)
                        continue
                    if runs_step is not None and num_new_tokens > 1:
                        # A prefill admission takes the step's prefill cap; one
                        # token left is a decode row on the decode headroom.
                        request_token_budget = min(
                            request_token_budget, runs_step.prefill_budget
                        )

                    # Pad new decode requests to uniform spec decoding size to
                    # preserve full cudagraph for this step.
                    # Not for diffusion where draft tokens can't be padded.
                    if (
                        (self.num_spec_tokens > 0 and self.dynamic_sd_lookup is None)
                        and self.num_sampled_tokens_per_step > 0
                        and num_new_tokens == 1
                        and not prefill_scheduled
                        # a fresh one-token
                        # prompt has no prior recurrent state, so the runner
                        # keeps it a prefill and its placeholder drafts would
                        # be folded into the Mamba state; pad it only without
                        # recurrent layers.
                        and (
                            num_computed_tokens > 0
                            or (scheduled_running_reqs and not self.has_mamba_layers)
                        )
                    ):
                        padded_num_tokens = 1 + self.num_spec_tokens
                        # Pad only when there is room for the sampled token(s).
                        if (
                            num_computed_tokens
                            + padded_num_tokens
                            + self.num_sampled_tokens_per_step
                            <= self.max_model_len
                        ):
                            if padded_num_tokens > request_token_budget:
                                # Prefer to not schedule than schedule un-padded.
                                if protected:  # park, not end the scan
                                    self.thrash.park_over_budget(
                                        request, num_computed_tokens, len(protected)
                                    )
                                    skip_request(request_queue)
                                    continue
                                break
                            num_new_tokens = padded_num_tokens
                            pad_spec_decode = True

                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        if protected:  # park, not end the scan
                            self.thrash.park_over_budget(
                                request, num_computed_tokens, len(protected)
                            )
                            skip_request(request_queue)
                            continue
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0

                    # Apply Mamba alignment before encoder caps.
                    if self.need_mamba_block_aligned_split:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            if protected:  # park, not end the scan
                                self.thrash.park_over_budget(
                                    request, num_computed_tokens, len(protected)
                                )
                            # Skip requests whose
                            # Mamba block-aligned split is 0 instead of blocking
                            # shorter requests behind them in the waiting queue.
                            skip_request(request_queue)
                            continue
                        if (
                            pad_spec_decode
                            and num_new_tokens != 1 + self.num_spec_tokens
                        ):
                            # Alignment clipped the placeholder rows. The split
                            # aligns prefill chunks, but the padded tail rows are
                            # speculative positions, not prefill tokens. A padded
                            # request must keep all 1 + num_spec rows or the
                            # sampler's row count stops matching its query rows,
                            # so drop the padding instead of shortening it.
                            num_new_tokens = 1
                            pad_spec_decode = False

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                            duplicate_encoder_inputs,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=self.num_prefill_lookahead,
                        )

                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )

                    if (
                        request.has_encoder_inputs
                        and not self.scheduler_config.enable_chunked_prefill
                        and not self.is_mm_encoder_only
                        and num_new_tokens > 0
                        and num_new_tokens < request.num_tokens - num_computed_tokens
                    ):
                        # Encoder cache pressure must not split a prompt that
                        # requires full prefill. Release references acquired by hits.
                        self.encoder_cache_manager.free(request)
                        num_new_tokens = 0

                    if num_new_tokens == 0:
                        # The request cannot be scheduled. Requeue it so it does
                        # not stall the requests behind it.
                        if protected:  # park
                            self.thrash.park_over_budget(
                                request, num_computed_tokens, len(protected)
                            )
                        skip_request(request_queue)
                        continue

                # During async KV load, no forward pass is run yet.
                # Allocate speculative lookahead slots later to avoid
                # mismatching local and remote block counts.
                limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                # An admission leaves
                # parked loads the blocks they still need. A landed load's own
                # next chunk reserves nothing for the others: it then runs and
                # frees its blocks like any running request, so an older load
                # it overtakes waits for it, never for a client. Not a
                # resumable session's: it could finish its turn and park on
                # what it took.
                if (
                    not load_kv_async
                    and self._is_inflight_prefill(request)
                    and self._is_parked_load(request)
                    and not request.resumable
                ):
                    reserved_blocks = 0
                else:
                    reserved_blocks = self._inflight_prefill_reserved_blocks(
                        exclude=request, parked_only=not load_kv_async
                    )
                # The part of the reservation other requests hold claim to.
                others_reserved_blocks = reserved_blocks
                full_sequence_reserved_blocks = None
                full_sequence_lookahead_tokens = None
                if load_kv_async:
                    # An async load holds its blocks for the whole transfer with
                    # no forward progress and isn't preemptible here. Admit it
                    # only if it fits in (free - other in-flight reservations)
                    # plus its own spec decode step blocks, to avoid deadlock and
                    # predictable preemptions.
                    reserved_blocks += self._spec_decode_step_blocks
                    if seatless:  # running headroom.
                        reserved_blocks += self.tier_plans.seatless_floor(
                            len(self.running)
                        )
                    # The others' remainders gate its first draw only, as
                    # before, so its copy starts when it did. When no block
                    # can come back (nothing running or scheduled, no free
                    # pending, and under FCFS no older load to run and free
                    # first), its whole sequence must fit with the lookahead
                    # slots it is admitted without, counted as its first step
                    # after landing draws them (prompt + lookahead), else the
                    # load lands and can never take its last chunk.
                    full_sequence_reserved_blocks = 0
                    if (
                        self.num_lookahead_tokens
                        and not self.running
                        and not num_scheduled_tokens
                        and not self._blocks_will_return(request)
                        and (
                            self.policy == SchedulingPolicy.PRIORITY
                            or not self._num_parked_loads(exclude=request)
                        )
                    ):
                        full_sequence_lookahead_tokens = self.num_lookahead_tokens
                # Async loads need room
                # for their full prompt even when scheduler_reserve_full_isl
                # is off.
                full_sequence_must_fit = (
                    self.scheduler_reserve_full_isl or load_kv_async
                )

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                # Reuse token and zeroing inputs.
                allocation_kwargs = dict(
                    num_new_tokens=num_tokens_past_hit,
                    num_new_computed_tokens=num_new_local_computed_tokens,
                    new_computed_blocks=new_computed_blocks,
                    num_lookahead_tokens=effective_lookahead_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    delay_cache_blocks=load_kv_async,
                    skip_zeroing_group_ids=(
                        self.connector.get_loaded_kv_cache_group_ids(request)
                        if load_kv_async and self.connector is not None
                        else ()
                    ),
                    num_encoder_tokens=num_encoder_tokens,
                    full_sequence_must_fit=full_sequence_must_fit,
                    reserved_blocks=reserved_blocks,
                    full_sequence_reserved_blocks=full_sequence_reserved_blocks,
                    full_sequence_lookahead_tokens=full_sequence_lookahead_tokens,
                    has_scheduled_reqs=bool(self.running),
                    # Finish the shared inputs.
                )
                # Same arguments on every attempt.
                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    **allocation_kwargs,
                    evicts_needed=(
                        self.thrash.eviction_check(request, protected)
                        if protected
                        else None
                    ),
                )
                if seatless and new_blocks is None:
                    break

                kv_cache_manager = self.kv_cache_manager
                # never yield a pin for a young miss
                # behind protected waiters: it is parked instead.
                yield_for_head = new_blocks is None and not protected and (
                    # A wait frees no pin.
                    getattr(kv_cache_manager, "last_alloc_deferred", False) is not True
                    and kv_cache_manager.last_alloc_shortfall > 0
                    and (
                        kv_cache_manager.num_grace_pins > 0
                        or kv_cache_manager.num_pinned_waiters > 0
                    )
                )
                # Pin yields for a real
                # shortfall only; the retries reuse this pass's plan.
                if yield_for_head:
                    self.thrash.site("admit", request, num_computed_tokens)
                    if (
                        self.prefix_pins
                        and request.num_computed_tokens == 0
                        and kv_cache_manager.pin_waiting_hit(request) > 0
                    ):
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            # Identical allocation inputs.
                            **allocation_kwargs,
                        )
                    yield_for_head = new_blocks is None and (
                        # A retry that
                        # turned into a demotion wait (shortfall 0) yields nothing.
                        0 < kv_cache_manager.last_alloc_shortfall
                        <= kv_cache_manager.num_yieldable_blocks(
                            keep=request_id, keep_hit=new_computed_blocks.blocks
                        )
                    )
                    if (
                        yield_for_head
                        and kv_cache_manager.release_pinned_extras(
                            request_id, new_computed_blocks.blocks
                        )
                        > 0
                    ):
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request,
                            # Identical allocation inputs.
                            **allocation_kwargs,
                        )
                if (
                    yield_for_head
                    and new_blocks is None
                    and kv_cache_manager.thrash.coherent
                ):
                    new_blocks, yield_for_head = self.thrash.head_yield(
                        request,
                        num_computed_tokens,
                        new_computed_blocks.blocks,
                        num_scheduled_tokens,
                        lambda: self.kv_cache_manager.allocate_slots(
                            request,
                            # Identical allocation inputs.
                            **allocation_kwargs,
                        ),
                    )
                while (
                    yield_for_head
                    and new_blocks is None
                    # No yield for a wait.
                    and 0 < kv_cache_manager.last_alloc_shortfall
                    <= kv_cache_manager.num_yieldable_blocks(
                        keep=request_id, keep_hit=new_computed_blocks.blocks
                    )
                    and kv_cache_manager.yield_pinned_hits(keep=request_id, limit=1)
                ):
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        # Identical allocation inputs.
                        **allocation_kwargs,
                    )

                if new_blocks is None:
                    # The request cannot be scheduled.
                    # A plan that waiting cannot
                    # fit lowers its boundary next pass, never stalls.
                    # A request told to wait one step
                    # (its CoW source or Mamba checkpoint was published this step)
                    # reports a sentinel shortfall that is not a plan that fails to
                    # fit: it waits, the plan stays, and nothing is booked unfit.
                    deferred = getattr(kv_cache_manager, "last_alloc_deferred", False) is True
                    if (
                        plan_hit is not None
                        and kv_cache_manager.last_alloc_shortfall
                        and not deferred
                    ):
                        # Parked loads
                        # will run and free their blocks as running requests
                        # do, and the plan's own need is measured without
                        # their reservations: a reservation alone never
                        # lowers a plan.
                        self.tier_plans.note_unfit(
                            request,
                            shortfall=self._own_shortfall(others_reserved_blocks),
                            num_running=len(self.running)
                            + self._num_parked_loads(exclude=request)
                            # A parked streaming session frees nothing until
                            # its client acts, so it is no progress.
                            + any(
                                other is not request
                                and other.status
                                != RequestStatus.WAITING_FOR_STREAMING_REQ
                                and self._holds_kv_blocks(other)
                                for other in self.requests.values()
                            ),
                        )
                    # Nothing runs or was scheduled, so no free is coming: a
                    # request short by more than every other block held would
                    # wait here forever.
                    if (
                        not deferred
                        and not self.running
                        and not num_scheduled_tokens
                        # An async load
                        # with no host-tier plan (that path lowers the plan
                        # instead) errors when it can never fit, as it did
                        # after its load before.
                        and (not load_kv_async or plan_hit is None)
                        and self._kv_dead_end(
                            request,
                            reserved_blocks=kv_cache_manager.last_alloc_shortfall
                            - self._own_shortfall(others_reserved_blocks),
                        )
                    ):
                        if request.has_encoder_inputs:
                            self.encoder_cache_manager.free(request)
                        skip_request(request_queue)
                        continue

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    # A landed load short
                    # of more than its estimated remainder keeps the
                    # difference reserved until it runs, so later admissions
                    # cannot take it either.
                    if (
                        not load_kv_async
                        and self._is_inflight_prefill(request)
                        and self._is_parked_load(request)
                        and kv_cache_manager.last_alloc_shortfall > 0
                        and not kv_cache_manager.last_alloc_demotion_wait
                        and not deferred
                    ):
                        self._note_parked_shortfall(
                            request, others_reserved_blocks
                        )
                    # A landed load that cannot take its next chunk while
                    # nothing can free a block would hold the queue for ever:
                    # give its blocks back to the prefix cache and admit it
                    # again from there.
                    if (
                        not self.running
                        and not num_scheduled_tokens
                        and not load_kv_async
                        and self._landed_load_cannot_progress(request)
                    ):
                        self._release_landed_load(request)
                        skip_request(request_queue)
                        continue
                    # Skip only the deferred request so independent waiting
                    # requests behind it can still be admitted this step.
                    defers_hit = getattr(kv_cache_manager, "defers_hit", None)
                    if (
                        deferred
                        and defers_hit is not None
                        and defers_hit(new_computed_blocks) is True
                    ):
                        skip_request(request_queue)
                        continue
                    if young_miss:
                        # A young miss that does not fit, or that the eviction
                        # check vetoed, does not hold the head of the line.
                        if protected:
                            why = (
                                "evict"
                                if kv_cache_manager.last_alloc_evicts_needed
                                else "hits"
                            )
                        else:
                            why = "nofit"
                        self.thrash.park(
                            request, why, num_computed_tokens, len(protected)
                        )
                        skip_request(request_queue)
                        continue
                    break

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    defer_load = (
                        load_kv_async
                        and self.defer_async_loads
                        and self.sched_step_seq > self.processed_step_seq
                    )
                    if defer_load:
                        request.last_sched_seq = self.sched_step_seq
                        self.deferred_loads[request_id] = (
                            self.sched_step_seq,
                            num_external_computed_tokens,
                            connector_prefix_cache_queries,
                            connector_prefix_cache_hits,
                        )
                    else:
                        self.connector.update_state_after_alloc(
                            request,
                            self.kv_cache_manager.get_blocks(request_id),
                            num_external_computed_tokens,
                        )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                        and not defer_load
                    ):
                        preempted = request.num_preemptions > 0
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=preempted,
                            # The connector knows the tier only after the load
                            # plan above exists.
                            hits_by_source=(
                                self.connector.get_external_cache_hit_sources(
                                    request, connector_prefix_cache_hits
                                )
                                if connector_prefix_cache_hits and not preempted
                                else None
                            ),
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request, num_new_local_computed_tokens
                    )

                if load_kv_async:
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    self._kv_transfer_req_ids.add(request.request_id)
                    num_async_kv_loads += 1
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(
                            request, num_computed_tokens
                        )
                    # With the host tier,
                    # parked loads stay in _inflight_prefills, summed on demand
                    # (_parked_extra and the parked-only sums read the set);
                    # without it their reservations are cached (vllm#65285).
                    if self.tier_plans is None:
                        self._reserve_parked(request)
                    else:
                        self._inflight_prefills.add(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    self._skip_ring_clear_block_ids.update(
                        self.kv_cache_manager.get_ring_block_ids(request.request_id)
                    )
                    skip_request(request_queue)
                    # Its copy just started.
                    seat_held(request.request_id)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                if did_prefix_cache_lookup:
                    cache_thrash.emit("admit", req=request_id, hit=num_computed_tokens)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                if self.collect_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                input_budget -= num_new_tokens + draft_slots
                if runs_step is not None:
                    runs_step.note_admitted(request, num_new_tokens, num_computed_tokens)
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                self._set_kv_fetch_stage(request, None)
                self._parked_extra.pop(request, None)
                drafts_needed = drafts_needed or not self._drafts_unused(
                    request, num_computed_tokens, num_new_tokens
                )
                if pad_spec_decode:
                    assert num_new_tokens == 1 + self.num_spec_tokens
                    scheduled_spec_decode_tokens[request_id] = [
                        -1
                    ] * self.num_spec_tokens
                # Track requests still prefilling after this chunk. A promoted load
                # also stays tracked until _update_after_schedule drops it.
                if (
                    num_computed_tokens + num_new_tokens < request.num_tokens
                    or request in self._parked_reservations
                ):
                    self._inflight_prefills.add(request)
                self._unreserve_parked(request)
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    if iteration_details is not None:
                        num_scheduled_encoder_inputs += len(encoder_inputs_to_schedule)
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    self._allocate_encoder_inputs(
                        request,
                        (encoder_inputs_to_schedule or [])
                        + external_load_encoder_input,
                        duplicate_encoder_inputs,
                    )

            # Bytes taken in this pass by a
            # request that no later gate scheduled go back.
            if self.score_host_budget is not None:
                self.score_host_budget.settle(self._score_request_scheduled)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if step_skipped_async_kv:
                self.async_kv_waiting.prepend_requests(step_skipped_async_kv)
            if seatless:  # behind every holder.
                for started in seatless_started:
                    self.kv_holding_waiting.add_request(started)
                self.tier_plans.seatless_pass = False
            # No plan lease outlives a pass.
            if self.tier_plans is not None:
                self.tier_plans.release_pending()

            # Whoever is still waiting keeps its prefix-cache hit.
            self._pin_waiting_hits()

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        if runs_step is not None:
            self.prefill_runs.end_step(self, runs_step)

        assert token_budget >= 0
        assert input_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(
            self.running
        )

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in scheduled_new_reqs
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
                iteration_details=iteration_details,
            )

        if iteration_details is not None:
            # Decode requests are counted in _make_cached_request_data()
            # Other scheduled requests - including new requests - are prefill
            iteration_details.num_prefill_requests = (
                len(num_scheduled_tokens) - iteration_details.num_decode_requests
            )
            iteration_details.num_prefill_tokens = (
                total_num_scheduled_tokens - iteration_details.num_decode_tokens
            )
            iteration_details.num_encoder_inputs = num_scheduled_encoder_inputs
            iteration_details.num_encoder_output_tokens = (
                self.max_num_encoder_input_tokens - encoder_compute_budget
            )
            if self.observability_config.enable_logging_iteration_details:
                iteration_details.scheduled_workload = make_scheduled_workload(
                    scheduled_new_reqs, scheduled_running_reqs, num_scheduled_tokens
                )

        # Mamba boundary states must be handed off with exact block ids;
        # they cannot be reconstructed from a connector's append-only block
        # table. Drained every step so stale offers cannot accumulate.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()

        kv_connector_block_state = None
        if self.connector is not None:
            # Any request scheduled this step can become a connector job now,
            # not only the ones that were allocated blocks: a store save lands
            # on the step that fills a block, which allocated none.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(
                req_id for req_id in boundary_state_offloads if req_id in self.requests
            )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        kv_cache_block_copies, cow_retained_blocks = (
            self.kv_cache_manager.take_kv_cache_block_copies()
        )
        if kv_cache_block_copies:
            # The copies run with this step's execution; the first non-empty
            # step at or after it gets seq `sched_step_seq + 1` (0-token steps
            # do not advance the seq), and its completion implies the copies
            # have run.
            self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
        pending_kv_cache_block_copies = kv_cache_block_copies or None

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]
        # The gate keeps a suffix step only
        # when every drafting request is confident; otherwise DFlash2's K.
        suffix_step = False
        if suffix_gate is not None:
            # The requests that get drafts from this step: no prefill left
            # after it (the rule _update_after_schedule applies below).
            suffix_drafting = [
                r
                for req_id, n in num_scheduled_tokens.items()
                if (r := self.requests[req_id]).num_computed_tokens + n
                >= r.num_tokens + r.num_output_placeholders
            ]
            if not drafts_needed:  # the worker proposes none (K=0)
                suffix_drafting = []
            num_spec_tokens_to_schedule, suffix_step = suffix_gate.step_kind(
                num_spec_tokens_to_schedule, len(self.running), suffix_drafting
            )
            suffix_gate.end_step(
                self.current_step,
                suffix_step,
                suffix_drafting,
                scheduled_spec_decode_tokens,
                self.requests,
            )
        # Per-step verify width W in {4, K_max+1}
        # with B * W <= 32 (no-op unless MERLIN_HY4_ADAPTIVE_K=1).
        hy41_ak = getattr(self, "hy41_adaptive_k", None)
        if hy41_ak is not None and num_spec_tokens_to_schedule > 0 and drafts_needed:
            ak_drafting = [
                r
                for req_id, n in num_scheduled_tokens.items()
                if (r := self.requests[req_id]).num_computed_tokens + n
                >= r.num_tokens + r.num_output_placeholders
            ]
            if ak_drafting:
                num_spec_tokens_to_schedule = hy41_ak.choose(ak_drafting) - 1

        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            iteration_details=iteration_details,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_cache_events=self.encoder_cache_manager.take_events() or None,
            encoder_cache_epoch=self._encoder_cache_epoch,
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            # Drained every step, never gated on KV zeroing.
            new_ring_block_ids_to_clear=self._get_new_ring_block_ids_to_clear(),
            has_sync_kv_loads=has_sync_kv_loads,
            has_pending_kv_transfers=bool(self._kv_transfer_req_ids),
            kv_cache_block_copies=pending_kv_cache_block_copies,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
            scheduler_step=self.current_step,
            merlin_suffix_step=suffix_step,
        )

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        # Exact H_run for the write-back walker:
        # the next step's block need of the running requests, before
        # _update_after_schedule advances them.
        if self.kv_cache_manager.running_headroom_hook is not None:
            self.kv_cache_manager.running_headroom_hook(
                self.kv_cache_manager.coordinator,
                self.kv_cache_manager.empty_kv_cache_blocks.blocks,
                self.running,
                num_scheduled_tokens,
                token_budget=self.max_num_scheduled_tokens,
                max_model_len=self.max_model_len,
                num_spec_tokens=self.num_spec_tokens,
                num_lookahead_tokens=self.num_lookahead_tokens,
                sampled_per_step=self.num_sampled_tokens_per_step,
                long_prefill_threshold=long_prefill_token_threshold,
                # Next step's full budgets, not this step's remainder.
                input_budget=self.scheduler_config.max_num_batched_tokens,
                draft_slots=draft_slots,
                # Parked KV-holding waiters (a streaming
                # session) resume writing into their own tables.
                kv_holders=tuple(self.kv_holding_waiting),
            )

        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = (
                self.aux_output_connector.build_connector_meta(
                    scheduler_output, self.requests
                )
            )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        if (
            self.skip_idle_steps
            and not total_num_scheduled_tokens
            and not self._has_decode_awaiting_cadence()
        ):
            self._idle_step = scheduler_output
        return scheduler_output

    def _build_kv_connector_meta(
        self, connector: KVConnectorBase_V1, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        return connector.build_connector_meta(scheduler_output)

    def _get_new_ring_block_ids_to_clear(self) -> list[int] | None:
        """Ring claims of this step whose tag words the worker clears.
        Unconditional (not under needs_kv_cache_zeroing); only blocks an async
        KV load is about to write are left out."""
        ids = self.kv_cache_manager.take_new_ring_block_ids()
        if self._skip_ring_clear_block_ids:
            skip = self._skip_ring_clear_block_ids
            ids = [b for b in ids if b not in skip]
            skip.clear()
        return ids or None

    def _get_new_block_ids_to_zero(self) -> list[int] | None:
        # Drain new attention block ids every step so the manager-side list
        # does not grow unbounded; only kv-cache zeroing consumes them.
        new_block_ids_to_zero = self.kv_cache_manager.take_new_block_ids()
        if not self.needs_kv_cache_zeroing:
            return None
        return new_block_ids_to_zero or None

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        """Preempt a request and put it back to the waiting queue.

        NOTE: The request should be popped from the running queue outside of this
        method.

        drop_stale_output: drop (rather than deliver) any in-flight output; used
        by reset_prefix_cache, whose same-step resume would otherwise deliver
        tokens out of order, and for connectors with a pending KV hand-off,
        which the preemption's block free would leave without valid KV.
        """
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        # A preempted prefix is a restore unit,
        # recorded before its blocks are freed.
        record_preempted = getattr(self.connector, "record_preempted", None)
        if record_preempted is not None:
            record_preempted(request)
        # Lifecycle (preempt grace); absent
        # without the tier.
        tier_preempted = getattr(
            getattr(self.connector, "scheduler_manager", None),
            "tier_preempted",
            None,
        )
        if tier_preempted is not None:
            tier_preempted(request)
        self._free_request_blocks(request)
        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        if request.spec_token_ids:
            request.spec_token_ids = []
        # Async scheduling: mark all in-flight output as stale. Its tokens are
        # still delivered on return (dropping them would perturb spec-decode
        # acceptance) but must not mutate the reset counters; each step drains
        # its share in update_from_output. num_in_flight_tokens already
        # includes any undrained stale share, so assign rather than accumulate.
        # An undrained drop-mode share stays dropped: its positions have
        # already been resampled.
        request.drop_stale_output = drop_stale_output or (
            request.drop_stale_output and request.num_stale_output_tokens > 0
        )
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0
        request.num_preemptions += 1
        if self.collect_stats:
            self._num_preempted_reqs += 1
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)
        self.reset_preempted_req_ids.add(request.request_id)

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        # Advance the number of computed tokens for the request AFTER
        # the request is scheduled.
        # 1. The scheduler_output of the current step has to include the
        #    original number of scheduled tokens to determine input IDs.
        # 2. Advance the number of computed tokens here allowing us to
        #    schedule the prefill request again immediately in the next
        #    scheduling step.
        # 3. If some tokens (e.g. spec tokens) are rejected later, the number of
        #    computed tokens will be adjusted in update_from_output.
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        for req_id, num_scheduled_token in num_scheduled_tokens.items():
            request = self.requests[req_id]
            request.num_computed_tokens += num_scheduled_token
            request.num_in_flight_tokens += num_scheduled_token
            if self.defer_block_free:
                # Record the in-flight step, to fence deferred block freeing.
                request.last_sched_seq = self.sched_step_seq
            request.is_prefill_chunk = request.num_computed_tokens < (
                request.num_tokens + request.num_output_placeholders
            )
            scheduler_output.has_structured_output_requests |= (
                request.use_structured_output and not request.is_prefill_chunk
            )
            # Drop from the in-flight-prefill set once it's no longer prefilling.
            if not request.is_prefill_chunk:
                self._inflight_prefills.discard(request)
                # Respect the worker sampled-token
                # relay interval in synchronous PP decoding too.
                request.next_decode_eligible_step = (
                    self.current_step + self.decode_stagger
                )
            # Safe before the step runs: a freed entry stays in the worker's
            # cache until a later step evicts it, and the worker runs steps
            # in order.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

        # Clear the finished and preempted request IDs.
        # NOTE: We shouldn't just clear() here because it will also affect
        # the scheduler output.
        self.finished_req_ids = set()
        self.reset_preempted_req_ids = set()

    def _update_request_as_session(
        self, session: Request, update: StreamingUpdate
    ) -> bool:
        """Updates the waiting session with the next streaming update.

        Discards the last sampled output token from the prior input chunk.
        Returns False if the update was dropped for exceeding max_model_len.
        """
        new_num_tokens = session.num_tokens - 1 + len(update.prompt_token_ids or ())
        if new_num_tokens + self.num_sampled_tokens_per_step > self.max_model_len:
            logger.warning(
                "Dropping streaming update for request %s: session would "
                "exceed max_model_len=%d.",
                session.request_id,
                self.max_model_len,
            )
            self.dropped_streaming_updates.append(session)
            return False

        # Keep all output tokens but the final sampled one.
        keep_end = session.num_tokens - 1
        assert keep_end >= session.num_computed_tokens
        del session._all_token_ids[keep_end:]
        del session.block_hashes[keep_end // self.hash_block_size :]
        session._output_token_ids.clear()
        assert session.prompt_token_ids is not None
        # Extend prompt with kept output tokens.
        extend_from_slice(
            session.prompt_token_ids,
            session._all_token_ids,
            session.num_prompt_tokens,
            keep_end,
        )

        if update.mm_features:
            base = session.num_tokens
            for mm_feature in update.mm_features:
                mm_feature.mm_position = replace(
                    mm_feature.mm_position, offset=mm_feature.mm_position.offset + base
                )
            session.mm_features.extend(update.mm_features)

        session._all_token_ids.extend(update.prompt_token_ids or ())
        session.prompt_token_ids.extend(update.prompt_token_ids or ())
        # Update block hashes for the new tokens.
        session.update_block_hashes()
        session.num_prompt_tokens = len(session.prompt_token_ids)
        session.arrival_time = update.arrival_time
        session.sampling_params = update.sampling_params
        session.prefix_cache_hit_limit = session.get_prefix_cache_hit_limit()
        session.max_tokens = update.max_tokens
        if session.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            self.num_waiting_for_streaming_input -= 1
            # Resumed: it takes a seat again.
            self.idle_streaming.seat_released.discard(session.request_id)
            if session.resume_needs_rewind:
                # Parked holding its blocks; after the rewind it holds none.
                self.kv_holding_waiting.remove_requests([session])
                self.deferred_waiting.discard(session)
                self._rewind_session(session)
                self.waiting.add_request(session)
        session.status = RequestStatus.WAITING
        # Stopped with this chunk already queued: update_from_output enqueues it.
        if session.resume_needs_rewind:
            self._rewind_session(session)
        self._refresh_queued_workload(session)

        if self.collect_stats:
            session.record_event(EngineCoreEventType.QUEUED)
        return True

    def _emit_dropped_streaming_updates(
        self, outputs: dict[int, list[EngineCoreOutput]]
    ) -> None:
        # End the reply to each dropped update with an empty turn.
        for req in self.dropped_streaming_updates:
            outputs[req.client_index].append(
                EngineCoreOutput(req.request_id, [], finish_reason=FinishReason.LENGTH)
            )
        self.dropped_streaming_updates.clear()

    def _make_cached_request_data(
        self,
        running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        spec_decode_tokens: dict[str, list[int]],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        iteration_details: IterationDetails | None = None,
    ) -> CachedRequestData:
        req_ids: list[str] = []
        new_token_ids: list[list[int]] = []
        new_block_ids: list[tuple[list[int], ...] | None] = []
        num_computed_tokens: list[int] = []
        num_output_tokens: list[int] = []

        for req in running_reqs:
            req_id = req.request_id
            req_ids.append(req_id)
            is_prefill = req.is_prefill_chunk
            # NOTE: In PP+async scheduling, we consume token ids via a direct GPU
            # broadcast path (`input_batch.prev_sampled_token_ids`), so we can
            # omit this payload.
            if self.use_pp and not self.scheduler_config.async_scheduling:
                # When using PP, the scheduler sends the sampled tokens back,
                # because there's no direct communication between the first-
                # stage worker and the last-stage worker. Otherwise, we don't
                # need to send the sampled tokens back because the model runner
                # will cache them.
                num_tokens = num_scheduled_tokens[req_id] - len(
                    spec_decode_tokens.get(req_id, ())
                )
                token_ids = req.all_token_ids[
                    req.num_computed_tokens : req.num_computed_tokens + num_tokens
                ]
                new_token_ids.append(token_ids)
            new_block_ids.append(
                req_to_new_blocks[req_id].get_block_ids(allow_none=True)
            )
            num_computed_tokens.append(req.num_computed_tokens)
            num_output_tokens.append(
                req.num_output_tokens + req.num_output_placeholders
            )
            if iteration_details is not None and not is_prefill:
                # Count decode requests here; all other scheduled reqs are prefills
                iteration_details.num_decode_requests += 1
                iteration_details.num_decode_tokens += num_scheduled_tokens[req_id]

        return CachedRequestData(
            req_ids=req_ids,
            new_token_ids=new_token_ids,
            new_block_ids=new_block_ids,
            num_computed_tokens=num_computed_tokens,
            num_output_tokens=num_output_tokens,
        )

    def _reject_on_encoder_cache_embed_mismatch(
        self,
        request: Request,
        input_id: int,
        identifier: str,
        cached_num_encoder_embeds: int,
        requested_num_encoder_embeds: int,
    ) -> bool:
        if cached_num_encoder_embeds == requested_num_encoder_embeds:
            return False
        logger.warning(
            "Encoder cache entry for multimodal identifier %r holds %d "
            "embeddings, but request %s input %d expects %d. A client-provided "
            "multimodal UUID may have been reused for different content.",
            identifier,
            cached_num_encoder_embeds,
            request.request_id,
            input_id,
            requested_num_encoder_embeds,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return True

    def _reject_on_missing_encoder_input(self, request: Request, input_id: int) -> bool:
        """Fail a request whose item would be encoded here with no input.

        A metadata-only item (the consumer side of EPD) can only be served from
        the EC connector or from transferred KV. When neither covers it, such as
        an EC miss or a KV consumer recomputing a failed load, scheduling a
        local encode would hand the model no pixels and kill the engine core.
        """
        mm_config = self.vllm_config.model_config.multimodal_config
        if (
            mm_config is None
            or not mm_config.allow_missing_mm_embeddings
            or self.is_encoder_decoder
        ):
            return False
        if self._ec_metadata_resolver is None:
            self._ec_metadata_resolver = PlaceholderMetadataResolver(
                self.vllm_config.model_config
            )
        feature = request.mm_features[input_id]
        if self._ec_metadata_resolver.has_encoder_input(feature):
            return False
        logger.warning(
            "Request %s input %d (identifier %r) has only placeholder metadata "
            "and neither the EC connector nor transferred KV covers it; failing "
            "the request instead of encoding it with no input.",
            request.request_id,
            input_id,
            feature.identifier,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return True

    def _allocate_encoder_inputs(
        self,
        request: Request,
        input_ids: list[int],
        duplicate_input_ids: list[int],
    ) -> None:
        for input_id in input_ids:
            self.encoder_cache_manager.allocate(request, input_id)
            if self.ec_connector is not None:
                self.ec_connector.update_state_after_alloc(request, input_id)

        for input_id in duplicate_input_ids:
            self.encoder_cache_manager.check_and_update_cache(request, input_id)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        """Determine which encoder inputs need to be scheduled in the current step,
        and update `num_new_tokens` and encoder token budget accordingly.

        An encoder input will be scheduled if:
        - Its output tokens overlap with the range of tokens being computed
        in this step, i.e.,
        [num_computed_tokens, num_computed_tokens + num_new_tokens).
        - It is not already computed and stored in the encoder cache.
        - It is not exist on remote encoder cache (via ECConnector)
        - There is sufficient encoder token budget to process it.
        - The encoder cache has space to store it.

        If an encoder input cannot be scheduled due to cache or budget
        limitations, the method adjusts `num_new_tokens` to schedule only the
        decoder tokens up to just before the unschedulable encoder input.

        Note that num_computed_tokens includes both locally cached
        blocks and externally cached blocks (via KVConnector).
        """
        if num_new_tokens == 0 or not request.has_encoder_inputs:
            return [], num_new_tokens, encoder_compute_budget, [], []
        encoder_inputs_to_schedule: list[int] = []
        mm_features = request.mm_features
        assert mm_features is not None
        assert len(mm_features) > 0
        external_load_encoder_input = []
        duplicate_encoder_inputs = []

        # NOTE: since scheduler operates on the request level (possibly with
        # multiple encoder inputs per request), we need to create temporary
        # trackers for accounting at the encoder input level.
        mm_hashes_to_schedule: dict[str, int] = {}
        num_embeds_to_schedule = 0

        encoder_window_end = (
            num_computed_tokens + num_new_tokens + shift_computed_tokens
        )
        lo, hi = get_mm_features_in_window(
            mm_features,
            start=num_computed_tokens,
            end=encoder_window_end,
        )
        # For encoder-decoder, all inputs sit at start_pos=0, so lo=0 always.
        if self.is_encoder_decoder:
            lo = 0

        cached_inputs = set()
        if (
            self.ec_connector is not None
            and request.ec_transfer_params
            and not self.is_encoder_decoder
        ):
            cached_inputs = {
                i
                for i in range(lo, hi)
                if self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                == request.get_num_encoder_embeds(i)
            }

        for i in range(lo, hi):
            mm_feature = mm_features[i]
            start_pos = mm_feature.mm_position.offset
            num_encoder_tokens = mm_feature.mm_position.length
            num_encoder_embeds = mm_feature.mm_position.get_num_embeds()
            item_identifier = mm_feature.identifier

            if self.is_encoder_decoder and num_computed_tokens > 0:
                assert start_pos == 0, (
                    "Encoder input should be processed at the beginning of "
                    "the sequence when encoder-decoder models are used."
                )
                # Encoder input has already been computed
                # The calculation here is a bit different. We don't turn encoder
                # output into tokens that get processed by the decoder and
                # reflected in num_computed_tokens. Instead, start_pos reflects
                # the position where we need to ensure we calculate encoder
                # inputs. This should always be 0 to ensure we calculate encoder
                # inputs before running the decoder.  Once we've calculated some
                # decoder tokens (num_computed_tokens > 0), then we know we
                # already calculated encoder inputs and can skip here.
                continue

            # If no encoder input chunking is allowed, we do not want to
            # partially schedule a multimodal item. If the scheduled range would
            # only cover part of the mm input, roll back to before the mm item.
            if (
                self.scheduler_config.disable_chunked_mm_input
                and not self.is_encoder_decoder
                and (num_computed_tokens + num_new_tokens)
                < (start_pos + num_encoder_tokens)
            ):
                if num_computed_tokens < start_pos:
                    # Account for EAGLE shift when rolling back to avoid
                    # encoder cache miss. This ensures the scheduled range
                    # stops before start_pos even with the shift.
                    num_new_tokens = max(
                        0, start_pos - (num_computed_tokens + shift_computed_tokens)
                    )
                else:
                    # The chunk starts on or inside the item (a prefix cache hit
                    # can end inside it), so there is nothing to roll back to.
                    # Schedule nothing until the rest of the item fits.
                    num_new_tokens = 0
                break

            if not self.is_encoder_decoder:
                # We are not using the encoder cache for encoder-decoder models,
                # yet.
                if item_identifier in mm_hashes_to_schedule:
                    scheduled_num_encoder_embeds = mm_hashes_to_schedule[
                        item_identifier
                    ]
                    if self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        scheduled_num_encoder_embeds,
                        num_encoder_embeds,
                    ):
                        return [], 0, encoder_compute_budget, [], []
                    # The same encoder input has already been scheduled in the
                    # current step.
                    duplicate_encoder_inputs.append(i)
                    continue

                cached_num_encoder_embeds = (
                    self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                )
                if cached_num_encoder_embeds is not None and (
                    self._reject_on_encoder_cache_embed_mismatch(
                        request,
                        i,
                        item_identifier,
                        cached_num_encoder_embeds,
                        num_encoder_embeds,
                    )
                ):
                    return [], 0, encoder_compute_budget, [], []

                if self.encoder_cache_manager.check_and_update_cache(request, i):
                    # The encoder input is already computed and cached from a
                    # previous step.
                    continue

            start_idx_rel = max(0, num_computed_tokens - start_pos)
            end_idx_rel = min(num_encoder_tokens, encoder_window_end - start_pos)
            curr_embeds_start, curr_embeds_end = (
                mm_feature.mm_position.get_embeds_indices_in_range(
                    start_idx_rel, end_idx_rel
                )
            )
            if curr_embeds_start == curr_embeds_end:
                continue

            # Earlier allocations may evict a runner hit. If the connector
            # still needs to fetch it, retry admission on the next step.
            needs_readmission = (
                i in cached_inputs
                and self.ec_connector is not None
                and self.ec_connector.requires_encoder_cache_readmission(request, i)
            )
            if needs_readmission or not self.encoder_cache_manager.can_allocate(
                request, i, encoder_compute_budget, num_embeds_to_schedule
            ):
                # The encoder cache is full or the encoder budget is exhausted.
                # NOTE(woosuk): We assume that the encoder input tokens should
                # be processed altogether, as the encoder usually uses
                # bidirectional attention.
                if num_computed_tokens < start_pos:
                    # We only schedule the decoder tokens just before the
                    # encoder input. No drafter shift here: its read-ahead into
                    # this unencoded input falls back to token embeddings.
                    num_new_tokens = min(
                        num_new_tokens, start_pos - num_computed_tokens
                    )
                else:
                    # Because of prefix caching, num_computed_tokens is greater
                    # than start_pos even though its encoder input is not
                    # available. In this case, we can't schedule any token for
                    # the request in this step.
                    num_new_tokens = 0
                break

            if self.ec_connector is not None and self.ec_connector.has_cache_item(
                item_identifier
            ):
                mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
                external_load_encoder_input.append(i)
                num_embeds_to_schedule += num_encoder_embeds
                continue

            if self._reject_on_missing_encoder_input(request, i):
                return [], 0, encoder_compute_budget, [], []

            num_embeds_to_schedule += num_encoder_embeds
            encoder_compute_budget -= num_encoder_embeds
            mm_hashes_to_schedule[item_identifier] = num_encoder_embeds
            encoder_inputs_to_schedule.append(i)

        return (
            encoder_inputs_to_schedule,
            num_new_tokens,
            encoder_compute_budget,
            external_load_encoder_input,
            duplicate_encoder_inputs,
        )

    def get_grammar_bitmask(
        self, scheduler_output: SchedulerOutput
    ) -> GrammarOutput | None:
        # Collect list of scheduled request ids that use structured output.
        # The corresponding rows of the bitmask will be in this order.
        if not scheduler_output.has_structured_output_requests:
            return None

        structured_output_request_ids = [
            req_id
            for req_id in scheduler_output.num_scheduled_tokens
            if (req := self.requests.get(req_id))
            and (req.use_structured_output and not req.is_prefill_chunk)
        ]
        if not structured_output_request_ids:
            return None

        bitmask = self.structured_output_manager.grammar_bitmask(
            self.requests,
            structured_output_request_ids,
            scheduler_output.scheduled_spec_decode_tokens,
        )
        return GrammarOutput(structured_output_request_ids, bitmask)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        # A step with tokens can make schedule() produce work again.
        if (
            scheduler_output.total_num_scheduled_tokens
            or scheduler_output is self._idle_step
        ):
            self._idle_step = None
        sampled_token_ids = model_runner_output.sampled_token_ids
        logprobs = model_runner_output.logprobs
        prompt_logprobs_dict = model_runner_output.prompt_logprobs_dict
        prompt_token_id_logprobs_dict = (
            model_runner_output.prompt_token_id_logprobs_dict
        )
        num_scheduled_tokens = scheduler_output.num_scheduled_tokens
        num_drafted_tokens_per_req = model_runner_output.num_drafted_tokens_per_req
        num_verified_tokens_per_req = model_runner_output.num_verified_tokens_per_req
        pooler_outputs = model_runner_output.pooler_output
        num_nans_in_logits = model_runner_output.num_nans_in_logits
        kv_connector_output = model_runner_output.kv_connector_output
        ec_connector_output = model_runner_output.ec_connector_output
        cudagraph_stats = model_runner_output.cudagraph_stats

        # Every GPU write enqueued by this and earlier steps has completed, so it is
        # safe to return deferred-free blocks to the pool.
        if self.defer_block_free and scheduler_output.total_num_scheduled_tokens > 0:
            self.processed_step_seq += 1
            self._drain_deferred_frees()
            self._drain_deferred_loads()

        perf_stats: PerfStats | None = None
        if self.perf_metrics and self.perf_metrics.is_enabled():
            perf_stats = self.perf_metrics.get_step_perf_stats_per_gpu(scheduler_output)

        outputs: dict[int, list[EngineCoreOutput]] = defaultdict(list)
        # Updates dropped on arrival precede outputs of any later update.
        self._emit_dropped_streaming_updates(outputs)
        spec_decoding_stats: SpecDecodingStats | None = None
        # The kind of the drafts verified here.
        suffix_gate = getattr(self, "suffix_gate", None)
        suffix_verify = (
            suffix_gate.verified_kind(scheduler_output.scheduler_step)
            if suffix_gate is not None
            else None
        )

        failed_kv_load_req_ids: set[str] = set()
        if kv_connector_output and kv_connector_output.failed_recving:
            failed_kv_load_req_ids.update(
                self._handle_failed_recving(kv_connector_output.failed_recving)
            )
        if kv_connector_output and kv_connector_output.invalid_block_ids:
            # These blocks contain externally computed tokens that failed to
            # load. Identify affected requests and adjust their computed token
            # count to trigger recomputation of the invalid blocks.
            failed_kv_load_req_ids.update(
                self._handle_invalid_blocks(
                    kv_connector_output.invalid_block_ids,
                    num_scheduled_tokens,
                )
            )
        if kv_connector_output and kv_connector_output.mrope_position_deltas:
            # Record before the loop below can finish (and free) a request.
            for req_id, delta in kv_connector_output.mrope_position_deltas.items():
                if (request := self.requests.get(req_id)) is not None:
                    request.mrope_position_delta = delta
        # NOTE(woosuk): As len(num_scheduled_tokens) can be up to 1K or more,
        # the below loop can be a performance bottleneck. We should do our best
        # to avoid expensive operations inside the loop.
        stopped_running_reqs: set[Request] = set()
        stopped_preempted_reqs: set[Request] = set()
        # Stopped resumable requests to re-enqueue, in output order.
        continuing_reqs: list[Request] = []
        # The worker's output order follows its batch, not num_scheduled_tokens.
        req_indices = {
            req_id: i for i, req_id in enumerate(model_runner_output.req_ids)
        }
        for req_id, num_tokens_scheduled in num_scheduled_tokens.items():
            assert num_tokens_scheduled > 0
            request = self.requests.get(req_id)
            output_is_stale = False
            if request is not None:
                request.num_in_flight_tokens -= num_tokens_scheduled
                # Drain any stale share (see _preempt_request) in lockstep.
                if request.num_stale_output_tokens > 0:
                    output_is_stale = True
                    request.num_stale_output_tokens -= num_tokens_scheduled
                    assert request.num_stale_output_tokens >= 0
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
                # skip failed or rescheduled requests from KV load failure
                continue
            if request is None or request.is_finished():
                # The request is already finished. This can happen if the
                # request is aborted while the model is executing it (e.g.,
                # in pipeline parallelism or in async scheduling).
                # NOTE(Kuntai): When delay_free_blocks=True (for async KV
                # cache transfer in KV connector), the aborted request will not
                # be set to None (in order to finish async KV transfer).
                # In this case, we use is_finished() to check.
                continue

            # Drop-mode stale output (same-step resume) is discarded entirely.
            if output_is_stale and request.drop_stale_output:
                continue

            req_index = req_indices[req_id]
            generated_token_ids = (
                sampled_token_ids[req_index] if sampled_token_ids else []
            )

            scheduled_spec_token_ids = (
                scheduler_output.scheduled_spec_decode_tokens.get(req_id)
            )
            if (not output_is_stale and request.num_output_placeholder_steps > 0) and (
                generated_token_ids or scheduled_spec_token_ids
            ):
                # Not a prefill chunk, so this step added placeholders.
                request.num_output_placeholder_steps -= 1
            if scheduled_spec_token_ids and (
                generated_token_ids or self.num_sampled_tokens_per_step == 0
            ):
                if num_drafted_tokens_per_req is not None:
                    assert num_verified_tokens_per_req is not None
                    num_draft_tokens = num_drafted_tokens_per_req[req_index]
                    num_verified = num_verified_tokens_per_req[req_index]
                else:
                    # The (out-of-tree) model runner does not report the counts.
                    num_draft_tokens = num_verified = len(scheduled_spec_token_ids)
                num_sampled = self.num_sampled_tokens_per_step
                num_accepted = max(len(generated_token_ids) - num_sampled, 0)
                num_rejected = len(scheduled_spec_token_ids) - num_accepted
                if suffix_gate is not None:
                    # The verified draft count
                    suffix_gate.observe(
                        request, suffix_verify, num_accepted, num_draft_tokens
                    )
                hy41_ak = getattr(self, "hy41_adaptive_k", None)
                if hy41_ak is not None and not output_is_stale:
                    hy41_ak.observe(request, num_draft_tokens, num_accepted)
                # Rejections roll back num_computed_tokens (and, under async
                # scheduling, num_output_placeholders, which covers the spec
                # tokens). A stale rejection count predates the preemption
                # rollback and must not apply.
                if not output_is_stale:
                    if request.num_computed_tokens > 0:
                        request.num_computed_tokens -= num_rejected
                    if request.num_output_placeholders > 0:
                        request.num_output_placeholders -= num_rejected

                spec_decoding_stats = self.make_spec_decoding_stats(
                    spec_decoding_stats,
                    num_draft_tokens=num_draft_tokens,
                    num_accepted_tokens=num_accepted,
                    num_verified_tokens=num_verified,
                )
                if request.spec_decode_metrics is not None:
                    request.spec_decode_metrics.observe(
                        num_draft_tokens=num_draft_tokens,
                        num_accepted=num_accepted,
                        detailed=self.spec_decode_metrics_level == "detailed",
                        num_verified_tokens=num_verified,
                    )

            # Frees inputs held back by pending output placeholders.
            if request.has_encoder_inputs:
                self._free_encoder_inputs(request)

            stopped = False
            new_logprobs = None
            new_sampling_mask = None
            new_token_ids = generated_token_ids
            pooler_output = pooler_outputs[req_index] if pooler_outputs else None
            kv_transfer_params = None
            ec_transfer_params = None
            prefill_stats = None
            watermarking = None
            status_before_stop = request.status

            # Check for stop and update request status.
            num_returned = len(new_token_ids)
            if new_token_ids:
                has_output_placeholders = request.num_output_placeholders > 0
                new_token_ids, stopped = self._update_request_with_output(
                    request, new_token_ids, is_stale=output_is_stale
                )
                if (
                    not output_is_stale
                    and status_before_stop == RequestStatus.RUNNING
                    and (
                        has_output_placeholders
                        or self.num_spec_tokens > 0
                        or (
                            self.has_mamba_layers
                            and not self.scheduler_config.async_scheduling
                            and self.cache_config.enable_prefix_caching
                        )
                    )
                ):
                    # Publish finalized states before retirement or completion.
                    self.kv_cache_manager.cache_blocks(
                        request,
                        request.num_computed_tokens - request.num_in_flight_tokens,
                    )
            elif request.pooling_params and pooler_output is not None:
                # Pooling stops as soon as there is output.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True
            elif (
                self.is_mm_encoder_only
                and request.num_computed_tokens >= request.num_prompt_tokens
            ):
                # An encoder instance runs the encoder and publishes the
                # embeddings instead of sampling, so it stops as soon as the
                # whole prompt is consumed. Encoder inputs are never scheduled
                # past a multi-modal item the encoder cache could not admit, so
                # a consumed prompt also means every item in it was encoded.
                request.status = RequestStatus.FINISHED_STOPPED
                stopped = True

            if new_token_ids and not self.structured_output_manager.accept_tokens(
                request, new_token_ids
            ):
                logger.error(
                    "Unexpected: grammar rejected tokens %s for request %s. "
                    "Terminating request.",
                    new_token_ids,
                    req_id,
                )
                request.status = RequestStatus.FINISHED_ERROR
                request.resumable = False
                stopped = True

            elif strict_stall_guard.should_end(req_id):
                request.status = RequestStatus.FINISHED_ERROR
                request.resumable = False
                stopped = True

            routed_experts = None
            should_emit_output = bool(
                new_token_ids or pooler_output is not None or stopped
            )
            if self.aux_output_connector is not None and should_emit_output:
                routed_experts = self.aux_output_connector.take_output(
                    request, model_runner_output.aux_output_connector_output
                )
            if should_emit_output:
                prefill_stats = request.take_prefill_stats()
                if prefill_stats is not None:
                    prefill_stats.finalize(
                        self.kv_cache_manager.estimate_cached_tokens(request)
                    )
                    params = request.sampling_params
                    if params is not None and self.vllm_config.watermark_config:
                        # Report the flag after enforcement; the sampler skips
                        # greedy and trace replay rows.
                        watermarking = bool(
                            params.watermarking
                            and params.temperature != 0
                            and params.trace_decode_token_ids is None
                        )

            # Extract sample logprobs before stop handling can replace the
            # sampling parameters for a streaming continuation.
            if (
                request.sampling_params is not None
                and request.sampling_params.num_logprobs is not None
                and logprobs
            ):
                new_logprobs = logprobs.slice_request(req_index, len(new_token_ids))

            finish_reason = None
            if stopped:
                # Capture finish_reason BEFORE _handle_stopped_request, which may
                # reset the status to WAITING for streaming requests that continue.
                finish_reason = request.get_finished_reason()
                self._check_stopped_frontier(
                    request, num_returned - len(new_token_ids), output_is_stale
                )
                finished = self._handle_stopped_request(request)
                if finished:
                    kv_transfer_params, ec_transfer_params = self._free_request(request)
                    if (
                        prefill_stats is not None
                        and kv_transfer_params is not None
                        and kv_transfer_params.get("do_remote_prefill")
                    ):
                        # P-side cache hits, so D can report them in
                        # prompt_tokens_details instead of its own (~100%)
                        # hit rate from the KV transfer.
                        kv_transfer_params["remote_prefill_cached_tokens"] = (
                            prefill_stats.num_cached_tokens
                        )
                else:
                    continuing_reqs.append(request)

                if status_before_stop == RequestStatus.RUNNING:
                    stopped_running_reqs.add(request)
                else:
                    stopped_preempted_reqs.add(request)

            if self.return_sampling_mask:
                sampling_masks = model_runner_output.sampling_masks
                if new_token_ids and sampling_masks is not None:
                    new_sampling_mask = sampling_masks.slice_request(
                        req_index, len(new_token_ids)
                    )

            if num_nans_in_logits is not None and req_id in num_nans_in_logits:
                request.num_nans_in_logits = num_nans_in_logits[req_id]

            # Get prompt logprobs for this request.
            prompt_logprobs_tensors = prompt_logprobs_dict.get(req_id)
            prompt_token_id_logprobs = prompt_token_id_logprobs_dict.get(req_id)
            if self.score_host_budget is not None and (
                prompt_logprobs_tensors is not None
                or prompt_token_id_logprobs is not None
            ):
                # The scores leave the engine with this output: the bytes return.
                self.score_host_budget.mark_delivered(req_id)
            if should_emit_output:
                # Add EngineCoreOutput for this Request.
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=req_id,
                        new_token_ids=new_token_ids,
                        finish_reason=finish_reason,
                        new_logprobs=new_logprobs,
                        new_sampling_mask=new_sampling_mask,
                        new_prompt_logprobs_tensors=prompt_logprobs_tensors,
                        prompt_token_id_logprobs=prompt_token_id_logprobs,
                        pooling_output=pooler_output,
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        prefill_stats=prefill_stats,
                        spec_decode_metrics=(
                            request.spec_decode_metrics
                            if finish_reason is not None
                            else None
                        ),
                        kv_transfer_params=kv_transfer_params,
                        ec_transfer_params=ec_transfer_params,
                        trace_headers=request.trace_headers,
                        routed_experts=routed_experts,
                        num_nans_in_logits=request.num_nans_in_logits,
                        watermarking=watermarking,
                    )
                )
            else:
                # Invariant: EngineCore returns no partial prefill outputs.
                assert not prompt_logprobs_tensors
                assert prompt_token_id_logprobs is None

        # Remove stopped requests from their queues, then enqueue the ones
        # that continue, so each ends up in exactly one queue.
        if stopped_running_reqs:
            self.running = remove_all(self.running, stopped_running_reqs)
        if stopped_preempted_reqs:
            self.waiting.remove_requests(stopped_preempted_reqs)
            self.kv_holding_waiting.remove_requests(stopped_preempted_reqs)
            self.async_kv_waiting.remove_requests(stopped_preempted_reqs)
            self.deferred_waiting.difference_update(stopped_preempted_reqs)
        for request in continuing_reqs:
            self._enqueue_waiting_request(request)

        request_errors = self.grammar_compile_error_reqs
        self.grammar_compile_error_reqs = {}
        error_req_ids = set(request_errors)
        error_req_ids.update(self.encoder_cache_mismatch_reqs)
        self.encoder_cache_mismatch_reqs.clear()

        # A request that can never fit the pool is the client's to shorten:
        # it reaches the API as a validation error carrying the logged cause,
        # not as an opaque internal error. A grammar error keeps its own.
        for req_id in self.kv_capacity_error_reqs | self.kv_dead_end_reqs:
            capacity_req = self.requests.get(req_id)
            if (
                req_id not in request_errors
                and capacity_req is not None
                and isinstance(capacity_req.stop_reason, str)
            ):
                request_errors[req_id] = RequestError(
                    code="validation_error", message=capacity_req.stop_reason
                )
        error_req_ids.update(self.kv_capacity_error_reqs)
        self.kv_capacity_error_reqs.clear()
        error_req_ids.update(self.kv_dead_end_reqs)
        self.kv_dead_end_reqs.clear()
        # Deterministic failures above take precedence over transient causes.
        retryable_errors: dict[str, str] = {}
        if failed_kv_load_req_ids and not self.recompute_kv_load_failures:
            retryable_errors.update(
                (req_id, "kv_load_failure")
                for req_id in failed_kv_load_req_ids - error_req_ids
            )
        if self.ec_connector is not None:
            # Re-issuing the request re-runs the encode.
            retryable_errors.update(
                (req_id, "encoder_input_unavailable")
                for req_id in self.ec_connector.take_unavailable_requests()
                if req_id not in error_req_ids
            )
        error_req_ids.update(retryable_errors)

        if error_req_ids:
            error_reqs = self.finish_requests(
                error_req_ids, RequestStatus.FINISHED_ERROR
            )
            for request in error_reqs:
                outputs[request.client_index].append(
                    EngineCoreOutput(
                        request_id=request.request_id,
                        new_token_ids=[],
                        finish_reason=request.get_finished_reason(),
                        retryable_error_code=retryable_errors.get(request.request_id),
                        stop_reason=request.stop_reason,
                        events=request.take_events(),
                        trace_headers=request.trace_headers,
                        error=request_errors.get(request.request_id),
                    )
                )

        # KV Connector: update state for finished KV Transfers.
        if kv_connector_output:
            self._update_from_kv_xfer_finished(kv_connector_output)

        # EC Connector: update state from worker-side EC connector output.
        if self.ec_connector is not None and ec_connector_output:
            self.ec_connector.update_connector_output(ec_connector_output)

        # Worker-side KV connector stats from the model runner output.
        kv_connector_stats: KVConnectorStats | None = (
            kv_connector_output.kv_connector_stats if kv_connector_output else None
        )
        if self.connector:
            # Scheduler-side KV connector stats collected after connector update.
            scheduler_kv_connector_stats = self.connector.get_kv_connector_stats()
            if (
                scheduler_kv_connector_stats is not None
                and not scheduler_kv_connector_stats.is_empty()
            ):
                kv_connector_stats = (
                    kv_connector_stats.aggregate(scheduler_kv_connector_stats)
                    if kv_connector_stats is not None
                    else scheduler_kv_connector_stats
                )

        # Worker-side EC connector stats from the model runner output.
        ec_connector_stats: ECConnectorStats | None = (
            ec_connector_output.ec_connector_stats if ec_connector_output else None
        )
        if self.ec_connector:
            # Scheduler-side EC connector stats collected after connector update.
            scheduler_ec_connector_stats = self.ec_connector.get_ec_connector_stats()
            if (
                scheduler_ec_connector_stats is not None
                and not scheduler_ec_connector_stats.is_empty()
            ):
                ec_connector_stats = (
                    ec_connector_stats.aggregate(scheduler_ec_connector_stats)
                    if ec_connector_stats is not None
                    else scheduler_ec_connector_stats
                )

        # collect KV cache events from KV cache manager
        events = self.kv_cache_manager.take_events()

        # collect KV cache events from connector
        if self.connector is not None:
            connector_events = self.connector.take_events()
            if connector_events:
                if events is None:
                    events = list(connector_events)
                else:
                    events.extend(connector_events)

        # publish collected KV cache events
        if events:
            batch = KVEventBatch(ts=time.time(), events=events)
            self.kv_event_publisher.publish(batch)

        # Updates dropped at turn end follow the turn's final output.
        self._emit_dropped_streaming_updates(outputs)

        # A batch may complete after its encoder cache entries were reset.
        ec_events = (
            scheduler_output.encoder_cache_events
            if scheduler_output.encoder_cache_epoch == self._encoder_cache_epoch
            else None
        )
        self._publish_ec_events(ec_events or [])

        # Create EngineCoreOutputs for all clients that have requests with
        # outputs in this step.
        engine_core_outputs = {
            client_index: EngineCoreOutputs(outputs=outs)
            for client_index, outs in outputs.items()
        }

        finished_req_ids = self.finished_req_ids_dict
        if finished_req_ids:
            # Include ids of requests that finished since last outputs
            # were sent.
            for client_index, finished_set in finished_req_ids.items():
                # Set finished request set in EngineCoreOutputs for this client.
                if (eco := engine_core_outputs.get(client_index)) is not None:
                    eco.finished_requests = finished_set
                else:
                    engine_core_outputs[client_index] = EngineCoreOutputs(
                        finished_requests=finished_set
                    )
            finished_req_ids.clear()

        if (
            stats := self.make_stats(
                spec_decoding_stats,
                kv_connector_stats,
                cudagraph_stats,
                perf_stats,
                ec_connector_stats=ec_connector_stats,
            )
        ) is not None:
            # Return stats to only one of the front-ends.
            if (eco := next(iter(engine_core_outputs.values()), None)) is None:
                # We must return the stats even if there are no request
                # outputs this step.
                engine_core_outputs[0] = eco = EngineCoreOutputs()
            stats.iteration_records = model_runner_output.iteration_records
            eco.scheduler_stats = stats

        return engine_core_outputs

    def _publish_ec_events(self, ec_events: list[ECCacheEvent]) -> None:
        """Publish EC events together with the ones queued by the EC connector."""
        if self.ec_connector is not None:
            ec_events = [*ec_events, *self.ec_connector.take_events()]
        if ec_events:
            batch = ECEventBatch(ts=time.time(), events=ec_events)
            self.ec_event_publisher.publish(batch)

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        """Whether an encoder input this request needs is still in transit."""
        return (
            self.ec_connector is not None
            and bool(request.mm_features)
            and not self.ec_connector.ensure_cache_available(
                request, num_computed_tokens
            )
        )

    @staticmethod
    def _is_blocked_waiting_status(status: RequestStatus) -> bool:
        return status in (
            RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR,
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING_FOR_STREAMING_REQ,
        )

    @staticmethod
    def _holds_kv_blocks(request: Request) -> bool:
        # Whether a request currently has kv blocks allocated.
        # While always the case when status is WAITING_FOR_REMOTE_KVS
        # or WAITING_FOR_STREAMING_REQ, there are such cases where it's
        # WAITING or PREEMPTED.
        return (
            request.num_computed_tokens > 0
            # num_computed_tokens is reset to 0 if kv transfer fails for requests in
            # WAITING_FOR_REMOTE_KVS state, before their allocated blocks are freed.
            or request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )

    def _refresh_queued_workload(self, request: Request) -> None:
        """Recount a request whose status or token counts changed while it may
        be in a waiting queue. The queues count what enters and leaves them."""
        if self.queued_workload_tally is not None:
            self.queued_workload_tally.refresh(request)

    def _enqueue_waiting_request(self, request: Request) -> None:
        if self._is_blocked_waiting_status(request.status):
            self.deferred_waiting.add(request)
        if self._holds_kv_blocks(request):
            self.kv_holding_waiting.add_request(request)
        elif (
            self.connector is not None
            and (
                self.scheduler_config.max_num_inflight_kv_loads
                or self.scheduler_config.max_async_kv_loads_per_step
            )
            and self.connector.may_load_async(request)
        ):
            self.async_kv_waiting.add_request(request)
        else:
            self.waiting.add_request(request)

    def _check_stopped_frontier(
        self, request: Request, num_trimmed: int, is_stale: bool
    ) -> None:
        """At a stop, before the session fold: check the prefix-cache keys and
        mark a resumable session whose private state may be past the kept
        history for a rewind (``_rewind_session``).

        A stale stop arrives after a preemption: the request then holds no
        blocks and resumes with a full prefill from computed 0 (the scheduler
        does not re-admit it while deliverable stale output is in flight), so
        it is already rewound.
        """
        # The stop tuple, for diagnosing stop races (debug log only).
        logger.debug(
            "stopped frontier: req=%s trimmed=%d stale=%s resumable=%s "
            "computed=%d placeholders=%d in_flight=%d tokens=%d",
            request.request_id, num_trimmed, is_stale, request.resumable,
            request.num_computed_tokens, request.num_output_placeholders,
            request.num_in_flight_tokens, request.num_tokens,
        )
        if is_stale or not (num_trimmed or request.resumable):
            return
        if self.num_sampled_tokens_per_step:
            # Not for diffusion: canvas positions are no autoregressive frontier.
            frontier = request.num_computed_tokens - request.num_output_placeholders
            self._assert_no_key_past(request, frontier)
        if not (request.resumable and self.resume_state_is_private):
            return
        if (
            # The runner committed the trimmed accepted drafts.
            num_trimmed > 0
            # An already dispatched step (async scheduling, PP batch queue)
            # verifies and commits past the stop, trim or not.
            or request.num_in_flight_tokens > 0
            # Non-last PP stages commit a step's state pp_size steps later.
            or self.use_pp
        ):
            request.resume_needs_rewind = True

    def _assert_no_key_past(self, request: Request, frontier: int) -> None:
        """No prefix-cache key of this request covers a position past
        ``frontier``, the kept history. Trimmed and in-flight tokens are never
        appended, so no hash can name them; a key past the frontier would let
        another request (or this session's rewind) load state that includes
        discarded tokens. Only the blocks that can reach past it are checked.
        """
        if not self.kv_cache_manager.enable_caching:
            return
        req_id = request.request_id
        for manager in self.kv_cache_manager.coordinator.single_type_managers:
            blocks = manager.req_to_blocks.get(req_id)
            if not blocks:
                continue
            block_size = manager.block_size
            for idx in range(max(frontier // block_size - 1, 0), len(blocks)):
                block = blocks[idx]
                if block.is_null or block.block_hash is None:
                    continue
                key_end = block.block_hash_num_tokens
                if key_end is None:
                    key_end = (idx + 1) * block_size
                assert key_end <= frontier, (
                    f"request {req_id}: prefix-cache key ends at {key_end}, "
                    f"past the kept frontier {frontier}"
                )

    def _rewind_session(self, session: Request) -> None:
        """Re-admit a stopped session from its newest prefix-cache checkpoint.

        Its private recurrent/ring state may include tokens the fold discarded
        (a stop-trimmed accepted draft, or the stop token and drafts of an
        already dispatched step), so it is not read again. As for a
        preemption: free the blocks (fenced by ``_free_request_blocks``),
        reset the worker slot (a preempted id frees the runner slot, whose
        generation bump drops late PP-deferred commits of the old turn) and
        resume from computed 0 with prefix-cache reads on. The hit lands on
        the newest published checkpoint at or below the kept history (no key
        names a discarded token, ``_assert_no_key_past``), and only the tail
        is prefilled.
        """
        session.resume_needs_rewind = False
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(session)
        self._free_request_blocks(session)
        self.encoder_cache_manager.free(session)
        self._inflight_prefills.discard(session)
        self._unreserve_parked(session)
        self.reset_preempted_req_ids.add(session.request_id)
        session.num_computed_tokens = 0

    def _reorder_waiting_by_cached_prefix(self) -> None:
        """Move waiting requests with a cached prefix to the front of the window.

        Reordering is confined to the slots held by plain waiting requests, so a
        request in a blocked status or one already partially computed keeps its
        exact position and nothing is moved past it. That keeps this a
        reordering among peers rather than a change in priority, and leaves the
        queue beyond the window untouched.
        """
        if len(self.waiting) < 2:
            return
        if self.kv_cache_manager.usage < self.cache_aware_threshold:
            return

        head = list(itertools.islice(self.waiting, self.cache_aware_window))
        slots = [
            i
            for i, request in enumerate(head)
            if request.status == RequestStatus.WAITING
            and not request.num_computed_tokens
        ]
        if len(slots) < 2:
            return

        # Deepest cached prefix first, arrival order breaking ties.
        get_num_cached = self.kv_cache_manager.get_num_cached_tokens
        cached = {i: get_num_cached(head[i]) for i in slots}
        order = sorted(slots, key=lambda i: (-cached[i], i))
        if order == slots:
            return

        reordered = list(head)
        for slot, source in zip(slots, order):
            reordered[slot] = head[source]
        # One pass to drop the whole window, then re-insert in the new order;
        # removing each request individually would be quadratic.
        self.waiting.remove_requests(head)
        for request in reversed(reordered):
            self.waiting.prepend_request(request)

    def _next_waiting_queue(self, take_async_kv: bool) -> RequestQueue:
        """self.waiting or self.async_kv_waiting, whichever head goes first."""
        async_kv = self.async_kv_waiting
        if not take_async_kv or not async_kv:
            return self.waiting
        if not self.waiting:
            return async_kv
        async_head, head = async_kv.peek_request(), self.waiting.peek_request()
        if self.policy == SchedulingPolicy.PRIORITY:
            return async_kv if async_head < head else self.waiting
        return async_kv if async_head.arrival_time < head.arrival_time else self.waiting

    def _admits_inflight_kv_load(self) -> bool:
        """Whether a new async KV load stays within --max-num-inflight-kv-loads."""
        limit = self.scheduler_config.max_num_inflight_kv_loads
        return limit is None or (
            self._kv_fetch_counts[KV_FETCH_IN_PROGRESS]
            + self._kv_fetch_counts[KV_FETCH_COMPLETED_WAITING]
            + len(self._aborted_kv_loads)
            < limit
        )

    def _handle_stopped_request(self, request: Request) -> bool:
        """Return True if finished (can be False for resumable requests)."""
        if not request.resumable:
            return True

        # A parked session holds no bytes; its
        # next turn (new prompt, new parameters) is admitted and charged afresh.
        if self.score_host_budget is not None:
            self.score_host_budget.release(request.request_id)

        # Drop the finished turn's in-flight work and resume from the
        # materialized frontier.
        safe_frontier = request.num_computed_tokens - request.num_output_placeholders
        assert safe_frontier >= 0
        request.num_computed_tokens = safe_frontier
        request.spec_token_ids = []
        request.drop_stale_output = True
        request.num_stale_output_tokens = request.num_in_flight_tokens
        request.num_output_placeholders = 0
        request.num_output_placeholder_steps = 0

        while request.streaming_queue:
            update = request.streaming_queue.popleft()
            if update is None:
                # Streaming request finished.

                request.stream_closed = self.streaming_close_release
                return True
            if self._update_request_as_session(request, update):
                return False

        request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
        self.num_waiting_for_streaming_input += 1
        self.idle_streaming.park(request)
        return False

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        num_new_tokens = len(new_token_ids)
        # Append generated tokens and check for stop. Note that if
        # a request is still being prefilled, we expect the model runner
        # to return empty token ids for the request.
        stopped = False
        for num_new, output_token_id in enumerate(new_token_ids, 1):
            request.append_output_token_ids(output_token_id)

            # Check for stop and update request state.
            # This must be called before we make the EngineCoreOutput.
            stopped = check_stop(request, self.max_model_len)
            if stopped:
                # num_computed_tokens covers all new tokens but the last one.
                # Keep that true after trimming: resumable requests resume from it.
                if not is_stale:
                    request.num_computed_tokens -= len(new_token_ids) - num_new
                del new_token_ids[num_new:]  # Trim new tokens if needed.
                break

        if not is_stale and request.num_output_placeholders > 0:
            # Resolve all returned tokens, including those trimmed at a stop.
            request.num_output_placeholders -= num_new_tokens
            assert request.num_output_placeholders >= 0
        return new_token_ids, stopped

    def _get_encoder_input_updates(
        self,
        scheduled: dict[str, int],
        new_requests: list[NewRequestData],
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> dict[str, dict[int, MultiModalKwargsItem | None]]:
        # Installations (including resume/streaming) replace worker features.
        # SHM descriptors follow the processor cache's separate ACK protocol;
        # EngineCore cannot replay their resolved tensors.
        for new_request in new_requests:
            if not new_request.mm_features:
                continue
            self._pending_encoder_input_ids[new_request.req_id] = {
                i
                for i, feature in enumerate(new_request.mm_features)
                if feature.data is not None and "address" not in feature.data
            }

        updates: dict[str, dict[int, MultiModalKwargsItem | None]] = {}
        for req_id in scheduled:
            request = self.requests[req_id]
            pending = self._pending_encoder_input_ids.get(req_id)
            if pending is None:
                continue
            encoding = scheduled_encoder_inputs.get(req_id, ())
            if not pending and not encoding:
                continue
            for input_id in encoding:
                data = request.mm_features[input_id].data
                if (
                    input_id not in pending
                    and data is not None
                    and "address" not in data
                ):
                    # A running request may rewind without being reinstalled.
                    updates.setdefault(req_id, {})[input_id] = data
                    pending.add(input_id)

            # schedule() advances progress before execution. Exclude in-flight
            # prefill and speculative placeholders to obtain confirmed progress.
            computed = request.num_computed_tokens - max(
                request.num_output_placeholders, request.num_in_flight_tokens
            )
            for input_id in list(pending):
                if input_id in encoding:
                    continue
                position = request.mm_features[input_id].mm_position
                if position.offset + position.length <= computed or (
                    self.is_encoder_decoder and computed > 0
                ):
                    updates.setdefault(req_id, {})[input_id] = None
                    pending.remove(input_id)
        return updates

    def _free_encoder_inputs(self, request: Request) -> None:
        cached_encoder_input_ids = self.encoder_cache_manager.get_cached_input_ids(
            request
        )
        # OPTIMIZATION: Avoid list(set) if the set is empty.
        if not cached_encoder_input_ids:
            return

        # Here, we use list(set) to avoid modifying the set while iterating
        # over it.
        for input_id in list(cached_encoder_input_ids):
            mm_feature = request.mm_features[input_id]
            start_pos = mm_feature.mm_position.offset
            num_tokens = mm_feature.mm_position.length
            if self.is_encoder_decoder and request.num_computed_tokens > 0:
                # With Whisper, as soon as we've generated a single token,
                # we know we're done with the encoder input. Cross Attention
                # KVs have been calculated and cached already.
                self._free_encoder_input(request, input_id)
            elif (
                start_pos + num_tokens
                <= request.num_computed_tokens - request.num_output_placeholders
            ):
                # Processed, stored in the decoder KV cache, and past the
                # placeholder range with no pending rejection that could roll
                # back into it. The drafter only reads ahead of
                # num_computed_tokens, so it cannot reference this input either.
                self._free_encoder_input(request, input_id)

    def _free_encoder_input(self, request: Request, input_id: int) -> None:
        self.encoder_cache_manager.free_encoder_input(request, input_id)
        if self.ec_connector is not None:
            self.ec_connector.update_state_after_free(request, input_id)

    def update_draft_token_ids(self, draft_token_ids: DraftTokenIds) -> None:
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            if request.is_prefill_chunk:
                # Ignore draft tokens for prefill chunks.
                if request.spec_token_ids:
                    request.spec_token_ids = []
                continue

            # Add newly generated spec token ids to the request.
            # Keep the first invalid draft.
            request.spec_token_ids = self.structured_output_manager.trim_spec_tokens(
                request, spec_token_ids
            )

    def update_draft_token_ids_in_output(
        self, draft_token_ids: DraftTokenIds, scheduler_output: SchedulerOutput
    ) -> None:
        sched_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        for req_id, spec_token_ids in zip(
            draft_token_ids.req_ids,
            draft_token_ids.draft_token_ids,
        ):
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # The request may have been finished. Skip.
                continue

            placeholder_spec_tokens = sched_spec_tokens.get(req_id)
            if not placeholder_spec_tokens:
                continue

            orig_num_spec_tokens = len(placeholder_spec_tokens)
            # Trim drafts to scheduled number of spec tokens
            # (needed for chunked prefill case for example).
            del spec_token_ids[orig_num_spec_tokens:]
            # Drop the drafts after the
            # first grammar-invalid one; that one is kept so it is rejected.
            spec_token_ids = self.structured_output_manager.trim_spec_tokens(
                request, spec_token_ids
            )
            # Pad to original number of spec tokens.
            spec_token_ids.extend([-1] * (orig_num_spec_tokens - len(spec_token_ids)))

            sched_spec_tokens[req_id] = spec_token_ids

    def get_request_counts(self) -> tuple[int, int]:
        """Returns (num_running_reqs, num_waiting_reqs)."""
        return len(self.running), (
            len(self.waiting)
            + len(self.kv_holding_waiting)
            + len(self.async_kv_waiting)
        )

    def get_kv_cache_usage(self) -> float:
        """Returns the fraction of the KV cache currently in use (0.0-1.0)."""
        return self.kv_cache_manager.usage

    def has_request(self, request_id: str) -> bool:
        return request_id in self.requests

    def add_request(self, request: Request) -> None:
        self._idle_step = None
        existing = self.requests.get(request.request_id)
        if existing is not None:
            update = StreamingUpdate.from_request(request)
            if existing.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
                assert existing.streaming_queue is not None, "duplicate request id"
                # Queue next input chunk (or finished sentinel).
                existing.streaming_queue.append(update)
            elif update is not None:
                # Commence next input chunk.
                self._update_request_as_session(existing, update)
            else:
                # Streaming-input session finished.

                existing.stream_closed = self.streaming_close_release
                self.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        else:
            if request.resumable:
                request.streaming_queue = deque()
            if self.connector is not None:
                # Before enqueueing: may_load_async can use what this records.
                self.connector.on_new_request(request)
            self._enqueue_waiting_request(request)
            self.requests[request.request_id] = request
            if self.spec_decode_metrics_level != "none":
                request.spec_decode_metrics = RequestSpecDecodeMetrics.new(
                    self.num_spec_tokens
                )
            if self.connector is not None:
                kv_transfer_params = request.kv_transfer_params
                if kv_transfer_params and kv_transfer_params.get("do_remote_prefill"):
                    # Count P/D requests on arrival: connector matching is
                    # skipped while all run slots are taken.
                    self._set_kv_fetch_stage(request, KV_FETCH_WAITING_TO_START)
            if self.collect_stats:
                request.record_event(EngineCoreEventType.QUEUED)

            if self.ec_connector is not None:
                self.ec_connector.on_new_request(request)

    def finish_requests(
        self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus
    ) -> list[Request]:
        """Handles the finish signal from outside the scheduler.

        For example, the API server can abort a request when the client
        disconnects.

        If request_ids is None, all requests will be finished.

        Returns:
            List of requests that were aborted. Will not include any that were
            already finished.

        """
        assert RequestStatus.is_finished(finished_status)
        if isinstance(request_ids, str):
            request_ids = (request_ids,)
        elif request_ids is not None:
            request_ids = set(request_ids)
        else:
            request_ids = self.requests.keys()

        running_requests_to_remove = set()
        waiting_requests_to_remove = []
        valid_requests = []

        # First pass: collect requests to remove from queues
        for req_id in request_ids:
            request = self.requests.get(req_id)
            if request is None or request.is_finished():
                # Invalid request ID.
                continue

            valid_requests.append(request)
            if request.status == RequestStatus.RUNNING:
                running_requests_to_remove.add(request)
            else:
                if request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
                    self.num_waiting_for_streaming_input -= 1

                    self.idle_streaming.seat_released.discard(req_id)
                waiting_requests_to_remove.append(request)

        # Remove all requests from queues at once for better efficiency
        if running_requests_to_remove:
            self.running = remove_all(self.running, running_requests_to_remove)
        if waiting_requests_to_remove:
            self.waiting.remove_requests(waiting_requests_to_remove)
            self.kv_holding_waiting.remove_requests(waiting_requests_to_remove)
            self.async_kv_waiting.remove_requests(waiting_requests_to_remove)
            self.deferred_waiting.difference_update(waiting_requests_to_remove)

        # Second pass: set status and free requests
        for request in valid_requests:
            delay_free_blocks = False
            if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                # A deferred load never started, so it will not report done.
                delay_free_blocks = (
                    self.deferred_loads.pop(request.request_id, None) is None
                    and request.request_id not in self.finished_recving_kv_req_ids
                )
                self.finished_recving_kv_req_ids.discard(request.request_id)
                self.failed_recving_kv_req_ids.discard(request.request_id)

            request.status = finished_status
            # An abort (cancel, client
            # disconnect, aclose) ends a resumable session for good, as the
            # end-of-input close does: no next turn to hold a grace pin for.
            if request.resumable and finished_status == RequestStatus.FINISHED_ABORTED:
                request.stream_closed = request.stream_closed or (
                    self.streaming_close_release
                )
            self._free_request(request, delay_free_blocks=delay_free_blocks)
            if delay_free_blocks:
                self._aborted_kv_loads.add(request.request_id)

        return valid_requests

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        assert request.is_finished()

        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self._parked_extra.pop(request, None)
        if self.score_host_budget is not None:
            self.score_host_budget.release(request.request_id)
        self._set_kv_fetch_stage(request, None)
        connector_delay_free_blocks, kv_xfer_params = self._connector_finished(request)

        # EC Connector: mirror the KV hook. The contract requires firing
        # before the encoder cache is freed so the connector can inspect
        # per-request state (e.g. which mm_hashes it recorded during
        # save_caches()) and emit ec_transfer_params for the response body.
        ec_xfer_params: dict[str, Any] | None = None
        if self.ec_connector is not None:
            ec_delay_free, ec_xfer_params = self.ec_connector.request_finished(request)
            connector_delay_free_blocks |= ec_delay_free

        self.encoder_cache_manager.free(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        request_id = request.request_id
        self.finished_req_ids.add(request_id)
        if self.finished_req_ids_dict is not None:
            self.finished_req_ids_dict[request.client_index].add(request_id)

        if connector_delay_free_blocks:
            self._kv_transfer_req_ids.add(request_id)
        delay_free_blocks |= connector_delay_free_blocks
        if not delay_free_blocks:
            self._free_blocks(request)

        return kv_xfer_params, ec_xfer_params

    def _free_blocks(self, request: Request):
        assert request.is_finished()
        self._free_request_blocks(request)
        del self.requests[request.request_id]
        self._kv_transfer_req_ids.discard(request.request_id)

    @property
    def pause_state(self) -> PauseState:
        return self._pause_state

    def set_pause_state(self, pause_state: PauseState) -> None:
        logger.info("setting pause state to %s", pause_state.name)
        self._pause_state = pause_state

    def _kv_dead_end(self, request: Request, reserved_blocks: int = 0) -> bool:
        """Whether ``request``'s last failed ``allocate_slots`` can never pass,
        and if so mark it to finish with FINISHED_ERROR (not resumable).

        It can never pass when its shortfall exceeds every block of the pool
        that neither is free nor belongs to the request (its table and its own
        pinned hit): no preemption, free, load or pin release can cover it.
        Without this, a lone request that outgrows the pool after admission
        (decode growth, spec-decode lookahead, Mamba checkpoint or CoW blocks)
        preempts itself, pins its own hit and waits forever with the engine
        idle and no error.

        ``reserved_blocks``: the other requests' reservation the failed
        allocation left free. Their holders give those blocks back, so they
        are not part of the request's own shortfall.
        """
        manager = self.kv_cache_manager
        # Split pools: each pool on its own rows.
        if getattr(manager.coordinator, "merlin_pool_of_group", None) is not None:
            from vllm.merlin.hy4_indexpage import kv_dead_end

            return kv_dead_end(self, request, reserved_blocks)
        pool = manager.block_pool
        usable = pool.num_gpu_blocks - 1  # the null block
        shortfall = manager.last_alloc_shortfall - reserved_blocks
        # 0: refused by a check other than capacity. (The Mamba same-step-hit
        # sentinel cannot reach here: a running request adopts no hit, and the
        # waiting caller requires an empty step, so no block was cached in it.)
        if shortfall <= 0:
            return False
        mine = (None, pool)  # not a private-pool (host tier) group's blocks
        own: set[int] = set()
        for group in manager.coordinator.get_blocks(request.request_id):
            own.update(
                id(b) for b in group if not b.is_null and owner_pool(b) in mine
            )
        own.update(
            id(b)
            for b in manager.pinned_hit_blocks(request.request_id)
            if owner_pool(b) in mine
        )
        free = pool.get_num_free_blocks()
        held_by_others = usable - free - len(own)
        if shortfall <= held_by_others:
            return False
        if request.request_id not in self.kv_dead_end_reqs:

            # One description for the log (with server-side advice) and for
            # the client message (without it).
            detail = (
                f"needs {len(own) + free + shortfall} KV cache blocks at once "
                f"({len(own)} held + {free + shortfall} new) but at most "
                f"{usable - held_by_others} of the {usable} usable blocks "
                "can ever be free for it"
            )
            request.stop_reason = (
                f"KV cache capacity exceeded: the request {detail}. "
                "Reduce the request length."
            )
            logger.error(
                "Request %s can never be scheduled: it %s. Finishing it with "
                "an error instead of waiting forever. Raise "
                "--kv-cache-memory-bytes (or --gpu-memory-utilization), or "
                "lower max_model_len or the request's length.",
                request.request_id,
                detail,
            )
        request.resumable = False
        self.kv_dead_end_reqs.add(request.request_id)
        return True

    def _request_blocks_can_be_freed(self, request: Request) -> bool:
        # We must defer freeing blocks if an async kv connector may
        # write to them immediately (not ordered with GPU stream).
        return not self.defer_block_free or (
            request.last_sched_seq <= self.processed_step_seq
        )

    def _free_request_blocks(self, request: Request):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        if self._request_blocks_can_be_freed(request):
            self.kv_cache_manager.free(request)
            return
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))

    def _free_cow_retained_blocks(
        self, blocks: list[KVCacheBlock], fence_seq: int
    ) -> None:
        """Release CoW copy retentions, deferring their return to the block
        pool while the step that runs the copy may still be in flight.
        """
        if not self.defer_block_free or fence_seq <= self.processed_step_seq:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            return
        # The immediate path above frees these as-is, so enqueue them as-is:
        # the drain no longer reverses.
        self.deferred_frees.append((fence_seq, blocks))

    def _drain_deferred_frees(self):
        """Return deferred blocks whose fence step has completed.

        Fences are appended in near-monotonic order (a CoW retention fence
        can lead request-free fences by one step), so stop at the first
        pending one; any satisfied entry behind it is merely freed later.
        """
        while self.deferred_frees:
            fence, _ = self.deferred_frees[0]
            if fence > self.processed_step_seq:
                break
            _, blocks = self.deferred_frees.popleft()
            # Already in eviction order (reversed per KV cache group by
            # `pop_blocks_for_free`), so free as-is.
            self.kv_cache_manager.block_pool.free_blocks(blocks)

    def _drain_deferred_loads(self) -> None:
        """Start deferred async loads whose fence step has completed."""
        for request_id, (fence, num_tokens, queries, hits) in list(
            self.deferred_loads.items()
        ):
            if fence > self.processed_step_seq:
                break
            del self.deferred_loads[request_id]
            assert self.connector is not None
            request = self.requests[request_id]
            self.connector.update_state_after_alloc(
                request, self.kv_cache_manager.get_blocks(request_id), num_tokens
            )
            if self.connector_prefix_cache_stats is not None and queries != 0:
                preempted = request.num_preemptions > 0
                self.connector_prefix_cache_stats.record(
                    num_tokens=queries,
                    num_hits=hits,
                    preempted=preempted,
                    hits_by_source=(
                        self.connector.get_external_cache_hit_sources(request, hits)
                        if hits and not preempted
                        else None
                    ),
                )

    def get_num_unfinished_requests(self) -> int:
        if self._pause_state == PauseState.PAUSED_ALL:
            return 0
        num_running, num_waiting = self.get_request_counts()
        if self._pause_state == PauseState.PAUSED_NEW:
            # Requests holding KV blocks still drain; queued ones stay queued.
            num_waiting = len(self.kv_holding_waiting)
        num_waiting -= self.num_waiting_for_streaming_input
        return num_waiting + num_running

    def has_finished_requests(self) -> bool:
        if self.finished_req_ids:
            return True
        # A released session's runner slot
        # and the freed-blocks gauge go out with one more (empty) step.
        if self.reset_preempted_req_ids and not self.has_unfinished_requests():
            return True
        if self.connector is None:
            return False
        # Finished requests waiting on delayed connector cleanup remain in
        # self.requests after they have been removed from scheduling queues.
        num_running, num_waiting = self.get_request_counts()
        return len(self.requests) > (num_running + num_waiting)

    def _needs_no_more_steps(self, request: Request) -> bool:
        return (
            request.num_output_placeholders > 0
            # Placeholders are included in num_computed_tokens; subtract them
            # and add the tokens in-flight steps are sure to produce, so no
            # further steps are needed even if all drafts are rejected.
            and request.num_computed_tokens
            + (1 + self._min_in_flight_output_tokens(request))
            - request.num_output_placeholders
            >= request.num_prompt_tokens + request.max_tokens
        )

    def _has_decode_awaiting_cadence(self) -> bool:
        """Whether a running request still needs a decode but awaits the cadence."""
        return any(
            self.current_step < r.next_decode_eligible_step
            and not self._needs_no_more_steps(r)
            for r in self.running
        )

    def should_schedule(self) -> bool:
        return self._idle_step is None and self.has_requests()

    def has_requests(self) -> bool:
        # Override the interface default to also keep the engine alive while a
        # connector still has pending push work (e.g. push-mode WRITE transfers
        # in flight after all "live" requests have finished). Without this hook
        # the engine would quiesce before the connector can drain completions.
        # TODO: replace with a more general mechanism for connectors to keep
        # the scheduler alive.
        return (
            self.has_unfinished_requests()
            or self.has_finished_requests()
            or bool(self.dropped_streaming_updates)
            or (self.connector is not None and self.connector.has_pending_push_work())
            or (
                self.ec_connector is not None
                and self.ec_connector.has_pending_push_work()
            )
        )

    def reset_prefix_cache(
        self, reset_running_requests: bool = False, reset_connector: bool = False
    ) -> bool:
        """Reset the KV prefix cache.

        If reset_running_requests is True, all the running requests will be
        preempted and moved to the waiting queue.
        Otherwise, this method will only reset the KV prefix cache when there
        is no running requests taking KV cache.
        """
        if reset_running_requests:
            # For logging.
            timestamp = time.monotonic()
            # Invalidate all the current running requests KV's by pushing them to
            # the waiting queue. In this case, we can reduce the ref count of all
            # the kv blocks to 0 and thus we can make sure the reset is successful.
            # Preempt in reverse order so the requests will be added back to the
            # running queue in FIFO order.
            while self.running:
                request = self.running.pop()
                self._preempt_request(request, timestamp, drop_stale_output=True)

        # Stop old-epoch publication before the
        # allocator reset. Evicting keys preserves physical DMA quarantine.
        tier_reset = self.connector is not None and kv_host_tier.is_active(
            self.vllm_config
        )
        connector_reset = True
        if tier_reset:
            # A completed receive is normally hashed when its waiter resumes.
            # Old-epoch receives must instead recompute, even if their worker
            # output was already queued before it received the epoch bump.
            for request in self.requests.values():
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    request.num_computed_tokens = 0
                    self.failed_recving_kv_req_ids.add(request.request_id)
            # The host tier is reset even when reset_connector is False: its
            # directory is keyed by the same block hashes this reset unkeys,
            # and old-epoch host copies must never be served afterwards.
            connector_reset = self.reset_connector_cache()
            pool = self.kv_cache_manager.block_pool
            pool.evict_blocks({
                block.block_id for block in pool.blocks
                if block.block_hash is not None
            })
        reset_successful = self.kv_cache_manager.reset_prefix_cache()
        # In-flight leases drain asynchronously.
        if reset_running_requests and not reset_successful and not tier_reset:
            raise RuntimeError(
                "Failed to reset KV cache even when all the running requests are "
                "preempted and moved to the waiting queue. This is likely due to "
                "the presence of running requests waiting for remote KV transfer, "
                "which is not supported yet."
            )

        # The shared directory always resets together.
        if tier_reset:
            reset_successful = connector_reset and reset_successful
        elif reset_connector:
            reset_successful = self.reset_connector_cache() and reset_successful

        if reset_successful and self.aux_output_connector is not None:
            self.aux_output_connector.reset()

        return reset_successful

    def reset_connector_cache(self) -> bool:
        if self.connector is None:
            # No connector attached -> nothing to reset, treat as success so
            # callers that unconditionally request a connector reset (e.g. as
            # part of a cache-clearing cascade after a weight update) don't
            # see reset_prefix_cache() flip to False purely because they
            # didn't configure a connector.
            logger.debug(
                "reset_connector requested but no KV connector is configured; "
                "treating as no-op success."
            )
            return True

        if self.connector.reset_cache() is False:
            return False

        if self.collect_stats:
            assert self.connector_prefix_cache_stats is not None
            self.connector_prefix_cache_stats.reset = True

        return True

    def reset_encoder_cache(self) -> None:
        """Reset the encoder cache to invalidate all cached encoder outputs.

        This should be called when model weights are updated to ensure
        stale vision embeddings are not reused.
        """
        self.encoder_cache_manager.reset()
        self._encoder_cache_epoch += 1
        if self.ec_connector is not None:
            self.ec_connector.reset()
        # An idle engine does not call `update_from_output`, so publish the
        # queued `AllECCleared` here instead of on the next request.
        self._publish_ec_events(self.encoder_cache_manager.take_events())

    def make_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None = None,
        kv_connector_stats: KVConnectorStats | None = None,
        cudagraph_stats: CUDAGraphStat | None = None,
        perf_stats: PerfStats | None = None,
        ec_connector_stats: ECConnectorStats | None = None,
    ) -> SchedulerStats | None:
        if not self.collect_stats:
            return None
        prefix_cache_stats = self.kv_cache_manager.make_prefix_cache_stats()
        assert prefix_cache_stats is not None
        connector_prefix_cache_stats: PrefixCacheStats | None = None
        if self.connector_prefix_cache_stats is not None:
            connector_prefix_cache_stats = self.connector_prefix_cache_stats
            self.connector_prefix_cache_stats = PrefixCacheStats()
        eviction_events = (
            self.kv_metrics_collector.drain_events()
            if self.kv_metrics_collector is not None
            else []
        )
        spec_stats = spec_decoding_stats
        connector_stats_payload = (
            kv_connector_stats.to_dict() if kv_connector_stats else None
        )
        ec_connector_stats_payload = (
            ec_connector_stats.data if ec_connector_stats else None
        )
        num_running, num_waiting = self.get_request_counts()
        num_deferred = len(self.deferred_waiting)
        num_preempted_reqs, self._num_preempted_reqs = self._num_preempted_reqs, 0
        queued_workload = None
        if self.queued_workload_tally is not None:
            queued_workload = self.queued_workload_tally.summary()
        return SchedulerStats(
            num_running_reqs=num_running,
            num_waiting_reqs=num_waiting - num_deferred,
            num_skipped_waiting_reqs=num_deferred,
            num_preempted_reqs=num_preempted_reqs,
            num_kv_fetch_reqs_by_stage=self._kv_fetch_counts.copy(),
            kv_cache_usage=self.kv_cache_manager.usage,
            prefix_cache_stats=prefix_cache_stats,
            connector_prefix_cache_stats=connector_prefix_cache_stats,
            kv_cache_eviction_events=eviction_events,
            spec_decoding_stats=spec_stats,
            kv_connector_stats=connector_stats_payload,
            cudagraph_stats=cudagraph_stats,
            perf_stats=perf_stats,
            ec_connector_stats=ec_connector_stats_payload,
            # Drain cumulative policy counters.
            policy_counters=self.policy_counter_deltas.snapshot(
                self.prefill_runs, self.decode_first
            ),
            queued_workload=queued_workload,
        )

    def make_spec_decoding_stats(
        self,
        spec_decoding_stats: SpecDecodingStats | None,
        num_draft_tokens: int,
        num_accepted_tokens: int,
        num_verified_tokens: int,
    ) -> SpecDecodingStats | None:
        if not self.collect_stats:
            return None
        if spec_decoding_stats is None:
            spec_decoding_stats = SpecDecodingStats.new(self.num_spec_tokens)
        spec_decoding_stats.observe_draft_stats_per_req(
            num_draft_tokens=num_draft_tokens,
            num_accepted_tokens=num_accepted_tokens,
            num_verified_tokens=num_verified_tokens,
        )
        return spec_decoding_stats

    def shutdown(self) -> None:
        logger.debug_once("[shutdown] Scheduler: start")
        # Both KV pools' use at shutdown.
        if (report := getattr(self.kv_cache_manager, "merlin_pool_report", None)):
            report.close()
        if self.kv_event_publisher:
            self.kv_event_publisher.shutdown()
        if self.ec_event_publisher:
            self.ec_event_publisher.shutdown()
        if self.connector is not None:
            self.connector.shutdown()

        if self.ec_connector is not None:
            self.ec_connector.shutdown()

        logger.debug_once("[shutdown] Scheduler: complete")

    ########################################################################
    # KV Connector Related Methods
    ########################################################################

    def get_kv_connector(self) -> KVConnectorBase_V1 | None:
        return self.connector

    def get_ec_connector(self) -> ECConnectorBase | None:
        return self.ec_connector

    def get_kv_event_publisher_config(self) -> KVEventsConfig | None:
        config = self.kv_event_publisher.get_publisher_config()
        assert config is None or isinstance(config, KVEventsConfig)
        return config

    def _connector_finished(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        """Invoke the KV connector request_finished() method if applicable.

        Returns optional kv transfer parameters to be included with the
        request outputs.
        """
        if self.connector is None:
            return False, None

        finished_partial_tails: list[tuple[int, int, int]] = []
        kv_transfer_config = self.vllm_config.kv_transfer_config
        if kv_transfer_config is not None and kv_transfer_config.is_kv_producer:
            finished_partial_tails = (
                self.kv_cache_manager.finalize_partial_tail_offloads(request)
            )

        # Free any out-of-window prefix blocks before we hand the block table to
        # the connector, on the processed-token basis (see `allocate_slots`).
        self.kv_cache_manager.remove_skipped_blocks(
            request_id=request.request_id,
            processed_computed_tokens=max(
                0, request.num_computed_tokens - request.num_in_flight_tokens
            ),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        block_ids = self.kv_cache_manager.get_block_ids_for_computed_tokens(
            request_id=request.request_id,
            num_computed_tokens=request.num_computed_tokens,
        )
        partial_tail_delay = False
        if finished_partial_tails:
            partial_tail_delay = self.connector.register_finished_partial_tail(
                request,
                block_ids,
                finished_partial_tails,
            )

        if not isinstance(self.connector, SupportsHMA):
            # NOTE(Kuntai): We should deprecate this code path after we enforce
            # all connectors to support HMA.
            # Hybrid memory allocator should be already turned off for this
            # code path, but let's double-check here.
            assert len(self.kv_cache_config.kv_cache_groups) == 1
            delay_free, kv_xfer_params = self.connector.request_finished(
                request, block_ids[0]
            )
        else:
            delay_free, kv_xfer_params = self.connector.request_finished_all_groups(
                request, block_ids
            )
        if kv_xfer_params is not None and request.mrope_position_delta is not None:
            kv_xfer_params = {
                **kv_xfer_params,
                MROPE_POSITION_DELTA_KEY: request.mrope_position_delta,
            }
        return delay_free or partial_tail_delay, kv_xfer_params

    def _request_remaining_blocks(self, request: Request) -> int:
        """Blocks `request` still needs to hold its full sequence and be promoted."""
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        num_tokens = full_num_tokens
        if self.num_spec_tokens:
            num_tokens += 1 + self.num_spec_tokens + self.num_lookahead_tokens
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens,
            new_computed_blocks=self.kv_cache_manager.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )

    def _set_kv_fetch_stage(self, request: Request, stage: str | None) -> None:
        kv_fetch_stages = self._kv_fetch_stages
        if kv_fetch_stages is not None:
            prev_stage = kv_fetch_stages.pop(request, None)
            if prev_stage is not None:
                self._kv_fetch_counts[prev_stage] -= 1
            if stage is not None:
                kv_fetch_stages[request] = stage
                self._kv_fetch_counts[stage] += 1

    def _is_parked_load(self, request: Request) -> bool:
        """An in-flight prefill that is not running and holds KV blocks: an
        async KV load in flight, or landed and waiting for its next chunk. It
        cannot be preempted and its blocks free only when it runs."""
        return request.status != RequestStatus.RUNNING and self._holds_kv_blocks(
            request
        )

    def _num_parked_loads(self, exclude: Request | None = None) -> int:
        parked = [r for r in self._inflight_prefills if self._is_parked_load(r)]
        return (
            len(parked)
            - (exclude in parked)
            + len(self._parked_reservations)
            - (exclude in self._parked_reservations)
        )


    def _is_inflight_prefill(self, request: Request) -> bool:
        """Tracked as an in-flight prefill: running, or a parked load (cached
        in _parked_reservations without the host tier)."""
        return request in self._inflight_prefills or (
            request in self._parked_reservations
        )


    def _landed_load_cannot_progress(self, request: Request) -> bool:
        """Whether ``request``, a landed async load whose next chunk just did
        not fit, can never get the blocks: nothing runs or was scheduled (the
        caller checks), no load is in flight, and no deferred free, in-flight
        step or connector transfer will return a block. Admissions and session
        growth leave parked loads their reservation and other running work
        frees its blocks when it ends, so this is reached only when the
        estimated remainder fell short of the load's real need."""
        if (
            not self._is_inflight_prefill(request)
            or not self._is_parked_load(request)
            or self.kv_cache_manager.last_alloc_shortfall <= 0
            or self._blocks_will_return(request)
        ):
            return False
        # A load whose receive arrived is not in flight: it waits to be
        # promoted by a scan this head stops.
        return not any(
            other.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and other.request_id not in self.finished_recving_kv_req_ids
            for other in self.requests.values()
            if other is not request
        )


    def _blocks_will_return(self, request: Request) -> bool:
        """Whether a block will come back without any request running: a
        deferred free, another request's in-flight step, a connector transfer
        that frees blocks, or a host-tier preempt grace (a bounded hold that
        ends within a few steps; pin yields never release it)."""
        return bool(
            self.deferred_frees
            or (
                self.connector is not None
                and self.connector.has_pending_block_frees()
            )
            or any(
                other.num_in_flight_tokens
                for other in self.requests.values()
                if other is not request
            )
            or self._tier_holds_preempt_grace()
        )

    def _own_shortfall(self, others_reserved_blocks: int) -> int:
        """The last failed allocation's shortfall net of other requests'
        reservations: the largest over the checks that failed, each net of
        the part of ``others_reserved_blocks`` that check carried."""
        manager = self.kv_cache_manager
        if manager.last_alloc_shortfall <= 0:
            return 0
        own = max(
            (
                shortfall - min(others_reserved_blocks, carried)
                for shortfall, carried in manager.last_alloc_checks
            ),
            default=manager.last_alloc_shortfall,
        )
        return max(own, 0)

    def _tier_holds_preempt_grace(self) -> bool:
        writeback = getattr(
            getattr(self.connector, "scheduler_manager", None), "writeback", None
        )
        copyq = getattr(writeback, "copyq", None)
        return copyq is not None and copyq.holds_preempt_grace()

    def _release_landed_load(self, request: Request) -> None:
        """Give a landed load's blocks back and requeue it from computed 0.
        Its loaded blocks were cached when it landed, so its next admission
        hits them (or their host copies) again: nothing is lost, nothing is
        recomputed that a hit can serve."""
        logger.warning(
            "Request %s: its loaded prefix cannot take the next %d KV cache "
            "block(s) and nothing can free one; its blocks go back to the "
            "prefix cache and it is admitted again from there.",
            request.request_id,
            self.kv_cache_manager.last_alloc_shortfall,
        )
        # As a preemption releases it:
        # the tier records the released prefix and its preempt grace, so the
        # next admission is booked as a resumed prefix, not a second restore.
        if self.aux_output_connector is not None:
            self.aux_output_connector.request_finished(request)
        record_preempted = getattr(self.connector, "record_preempted", None)
        if record_preempted is not None:
            record_preempted(request)
        tier_preempted = getattr(
            getattr(self.connector, "scheduler_manager", None),
            "tier_preempted",
            None,
        )
        if tier_preempted is not None:
            tier_preempted(request)
        self._free_request_blocks(request)
        self._pending_encoder_input_ids.pop(request.request_id, None)
        self._inflight_prefills.discard(request)
        self._unreserve_parked(request)
        self._parked_extra.pop(request, None)
        self._set_kv_fetch_stage(request, None)
        request.num_computed_tokens = 0
        counters = self._tier_plan_counters()
        if counters is not None:
            counters.restore_released += 1

    def _inflight_prefill_reserved_blocks(
        self, exclude: Request | None = None, *, parked_only: bool = False
    ) -> int:
        """Blocks in-flight prefills still need to finish (their reservation).

        ``parked_only``: only the parked loads' (``_is_parked_load``), which
        new admissions and resumable-session growth must leave free; a running prefill can be preempted,
        so only async loads keep room for it too. A prefill that holds no
        blocks (a failed load, freed) reserves nothing: it is admitted afresh.
        """
        if parked_only and self.kv_cache_config.hisparse_host_num_blocks is not None:
            # HiSparse loads can return the host-pool admission sentinel; like
            # their host pages, they gate async loads only.
            return 0
        # The cached parked loads
        # (vllm#65285; none with the host tier), minus the request itself.
        cached = self._parked_reserved_blocks - self._parked_reservations.get(
            exclude, 0
        )
        reserving = [
            req
            for req in self._inflight_prefills
            if req is not exclude
            and (
                self._is_parked_load(req)
                or (not parked_only and req.status == RequestStatus.RUNNING)
            )
        ]
        return cached + sum(
            self._request_remaining_blocks(req) + self._parked_extra.get(req, 0)
            for req in reserving
        )

    def _reserve_parked(self, request: Request) -> None:
        """Cache a parked async KV load's reservation (vllm#65285). Set when
        parked and refreshed at promotion and when a landed load's next chunk
        falls short, the only points where its held blocks or extra change."""
        if self.kv_cache_config.hisparse_host_num_blocks is not None:
            # HiSparse's depends on free host blocks, so it is summed on demand.
            self._inflight_prefills.add(request)
            return
        blocks = self._request_remaining_blocks(request) + self._parked_extra.get(
            request, 0
        )
        cached = self._parked_reservations.get(request, 0)
        self._parked_reserved_blocks += blocks - cached
        self._parked_reservations[request] = blocks

    def _unreserve_parked(self, request: Request) -> None:
        self._parked_reserved_blocks -= self._parked_reservations.pop(request, 0)

    def _note_parked_shortfall(self, request: Request, reserved_blocks: int) -> None:
        """A landed load's next chunk just failed for room, leaving
        ``reserved_blocks`` to the other parked loads (none for a chat load,
        their remainders for a resumable one): remember what it needed beyond
        its estimated remainder, which estimator drift (a Mamba state or
        checkpoint block at promotion) can leave short. The others' share is
        theirs, not this load's need."""
        need = (
            self.kv_cache_manager.last_alloc_shortfall
            + self.kv_cache_manager.block_pool.get_num_free_blocks()
            - reserved_blocks
        )
        extra = need - self._request_remaining_blocks(request)
        if extra > 0:
            self._parked_extra[request] = extra
        else:
            self._parked_extra.pop(request, None)
        if request in self._parked_reservations:
            self._reserve_parked(request)

    def _tier_plan_counters(self):
        return self.tier_plans.counters if self.tier_plans is not None else None

    def _note_reservation_preemption(self, request: Request) -> None:
        """A resumable session's growth fell short only by a parked load's
        reservation and ``request`` is preempted for it."""
        counters = self._tier_plan_counters()
        if counters is not None:
            counters.reservation_preemptions += 1
            counters.reservation_preempt_tokens += max(
                request.num_computed_tokens - request.num_in_flight_tokens, 0
            )

    def _load_restores_replay_window(self, request: Request) -> bool:
        """Whether the KV connector's load for `request` restores every DSV41
        SWA bounded-replay group, as a P/D transfer of the request's own blocks
        does; a prefix-cache store holds no window."""
        assert self.connector is not None
        return bool(self.prefix_replay_group_ids) and set(
            self.prefix_replay_group_ids
        ).issubset(self.connector.get_loaded_kv_cache_group_ids(request))

    def _mark_prefix_replay(
        self, request: Request, num_hit_tokens: int, window_loaded: bool
    ) -> int:
        """Record where a prefix hit's replay starts and return the number of
        hit tokens to recompute; the caller rewinds the computed count by it.

        The replayed tokens are the hit's last window (see
        `Request.replay_start`): the worker rebuilds their sliding-window KV
        and leaves their cached KV alone. A hit whose KV load carries the
        window replays nothing.
        """
        if not self.prefix_replay_tokens:
            return 0
        if window_loaded:
            request.replay_start = 0
            return 0
        num_replay_tokens = min(self.prefix_replay_tokens, num_hit_tokens)
        request.replay_start = num_hit_tokens - num_replay_tokens
        return num_replay_tokens

    def _update_waiting_for_remote_kv(self, request: Request) -> None:
        """KV Connector: update request state after async recv is finished.

        When the kv transfer is ready, we cache the blocks
        and the request state will be moved back to WAITING from
        WAITING_FOR_REMOTE_KV.
        """
        assert self.connector is not None

        load_failed = request.request_id in self.failed_recving_kv_req_ids
        if load_failed:
            # Request had KV load failures; num_computed_tokens was already
            # updated in _update_requests_with_invalid_blocks
            if request.num_computed_tokens:
                # Cache any valid computed tokens.
                self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)
                if self.needs_kv_cache_zeroing:
                    # The failed load left the blocks beyond the valid
                    # prefix unwritten and their zeroing was skipped; zero
                    # them before they are recomputed locally.
                    self.kv_cache_manager.record_blocks_for_zeroing(
                        request.request_id, request.num_computed_tokens
                    )
            else:
                # No valid computed tokens, release allocated blocks.
                # There may be a local cache hit on retry.
                # (Freed blocks are re-recorded for zeroing when
                # reallocated, so the skipped blocks need no handling.)
                self.kv_cache_manager.free(request)

            self.failed_recving_kv_req_ids.remove(request.request_id)
        else:
            # Now that the blocks are ready, actually cache them.
            # This will cache the blocks iff caching is enabled.
            self.kv_cache_manager.cache_blocks(request, request.num_computed_tokens)

        # DSV41 SWA bounded replay recomputes the tail of a hit loaded without
        # its window, or of a failed load, which may have lost it; the replay
        # covers the last token. Otherwise a full prompt hit re-computes that
        # token so the next one can be sampled.
        num_replay_tokens = self._mark_prefix_replay(
            request,
            request.num_computed_tokens,
            window_loaded=not load_failed
            and self._load_restores_replay_window(request),
        )
        if num_replay_tokens > 0:
            request.num_computed_tokens -= num_replay_tokens
        elif request.num_computed_tokens == request.num_tokens:
            request.num_computed_tokens = request.num_tokens - 1
        self.finished_recving_kv_req_ids.remove(request.request_id)

    def _handle_blocked_waiting_request(self, request: Request) -> bool:
        """Returns True if scheduling of this request should proceed, False if
        it should be skipped for this step."""
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            # Check whether async loading requests are finished.
            request_id = request.request_id
            if request_id not in self.finished_recving_kv_req_ids:
                logger.debug("%s is still in WAITING_FOR_REMOTE_KVS state.", request_id)
                return False
            # Promote request to waiting or preempted.
            self._update_waiting_for_remote_kv(request)
            if self.tier_plans is None:
                self._reserve_parked(request)
            if request.num_preemptions:
                request.status = RequestStatus.PREEMPTED
            else:
                request.status = RequestStatus.WAITING
            self._refresh_queued_workload(request)

        elif request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            # Check whether grammar compilation has finished.
            struct_output_req = request.structured_output_request
            if not struct_output_req or struct_output_req.grammar is None:
                return False
            if isinstance(struct_output_req.grammar, Exception):
                self.grammar_compile_error_reqs[request.request_id] = RequestError(
                    code="validation_error",
                    message=f"Invalid structured outputs: {struct_output_req.grammar}",
                )
                return False
            # Grammar is ready, promote to waiting state.
            request.status = RequestStatus.WAITING

        elif request.status == RequestStatus.WAITING_FOR_STREAMING_REQ:
            # Streaming input request waiting for more input.
            assert not request.streaming_queue
            return False

        return True

    def _update_from_kv_xfer_finished(self, kv_connector_output: KVConnectorOutput):
        """KV Connector: update the scheduler state based on the output.

        The Worker side connectors add finished_recving and
        finished_sending reqs to the output.
        * if finished_sending: free the blocks
        # if finished_recving: add to state so we can
            schedule the request during the next step.
        """
        if self.connector is not None:
            self.connector.update_connector_output(kv_connector_output)

        # KV Connector:: update recv and send status from last step.
        for req_id in kv_connector_output.finished_recving or ():
            logger.debug("Finished recving KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._kv_transfer_req_ids.discard(req_id)
            req = self.requests[req_id]
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                self.finished_recving_kv_req_ids.add(req_id)
                self._set_kv_fetch_stage(req, KV_FETCH_COMPLETED_WAITING)
            else:
                assert RequestStatus.is_finished(req.status)
                self._aborted_kv_loads.discard(req_id)
                self._free_blocks(self.requests[req_id])
        for req_id in kv_connector_output.finished_sending or ():
            logger.debug("Finished sending KV transfer for request %s", req_id)
            assert req_id in self.requests
            self._free_blocks(self.requests[req_id])

    def _update_requests_with_invalid_blocks(
        self,
        requests: Iterable[Request],
        invalid_block_ids: set[int],
        num_scheduled_tokens: dict[str, int],
        evict_blocks: bool = True,
    ) -> tuple[set[str], int, set[int]]:
        """Identify and update requests affected by invalid KV cache blocks.

        This method scans the given requests, detects those with invalid blocks
        and adjusts their `num_computed_tokens` to the longest valid prefix.
        For observability, it also accumulates the total number of tokens that
        will need to be recomputed across all affected requests.

        Args:
            requests: The set of requests to scan for invalid blocks.
            invalid_block_ids: IDs of invalid blocks.
            num_scheduled_tokens: req_id -> number of scheduled tokens.
            evict_blocks: Whether to collect blocks for eviction (False for
                async requests which aren't cached yet).

        Returns:
            tuple:
                - affected_req_ids (set[str]): IDs of requests impacted by
                invalid blocks.
                - total_affected_tokens (int): Total number of tokens that must
                be recomputed across all affected requests.
                - blocks_to_evict (set[int]): Block IDs to evict from cache,
                including invalid blocks and downstream dependent blocks.

        """
        affected_req_ids: set[str] = set()
        total_affected_tokens = 0
        blocks_to_evict: set[int] = set()
        # If a block is invalid and shared by multiple requests in the batch,
        # these requests must be rescheduled, but only the first will recompute
        # it. This set tracks blocks already marked for recomputation.
        marked_invalid_block_ids: set[int] = set()
        for request in requests:
            is_affected = False
            marked_invalid_block = False
            req_id = request.request_id
            # One block-id list per KV cache group; single-group layouts are
            # enforced by _handle_invalid_blocks.
            (req_block_ids,) = self.kv_cache_manager.get_block_ids(req_id)
            # We iterate only over blocks that may contain externally computed
            # tokens
            req_num_computed_tokens = (
                request.num_computed_tokens - num_scheduled_tokens.get(req_id, 0)
            )

            req_num_computed_blocks = (
                req_num_computed_tokens + self.block_size - 1
            ) // self.block_size
            for idx, block_id in zip(range(req_num_computed_blocks), req_block_ids):
                if block_id not in invalid_block_ids:
                    continue

                is_affected = True

                if block_id in marked_invalid_block_ids:
                    # This invalid block is shared with a previous request
                    # and was already marked for recomputation.
                    # This means this request can still consider this block
                    # as computed when rescheduled.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    continue

                marked_invalid_block_ids.add(block_id)

                if marked_invalid_block:
                    # This request has already marked an invalid block for
                    # recomputation and updated its num_computed_tokens.
                    continue

                marked_invalid_block = True
                # Truncate the computed tokens at the first failed block
                request.num_computed_tokens = idx * self.block_size
                num_affected_tokens = (
                    req_num_computed_tokens - request.num_computed_tokens
                )
                total_affected_tokens += num_affected_tokens

                # collect invalid block and all downstream dependent blocks
                if evict_blocks:
                    blocks_to_evict.update(req_block_ids[idx:])

            if is_affected:
                if not marked_invalid_block:
                    # All invalid blocks of this request are shared with
                    # previous requests and will be recomputed by them.
                    # Revert to considering only cached tokens as computed.
                    # Currently this only applies to sync loading; Async
                    # loading does not yet support block sharing
                    total_affected_tokens += (
                        request.num_computed_tokens - req_num_computed_tokens
                    )
                    request.num_computed_tokens = req_num_computed_tokens

                affected_req_ids.add(request.request_id)
                self._refresh_queued_workload(request)

        return affected_req_ids, total_affected_tokens, blocks_to_evict

    def _handle_failed_recving(self, failed_req_ids: set[str]) -> set[str]:
        """Fail closed for layouts whose block IDs are not globally unique."""
        affected_req_ids: set[str] = set()
        for req_id in failed_req_ids:
            request = self.requests.get(req_id)
            if (
                request is not None
                and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                affected_req_ids.add(req_id)
                if self.recompute_kv_load_failures:
                    request.num_computed_tokens = 0
                    self._refresh_queued_workload(request)
                    self.failed_recving_kv_req_ids.add(req_id)
        return set() if self.recompute_kv_load_failures else affected_req_ids

    def _handle_invalid_blocks(
        self, invalid_block_ids: set[int], num_scheduled_tokens: dict[str, int]
    ) -> set[str]:
        """Handle requests affected by invalid KV cache blocks.

        Returns:
            Set of affected request IDs to skip in update_from_output main loop.

        """
        if len(self.kv_cache_config.kv_cache_groups) > 1:
            # Block IDs are only unique within a group, so a flat set of
            # invalid block IDs cannot be mapped back to requests.
            raise RuntimeError(
                "A KV connector reported block-level load failures "
                "(invalid_block_ids) which is not supported for models "
                "with multiple KV cache groups. "
                "Connectors must report failed requests via "
                "KVConnectorTransferResults.failed_recving instead."
            )

        should_fail = not self.recompute_kv_load_failures

        # handle async KV loads (not cached yet, evict_blocks=False)
        async_load_reqs = (
            req
            for req in self.kv_holding_waiting
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        )
        async_failed_req_ids, num_failed_tokens, _ = (
            self._update_requests_with_invalid_blocks(
                async_load_reqs,
                invalid_block_ids,
                num_scheduled_tokens,
                evict_blocks=False,
            )
        )

        total_failed_requests = len(async_failed_req_ids)
        total_failed_tokens = num_failed_tokens

        # handle sync loads (may be cached, collect blocks for eviction)
        sync_failed_req_ids, num_failed_tokens, sync_blocks_to_evict = (
            self._update_requests_with_invalid_blocks(
                self.running, invalid_block_ids, num_scheduled_tokens, evict_blocks=True
            )
        )

        total_failed_requests += len(sync_failed_req_ids)
        total_failed_tokens += num_failed_tokens

        if not total_failed_requests:
            return set()

        # evict invalid blocks and downstream dependent blocks from cache
        # only when not using recompute policy (where blocks will be recomputed
        # and reused by other requests sharing them)
        if sync_blocks_to_evict and not self.recompute_kv_load_failures:
            self.kv_cache_manager.evict_blocks(sync_blocks_to_evict)

        if should_fail:
            all_failed_req_ids = async_failed_req_ids | sync_failed_req_ids
            logger.error(
                "Failing %d request(s) due to KV load failure "
                "(failure_policy=fail, %d tokens affected). Request IDs: %s",
                total_failed_requests,
                total_failed_tokens,
                all_failed_req_ids,
            )
            return all_failed_req_ids

        logger.warning(
            "Recovered from KV load failure: "
            "%d request(s) rescheduled (%d tokens affected).",
            total_failed_requests,
            total_failed_tokens,
        )

        # Mark async requests with KV load failures for retry once loading completes
        self.failed_recving_kv_req_ids |= async_failed_req_ids
        # Return sync affected IDs to skip in update_from_output
        return sync_failed_req_ids
