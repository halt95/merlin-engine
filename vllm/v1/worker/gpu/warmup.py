# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.

import gc
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.merlin import qwen4_suffix_draft
from vllm.model_executor.warmup.startup_timing import startup_warmup_phase
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request
from vllm.v1.worker.extensible_kv_cache import (
    ensure_kv_cache_blocks,
    num_committable_kv_blocks,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _reserved_block_count(
    num_tokens: int,
    group: KVCacheGroup,
    *,
    vllm_config: VllmConfig,
    num_lookahead_tokens: int,
    max_model_len: int,
    max_encoder_len: int,
    dcp_world_size: int = 1,
) -> int:
    """Number of blocks the scheduler would hold for a request of `num_tokens`.

    Warmup hand-builds its `SchedulerOutput`s, so it must reserve what
    `KVCacheManager.allocate_slots` reserves: the token range plus
    `num_lookahead_tokens`, where the speculator writes the KV of its drafts.
    A DCP-sharded block holds `dcp_world_size` times its tokens.
    """
    block_size = group.block_size
    config = group.manager_config
    if issubclass(config.manager_cls, CircularBufferManager):
        # Circular caches keep one physical ring block for the request lifetime.
        return 1
    if issubclass(config.manager_cls, CrossAttentionManager):
        # Cross-attention blocks cover the encoder sequence only.
        return cdiv(max_encoder_len, block_size)
    num_speculative_blocks = 0
    if isinstance(config.params, MambaManager.Params):
        # MambaManager appends speculative running-state blocks either way;
        # with prefix caching it sizes from the uncapped, lookahead-free token
        # range.
        num_speculative_blocks = config.params.num_speculative_blocks
        if config.params.enable_prefix_caching:
            return cdiv(num_tokens, block_size) + num_speculative_blocks
    if group.dcp_sharded:
        block_size *= dcp_world_size
    num_tokens = min(num_tokens + num_lookahead_tokens, max_model_len)
    num_blocks = cdiv(num_tokens, block_size) + num_speculative_blocks
    if isinstance(config.params, MambaManager.Params):
        # MambaManager may hold more blocks than its block-table row length.
        return num_blocks
    return min(num_blocks, group.max_num_blocks_per_req(vllm_config, max_model_len))


def _warmup_token_ids(model_runner: GPUModelRunner, num_tokens: int) -> list[int]:
    """Distinct-looking prompt token ids that stay within the vocabulary, which
    can be smaller than a full-budget or full-length prompt."""
    vocab_size = model_runner.model_config.get_vocab_size()
    return [i % vocab_size for i in range(num_tokens)]


def _warmup_block_counter(
    model_runner: GPUModelRunner,
) -> Callable[[int, KVCacheGroup], int]:
    """Bind `_reserved_block_count` to `model_runner`'s reservation policy."""
    vllm_config = model_runner.vllm_config
    num_lookahead_tokens = vllm_config.num_lookahead_tokens
    max_model_len = model_runner.max_model_len
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size

    def block_count(num_tokens: int, group: KVCacheGroup) -> int:
        return _reserved_block_count(
            num_tokens,
            group,
            vllm_config=vllm_config,
            num_lookahead_tokens=num_lookahead_tokens,
            max_model_len=max_model_len,
            max_encoder_len=max_encoder_len,
            dcp_world_size=dcp_world_size,
        )

    return block_count


def _cap_num_warmup_reqs(
    model_runner: GPUModelRunner, num_reqs: int, num_tokens_per_req: int
) -> int:
    """Limit synthetic requests to the scheduler's token budget."""
    spec_config = model_runner.speculative_config
    num_draft_slots = (
        spec_config.max_num_new_slots_for_drafting if spec_config is not None else 0
    )
    return min(
        num_reqs, model_runner.max_num_tokens // (num_tokens_per_req + num_draft_slots)
    )


def _run_step(
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any] | None,
    scheduler_output: SchedulerOutput,
) -> None:
    """Run one synthetic step and wait for the GPU to finish it.

    UvaBufferPool reuses a staging slot two writes later, which is safe in
    serving because the engine waits on each step's output. Warmup discards
    the outputs, so without this a slow GPU reads slots already overwritten.
    """
    worker_execute_model(scheduler_output)
    if worker_sample_tokens is not None:
        worker_sample_tokens(None)
    torch.accelerator.synchronize()


@contextmanager
def _fixed_draft_counts(model_runner: GPUModelRunner) -> Iterator[None]:
    """Verify fixed draft counts: adaptive costs are calibrated during
    capture, after the warmups."""
    adaptive_verification = model_runner.adaptive_verification
    model_runner.adaptive_verification = None
    rejection_sampler = model_runner.rejection_sampler
    adaptive_sampling = (
        rejection_sampler is not None and rejection_sampler.enable_adaptive_verification
    )
    if adaptive_sampling:
        assert rejection_sampler is not None
        rejection_sampler.enable_adaptive_verification = False
    try:
        yield
    finally:
        model_runner.adaptive_verification = adaptive_verification
        if adaptive_sampling:
            assert rejection_sampler is not None
            rejection_sampler.enable_adaptive_verification = True


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
    prompt_logprobs: int | None = None,
    prefill_only_fallback: bool = False,
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs,
    requesting prompt_logprobs on the prefill requests.

    Prefill tokens beyond what one request can hold (max_model_len - 1) are
    split across further prefill requests, up to max_num_reqs. If
    prefill_only_fallback, the prefills run alone when request slots rather
    than tokens limit them, including on a runner limited to one request.
    """
    with_decode = model_runner.max_num_reqs >= 2
    if model_runner.is_pooling_model or not (with_decode or prefill_only_fallback):
        return False

    max_prefill_len = model_runner.max_model_len - 1
    # The decode request verifies a full set of drafts, as in serving: some
    # backends allocate their largest decode workspace only to verify.
    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len if num_spec_steps else 1
    if with_decode and prefill_only_fallback:
        # The decode request takes a slot a further prefill could fill.
        with_decode = (
            cdiv(num_tokens - decode_query_len, max_prefill_len)
            < model_runner.max_num_reqs
        )
    num_decode_reqs = int(with_decode)
    decode_scheduled_tokens = num_decode_reqs * decode_query_len
    num_prefill_reqs = min(
        cdiv(num_tokens - decode_scheduled_tokens, max_prefill_len),
        model_runner.max_num_reqs - num_decode_reqs,
    )
    num_warmup_reqs = num_decode_reqs + num_prefill_reqs
    num_tokens = min(
        num_tokens, decode_scheduled_tokens + num_prefill_reqs * max_prefill_len
    )
    # This synthetic batch bypasses the scheduler's correction-slot reservation.
    spec_config = model_runner.speculative_config
    if spec_config is not None:
        # Keep room for the draft slots of every request.
        num_tokens = min(
            num_tokens,
            model_runner.max_num_tokens
            - num_warmup_reqs * spec_config.max_num_new_slots_for_drafting,
        )
    if num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    decode_req_ids = [decode_req_id] if with_decode else []
    decode_prompt_len = 2
    total_prefill_len = num_tokens - decode_scheduled_tokens
    # Full-length prompts first, then the remainder.
    prefill_lens = [
        min(max_prefill_len, total_prefill_len - i)
        for i in range(0, total_prefill_len, max_prefill_len)
    ]
    decode_token_ids = _warmup_token_ids(model_runner, decode_prompt_len)

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    decode_prefill_block_counts = [
        block_count(decode_prompt_len, s) * num_decode_reqs for s in kv_cache_groups
    ]
    decode_block_counts = [
        block_count(decode_prompt_len + decode_scheduled_tokens, s) * num_decode_reqs
        for s in kv_cache_groups
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        [block_count(prefill_len, s) for s in kv_cache_groups]
        for prefill_len in prefill_lens
    ]
    required_blocks = sum(decode_block_counts) + sum(map(sum, prefill_block_counts))
    num_blocks = num_committable_kv_blocks(model_runner)
    # Drop extra prefill requests the committable blocks cannot hold.
    while num_blocks <= required_blocks and len(prefill_lens) > 1:
        prefill_lens.pop()
        required_blocks -= sum(prefill_block_counts.pop())
    num_tokens = decode_scheduled_tokens + sum(prefill_lens)
    prefill_req_ids = [
        f"{req_id_prefix}_prefill_{i}_" for i in range(len(prefill_lens))
    ]
    if num_blocks <= required_blocks:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because only %d KV blocks "
            "are available for %d required warmup blocks.",
            num_blocks,
            required_blocks,
        )
        return False
    ensure_kv_cache_blocks(model_runner, 1 + required_blocks)

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        block_ids = list(range(next_block_id, next_block_id + num_blocks))
        next_block_id += num_blocks
        return block_ids

    # Split pools: each group's ids in its pool.
    from vllm.merlin.hy4_indexpage import split_warmup_allocator

    _alloc_blocks = split_warmup_allocator(model_runner.kv_cache_config, _alloc_blocks)
    # A packed ring's id is its pool id x slots.
    from vllm.merlin.slot_packed_warmup import slot_packed_warmup_allocator

    _alloc_blocks = slot_packed_warmup_allocator(
        model_runner.kv_cache_config, _alloc_blocks
    )

    sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
    )

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len

    decode_new_blocks = tuple(_alloc_blocks(n) for n in decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    if with_decode:
        mixed_output.scheduled_cached_reqs = cached_decode_req
    prefill_sampling_params = SamplingParams(
        max_tokens=2,
        temperature=0.0,
        watermarking=False,
        prompt_logprobs=prompt_logprobs,
    )
    mixed_output.scheduled_new_reqs = []
    mixed_output.num_scheduled_tokens = dict.fromkeys(
        decode_req_ids, decode_scheduled_tokens
    )
    if num_spec_steps:
        mixed_output.scheduled_spec_decode_tokens = {
            req_id: [0] * num_spec_steps for req_id in decode_req_ids
        }
    for req_id, prefill_len, block_counts in zip(
        prefill_req_ids, prefill_lens, prefill_block_counts
    ):
        prefill_token_ids = _warmup_token_ids(model_runner, prefill_len)
        mixed_output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prefill_token_ids,
                mm_features=[],
                sampling_params=prefill_sampling_params,
                pooling_params=None,
                block_ids=tuple(_alloc_blocks(n) for n in block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prefill_token_ids,
            )
        )
        mixed_output.num_scheduled_tokens[req_id] = prefill_len
    mixed_output.total_num_scheduled_tokens = num_tokens

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {*decode_req_ids, *prefill_req_ids}

    context = mixed_step_context or nullcontext()
    fixed_drafts = (
        _fixed_draft_counts(model_runner) if num_spec_steps else nullcontext()
    )
    model_runner.kv_connector.set_disabled(True)
    try:
        with fixed_drafts:
            if with_decode:
                _run_step(
                    worker_execute_model, worker_sample_tokens, decode_prefill_output
                )
            with context:
                _run_step(worker_execute_model, worker_sample_tokens, mixed_output)
            _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


def run_context_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_context_tokens: int,
) -> bool:
    """Run a prefill step over about `num_context_tokens` of cached context.

    MLA up-projects a prefix cache hit's context chunk by chunk, a transient
    that no step starting from an empty prefix reaches. The queries are kept
    short: the full-budget step already measured theirs.
    """
    query_len = model_runner.decode_query_len + 1
    # Leave room for a sampled token after the prompt; and no request needs
    # more context than the step does.
    context_len = min(model_runner.max_model_len - query_len - 1, num_context_tokens)
    if model_runner.is_pooling_model or context_len <= 0:
        return False

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    block_count = _warmup_block_counter(model_runner)
    block_counts = [block_count(context_len + query_len, g) for g in kv_cache_groups]
    blocks_per_req = max(sum(block_counts), 1)
    num_reqs = min(
        cdiv(num_context_tokens, context_len),
        _cap_num_warmup_reqs(model_runner, model_runner.max_num_reqs, query_len),
        (num_committable_kv_blocks(model_runner) - 1) // blocks_per_req,
    )
    if num_reqs < 1:
        return False
    ensure_kv_cache_blocks(model_runner, 1 + num_reqs * blocks_per_req)

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        return list(range(next_block_id, next_block_id := next_block_id + num_blocks))

    # A packed ring's id is its pool id x slots.
    from vllm.merlin.slot_packed_warmup import slot_packed_warmup_allocator

    _alloc_blocks = slot_packed_warmup_allocator(
        model_runner.kv_cache_config, _alloc_blocks
    )

    req_ids = [f"_context_warmup_{i}_" for i in range(num_reqs)]
    token_ids = _warmup_token_ids(model_runner, context_len + query_len)
    sampling_params = SamplingParams(max_tokens=1, temperature=0.0)
    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = (
        model_runner.vllm_config.num_scheduled_spec_tokens
    )
    prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in block_counts),
            num_computed_tokens=context_len,
            lora_request=None,
            prefill_token_ids=token_ids,
        )
        for req_id in req_ids
    ]
    prefill_output.num_scheduled_tokens = dict.fromkeys(req_ids, query_len)
    prefill_output.total_num_scheduled_tokens = num_reqs * query_len

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)

    model_runner.kv_connector.set_disabled(True)
    try:
        _run_step(worker_execute_model, worker_sample_tokens, prefill_output)
        _run_step(worker_execute_model, None, cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@contextmanager
def _measure_sizing_step(
    model_runner: GPUModelRunner, label: str = "step"
) -> Iterator[None]:
    """Record how far a sizing step grows torch's reservation from an emptied
    cache, as serving starts once the cache is sized. Unlike the allocated
    peak, this includes fragmentation, e.g. a large per-layer workspace that
    no longer fits the segments freed around it. Allocations the step keeps
    are not counted."""
    kv_cache = model_runner.extensible_kv_cache
    if kv_cache is None:
        yield
        return
    device = model_runner.device
    kv_cache.record_transient_peak()
    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    stats = torch.accelerator.memory_stats(device)
    reserved_before = stats.get("reserved_bytes.all.current", 0)
    allocated_before = stats.get("allocated_bytes.all.current", 0)
    # Free parts of split segments before.
    split_before = stats.get("inactive_split_bytes.all.current", 0)
    yield
    stats = kv_cache.record_transient_peak()
    left_allocated = max(
        stats.get("allocated_bytes.all.current", 0) - allocated_before, 0
    )
    # Keep what torch cannot release at its
    # cap. Serving runs under set_torch_memory_limit, and at the cap torch frees
    # its cached whole free segments before it grows, so of the reservation
    # growth only allocated bytes and the free parts of split segments (in use
    # around them, e.g. a workspace that no longer fits the segment a kept buffer
    # split) must stay free. The sum of the two peaks bounds that; the
    # reservation growth stays the cap on it.
    reserved_growth = (
        stats.get("reserved_bytes.all.peak", 0) - reserved_before - left_allocated
    )
    allocated_peak = stats.get("allocated_bytes.all.peak", 0) - allocated_before
    split_peak = stats.get("inactive_split_bytes.all.peak", 0) - split_before
    held = reserved_growth
    from vllm.merlin.nemochonk.scope import is_nemochonk

    if is_nemochonk(getattr(model_runner, "model_config", None)):
        held = min(held, allocated_peak + split_peak - left_allocated)
    kv_cache.torch_reserve_growth_bytes = max(kv_cache.torch_reserve_growth_bytes, held)
    # Log-only: which step sets the kept transient.
    logger.info(
        "KV sizing step %s: reservation growth %.3f GiB, allocated peak %.3f GiB, "
        "split-segment free peak %.3f GiB, left allocated %.3f GiB; %.3f GiB kept",
        label,
        reserved_growth / 2**30,
        allocated_peak / 2**30,
        split_peak / 2**30,
        left_allocated / 2**30,
        held / 2**30,
    )


@torch.inference_mode()
def run_kv_cache_sizing_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run the steps an extensible KV cache measures its transient reserve on.
    These size rather than compile, so they run without JIT warmup.
    """
    if model_runner.is_encoder_decoder:
        return
    # Profiling skipped attention; measure it on the largest possible step,
    # split across requests when max_model_len < max_num_batched_tokens.
    max_logprobs = model_runner.model_config.max_logprobs
    prompt_logprobs = max_logprobs if max_logprobs != 0 else None
    max_num_tokens = model_runner.scheduler_config.max_num_batched_tokens
    max_prompt_len = min(max_num_tokens, model_runner.max_model_len)
    # Prompt logprobs are computed for every token of a step that requests
    # them, so request them on a single-prompt step: on the full budget,
    # max_logprobs=-1 would reserve full-vocab logprobs for every token.
    # Without room for a second prefill request the steps would be the same.
    if (
        prompt_logprobs is not None
        and max_prompt_len < max_num_tokens
        and model_runner.max_num_reqs > 1
    ):
        run_mixed_prefill_decode_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            max_prompt_len,
            prompt_logprobs=prompt_logprobs,
            prefill_only_fallback=True,
            mixed_step_context=_measure_sizing_step(
                model_runner, "prompt-logprobs"
            ),
        )
        prompt_logprobs = None
    run_mixed_prefill_decode_warmup(
        model_runner,
        worker_execute_model,
        worker_sample_tokens,
        max_num_tokens,
        prompt_logprobs=prompt_logprobs,
        prefill_only_fallback=True,
        mixed_step_context=_measure_sizing_step(
            model_runner, f"full-budget prompt_logprobs={prompt_logprobs}"
        ),
    )
    if model_runner.model_config.use_mla:
        from vllm.model_executor.layers.attention.mla_attention import (
            MLACommonMetadataBuilder,
        )

        # Fill one chunked-context workspace, so the measured peak covers
        # up-projecting a prefix cache hit's context.
        workspace_size = (
            MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                model_runner.vllm_config
            )
        )

        with _measure_sizing_step(model_runner, "MLA context"):
            run_context_prefill_warmup(
                model_runner, worker_execute_model, worker_sample_tokens, workspace_size
            )


# (GitHub PR #34)
def _greedy_logprobs_warmup(model_runner: GPUModelRunner) -> bool:
    """(GitHub PR #34 by brandon-nuttall) - the
    extra greedy logprobs=0 warm-up pass runs with MERLIN_SPEC_JIT_NOSPEC on
    (the default; =0 skips it) and only where the vocab-parallel greedy argmax would bypass the rejection
    sampler in the plain greedy pass."""
    from vllm.merlin import spec_jit_nospec

    if not spec_jit_nospec.on():
        return False
    from vllm.merlin.inkling2_argmax import vocab_parallel_argmax_enabled

    return bool(vocab_parallel_argmax_enabled(model_runner))


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run scheduler-realistic prefill and decode steps to JIT compile kernels.

    We must call the provided worker's execute_model for pipeline parallel
    coordination.
    """
    with _fixed_draft_counts(model_runner):
        _warmup_kernels(model_runner, worker_execute_model, worker_sample_tokens)
        # All PP ranks must run the same forwards to match sends and receives.
        if model_runner.speculative_config is not None:
            # Greedy batches skip logits processing, so rejection kernels
            # also see model-dtype logits instead of FP32.
            _warmup_kernels(
                model_runner, worker_execute_model, worker_sample_tokens, greedy=True
            )
            # (GitHub PR #34) - with the
            # vocab-parallel greedy argmax on, the greedy pass above takes
            # try_vocab_parallel_sample and skips the rejection sampler; a
            # greedy logprobs=0 pass compiles the model-dtype rejection kernels
            # and the top-1 log-softmax before READY. Runs with
            # MERLIN_SPEC_JIT_NOSPEC on (the default); =0 = the stock warm-up.
            if _greedy_logprobs_warmup(model_runner):
                _warmup_kernels(
                    model_runner,
                    worker_execute_model,
                    worker_sample_tokens,
                    greedy=True,
                    logprobs=0,
                )
    adaptive_verification = model_runner.adaptive_verification
    if adaptive_verification is not None:
        adaptive_verification.warmup_budget_kernel()
    acceptance_estimator = getattr(
        model_runner.speculator, "acceptance_estimator", None
    )
    if acceptance_estimator is not None:
        acceptance_estimator.warmup()


def _warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    greedy: bool = False,
    logprobs: int | None = None,  # (GitHub PR #34)
) -> None:
    if model_runner.vllm_config.is_mm_encoder_only:
        return

    num_spec_steps = model_runner.vllm_config.num_scheduled_spec_tokens
    decode_query_len = model_runner.decode_query_len
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    # Upper bound on the decode steps built in `decode_steps` below.
    num_decode_steps = 1
    if not model_runner.is_pooling_model:
        num_decode_steps = 5 if num_spec_steps > 0 else 3
    # Size the block allocation for the worst case: every request advancing
    # decode_query_len tokens on every decode step.
    decode_len = prompt_len + num_decode_steps * decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups

    # Encoder-decoder models: give each warmup request a dummy encoder input so
    # cross-attention warms up over a realistic, non-empty key sequence.
    # The dummy mm_feature is registered in the encoder cache and only its encoder
    # length is read (not the inputs themselves); the encoder itself is not scheduled.
    max_encoder_len = getattr(model_runner.model_state, "max_encoder_len", 0)
    warmup_mm_features: list[MultiModalFeatureSpec] = []
    if model_runner.is_encoder_decoder and max_encoder_len:
        warmup_mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="",
                identifier="_warmup_encoder",
                mm_position=PlaceholderRange(offset=0, length=max_encoder_len),
            )
        ]

    # Compute per-request block counts for each KV cache group.
    block_count = _warmup_block_counter(model_runner)
    prefill_block_counts = [block_count(prompt_len, s) for s in kv_cache_groups]
    decode_block_counts = [block_count(decode_len, s) for s in kv_cache_groups]
    max_blocks_per_req = sum(decode_block_counts)

    num_reqs = _cap_num_warmup_reqs(
        model_runner,
        model_runner.scheduler_config.max_num_seqs,
        max(prompt_len, decode_query_len),
    )
    block_tables = getattr(model_runner, "block_tables", None)
    null_blocks = block_tables is not None and (
        block_tables.redirect_writes_to_null_block
    )
    if max_blocks_per_req > 0 and not null_blocks:
        # Reserve block 0 (null block) and ensure we have enough blocks.
        # Encoder-only models allocate no KV blocks, so this cap doesn't apply.
        num_reqs = min(
            num_reqs,
            max(1, (num_committable_kv_blocks(model_runner) - 1) // max_blocks_per_req),
        )
        ensure_kv_cache_blocks(model_runner, 1 + num_reqs * max_blocks_per_req)

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_task = model_runner.model_config.get_pooling_task(
            model_runner.get_supported_tasks()
        )
        pooling_params = PoolingParams(task=pooling_task)
        pooling_params.verify(model_runner.model_config)
    else:
        sampling_params = (
            # Logprobs None except the GitHub PR #34 pass
            SamplingParams(temperature=0, logprobs=logprobs)
            if greedy
            else SamplingParams.for_sampler_warmup()
        )
        pooling_params = None

    # Assign distinct block IDs per request per group. 0 null block, start from 1.
    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        return list(range(next_block_id, next_block_id := next_block_id + num_blocks))

    # Split pools: each group's ids in its pool.
    from vllm.merlin.hy4_indexpage import split_warmup_allocator

    _alloc_blocks = split_warmup_allocator(model_runner.kv_cache_config, _alloc_blocks)
    # A packed ring's id is its pool id x slots.
    from vllm.merlin.slot_packed_warmup import slot_packed_warmup_allocator

    _alloc_blocks = slot_packed_warmup_allocator(
        model_runner.kv_cache_config, _alloc_blocks
    )

    # The KV-block zeroing kernel is driven by the scheduler's
    # new_block_ids_to_zero, so none of the steps below reach it.
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.warmup(model_runner.kv_cache_config.num_blocks)

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(
                req_ids[i],
                prompt_token_ids,
                sampling_params,
                pooling_params,
                mm_features=warmup_mm_features,
            ),
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.num_spec_tokens_to_schedule = num_spec_steps
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    with startup_warmup_phase(model_runner.vllm_config, "scheduler_prefill"):
        worker_execute_model(prefill_output)

    if not model_runner.is_pooling_model:
        # Warm up sampler and perform a decode step for non-pooling models.

        grammar_output = None
        if model_runner.is_last_pp_rank:
            # Build a GrammarOutput to exercise the structured output bitmask
            # kernel during the prefill step.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids) * model_runner.decode_query_len, bitmask_width),
                fill_value=-1,
                dtype=np.int32,
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
            )

        worker_sample_tokens(grammar_output)

        # Per-request state carried across the decode steps.
        req_computed = [prompt_len] * num_reqs
        req_blocks = [list(prefill_block_counts) for _ in range(num_reqs)]
        req1_init_blocks = (
            tuple(bids for bids in new_reqs[1].block_ids) if num_reqs >= 2 else None
        )

        def _run_decode_step(
            indices: list[int],
            spec_flags: list[bool],
            suffix_step: bool = False,
        ) -> None:
            """Decode `indices`, spec-decoding the ones flagged in `spec_flags`."""
            cached_req_data = CachedRequestData.make_empty()
            cached_req_data.req_ids = [req_ids[i] for i in indices]
            cached_req_data.num_computed_tokens = [req_computed[i] for i in indices]
            cached_req_data.num_output_tokens = [1] * len(indices)
            cached_req_data.new_block_ids = []

            step_num_scheduled_tokens: dict[str, int] = {}
            step_spec_tokens: dict[str, list[int]] = {}
            for i, use_spec in zip(indices, spec_flags):
                num_tokens = decode_query_len if use_spec else 1
                after = req_computed[i] + num_tokens
                deltas = [
                    block_count(after, spec) - held
                    for spec, held in zip(kv_cache_groups, req_blocks[i])
                ]
                cached_req_data.new_block_ids.append(
                    tuple(_alloc_blocks(n) for n in deltas) if any(deltas) else None
                )
                req_blocks[i] = [
                    held + delta for held, delta in zip(req_blocks[i], deltas)
                ]
                step_num_scheduled_tokens[req_ids[i]] = num_tokens
                if use_spec:
                    step_spec_tokens[req_ids[i]] = [0] * num_spec_steps

            decode_output = SchedulerOutput.make_empty()
            decode_output.num_spec_tokens_to_schedule = num_spec_steps
            decode_output.merlin_suffix_step = suffix_step
            decode_output.scheduled_cached_reqs = cached_req_data
            decode_output.num_scheduled_tokens = step_num_scheduled_tokens
            decode_output.scheduled_spec_decode_tokens = step_spec_tokens
            decode_output.total_num_scheduled_tokens = sum(
                step_num_scheduled_tokens.values()
            )

            with startup_warmup_phase(
                model_runner.vllm_config,
                "scheduler_decode",
                f"requests={len(indices)} spec_flags={spec_flags}",
            ):
                worker_execute_model(decode_output)
                worker_sample_tokens(None)

            for i, use_spec in zip(indices, spec_flags):
                req_computed[i] += decode_query_len if use_spec else 1

        all_indices = list(range(num_reqs))
        use_spec_decode = num_spec_steps > 0

        # Decode steps to warm, as (request indices, per-request spec flag).
        # Under spec decoding the scheduler drops requests the drafter proposed
        # nothing for, so warm each batch shape with and without draft tokens.
        decode_steps: list[tuple[list[int], list[bool]]] = [
            (all_indices, [use_spec_decode] * num_reqs),
        ]
        if num_reqs >= 2:
            # Mixed spec / non-spec: GDN and KDA reclassify the non-spec decode
            # as a prefill and split the batch into spec/non-spec token indices.
            decode_steps.append(([0, 1], [use_spec_decode, False]))
            if use_spec_decode:
                # Exercise the model paths that split a batch by whether each
                # request received draft tokens.
                decode_steps.append(([0, 1], [False, False]))
        if num_reqs > 1:
            decode_steps.append(([0], [use_spec_decode]))
            if use_spec_decode:
                decode_steps.append(([0], [False]))
        elif use_spec_decode:
            decode_steps.append(([0], [False]))

        for step_indices, step_spec_flags in decode_steps:
            _run_decode_step(step_indices, step_spec_flags)
        # Warm the mixed prefill+spec-decode path on NemoChonk so fallback
        # kernels (`_causal_conv1d_update_kernel` varlen+spec and non-fused
        # `_gdp_recoverssm_verify_kernel`) compile before READY even when
        # `NEMOCHONK_GDP_FUSED_VERIFY=1` serves pure-decode steps.
        from vllm.merlin.nemochonk.scope import is_nemochonk

        if (
            use_spec_decode
            and num_reqs >= 2
            and req1_init_blocks is not None
            and is_nemochonk(model_runner.model_config)
        ):
            mixed_finish = SchedulerOutput.make_empty()
            mixed_finish.finished_req_ids = {req_ids[1]}
            worker_execute_model(mixed_finish)

            mixed_prefill_id = "_warmup_mixed_"
            mixed_new = NewRequestData.from_request(
                Request(
                    mixed_prefill_id,
                    prompt_token_ids,
                    sampling_params,
                    pooling_params,
                    mm_features=warmup_mm_features,
                ),
                block_ids=req1_init_blocks,
                prefill_token_ids=prompt_token_ids,
            )
            after0 = req_computed[0] + decode_query_len
            deltas0 = [
                block_count(after0, spec) - held
                for spec, held in zip(kv_cache_groups, req_blocks[0])
            ]
            mixed_cached = CachedRequestData.make_empty()
            mixed_cached.req_ids = [req_ids[0]]
            mixed_cached.num_computed_tokens = [req_computed[0]]
            mixed_cached.num_output_tokens = [1]
            mixed_cached.new_block_ids = [
                tuple(_alloc_blocks(n) for n in deltas0) if any(deltas0) else None
            ]
            req_blocks[0] = [
                held + delta for held, delta in zip(req_blocks[0], deltas0)
            ]
            mixed_out = SchedulerOutput.make_empty()
            mixed_out.num_spec_tokens_to_schedule = num_spec_steps
            mixed_out.scheduled_new_reqs = [mixed_new]
            mixed_out.scheduled_cached_reqs = mixed_cached
            mixed_out.num_scheduled_tokens = {
                req_ids[0]: decode_query_len,
                mixed_prefill_id: prompt_len,
            }
            mixed_out.scheduled_spec_decode_tokens = {
                req_ids[0]: [0] * num_spec_steps
            }
            mixed_out.total_num_scheduled_tokens = decode_query_len + prompt_len
            with startup_warmup_phase(
                model_runner.vllm_config,
                "scheduler_mixed",
                "nemochonk prefill+spec",
            ):
                worker_execute_model(mixed_out)
                worker_sample_tokens(None)
            req_computed[0] = after0
            req_ids.append(mixed_prefill_id)
            req_ids.remove(req_ids[1])
        # Warm the suffix lookup kernels and
        # the point-mass verify: one suffix propose, then the step verifying it
        # (config-keyed, so every rank runs the same steps).
        if use_spec_decode and qwen4_suffix_draft.active(model_runner.vllm_config):
            _run_decode_step([0], [True], suffix_step=True)
            _run_decode_step([0], [True])

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)
    if model_runner.speculator is not None:
        # Reset state for drafters that learn across requests.
        model_runner.speculator.reset_state()
    model_runner.kv_connector.set_disabled(False)
    if model_runner.kv_block_zeroer is not None:
        model_runner.kv_block_zeroer.zero_block_ids([0])
    torch.accelerator.synchronize()
