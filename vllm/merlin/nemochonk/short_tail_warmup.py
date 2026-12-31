# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk on sm_8x: run a prompt's short last piece once before the server is ready.

The indexer scores a decode step with one kernel per step width: ``_paged_logits_kernel`` has the width as the
compile-time argument ``NEXT_N``. Which widths a served step has (``indexer_op_sm86._decode``,
``utils.split_decodes_and_prefills``):

* 1 + K, a verify step with K drafts. The CUDA graph captures build it.
* 1 to K, a prompt whose last piece is that short: its length, or what a prefix cache hit or the prompt step leaves
  over. The step's first request sets the width, whatever else is in the step. Every start can meet it, with and
  without ``--swarm``. The captures spread their tokens over up to ``max_num_seqs`` requests and so build some of
  these widths, which ones depends on the sizes: with 24 requests and 48 tokens 1 and 2, but not 3 (2026-12-29:
  120,067 tokens in blocks of 1,792 left three, and the kernel compiled while serving).
* With mixed widths (``MERLIN_NEMOCHONK_MIXED_DECODE_WIDTHS=1`` or ADAPTIVE_MTP=1) short pieces of different length
  share a step: the widest one sets the width, and the shorter ones go through the pack and unpack kernels.

The kernel's other arguments don't vary: row lengths are always per row, the block table's stride is the table's own
width, and the logits are a whole number of 64-column tiles or the full width wide.

A prompt of one or two tokens in all, beside a verify step, goes the other way, through the scorer for prompts. There
``_pack_keys_kernel`` (more than one card per context) has the logits' width as an ordinary argument, and Triton
compiles such a number three times: for 1, for multiples of 16, for the rest. ``short_prompts`` has a prompt for each.
The key cache's write has the step's token count that way. With two requests, or without drafts, the captures end at 8
tokens and no other step of the start had a multiple of 16, so the first such prompt step compiled it while serving
(2026-12-21, three cards). The last of ``short_prompts`` makes such a step.

So the start runs these steps for real, as the engine schedules a prefix cache hit: every other kernel of such a step
(sparse attention, linear attention, experts, sampler, drafter) then has its own arguments too, without a list of them
here. Steps only: no kernel and no result changes, and the steps' memory goes back to torch's pool.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)


def short_tail_steps(num_speculative_tokens: int, mixed_widths: bool) -> list[tuple[int, ...]]:
    """The last pieces of each step, in tokens per request. With one draft or none there is only the piece of one
    token; without drafts it is an ordinary decode step, which the captures build."""
    steps = [(n,) for n in range(1, num_speculative_tokens + 1)]
    if mixed_widths and num_speculative_tokens > 1:
        steps += [(1, n) for n in range(2, num_speculative_tokens + 1)]
    return steps


def short_prompts(decode_query_len: int, dcp_size: int) -> list[int]:
    """Whole prompts, in tokens, whose rows are 1, a multiple of 16 and any other number of columns wide on each of
    ``dcp_size`` cards, and one that makes a multiple of 16 tokens with the verify step. None is as long as the verify step beside it, which would make it part of that step."""
    one = 1 if decode_query_len != 1 else 2
    other = next(n for n in (5, 7) if n != decode_query_len)
    return [one, other, 16 * dcp_size, 32 + -decode_query_len % 16]


def above_the_direct_combine(steps: list[int], cap: int) -> list[int]:
    """One more step if none in ``steps`` has more rows than ``cap``, the largest that the direct exchange of the sparse
    attention's output takes. Every longer prompt step goes through ``dcp_a2a_lse_reduce``, whose pack kernel gets no
    empty-shard mask here, and its registered warm-up builds only the form with one. Row counts aren't in that kernel's
    key on this model, so one step is enough. With one seat nothing else ran it (four RTX 3090, 2026-12-29)."""
    return [] if any(n > cap for n in steps) else [cap + 1]


def _run_tails(
    runner: Any, execute_model: Callable, sample_tokens: Callable, tails: tuple[int, ...], cached: bool = True
) -> bool:
    """One step over the last ``tails[i]`` tokens of request i, whose earlier tokens count as cached (or that has no
    earlier ones, with ``cached=False``); then the requests end. False without a step if the context or the free KV blocks are too small for it."""
    from vllm.merlin.slot_packed_warmup import slot_packed_warmup_allocator
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.worker.gpu import warmup

    cache = runner.vllm_config.cache_config
    # a cached prefix is whole blocks
    context = max(cache.block_size, getattr(cache, "mamba_block_size", None) or 0) if cached else 0
    if context + max(tails) + 1 > runner.max_model_len or len(tails) > runner.max_num_reqs:
        return False
    count = warmup._warmup_block_counter(runner)
    groups = runner.kv_cache_config.kv_cache_groups
    counts = [[count(context + n, g) for g in groups] for n in tails]
    needed = 1 + sum(map(sum, counts))  # block 0 is the null block
    if needed > warmup.num_committable_kv_blocks(runner):
        return False
    warmup.ensure_kv_cache_blocks(runner, needed)
    free = iter(range(1, needed))
    alloc = slot_packed_warmup_allocator(runner.kv_cache_config, lambda n: [next(free) for _ in range(n)])

    step = SchedulerOutput.make_empty()
    step.num_spec_tokens_to_schedule = runner.vllm_config.num_scheduled_spec_tokens
    for i, (n, blocks) in enumerate(zip(tails, counts)):
        tokens = warmup._warmup_token_ids(runner, context + n)
        step.scheduled_new_reqs.append(
            NewRequestData(
                req_id=f"_short_tail_warmup_{i}_", prompt_token_ids=tokens, mm_features=[],
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0), pooling_params=None,
                block_ids=tuple(alloc(b) for b in blocks), num_computed_tokens=context, lora_request=None,
                prefill_token_ids=tokens,
            )
        )
    step.num_scheduled_tokens = {r.req_id: n for r, n in zip(step.scheduled_new_reqs, tails)}
    step.total_num_scheduled_tokens = sum(tails)
    end = SchedulerOutput.make_empty()
    end.finished_req_ids = set(step.num_scheduled_tokens)

    runner.kv_connector.set_disabled(True)
    try:
        warmup._run_step(execute_model, sample_tokens, step)
        warmup._run_step(execute_model, None, end)
    finally:
        runner.kv_connector.set_disabled(False)
    return True


def warm_short_tails(worker: Any) -> int:
    """The steps above, through the worker as in serving. Every rank decides alike, from the configuration. Not
    fail-soft: after an error amid an exchange the ranks no longer match. Before them, on every model: the pieces
    that a start with fewer seats has no graph for (vllm/merlin/few_seats_warmup.py)."""
    from vllm.merlin.few_seats_warmup import warm_prompt_steps
    from vllm.merlin.nemochonk.scope import is_nemochonk

    pieces = warm_prompt_steps(worker)

    config = getattr(worker, "vllm_config", None)
    if not is_nemochonk(getattr(config, "model_config", None)):
        return pieces
    from vllm.models.mistral.mistral_large5.nvidia.indexer import use_sm8x_indexer

    if not use_sm8x_indexer():
        return 0
    import time

    from vllm.merlin.nemochonk import indexer_backend_sm86 as backend
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens
    from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

    mixed = backend.mixed_decode_widths_switch() or backend._adaptive_schedule_set(config)
    steps = short_tail_steps(config.num_speculative_tokens, mixed)
    runner, run = worker.model_runner, (worker.execute_model, worker.sample_tokens)
    query_len = runner.decode_query_len if config.num_scheduled_spec_tokens else 1
    dcp = config.parallel_config.decode_context_parallel_size
    # in rows of the step: the prompt and the verify step beside it; with one seat the prompt has them all
    prompts = [query_len + n for n in short_prompts(query_len, dcp)]
    if dcp > 1:
        prompts += above_the_direct_combine(prompts, get_dcp_workspace_max_num_tokens(config))
    alone = runner.max_num_reqs == 1
    began = time.perf_counter()
    ran = sum(_run_tails(runner, *run, tails) for tails in steps)
    beside = sum(
        _run_tails(runner, *run, (n,), cached=False) if alone
        else run_mixed_prefill_decode_warmup(runner, *run, n, req_id_prefix="_short_prompt_warmup")
        for n in prompts
    )
    log = logger.info if ran == len(steps) and beside == len(prompts) else logger.warning
    log(
        "NemoChonk: %d of %d steps with a prompt's short last piece (%s tokens) and %d of %d with a short prompt %s "
        "(%s rows) run before READY, %.1f s.",
        ran, len(steps), ", ".join("+".join(map(str, t)) for t in steps), beside, len(prompts),
        "alone" if alone else "beside a decode", ", ".join(map(str, prompts)), time.perf_counter() - began,
    )
    return ran + beside
