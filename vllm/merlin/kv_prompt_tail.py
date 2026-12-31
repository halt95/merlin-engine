# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Prefix-cache pages for a second question on the same text.

With ``prefix_cache_retention_interval=0`` only what a repeat of the whole
prompt reads is kept. A prompt that repeats the text and ends in another
question branches off a little earlier and can miss on one page of 64 tokens:

* sliding window: the page before the oldest kept one;
* DFlash/DSpark drafter: a prompt shorter than the cached one reads its window
  from a little further back, and the page there was not kept;
* short convolution (Inkling): its inputs are kept only at the last multiple of
  the hit step (128 tokens there), which may lie behind the branch-off.

``MERLIN_KV_PROMPT_TAIL_TOKENS=S`` (0 = off) keeps what a prompt needs that
branches off anywhere in the last ``S`` tokens; it hits at its branch-off,
rounded down to the hit step. Windows above ``S`` need one more end point: the
kept pages join up. A window of at most ``S`` (a short convolution's) has no
pages to join, so every hit step in the last ``S`` tokens is an end point.
Cost: ``S`` tokens of window pages per cached prompt, plus one page per
convolution layer and end point; evicted like any other cached page.

Scheduler and drafter read the same value: the drafter must compute the pages
the scheduler keys (``dflash_prefill_window``). A recurrent group (Mamba, GDN)
would have to keep one more state, so any such group is refused at start.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

logger = init_logger(__name__)


def prompt_tail_tokens(kv_cache_groups: Sequence[Any]) -> int:
    """``S``, or 0 when off; raises if a group cannot serve the end point."""
    from vllm import envs

    tail = envs.MERLIN_KV_PROMPT_TAIL_TOKENS
    if not tail:
        return 0
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
        FullAttentionManager,
        InklingSconvTailManager,
        SlidingWindowManager,
    )

    allowed = (
        FullAttentionManager,
        SlidingWindowManager,
        DFlashSlidingWindowManager,
        InklingSconvTailManager,
    )
    other = {g.manager_cls.__name__ for g in kv_cache_groups} - {
        c.__name__ for c in allowed
    }
    if other:
        raise ValueError(
            "MERLIN_KV_PROMPT_TAIL_TOKENS is only for models of full and "
            "sliding-window attention and short convolution; this one also has "
            f"{sorted(other)}. Unset it."
        )
    return tail


def prompt_tail_step(kv_cache_groups: Sequence[Any], tail: int, hit_step: int) -> int:
    """``hit_step`` if a group's window does not span ``tail``, else 0: the
    distance between the end points in the tail, 0 for a single one."""
    if not tail:
        return 0
    windows = (
        getattr(g.manager_config.params, "sliding_window", None)
        for g in kv_cache_groups
    )
    return hit_step if any(w is not None and w <= tail for w in windows) else 0


def scheduler_prompt_tail(
    kv_cache_groups: Sequence[Any], hit_step: int
) -> tuple[int, int]:
    """``(tail, step)`` for ``prompt_tail_boundaries``; ``(0, 0)`` when off."""
    tail = prompt_tail_tokens(kv_cache_groups)
    if not tail:
        return 0, 0
    step = prompt_tail_step(kv_cache_groups, tail, hit_step)
    logger.info(
        "Prefix cache: prompts that branch off in the last %d tokens of a cached "
        "one hit (MERLIN_KV_PROMPT_TAIL_TOKENS), end points: %s",
        tail,
        f"every {step} tokens" if step else "one",
    )
    return tail, step


def prompt_tail_boundaries(
    num_prompt_tokens: int, tail: int, step: int
) -> tuple[int, ...]:
    """End points kept besides ``replay_boundaries``; empty when off."""
    if not tail:
        return ()
    first = max(num_prompt_tokens - tail, 0)
    if not step:
        return (first,)
    return (first, *range((first // step + 1) * step, num_prompt_tokens, step))


def draft_tail_margin(vllm_config: Any, sliding_window: int) -> int:
    """Tokens a DFlash drafter's allocation reaches further back, so that the
    pages of the last ``S`` tokens' end points exist. 0 when off, and when one
    step's tokens fit the drafter's own tail: every page is then backed."""
    from vllm import envs

    tail = envs.MERLIN_KV_PROMPT_TAIL_TOKENS
    if not tail:
        return 0
    sched = vllm_config.scheduler_config
    chunk = max(sched.max_num_batched_tokens, sched.max_num_scheduled_tokens or 0)
    in_flight = vllm_config.num_speculative_tokens * vllm_config.max_concurrent_batches
    if chunk <= sliding_window + in_flight:
        return 0
    return max(tail - in_flight, 0)


def conv_tail_boundaries(block_size: int) -> int:
    """Upper bound of a prompt's end points besides the three of an Inkling
    convolution group (repeat, longer prompt, shared prefix), for admission.
    ``block_size`` divides the hit step."""
    from vllm import envs

    return cdiv(envs.MERLIN_KV_PROMPT_TAIL_TOKENS, block_size)
