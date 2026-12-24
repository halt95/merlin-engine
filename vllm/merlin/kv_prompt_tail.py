# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Sliding-window pages for a second question on the same text.

With ``prefix_cache_retention_interval=0`` the window layers keep only the
window before the previous prompt's last whole page. A prompt that repeats the
text and ends in another question branches off a little earlier, needs one page
that was not kept, and recomputes everything.

``MERLIN_KV_PROMPT_TAIL_TOKENS=S`` (0 = off) keeps one more end point, ``S``
tokens before the prompt's end. As ``S`` is below the window, the kept pages
join up, so a prompt that branches off anywhere in the last ``S`` tokens hits
at its branch-off, rounded down to a page. Cost: ``S`` tokens of window pages
per cached prompt; they are evicted like any other cached page.

Scheduler and drafter read the same value: the drafter must compute the pages
the scheduler keys (``dflash_prefill_window``). Only for models of full and
sliding-window attention: a recurrent or short-convolution group would have to
keep one more state, so any other group is refused at start.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def prompt_tail_tokens(kv_cache_groups: Sequence[Any]) -> int:
    """``S``, or 0 when off; raises if a group cannot serve the end point."""
    from vllm import envs

    tail = envs.MERLIN_KV_PROMPT_TAIL_TOKENS
    if not tail:
        return 0
    from vllm.v1.core.single_type_kv_cache_manager import (
        DFlashSlidingWindowManager,
        FullAttentionManager,
        SlidingWindowManager,
    )

    allowed = (FullAttentionManager, SlidingWindowManager, DFlashSlidingWindowManager)
    other = {g.manager_cls.__name__ for g in kv_cache_groups} - {
        c.__name__ for c in allowed
    }
    if other:
        raise ValueError(
            "MERLIN_KV_PROMPT_TAIL_TOKENS is only for models of full and "
            f"sliding-window attention; this one also has {sorted(other)}. Unset it."
        )
    return tail


def prompt_tail_boundary(num_prompt_tokens: int, tail: int) -> int:
    return max(num_prompt_tokens - tail, 0)
