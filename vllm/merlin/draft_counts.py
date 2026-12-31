# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Drafted and verified tokens per request, counted on the host.

The runner reports both numbers with every verify step. Upstream counts them on
the GPU: six small launches, an extra event and two more host copies, all from
the thread that launches the next step. On Flash-Next with four cards that
thread sets the pace. Recorded traces put the count at about 0.13 ms of its
17.3 ms loop (calculated, with the profiler's own cost taken out).

An MTP drafter fills every slot it is asked for, so nothing in the count depends
on the GPU. The host knows how many slots the last proposal for a request asked
for, and how many draft tokens this step verifies.

``MERLIN_SPEC_COUNTS_ON_HOST`` (strict 0/1, default 0). Where a draft slot can
stay empty or the GPU decides how many drafts go in, the count stays on the GPU:
every drafter but plain MTP, lookup drafts, adaptive verification and prefill
context parallelism.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class HostDraftCounts:
    """Slots the last proposal filled, per request slot of the runner."""

    def __init__(self, max_num_reqs: int, num_steps: int) -> None:
        self.num_steps = num_steps
        self.filled = np.full(max_num_reqs, num_steps, dtype=np.int32)

    def add_request(self, req_index: int) -> None:
        # The runner zeroes the slot's draft tokens, and 0 counts as a token.
        self.filled[req_index] = self.num_steps

    def proposed(self, idx_mapping_np: np.ndarray, num_spec_tokens: int) -> None:
        """The runner blanks the slots from ``num_spec_tokens`` on with -1."""
        self.filled[idx_mapping_np] = min(num_spec_tokens, self.num_steps)

    def counts(
        self, idx_mapping_np: np.ndarray, num_draft_tokens_per_req: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """New arrays: the step's output is read after the next proposal."""
        num_drafted = self.filled[idx_mapping_np]  # an index array copies
        num_verified = np.minimum(num_draft_tokens_per_req, num_drafted)
        return num_drafted, num_verified


def why_not(runner) -> str | None:
    """The reason this runner's count needs the GPU, or None."""
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

    # The exact class: a subclass may leave slots empty.
    if type(runner.speculator) is not MTPSpeculator:
        return f"the drafter is {type(runner.speculator).__name__}, not plain MTP"
    if runner._lookup_hook is not None:
        return "lookup drafts leave slots empty"
    if runner.adaptive_verification is not None:
        return "adaptive verification picks the drafts on the GPU"
    if runner.pcp_manager is not None:
        return "prefill context parallelism shares drafts between ranks"
    return None


def maybe_create(runner) -> HostDraftCounts | None:
    """Called once, after the runner built its drafter and block tables."""
    from vllm import envs

    if runner.speculator is None or not envs.MERLIN_SPEC_COUNTS_ON_HOST:
        return None
    reason = why_not(runner)
    if reason is not None:
        logger.warning(
            "MERLIN_SPEC_COUNTS_ON_HOST=1 has no effect: %s; draft counts stay "
            "on the GPU",
            reason,
        )
        return None
    logger.info(
        "MERLIN_SPEC_COUNTS_ON_HOST=1: drafted and verified tokens are counted "
        "on the host (%d draft slots per request)",
        runner.num_speculative_steps,
    )
    return HostDraftCounts(runner.max_num_reqs, runner.num_speculative_steps)
