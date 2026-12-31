# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""With few seats: run a prompt's short pieces once before the server is ready.

A prompt's last piece has any length. Within the prompt graphs it is filled up to the next size, above the largest one
it runs with its own row count, and Triton builds a kernel again for a count that 16 divides, for other tiles, or, with
Qwen 4's expert align, for every count up to 64. With recoverSSM the engine keeps no prompt graph above
``max_num_seqs`` x the verify width (``CudaGraphManager._init_candidates``), whatever list it is given. So one seat on
Qwen4-35B-A3B with DFlash2 had graphs up to 8 rows, and pieces of 9 to 40 tokens compiled 17 kernels while serving
(2026-12-29).

The launcher sets ``MERLIN_PROMPT_STEPS_TO`` to the largest graph of the profile's own start if this start has fewer
seats. From the largest graph the engine did keep up to there, real steps run here, as serving does. Pieces above it run
as in the profile's own start. Without the variable nothing runs. No kernel and no result changes."""

from __future__ import annotations

import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

EACH = 16  # up to here every count: small-batch kernels take their tiles from it
QWEN4_EACH = 64  # Qwen 4's fused expert align has the count as a constant (moe_rotation.PRE_ALIGN_MAX_ROWS)
SPANS = (24, 32, 40, 48, 64, 80, 96, 112, 128, 192, 256)


def step_sizes(kept: int, top: int, each: int) -> list[int]:
    """Tokens per step above ``kept`` up to ``top``: every count up to ``each``, then each graph size of the ladder and
    the count before it, so a multiple of 16 and another in every span. Largest first."""
    sizes = {*range(1, each + 1), top // 16 * 16, *(n - i for n in (*SPANS, top) for i in (0, 1))}
    return sorted((n for n in sizes if kept < n <= top), reverse=True)


def kept_prompt_tokens(manager: Any) -> int:
    """The largest graph the engine kept for steps of any shape, 0 without one."""
    return max(
        (d.num_tokens for descs in manager._capture_descs.values() for d in descs if d.uniform_token_count is None),
        default=0,
    )


def warm_prompt_steps(worker: Any) -> int:
    """The steps above, through the worker as in serving. Every rank decides alike, from the configuration. Not
    fail-soft: after an error amid an exchange the ranks no longer match."""
    import vllm.envs as envs

    top, runner = envs.MERLIN_PROMPT_STEPS_TO, getattr(worker, "model_runner", None)
    manager = getattr(runner, "cudagraph_manager", None)
    if not top or manager is None:
        return 0
    kept = kept_prompt_tokens(manager)
    if not kept or kept >= top:  # graphs are off, or cover it
        return 0
    from vllm.merlin.qwen4_decode_step import qwen4_official_built
    from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

    sizes = step_sizes(kept, min(top, runner.max_num_tokens), QWEN4_EACH if qwen4_official_built() else EACH)
    began = time.perf_counter()
    ran = sum(
        run_mixed_prefill_decode_warmup(
            runner, worker.execute_model, worker.sample_tokens, size,
            req_id_prefix="_prompt_piece_warmup", prefill_only_fallback=True,
        )
        for size in sizes
    )
    log = logger.info if ran == len(sizes) else logger.warning
    log(
        "Few seats: the prompt graphs end at %d tokens, so %d of %d steps of up to %d tokens run before READY, %.1f s.",
        kept, ran, len(sizes), top, time.perf_counter() - began,
    )
    return ran
