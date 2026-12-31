# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Keep the draft check's largest logits buffers in torch's cache from the start on.

The end of the warm-up runs the sampler once so that later steps reuse its buffers
"instead of reserving a new, larger block at each new batch size" (gpu_worker.py). It
does so with one logits row per request, but a request with K drafts has K + 1 rows.
Requests that start one after the other then make every step a little larger than the
one before: each size gets blocks of its own, and the smaller ones stay cached. Qwen 4
on two RTX 3090 went down to 460 MiB free that way with 32 requests.

``reserve`` gives back what the warm-up left in the cache (the prepare kernel for steps
over 4,096 tokens alone takes 75 MiB and more), then allocates the buffers of one full
step together and releases them to the cache. Smaller steps split these blocks. Nothing
is held: torch still gives the memory back when an allocation of its own fails. Official
Qwen 4 only; ranks that check no drafts only give back, and a last stage without drafts
keeps its sampler's buffers. ``MERLIN_RESERVE_VERIFY_BUFFERS=0`` turns all of it off.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)
SWITCH = "MERLIN_RESERVE_VERIFY_BUFFERS"


def full_step_rows(runner: Any) -> int:
    """Logits rows of the largest draft check this rank runs; 0 if it runs none."""
    if getattr(runner, "rejection_sampler", None) is None or not runner.is_last_pp_rank:
        return 0
    per_request = int(runner.decode_query_len)
    requests = min(int(runner.max_num_reqs), int(runner.max_num_tokens) // per_request)
    return requests * per_request if per_request > 1 else 0


def buffer_shapes(runner: Any) -> list[tuple[tuple[int, int], torch.dtype]]:
    """This card's part of the logits, the whole vocabulary, and its FP32 copy."""
    rows = full_step_rows(runner)
    if not rows:
        return []
    vocab, cards = int(runner.vocab_size), int(runner.parallel_config.tensor_parallel_size)
    # a batch-sharded check holds the whole vocabulary for its own requests only
    mine = rows
    if getattr(runner, "batch_sharder", None) is not None:
        per_request = int(runner.decode_query_len)
        mine = -(-(rows // per_request) // cards) * per_request
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

    shapes = [((mine, vocab), runner.dtype), ((min(mine, get_max_chunk_logits(vocab)), vocab), torch.float32)]
    if cards > 1:
        shapes.insert(0, ((rows, -(-vocab // cards)), runner.dtype))
    return shapes


def reserve(runner: Any) -> int:
    """Bytes of the buffers put into torch's cache, 0 if this process needs none."""
    import vllm.envs as envs
    from vllm.merlin.qwen4_decode_step import qwen4_official_built

    if not envs.MERLIN_RESERVE_VERIFY_BUFFERS or not qwen4_official_built():
        return 0  # before anything of the runner is read: other models never get further
    device = torch.device(runner.device)
    if device.type != "cuda":
        return 0
    shapes = buffer_shapes(runner)
    if not shapes and runner.is_last_pp_rank:
        return 0  # the sampler's buffers for one row per request are the right ones here
    before = torch.cuda.mem_get_info(device)[0]
    torch.cuda.empty_cache()
    held: list[torch.Tensor] = []
    try:
        for shape, dtype in shapes:
            held.append(torch.empty(shape, dtype=dtype, device=device))
    except torch.OutOfMemoryError:
        held.clear()
        torch.cuda.empty_cache()  # or the first buffers stay cached and are too small for a full step
        logger.warning("%s: no room for the buffers of a full draft check; the first full step reserves them.", SWITCH)
        return 0
    if not shapes:
        logger.info(
            "%s: this stage checks no drafts; %d MiB free after the start's cached memory went back, %d before.",
            SWITCH, torch.cuda.mem_get_info(device)[0] >> 20, before >> 20,
        )
        return 0
    size = sum(x.nbytes for x in held)
    held.clear()
    logger.info(
        "%s: %d logits rows (%d requests x %d), %d MiB kept in torch's cache; %d MiB free, %d before.",
        SWITCH, full_step_rows(runner), full_step_rows(runner) // int(runner.decode_query_len),
        int(runner.decode_query_len), size >> 20, torch.cuda.mem_get_info(device)[0] >> 20, before >> 20,
    )
    return size
