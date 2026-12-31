# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Two small savings per draft pass, each strict 0/1 and off by default.
Both are for every model that takes the path, not for Qwen 4 alone.

``MERLIN_DRAFT_PACKED_TOPK``
    Vocab-parallel draft top-k: a rank's values and token ids travel in one
    int64 all-gather instead of two all-gathers. The value's bit pattern sits in
    the upper 32 bits, the id in the lower; an all-gather only copies, so what
    comes out is bit for bit what the two gathers deliver.

``MERLIN_DFLASH2_ONE_MASK_ROW``
    A DFlash2 block is one anchor token and K times the mask token. The
    embedding (a table in host memory plus an all-reduce on some rows) is looked
    up for the anchors and once for the mask token, then laid out as the full
    block. Every row is written again in every pass, so a weight reload needs
    no care. The rows sit in one buffer made at the start: a partial CUDA graph
    replays with the address it was captured with (compilation/cuda_graph.py)
    and would read a new tensor's old memory.
    Live rows get the same embeddings; an unused row of a padded batch gets the
    mask token's instead of token 0's, and nothing reads its result. With an
    ``input_embedding_scale`` other than 1 the scaled rows are rounded to the
    buffer's type before the compiled drafter reads them.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@lru_cache(maxsize=1)
def packed_topk_on() -> bool:
    import vllm.envs as envs

    on = bool(envs.MERLIN_DRAFT_PACKED_TOPK)
    if on:
        logger.info("MERLIN_DRAFT_PACKED_TOPK active: draft top-k values and ids in one all-gather")
    return on


def gather_topk_packed(
    values: torch.Tensor, ids: torch.Tensor, all_gather: Callable[..., torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(all_gather(values), all_gather(ids))`` over the last axis with one call.
    ``values`` 2- or 4-byte floats, ``ids`` token ids (0 <= id < 2^32)."""
    as_int = {2: torch.int16, 4: torch.int32}[values.element_size()]
    packed = (values.contiguous().view(as_int).to(torch.int64) << 32) | ids
    packed = all_gather(packed, dim=-1)
    return (packed >> 32).to(as_int).view(values.dtype), packed & 0xFFFFFFFF


@lru_cache(maxsize=1)
def one_mask_row_on() -> bool:
    import vllm.envs as envs

    on = bool(envs.MERLIN_DFLASH2_ONE_MASK_ROW)
    if on:
        logger.info("MERLIN_DFLASH2_ONE_MASK_ROW active: the mask token is embedded once per draft pass")
    return on


def embed_draft_block(
    embed: Callable[[torch.Tensor], torch.Tensor],
    input_ids: torch.Tensor,
    block: int,
    mask_id: int,
    buffer: torch.Tensor,
) -> torch.Tensor:
    """``embed(input_ids)`` for ``[anchor, mask, ..., mask]`` blocks of ``block``
    rows, in the first rows of ``buffer``."""
    num_rows = input_ids.shape[0]
    # No fallback: the compiled drafter was traced with embeddings as its input.
    if num_rows % block or num_rows > buffer.shape[0]:
        raise ValueError(f"{num_rows} draft rows are not whole blocks of {block} or more than {buffer.shape[0]}")
    anchors = input_ids[::block]
    rows = embed(torch.cat((anchors, anchors.new_full((1,), mask_id))))
    if rows.dtype != buffer.dtype:
        raise ValueError(f"the drafter embeds in {rows.dtype}, MERLIN_DFLASH2_ONE_MASK_ROW has room for {buffer.dtype}")
    out = buffer[:num_rows]
    out.copy_(rows[-1:].expand_as(out))
    out[::block] = rows[:-1]
    return out
