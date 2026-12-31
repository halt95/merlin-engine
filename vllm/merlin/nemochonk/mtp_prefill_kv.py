# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk MTP on prompt chunks that draft nothing.

A step whose drafts no request can use (the scheduler's K = 0: every row is a
prompt chunk that is not the last, or a request at its last token) runs the MTP
layer only to keep the drafter's cache in step. That cache, the layer's K and V
and its index keys, is made from the layer's input. The search over all earlier
index keys and the sparse attention come after it, and their result is dropped.

The search grows with the position in the prompt and the second pipeline stage
runs five of them per chunk, four for the trunk and this one.
MERLIN_NEMOCHONK_MTP_PREFILL_KV=1 (strict 0/1, default off) leaves this one out
on those steps. The cache bytes are the same, so the drafts and the text are too.

Nothing compiled changes: the indexer op and the attention op, both outside
every compiled graph, ask ``active()`` when they run. A replayed FULL graph never
gets here, and all ranks see the same K, so they skip the same exchanges.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

_active = False


def active() -> bool:
    """Whether the MTP pass running now only has to write its cache."""
    return _active


def _cache_needs_input_only(model: torch.nn.Module) -> bool:
    # The keys of a second MTP layer would come from the first one's attention.
    return (
        type(model).__name__ == "MistralLarge5MTP"
        and model.config.num_hidden_layers == 1
    )


@contextmanager
def draft_prefill(model: torch.nn.Module, skip_sample: bool) -> Iterator[None]:
    """Around one eager draft prefill; ``skip_sample``: the step drafts nothing."""
    global _active
    if not (
        skip_sample
        and _cache_needs_input_only(model)
        and envs.MERLIN_NEMOCHONK_MTP_PREFILL_KV
    ):
        yield
        return
    logger.info_once(
        "NemoChonk MTP prefill: a prompt chunk that drafts nothing writes the "
        "drafter's cache and skips its index search and attention "
        "(MERLIN_NEMOCHONK_MTP_PREFILL_KV=1)",
        scope="process",  # the drafter runs on the last stage, whose cards the default scope keeps silent
    )
    _active = True
    try:
        yield
    finally:
        _active = False
