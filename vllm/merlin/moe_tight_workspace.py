# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Activation cache of the MoE experts at its real width (
moe-tight-workspace).

An experts call has three intermediate rows sets, one row per (token, top-k
slot), K = hidden size, N = expert intermediate size (gated: GEMM1 writes 2N):

    GEMM1  hidden      -> cache1 [M*topk, 2N]
    act    cache1      -> cache2 [M*topk, N]
    GEMM2  cache2      -> cache3 [M*topk, K]
    sum    cache3      -> output [M, K]

cache1 and cache3 are never live together and share one buffer. cache2 and the
output are never live together either and share the other one. That second
buffer is sized ``M * topk * max(N, K)`` although only ``M * topk * N`` of it is
ever addressed (``_resize_cache`` takes the first ``M * topk * N`` elements).
With K > N the rest is reserved for the life of the process and never touched:
Qwen4-35B-A3B has K = 2048 and N = 512, so three quarters of it. At a step
budget of 4,288 tokens and top-8 that is 100.5 of 134 MiB per card
(calculated).

``MERLIN_MOE_TIGHT_WORKSPACE=1`` asks the shared workspace for ``M * topk * N``
instead. The kernels get tensors of the same shape, stride and dtype with the
same contents; only the start address of the cache1/cache3 buffer moves, by a
multiple of 256 bytes. No kernel reads past row ``M * topk``: the Marlin and
Triton GEMMs mask the padding rows of a block (``sorted_token_ids`` >= rows).
``_allocate_buffers`` still takes the larger of this buffer and the output rows,
so the output always fits.

Exactly ``MarlinExperts`` and ``TritonExperts`` take part (the W4A16 target and
the BF16 MTP layer). A subclass may use the wider buffer in its own ``apply``,
so it keeps the stock size. A model with N >= K (Hy4 Flash) sees no change.

0 (the default) is the stock size.
"""

from __future__ import annotations

import logging

ENV = "MERLIN_MOE_TIGHT_WORKSPACE"
EXPERTS = ("MarlinExperts", "TritonExperts")

logger = logging.getLogger("vllm.merlin.moe_tight_workspace")
_logged: set[str] = set()


def enabled() -> bool:
    import vllm.envs as envs

    return envs.MERLIN_MOE_TIGHT_WORKSPACE


def applies_to(experts) -> bool:
    """True when ``experts`` sizes its activation cache at N columns."""
    name = type(experts).__name__
    if name not in EXPERTS or not enabled():
        return False
    if name not in _logged:
        _logged.add(name)
        logger.info("%s=1: %s sizes its activation cache at its real width", ENV, name)
    return True


def cache2_width(experts, act_width: int, hidden: int) -> int:
    """Columns the workspace reserves per (token, top-k slot) for the activation
    output of ``act_width`` columns; stock is ``max(act_width, hidden)``."""
    return act_width if applies_to(experts) else max(act_width, hidden)
