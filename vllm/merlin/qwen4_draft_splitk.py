# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The Qwen 4 DFlash2 drafter's BF16 ``down_proj`` split over K on RTX 30 cards
(``MERLIN_QWEN4_DRAFT_SPLITK``, strict 0/1, default off; needs
``MERLIN_DFLASH_SM86_LINEAR=1``).

2,048 output columns in tiles of 64 give 32 programs for a card with 82 SMs.
Three K splits make 96: each writes an FP32 partial product, a second kernel adds
the three in a fixed order and rounds to BF16 once. No atomics, no zeroed
buffers. The weights and the output stay BF16.

Accuracy: every block product has its own FP32 accumulator, as in
``draft_head_gemm.det_linear``; a third of the additions follow one another, then
two more. The rounding error bound is no larger than one long sum's, but the bits
can differ from the kernel this replaces (``det_linear`` up to 16 rows, cuBLAS
above), and so can a draft. What is served stays the target's own.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

SWITCH = "MERLIN_QWEN4_DRAFT_SPLITK"
#: down_proj as (hidden, intermediate / tensor-parallel size): 2 and 4 cards.
SHAPES = frozenset({(2048, 3072), (2048, 1536)})
SPLIT_K = 3
BLOCK_N = 64
REDUCE_BLOCK = 1024
#: (most rows, BLOCK_M, BLOCK_K, warps); K / BLOCK_K divides by SPLIT_K in each.
CONFIGS = ((16, 16, 128, 4), (32, 32, 128, 4), (64, 64, 64, 8))
MAX_M = CONFIGS[-1][0]


@lru_cache(maxsize=1)
def switch_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_DRAFT_SPLITK)


def config_for(m: int, n: int, k: int) -> tuple[int, int, int] | None:
    """(BLOCK_M, BLOCK_K, warps) for an ``m`` x ``k`` input, or None: not this kernel."""
    if (n, k) not in SHAPES or not 0 < m <= MAX_M:
        return None
    return next(cfg[1:] for cfg in CONFIGS if m <= cfg[0])


@triton.jit
def _partials_kernel(
    x_ptr,
    w_ptr,
    partials_ptr,
    M,
    stride_xm,
    stride_wn,
    N: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for tile in range(TILES_PER_SPLIT):
        k = (split * TILES_PER_SPLIT + tile) * BLOCK_K + offs_k
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + k[None, :])
        x = tl.load(x_ptr + offs_m[None, :] * stride_xm + k[:, None], mask=mask_m[None, :], other=0.0)
        acc += tl.dot(w, x)
    tl.store(
        partials_ptr + split * M * N + offs_m[None, :] * N + offs_n[:, None],
        acc,
        mask=mask_m[None, :],
    )


@triton.jit
def _reduce_kernel(partials_ptr, out_ptr, total, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(partials_ptr + split * total + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)


def splitk_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for ``x`` [M, K] and ``weight`` [N, K], both BF16."""
    m, k = x.shape
    n = weight.shape[0]
    cfg = config_for(m, n, k)
    assert cfg is not None and weight.stride(1) == 1
    block_m, block_k, num_warps = cfg
    if x.stride(1) != 1:
        x = x.contiguous()
    partials = torch.empty((SPLIT_K, m, n), dtype=torch.float32, device=x.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _partials_kernel[(n // BLOCK_N, SPLIT_K)](
        x, weight, partials, m, x.stride(0), weight.stride(0),
        N=n, TILES_PER_SPLIT=k // block_k // SPLIT_K,
        BLOCK_M=block_m, BLOCK_N=BLOCK_N, BLOCK_K=block_k,
        num_warps=num_warps, num_stages=2,
    )
    _reduce_kernel[(triton.cdiv(m * n, REDUCE_BLOCK),)](
        partials, out, m * n, SPLIT_K=SPLIT_K, BLOCK=REDUCE_BLOCK, num_warps=4,
    )
    return out


def log_state(shapes: list[tuple[int, int]], linear_on: bool) -> None:
    """One line at load: runs for how many layers, or why not."""
    if not switch_on():
        return
    count = sum(s in SHAPES for s in shapes)
    if linear_on and count:
        logger.info("%s active: %d draft down_proj layers split over K up to %d rows", SWITCH, count, MAX_M)
    else:
        logger.warning(
            "%s=1 does nothing here: %s", SWITCH,
            "no draft layer has its shape" if linear_on else "it needs MERLIN_DFLASH_SM86_LINEAR=1 on an RTX 30 card",
        )
