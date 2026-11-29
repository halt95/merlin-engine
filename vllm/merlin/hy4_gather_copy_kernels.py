# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Integer-only gather/store kernels; imported only by supported CUDA calls."""

from vllm.triton_utils import tl, triton


@triton.jit
def _adaptive_copy(
    HOT, MASTER, CANDIDATES, VICTIMS, SWAP,
    SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    slot = tl.program_id(1)
    # Uniform branch avoids even a speculative master load for false swaps.
    if tl.load(SWAP + slot):
        src = tl.load(CANDIDATES + slot).to(tl.int64)
        dst = tl.load(VICTIMS + slot).to(tl.int64)
        col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        bits = tl.load(MASTER + src * SIZE + col, col < SIZE, other=0)
        tl.store(HOT + dst * SIZE + col, bits, col < SIZE)


@triton.jit
def _snapshot_copy(
    DST, SRC, QSL,
    DST_STRIDE: tl.constexpr, SRC_STRIDE: tl.constexpr,
    COLS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    req = row // WIDTH
    start = tl.load(QSL + req).to(tl.int64)
    end = tl.load(QSL + req + 1).to(tl.int64)
    source = end - WIDTH + row % WIDTH
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = (source >= start) & (source >= 0)
    # Invalid tails are -1; no gather allocation or separate where/copy.
    bits = tl.load(
        SRC + tl.maximum(source, 0) * SRC_STRIDE + col,
        valid & (col < COLS), other=-1,
    )
    tl.store(DST + row * DST_STRIDE + col, bits, col < COLS)
