# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pointwise trains only; launches must disable floating-point contraction."""

from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice


@triton.jit
def _sigmoid(x):
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _attention(X, G, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    # Stock stores sigmoid in the gate dtype before multiplying.
    s = _sigmoid(g).to(G.dtype.element_ty).to(tl.float32)
    tl.store(OUT + i, x * s, i < N)


@triton.jit
def _engram_gate(G, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dtype: tl.constexpr = G.dtype.element_ty
    g = tl.load(G + i, i < N, 0).to(tl.float32)
    floor = tl.full((), 1e-6, tl.float32).to(dtype).to(tl.float32)
    absolute = tl.abs(g).to(dtype).to(tl.float32)
    clamped = tl.maximum(absolute, floor).to(dtype).to(tl.float32)
    root = libdevice.sqrt_rn(clamped).to(dtype).to(tl.float32)
    sign = ((g > 0).to(tl.float32) - (g < 0).to(tl.float32))
    sign = sign.to(dtype).to(tl.float32)
    signed = (root * sign).to(dtype).to(tl.float32)
    tl.store(OUT + i, _sigmoid(signed).to(dtype), i < N)


@triton.jit
def _lookup(
    ROWS, MEAN, GAMMA, OUT, N: tl.constexpr,
    WIDTH: tl.constexpr, DIM: tl.constexpr, EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(ROWS + i, i < N, 0)
    mean = tl.load(MEAN + i // DIM, i < N, 0)
    gamma = tl.load(GAMMA + i % WIDTH, i < N, 0)
    inv = tl.rsqrt(mean + EPS)
    normalized = x * inv
    weighted = normalized * gamma
    tl.store(OUT + i, weighted, i < N)


@triton.jit
def _merge(
    HIDDEN, GATE, VALUE, GAMMA, SCALES, HASHES, MEAN, OUT,
    EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    channel = tl.program_id(1)
    d = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)

    v = tl.load(VALUE + row * 3072 + d)
    gamma = tl.load(GAMMA + d).to(tl.float32)
    mean = tl.load(MEAN + row)
    # Separate FP32 products, in the stock expression's order.
    weighted_value = gamma * v
    signal = weighted_value * tl.rsqrt(mean + EPS)

    gate = tl.load(GATE + row * 4 + channel).to(tl.float32)
    scale = tl.load(SCALES + channel * 3072 + d)
    factor = gate + scale
    delta = (factor * signal).to(tl.bfloat16).to(tl.float32)

    h = tl.arange(0, 16)
    hashes = tl.load(HASHES + row * 16 + h)
    invalid = tl.sum((hashes >= 0).to(tl.int32), 0) == 0
    # masked_fill occurs after the contribution's BF16 conversion.
    delta = tl.where(invalid, 0.0, delta)

    offset = (row * 4 + channel) * 3072 + d
    residual = tl.load(HIDDEN + offset).to(tl.float32)
    tl.store(OUT + offset, residual + delta)
