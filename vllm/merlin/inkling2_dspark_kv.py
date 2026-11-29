# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""BF16 DSpark cache scatter, with no TMA, FP8 conversion or PDL."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _write_kv(K, V, CACHE, SLOTS,
              K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
              V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr,
              C0: tl.constexpr, C1: tl.constexpr, C2: tl.constexpr,
              C3: tl.constexpr, S0: tl.constexpr,
              HEADS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
              CAPACITY: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(SLOTS + row * S0).to(tl.int64)
    if slot < 0 or slot >= CAPACITY:
        return
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head, dim = col // D, col % D
    mask = col < HEADS * D
    key = tl.load(K + row * K0 + head * K1 + dim * K2, mask, 0)
    value = tl.load(V + row * V0 + head * V1 + dim * V2, mask, 0)
    dst = (slot // PAGE) * C0 + head * C1 + (slot % PAGE) * C2 + dim * C3
    tl.store(CACHE + dst, key, mask)
    tl.store(CACHE + dst + D * C3, value, mask)


def write_kv(key, value, cache, slots) -> None:
    # All validation uses host tensor metadata; no data-dependent sync/copy.
    if key.ndim != 3 or key.shape != value.shape or cache.ndim != 4:
        raise ValueError("DSpark needs K/V (tokens, heads, D) and BHN(2D) cache")
    tokens, heads, dim = key.shape
    if (cache.shape[1] != heads or cache.shape[3] != 2 * dim
            or cache.shape[2] <= 0 or slots.ndim != 1
            or slots.numel() > tokens):
        raise ValueError("DSpark KV shape/slot mismatch")
    if any(x.dtype != torch.bfloat16 for x in (key, value, cache)):
        raise ValueError("DSpark draft KV must be BF16")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("DSpark slots must be int32 or int64")
    if key.device.type != "cuda" or any(
        x.device != key.device for x in (value, cache, slots)
    ):
        raise ValueError("DSpark KV scatter needs tensors on the same CUDA device")
    if slots.numel():
        _write_kv[(slots.numel(), triton.cdiv(heads * dim, 256))](
            key, value, cache, slots, *key.stride(), *value.stride(),
            *cache.stride(), slots.stride(0), heads, dim, cache.shape[2],
            cache.shape[0] * cache.shape[2], 256, num_warps=4,
        )
