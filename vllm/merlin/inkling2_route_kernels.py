# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One CTA: unchanged Inkling top-8 arithmetic, then exact M=1 alignment."""
import torch

from vllm.models.inkling2.nvidia.ops.linear import k_group_partials
from vllm.models.inkling2.nvidia.ops.moe import (
    _load_bias, _local_experts, _select_experts,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _select_align(Partials, Bias, Bounds, Padding, Ids, Weights, Mapping,
                  Sorted, Experts, Count, route_scale, GROUPS: tl.constexpr):
    token = tl.arange(0, 1)
    ids, weights = _select_experts(
        Partials, _load_bias(Bias, 128, 128), token, 1, route_scale,
        128, 128, GROUPS, 8, True,
    )
    padding = None
    if Padding is not None:
        padding = tl.load(Padding + token)
    local = _local_experts(ids, tl.load(Bounds), tl.load(Bounds + 1), padding)
    local = tl.reshape(local, (8,))
    row = tl.arange(0, 8)
    valid = local >= 0
    tl.store(Ids + row, local)
    tl.store(Weights + row, tl.reshape(weights, (8,)))
    tl.store(Mapping + row, tl.where(valid, row, -1))
    # Each valid expert has exactly one route. Count smaller expert IDs to
    # obtain its block, matching the native expert prefix sum.
    block = tl.sum(
        ((local[None, :] < local[:, None]) & valid[None, :]).to(tl.int32), 1
    )
    pos = tl.arange(0, 128)
    hit = valid[:, None] & (pos[None, :] == 16 * block[:, None])
    ordered = tl.min(tl.where(hit, row[:, None], 8), 0)
    tl.store(Sorted + pos, ordered)
    block_expert = tl.max(
        tl.where(valid[:, None] & (block[:, None] == row[None, :]),
                 local[:, None], -1), 0
    )
    tl.store(Experts + row, block_expert)
    tl.store(Count, tl.sum(valid.to(tl.int32), 0) * 16)


def select_align_partials(partials, bias, route_scale, bounds, padding=None):
    if partials.shape[1:] != (1, 128):
        raise ValueError("Fused routing requires [groups, 1, 128]")
    ids = torch.empty((1, 8), dtype=torch.int32, device=partials.device)
    weights = torch.empty((8,), dtype=torch.float32, device=partials.device)
    mapping = torch.empty_like(ids.flatten())
    sorted_ids = torch.empty((128,), dtype=torch.int32, device=partials.device)
    experts = torch.empty((8,), dtype=torch.int32, device=partials.device)
    count = torch.empty((1,), dtype=torch.int32, device=partials.device)
    _select_align[(1,)](
        partials, bias, bounds, padding, ids, weights, mapping,
        sorted_ids, experts, count, route_scale, partials.shape[0], num_warps=4,
    )
    return ids, weights, mapping, (sorted_ids, experts, count)


def select_align(x, weight, bias, route_scale, bounds, padding=None):
    return select_align_partials(
        k_group_partials(x, weight), bias, route_scale, bounds, padding
    )


@triton.jit
def _select_align_verify(Partials, Bias, Bounds, Padding, Ids, Weights, Mapping,
                         Sorted, Experts, Count, route_scale,
                         T: tl.constexpr, GROUPS: tl.constexpr, R: tl.constexpr):
    bias = _load_bias(Bias, 128, 128)
    lo, hi = tl.load(Bounds), tl.load(Bounds + 1)
    # Keep the original one-token helper's shapes and reduction/transcendental
    # order, rather than vectorizing its top-k reduction across token rows.
    for t in tl.static_range(T):
        token = tl.full((1,), t, tl.int32)
        ids, weights = _select_experts(
            Partials, bias, token, T, route_scale, 128, 128, GROUPS, 8, True,
        )
        padding = None
        if Padding is not None:
            padding = tl.load(Padding + token)
        local = tl.reshape(_local_experts(ids, lo, hi, padding), (8,))
        row = t * 8 + tl.arange(0, 8)
        tl.store(Ids + row, local)
        tl.store(Weights + row, tl.reshape(weights, (8,)))
        tl.store(Mapping + row, tl.where(local >= 0, row, -1))
    tl.debug_barrier()
    rows = tl.arange(0, R)
    local = tl.load(Ids + rows, rows < T * 8, other=-1, cache_modifier=".cg")
    expert = tl.arange(0, 128)
    hit = expert[:, None] == local[None, :]
    count = tl.sum(hit.to(tl.int32), 1)
    active = count > 0
    block = tl.cumsum(active.to(tl.int32), 0) - active.to(tl.int32)
    rank = tl.cumsum(hit.to(tl.int32), 1) - 1
    # At most T<=8 distinct selected rows per expert, so one M=16 block
    # covers the expert. Initialize *all* tails on every graph replay.
    pos = tl.arange(0, R * 16)
    tl.store(Sorted + pos, T * 8, pos < T * 8 * 16)
    tl.store(Experts + rows, -1, rows < T * 8)
    tl.debug_barrier()
    tl.store(Sorted + block[:, None] * 16 + rank, rows[None, :], hit)
    tl.store(Experts + block, expert, active)
    tl.store(Count, tl.sum(active.to(tl.int32), 0) * 16)


def select_align_verify_partials(partials, bias, route_scale, bounds, padding=None):
    groups, tokens, experts = partials.shape
    if not 1 <= tokens <= 8 or experts != 128:
        raise ValueError("Expected [groups, 1..8 tokens, 128 experts]")
    ids = torch.empty((tokens, 8), dtype=torch.int32, device=partials.device)
    weights = torch.empty(tokens * 8, dtype=torch.float32, device=partials.device)
    mapping = torch.empty_like(ids.flatten())
    sorted_ids = torch.empty(tokens * 8 * 16, dtype=torch.int32,
                             device=partials.device)
    expert_ids = torch.empty_like(ids.flatten())
    count = torch.empty(1, dtype=torch.int32, device=partials.device)
    _select_align_verify[(1,)](
        partials, bias, bounds, padding, ids, weights, mapping,
        sorted_ids, expert_ids, count, route_scale,
        tokens, groups, triton.next_power_of_2(tokens * 8), num_warps=4,
    )
    return ids, weights, mapping, (sorted_ids, expert_ids, count)


def select_align_verify(x, weight, bias, route_scale, bounds, padding=None):
    return select_align_verify_partials(
        k_group_partials(x, weight), bias, route_scale, bounds, padding,
    )
