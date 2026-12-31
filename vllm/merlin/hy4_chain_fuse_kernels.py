# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Device code for the Hy4 chain fusion; imported only by an enabled CUDA operation."""
import torch

from vllm.merlin.hy4_ihc_fuse import _row_inv
from vllm.triton_utils import tl, triton


@triton.jit
def _commit(C, T, O, G, L, Q, S, CS: tl.constexpr, TS: tl.constexpr,
            PAGE: tl.constexpr, PAGES: tl.constexpr, COLS: tl.constexpr,
            UNIT: tl.constexpr, SIZE: tl.constexpr, RANK: tl.constexpr):
    row = tl.program_id(0)
    group = tl.load(G + row).to(tl.int64)
    active = tl.load(L + row)
    local = group
    if SIZE > 1:
        owned = (group // UNIT) % SIZE == RANK
        local = tl.where(owned, (group // (UNIT * SIZE)) * UNIT + group % UNIT, 0)
        active = active & owned
    owner = tl.load(O + row).to(tl.int64)
    column = tl.minimum(tl.maximum(local // PAGE, 0), COLS - 1)
    page = tl.load(T + owner * TS + column).to(tl.int64)
    slot = page * PAGE + local % PAGE
    good = active & (slot >= 0) & (slot < PAGES * PAGE)
    # The physical cache is page-planar, not [slot,132] interleaved.
    physical_page = slot // PAGE
    offset = slot % PAGE
    d = tl.arange(0, 128)
    q = tl.load(Q + row * 128 + d)
    tl.store(C + physical_page * CS + offset * 128 + d, q, good)
    bits = tl.load(S + row).to(tl.int32, bitcast=True)
    b = tl.arange(0, 4)
    byte = ((bits >> (8 * b)) & 255).to(tl.uint8)
    tl.store(C + physical_page * CS + PAGE * 128 + offset * 4 + b, byte, good)


def commit(cache, table, owners, groups, live, quant, scales, unit, size, rank):
    _commit[(groups.numel(),)](
        cache, table, owners, groups, live, quant, scales,
        cache.stride(0), table.stride(0), cache.shape[1], cache.shape[0],
        table.shape[1], unit, size, rank, num_warps=4,
    )


@triton.jit
def _finish(V, P, G, POS, ACTIVE, OUT, V0: tl.constexpr, P0: tl.constexpr,
            NK: tl.constexpr, COUNT: tl.constexpr, K: tl.constexpr,
            R: tl.constexpr, O0: tl.constexpr, B: tl.constexpr, W: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, B)
    value = tl.load(V + row * V0 + i, i < COUNT, float("-inf"))
    pick = tl.load(P + row * P0 + i, i < COUNT, 0)
    gid = tl.load(G + row * NK + pick, i < COUNT, 0)
    chosen = tl.where((i < COUNT) & (value != float("-inf")),
                      gid, 2147483647).to(tl.int32)
    chosen = tl.sort(chosen, descending=False)
    chosen = tl.where(chosen == 2147483647, -1, chosen)
    column = tl.arange(0, W)
    group = tl.gather(chosen, tl.minimum(column // R, B - 1), axis=0).to(tl.int64)
    pos = tl.load(POS + row).to(tl.int64)
    live = (pos >= 0) & tl.load(ACTIVE + row)
    upper = pos // R
    history = tl.where(live & (group >= 0) & (group < upper),
                       group * R + column % R, -1)
    tail = upper * R + column % R
    tail = tl.where(live & (tail <= pos), tail, -1)
    candidate = tl.where(column < K * R, history, tail).to(tl.int32)
    width: tl.constexpr = (K + 1) * R
    valid = (column < width) & (candidate >= 0)
    prefix = tl.cumsum(valid.to(tl.int32), 0)
    count = tl.sum(valid.to(tl.int32), 0)
    dest = tl.where(valid, prefix - 1, count + column - prefix)
    tl.store(OUT + row * O0 + dest, candidate, column < width)


def finish_expand(values, pick, ids, positions, active, out, budget, ratio):
    _finish[(out.shape[0],)](
        values, pick, ids, positions, active, out,
        values.stride(0), pick.stride(0), ids.shape[1], values.shape[1],
        budget, ratio, out.stride(0), triton.next_power_of_2(budget),
        triton.next_power_of_2((budget + 1) * ratio), num_warps=4,
    )


@triton.jit
def _post(X, NW, RES, GATES, NEXT, OUT, PART,
          HAS_NORM: tl.constexpr, NEXT_PRE: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    d = block * 1024 + tl.arange(0, 1024)
    x = tl.load(X + row * 3072 + d).to(tl.float32)
    if HAS_NORM:
        # Same scalar FMA chains and explicit CUB tree replay as the incumbent
        # bitwise candidate; compute it three times per row, rather than twelve.
        inv = _row_inv(X + row * 3072, 3072, 512, EPS, 384)
        w = tl.load(NW + d).to(tl.float32)
        x = (x * inv * w).to(OUT.dtype.element_ty).to(tl.float32)
    h = tl.arange(0, 4)
    gates = tl.load(GATES + row * 4 + h)
    for c in tl.static_range(4):
        gate = tl.sum(tl.where(h == c, gates, 0.0), 0)
        residual = tl.load(RES + row * 12288 + c * 3072 + d).to(tl.float32)
        value = (gate * x + residual).to(OUT.dtype.element_ty)
        tl.store(OUT + row * 12288 + c * 3072 + d, value)
        if NEXT_PRE:
            # Preserve the stock 1024-element split and [4,1024] reductions.
            xs = value.to(tl.float32)
            offsets = h[:, None] * 12288 + c * 3072 + d[None, :]
            pre = tl.sum(tl.load(NEXT + offsets) * xs[None, :], 1)
            post = tl.sum(tl.load(NEXT + 4 * 12288 + offsets) * xs[None, :], 1)
            partial = PART + (row * 12 + c * 3 + block) * 9
            tl.store(partial, tl.sum(xs * xs, 0))
            tl.store(partial + 1 + h, pre)
            tl.store(partial + 5 + h, post)


def norm_post(x, weight, residual, post, next_weight, eps):
    out = torch.empty_like(residual)
    partial = x.new_empty(
        (x.shape[0], 12 if next_weight is not None else 0, 9),
        dtype=torch.float32,
    )
    _post[(x.shape[0], 3)](
        x, weight if weight is not None else x, residual, post,
        next_weight if next_weight is not None else x, out, partial,
        weight is not None, next_weight is not None, eps,
        num_warps=8, enable_fp_fusion=False,
    )
    return out, partial


@triton.jit
def _imax(a, b):
    return tl.maximum(a, b)


@triton.jit
def _imin(a, b):
    return tl.minimum(a, b)


@triton.jit
def _align(IDS, MAP0, MAP1, COUNTS, S0, E0, N0, S1, E1, N1,
           N: tl.constexpr, BN: tl.constexpr, BLOCK: tl.constexpr,
           CAP: tl.constexpr, BCAP: tl.constexpr,
           MAP0_ON: tl.constexpr, MAP1_ON: tl.constexpr, COUNT_ON: tl.constexpr,
           NE: tl.constexpr = 512):
    half = tl.program_id(0)
    i = tl.arange(0, BN)
    ids = tl.load(IDS + i, i < N, -1).to(tl.int32)
    valid = (i < N) & (ids >= 0) & (ids < NE)
    mapped = ids
    if half == 0:
        if MAP0_ON:
            mapped = tl.load(MAP0 + ids, valid, -1)
        sorted_out, experts_out, total_out = S0, E0, N0
    else:
        if MAP1_ON:
            mapped = tl.load(MAP1 + ids, valid, -1)
        sorted_out, experts_out, total_out = S1, E1, N1
    mapped = tl.where(valid & (mapped >= 0) & (mapped < NE), mapped, NE)
    # Stable ascending (local expert, original routed row), including repeats.
    key = tl.sort(mapped * BN + i, descending=False)
    local = key // BN
    original = key % BN
    prev = tl.gather(local, tl.maximum(i - 1, 0), 0)
    nxt = tl.gather(local, tl.minimum(i + 1, BN - 1), 0)
    first = (i == 0) | (local != prev)
    last = (i == BN - 1) | (local != nxt)
    start = tl.associative_scan(tl.where(first, i, 0), 0, _imax)
    end = tl.associative_scan(tl.where(last, i + 1, BN), 0, _imin, reverse=True)
    length = end - start
    padded = tl.where(first & (local < NE),
                      ((length + BLOCK - 1) // BLOCK) * BLOCK, 0)
    prefix = tl.cumsum(padded, 0)
    base = tl.associative_scan(tl.where(first, prefix - padded, 0), 0, _imax)
    d = tl.arange(0, BCAP)
    tl.store(sorted_out + d, N, d < CAP)
    tl.store(experts_out + i, -1, i < (CAP + BLOCK - 1) // BLOCK)
    tl.debug_barrier()
    tl.store(sorted_out + base + i - start, original, local < NE)
    for b in range((BN + BLOCK - 1) // BLOCK):
        tl.store(experts_out + base // BLOCK + b, local,
                 first & (local < NE) & (b * BLOCK < length))
    tl.store(total_out, tl.sum(padded, 0))
    if COUNT_ON:
        if half == 0:
            hits = tl.histogram(tl.where(valid, ids, 0), NE)
            e = tl.arange(0, NE)
            hits -= tl.where(e == 0, tl.sum((~valid).to(tl.int32), 0), 0)
            count = tl.load(COUNTS + e)
            tl.store(COUNTS + e, count + (hits > 0).to(tl.float32))


def align(ids, map0, map1, counts, block):
    from vllm.merlin.hy4_chain_fuse import _align_fake
    result = _align_fake(ids, map0, map1, counts, block)
    n = ids.numel()
    cap = result[0].numel()
    _align[(2 if map1 is not None else 1,)](
        ids, map0 if map0 is not None else ids,
        map1 if map1 is not None else ids, counts if counts is not None else ids,
        *result, n, triton.next_power_of_2(n), block, cap,
        triton.next_power_of_2(cap), map0 is not None, map1 is not None,
        counts is not None, num_warps=4,
    )
    return result


def align_experts(ids, mapping, out, block, experts):
    """Stock moe_align_block_size routing for ``experts`` routed experts in one
    launch (Qwen4: 256; opt-in Flash-Next top-8 / NemoChonk top-10: 512);
    ``out`` = (sorted_ids, expert_ids, total) sized as stock. Same kernel as
    the Hy4 512-expert path. Single-CTA 4-warp launch: keep M <= 8 by default
    (wider M such as 64 risks register spills vs stock multi-CTA align)."""
    n = ids.numel()
    cap = out[0].numel()
    _align[(1,)](
        ids, mapping if mapping is not None else ids, ids, ids,
        *out, *out, n, triton.next_power_of_2(n), block, cap,
        triton.next_power_of_2(cap), mapping is not None, False, False,
        experts, num_warps=4,
    )
    return out
