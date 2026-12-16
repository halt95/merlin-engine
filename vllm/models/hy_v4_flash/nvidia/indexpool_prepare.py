# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Read committed carry before retaining new speculative IndexPool keys.

Merlin: the Triton kernels follow #68296
``hy_v4_flash/nvidia/indexpool_prepare.py:1-291`` (plain Triton, no FP8 or
arch-specific ops, so they run on sm_86), with its three preparation kernels in
one launch (``_prepare``) and every per-step size, plus the positions-plane and
block-table row strides, a runtime and unspecialized argument. #68296 made
batch, tokens and slots constexprs, so concurrent serving compiled a new variant
almost every step (found by the-crypt-keeper, merlin-engine fork commit
91369a0b3e). Outputs are bit-identical to #68296's kernels. On CPU tensors
``prepare_groups`` / ``write_tails`` take the torch references at the end of the
file, which follow the kernels line for line and are what the CPU gate checks
.
"""

import torch

from vllm.triton_utils import tl, triton


# Requests per chunk of the in-program prefix sum and tokens per query-metadata
# program: tile shapes, so constexpr; fixed, so one specialization at any batch.
_REQ_BLOCK = 128
_TOKEN_BLOCK = 256


@triton.jit
def _gather_one(
    slot,
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    Raw,
    XYZ,
    Requests,
    Groups,
    Live,
    batch,
    tokens,
    slots,
    R: tl.constexpr,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW,
    REQ_BLOCK: tl.constexpr,
):
    # The group prefix, in this program: ``ends`` is the inclusive cumsum of
    # each request's new-group count (#68296's _group_prefix), chunk by chunk
    # with a carry. Counts are >= 0, so ``ends`` is non-decreasing and
    # #68296's binary search "first request with slot < ends" is the number
    # of requests with ends <= slot. Its ``ends[request - 1]`` (request
    # clamped to batch - 1, 0 at request 0) is the largest such end among the
    # first batch - 1 requests.
    if batch == 1:
        # c1 fast path (a runtime branch, no extra variant): one request, so
        # ends = [count], request 0, previous 0.
        start0 = tl.load(Starts)
        end0 = tl.load(Starts + 1)
        length0 = tl.load(Lengths)
        context0 = length0 - (end0 - start0)
        count0 = tl.where(
            (end0 > start0) & (context0 >= 0),
            length0 // R - tl.maximum(context0, 0) // R,
            0,
        )
        below = (count0 <= slot).to(tl.int32)
        previous = below * 0
    else:
        carry = 0
        below = 0
        previous = 0
        for base in range(0, batch, REQ_BLOCK):
            index = base + tl.arange(0, REQ_BLOCK)
            valid = index < batch
            start = tl.load(Starts + index, valid, 0)
            end = tl.load(Starts + index + 1, valid, 0)
            length = tl.load(Lengths + index, valid, 0)
            context = length - (end - start)
            live = valid & (end > start) & (context >= 0)
            count = tl.where(live, length // R - tl.maximum(context, 0) // R, 0)
            ends = tl.cumsum(count, 0) + carry
            carry = carry + tl.sum(count, 0)
            passed = valid & (ends <= slot)
            below = below + tl.sum(passed.to(tl.int32), 0)
            previous = tl.maximum(
                previous, tl.max(tl.where(passed & (index < batch - 1), ends, 0), 0)
            )
    live = below < batch
    request = tl.minimum(below, batch - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = tl.maximum(length - (end - start), 0)
    group = context // R + slot - previous
    first = group * R
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    member = first + tl.arange(0, R)
    channel = tl.arange(0, 128)
    old = member < context
    source = start + member - context
    retained = tl.load(
        Tail
        + block * TAIL_BLOCK
        + (member % RING)[:, None] * TAIL_ROW
        + channel[None, :],
        live & old[:, None],
        0,
    )
    current = tl.load(
        Keys + source[:, None] * KEY_ROW + channel[None, :] * KEY_COL,
        live & ~old[:, None] & (source[:, None] >= 0) & (source[:, None] < tokens),
        0,
    )
    tl.store(
        Raw + slot * R * 128 + tl.arange(0, R)[:, None] * 128 + channel[None, :],
        tl.where(old[:, None], retained, current),
    )
    axis = tl.arange(0, 4)
    retained_xyz = tl.load(
        Tail + block * TAIL_BLOCK + (first % RING) * TAIL_ROW + 128 + axis,
        live & (first < context) & (axis < 3),
        0,
    ).to(tl.int64)
    source_first = start + first - context
    if THREE:
        position = tl.load(
            Positions + axis * POS_PLANE + source_first * POS_TOKEN,
            live & (first >= context) & (axis < 3),
            0,
        ).to(tl.int64)
    else:
        position = tl.load(
            Positions + source_first * POS_TOKEN,
            live & (first >= context),
            0,
        ).to(tl.int64)
    coordinates = tl.where(first < context, retained_xyz, position)
    tl.store(XYZ + axis * slots + slot, tl.where(live, coordinates, 0), axis < 3)
    tl.store(Requests + slot, request)
    tl.store(Groups + slot, group)
    tl.store(Live + slot, live)


@triton.jit
def _query_block(
    program,
    Starts,
    Lengths,
    Owner,
    Logical,
    Upper,
    Live,
    batch,
    tokens,
    steps,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # #68296's _query_metadata; ``steps`` = (batch + 1).bit_length(), its
    # search length, is now a runtime loop bound.
    token = program * BLOCK + tl.arange(0, BLOCK)
    if batch == 1:
        # c1 fast path: the two-step search over one request ends at
        # lo = token >= Starts[1].
        lo = (token >= tl.load(Starts + 1)).to(tl.int32)
    else:
        lo = tl.zeros((BLOCK,), tl.int32)
        hi = lo + batch
        for _ in range(steps):
            mid = (lo + hi) // 2
            end = tl.load(Starts + mid + 1, mid < batch, 2147483647)
            left = token < end
            hi = tl.where(left, mid, hi)
            lo = tl.where(left, lo, mid + 1)
    request = tl.minimum(lo, batch - 1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    live = (lo < batch) & (end > start) & (context >= 0)
    logical = tl.maximum(context, 0).to(tl.int64) + token - start
    tl.store(Owner + token, request, token < tokens)
    tl.store(Logical + token, logical, token < tokens)
    tl.store(Upper + token, tl.where(live, logical // R, 0), token < tokens)
    tl.store(Live + token, live, token < tokens)


# One launch per step: programs [0, slots) gather a group each, the rest write
# the query metadata. Every per-step size (batch, tokens, slots, steps) is a
# runtime argument and none is specialized (no ==1 / %16 variants), so one
# compiled variant serves every batch, chunk and capture size. POS_PLANE and
# TABLE_ROW are runtime too: contiguous [3, tokens] positions have a plane
# stride equal to tokens.
@triton.jit(
    do_not_specialize=["batch", "tokens", "slots", "steps", "POS_PLANE", "TABLE_ROW"]
)
def _prepare(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    Raw,
    XYZ,
    Requests,
    Groups,
    GroupLive,
    Owner,
    Logical,
    Upper,
    TokenLive,
    batch,
    tokens,
    slots,
    steps,
    R: tl.constexpr,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW,
    REQ_BLOCK: tl.constexpr,
    TOKEN_BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    if program < slots:
        _gather_one(
            program,
            Keys,
            Positions,
            Tail,
            Table,
            Starts,
            Lengths,
            Raw,
            XYZ,
            Requests,
            Groups,
            GroupLive,
            batch,
            tokens,
            slots,
            R,
            RING,
            KEY_ROW,
            KEY_COL,
            POS_PLANE,
            POS_TOKEN,
            THREE,
            TAIL_BLOCK,
            TAIL_ROW,
            TABLE_ROW,
            REQ_BLOCK,
        )
    else:
        _query_block(
            program - slots,
            Starts,
            Lengths,
            Owner,
            Logical,
            Upper,
            TokenLive,
            batch,
            tokens,
            steps,
            R,
            TOKEN_BLOCK,
        )


@triton.jit(do_not_specialize=["POS_PLANE", "TABLE_ROW"])
def _write_tails(
    Keys,
    Positions,
    Tail,
    Table,
    Starts,
    Lengths,
    RING: tl.constexpr,
    KEY_ROW: tl.constexpr,
    KEY_COL: tl.constexpr,
    POS_PLANE,
    POS_TOKEN: tl.constexpr,
    THREE: tl.constexpr,
    TAIL_BLOCK: tl.constexpr,
    TAIL_ROW: tl.constexpr,
    TABLE_ROW,
):
    request, offset = tl.program_id(0), tl.program_id(1)
    start = tl.load(Starts + request)
    end = tl.load(Starts + request + 1)
    length = tl.load(Lengths + request)
    context = length - (end - start)
    token = length - RING + offset
    live = (end > start) & (context >= 0) & (token >= context)
    source = start + token - context
    block = tl.load(Table + request * TABLE_ROW, live, 0).to(tl.int64)
    channel = tl.arange(0, 256)
    key = tl.load(
        Keys + source * KEY_ROW + channel * KEY_COL,
        live & (channel < 128),
        0,
    ).to(tl.float32)
    if THREE:
        axis = tl.maximum(channel - 128, 0)
        position = tl.load(
            Positions + axis * POS_PLANE + source * POS_TOKEN,
            live & (channel >= 128) & (channel < 131),
            0,
        ).to(tl.float32)
    else:
        position = tl.load(Positions + source * POS_TOKEN, live, 0).to(tl.float32)
    tl.store(
        Tail + block * TAIL_BLOCK + (token % RING) * TAIL_ROW + channel,
        tl.where(channel < 128, key, position),
        live & (channel < 131),
    )


def _prepare_groups_triton(
    keys, positions, tail, table, starts, lengths, tokens, ratio, *,
    req_block=_REQ_BLOCK,
):
    # The batch == 1 branch and the general
    # branch must give ``below``/``previous`` one type; an int64 seq_lens makes
    # the c1 branch int64 and fails at compile time. Sequence lengths fit int32.
    assert lengths.dtype in (torch.int32, torch.int64), lengths.dtype
    if lengths.dtype != torch.int32:
        lengths = lengths.to(torch.int32)
    batch, device = lengths.numel(), keys.device
    slots = (tokens + batch * (ratio - 1)) // ratio
    raw = torch.empty((slots, ratio, 128), dtype=keys.dtype, device=device)
    coordinates = torch.empty((3, slots), dtype=torch.int64, device=device)
    requests = torch.empty(slots, dtype=torch.int32, device=device)
    groups = torch.empty(slots, dtype=torch.int64, device=device)
    group_live = torch.empty(slots, dtype=torch.bool, device=device)
    owner = torch.empty(tokens, dtype=torch.int64, device=device)
    logical = torch.empty(tokens, dtype=torch.int64, device=device)
    upper = torch.empty(tokens, dtype=torch.int32, device=device)
    token_live = torch.empty(tokens, dtype=torch.bool, device=device)
    programs = slots + triton.cdiv(tokens, _TOKEN_BLOCK)
    # batch 0 never reaches here (select returns first; #68296's kernels read
    # Starts[-1] there); this launches nothing for it.
    if batch and programs:
        _prepare[(programs,)](
            keys,
            positions,
            tail,
            table,
            starts,
            lengths,
            raw,
            coordinates,
            requests,
            groups,
            group_live,
            owner,
            logical,
            upper,
            token_live,
            batch,
            tokens,
            slots,
            (batch + 1).bit_length(),
            ratio,
            tail.shape[1],
            keys.stride(0),
            keys.stride(1),
            positions.stride(0) if positions.ndim == 2 else 0,
            positions.stride(-1),
            positions.ndim == 2,
            tail.stride(0),
            tail.stride(1),
            table.stride(0),
            req_block,
            _TOKEN_BLOCK,
        )
    group_positions = coordinates if positions.ndim == 2 else coordinates[0]
    return (
        raw,
        group_positions,
        requests,
        groups,
        group_live,
        owner,
        logical,
        upper,
        token_live,
    )


def prepare_groups(keys, positions, tail, table, starts, lengths, tokens, ratio):
    if not keys.is_cuda:
        return prepare_groups_reference(
            keys, positions, tail, table, starts, lengths, tokens, ratio
        )
    return _prepare_groups_triton(
        keys, positions, tail, table, starts, lengths, tokens, ratio
    )


def write_tails(keys, positions, tail, table, starts, lengths):
    if not keys.is_cuda:
        return write_tails_reference(keys, positions, tail, table, starts, lengths)
    if lengths.numel():
        _write_tails[(lengths.numel(), tail.shape[1])](
            keys,
            positions,
            tail,
            table,
            starts,
            lengths,
            tail.shape[1],
            keys.stride(0),
            keys.stride(1),
            positions.stride(0) if positions.ndim == 2 else 0,
            positions.stride(-1),
            positions.ndim == 2,
            tail.stride(0),
            tail.stride(1),
            table.stride(0),
        )


# The kernel entry points by their 3.0.2.2 names (the
# GPU parity test calls them on CUDA tensors, which take the Triton kernels).
# ``_prepare_groups_triton`` is defined above (it takes ``req_block``).
_write_tails_triton = write_tails


# ---------------------------------------------------------------------------
# Torch references (CPU gate). Same outputs as the kernels above.
# ---------------------------------------------------------------------------


def _request_bounds(starts, lengths):
    batch = lengths.numel()
    begin = starts[:batch].long().tolist()
    end = starts[1 : batch + 1].long().tolist()
    return begin, end, lengths.long().tolist()


def _positions_at(positions, source, three):
    """[3, n] int64 coordinates of ``source`` tokens (1-D positions broadcast)."""
    if three:
        return positions[:, source].long()
    return positions[source].long()[None].expand(3, -1)


def prepare_groups_reference(
    keys, positions, tail, table, starts, lengths, tokens, ratio
):
    batch, device = lengths.numel(), keys.device
    slots = (tokens + batch * (ratio - 1)) // ratio
    ring = tail.shape[1]
    three = positions.ndim == 2
    begin, end, length = _request_bounds(starts, lengths)
    raw = torch.zeros((slots, ratio, 128), dtype=keys.dtype, device=device)
    coordinates = torch.zeros((3, slots), dtype=torch.int64, device=device)
    requests = torch.zeros(slots, dtype=torch.int32, device=device)
    groups = torch.zeros(slots, dtype=torch.int64, device=device)
    group_live = torch.zeros(slots, dtype=torch.bool, device=device)
    counts = []
    for b in range(batch):
        context = length[b] - (end[b] - begin[b])
        live = end[b] > begin[b] and context >= 0
        counts.append(length[b] // ratio - max(context, 0) // ratio if live else 0)
    prefix = torch.tensor(counts, dtype=torch.int64).cumsum(0).tolist()
    for slot in range(slots):
        request = next((b for b in range(batch) if slot < prefix[b]), batch)
        live = request < batch
        request = min(request, batch - 1)
        context = max(length[request] - (end[request] - begin[request]), 0)
        previous = prefix[request - 1] if request > 0 else 0
        group = context // ratio + slot - previous
        first = group * ratio
        requests[slot], groups[slot], group_live[slot] = request, group, live
        if not live:
            continue
        block = int(table[request, 0])
        for lane in range(ratio):
            member = first + lane
            if member < context:
                raw[slot, lane] = tail[block, member % ring, :128].to(keys.dtype)
            else:
                source = begin[request] + member - context
                if 0 <= source < tokens:
                    raw[slot, lane] = keys[source, :128]
        if first < context:
            coordinates[:, slot] = tail[block, first % ring, 128:131].long()
        else:
            source = begin[request] + first - context
            coordinates[:, slot] = _positions_at(positions, [source], three)[:, 0]
    owner = torch.zeros(tokens, dtype=torch.int64, device=device)
    logical = torch.zeros(tokens, dtype=torch.int64, device=device)
    upper = torch.zeros(tokens, dtype=torch.int32, device=device)
    token_live = torch.zeros(tokens, dtype=torch.bool, device=device)
    for token in range(tokens):
        request = next((b for b in range(batch) if token < end[b]), batch)
        live = request < batch
        request = min(request, batch - 1)
        context = length[request] - (end[request] - begin[request])
        live = live and end[request] > begin[request] and context >= 0
        position = max(context, 0) + token - begin[request]
        owner[token], logical[token], token_live[token] = request, position, live
        upper[token] = position // ratio if live else 0
    group_positions = coordinates if three else coordinates[0]
    return (
        raw,
        group_positions,
        requests,
        groups,
        group_live,
        owner,
        logical,
        upper,
        token_live,
    )


def write_tails_reference(keys, positions, tail, table, starts, lengths):
    ring = tail.shape[1]
    three = positions.ndim == 2
    begin, end, length = _request_bounds(starts, lengths)
    for request in range(lengths.numel()):
        context = length[request] - (end[request] - begin[request])
        if end[request] <= begin[request] or context < 0:
            continue
        block = int(table[request, 0])
        for offset in range(ring):
            token = length[request] - ring + offset
            if token < context:
                continue
            source = begin[request] + token - context
            row = tail[block, token % ring]
            row[:128] = keys[source, :128].float()
            row[128:131] = _positions_at(positions, [source], three)[:, 0].float()
