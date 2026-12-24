# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DSA indexer top-k under decode context parallelism.

Under DCP each rank of a TP pair stores every N-th interleave group of a
request's tokens (``owner(t) = (t // I) % N``, ``local(t) = (t // (I*N)) * I
+ t % I``, as the block-table slot mapping and
``triton_filter_and_convert_dcp_index``). Each rank scores only its own keys
and takes its local top-k with ``merlin_persistent_topk``; this module merges
the per-rank candidates into the global top-k the single-rank indexer selects.

Order (the single-rank kernel's, ``csrc/merlin/topk/persistent_topk.cuh``):
a score ranks by ``convert_to_uint32_v2`` (sign-flipped float bits, so -0.0
ranks below +0.0) and ties at the cutoff go to the most recent position
(deterministic most-recent-wins). Each candidate becomes one int64 key,
``(u32(score) - 2**31) * 2**32 + (global_id + 1)``: a strict total order equal
to (score key, position) descending. The low word is ``global_id + 1``, so it
is never 0 for a candidate: ``PAD_KEY`` (``INT64_MIN``, low word 0) is below
every candidate key, whatever the score bits (an all-ones negative NaN at
position 0 is ``INT64_MIN + 1``), and a key decodes as ``low word - 1`` with
padding decoding to -1. A token in the global top-k has at most k - 1 tokens
ahead of it, hence at most k - 1 on its own rank, so it is in its rank's local
top-k (same order restricted to the rank: local column order is monotone in
the global position). Selecting the k largest keys from the union of the
candidates therefore returns the single-rank set exactly, ties included.
Output: request-relative global ids, ascending, -1 padded last (the kernel's
sorted emission).

Score-domain contract (CUDA): the merge is exact for NaN-free fp32 scores
(+-0, +-inf and subnormals included). ``merlin_persistent_topk`` bins scores
by their FP16 conversion before its exact uint32 passes
(``persistent_topk.cuh`` ``decode_bin`` / ``convert_to_uint8``); float->half
rounding is monotone for non-NaN values, so the coarse bins never reorder
them, but a NaN's half payload is not ordered like its fp32 bits. The indexer
logits are NaN-free by construction (finite E4M3 codes times finite
power-of-two scales and BF16 head weights, summed in fp32), so the contract
holds unless the layer's inputs are already NaN. Outside it (a NaN score) the
selection may differ from DCP1's, but every emitted id is still a valid
in-context position or -1 (the key never collides with padding or with
another position).

Candidate loads are predicated: ``pack_keys`` reads a score only for a valid
(>= 0) candidate (a Triton kernel with ``mask=valid`` on CUDA), so a rank
whose row holds no keys never reads its logits buffer, which the paged logits
kernel may have left unwritten.

Collectives: every merge is one all-gather over the DCP group. The callers run
the same number of merges with the same shapes on every rank (decode: once per
step; prefill: once per rank-independent row slice in fixed ``MERGE_ROWS``
blocks), and a rank with no local keys sends padding.

Memory: one merge block keeps at most two of its full-size temporaries alive
at a time (local keys -> gathered -> union -> top-k -> int32 ids -> sort); the
memory profile reserves the derived per-block bound (``merge_transient_bytes``)
and runs the runtime merge over two blocks on a fake gather
(``reserve_merge_peak``), so the profiled peak is at least the bound and
covers torch's real top-k and sort scratch; the pair check holds the measured
multi-block runtime peak to that bound. Each block drops all of its
temporaries (the union included) before the next one starts.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

AllGather = Callable[[torch.Tensor], torch.Tensor]
"""``[rows, k]`` int64 on this rank -> ``[N, rows, k]`` (rank-major)."""

MERGE_ROWS = 512
"""Rows per merge collective (bounds the transient, see ``merge_transient_bytes``)."""

PAD_KEY = torch.iinfo(torch.int64).min
_TWO32 = 1 << 32
_TWO31 = 1 << 31
_LOW32 = 0xFFFFFFFF
_INT32_MAX = torch.iinfo(torch.int32).max
# Largest global id: ids are emitted as int32 and keyed as id + 1 in 32 bits.
MAX_GLOBAL_ID = _INT32_MAX - 1


def ordered_u32(scores: torch.Tensor) -> torch.Tensor:
    """fp32 scores -> int64 in [0, 2**32): ``convert_to_uint32_v2`` of the
    persistent top-k kernel (higher key = ranks first)."""
    bits = scores.to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    u = bits & 0xFFFFFFFF
    return torch.where(bits < 0, (~u) & 0xFFFFFFFF, u | 0x80000000)


def local_to_global(
    local_ids: torch.Tensor, rank: int, world: int, interleave: int
) -> torch.Tensor:
    """Request-relative local positions on ``rank`` -> global positions
    (-1 stays -1)."""
    ids = local_ids.to(torch.int64)
    g = (ids // interleave) * (interleave * world) + rank * interleave + ids % interleave
    return torch.where(ids < 0, torch.full_like(g, -1), g)


def global_to_owner_local(
    global_ids: torch.Tensor, world: int, interleave: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global positions -> (owning rank, local position)."""
    g = global_ids.to(torch.int64)
    owner = (g // interleave) % world
    local = (g // (interleave * world)) * interleave + g % interleave
    return owner, local


def local_len(global_len: torch.Tensor, rank: int, world: int, interleave: int) -> torch.Tensor:
    """Tokens of ``[0, global_len)`` stored on ``rank`` (``get_dcp_local_seq_lens``)."""
    n = global_len.to(torch.int64)
    base = (n // (interleave * world)) * interleave
    rem = n - base * world
    return base + (rem - rank * interleave).clamp(min=0, max=interleave)


def local_logits_width(width: int, world: int, interleave: int) -> int:
    """Local columns that cover any global width (``dcp_decode_logits_width``)."""
    if world <= 1:
        return width
    return -(-width // (world * interleave)) * interleave


def prefill_width(max_seqlen_k: int, world: int, interleave: int) -> int:
    """Logits columns of a prefill row over ``max_seqlen_k`` global keys, the
    same on every rank. Off: the global count, whose columns past the rank's
    share are only written with -inf, while ``merlin_persistent_topk`` sizes
    its cooperative group (one 24,824-column CTA each on sm_86) from the row
    stride: at 1M columns one row at a time fits 82 SMs, at 512K three. With
    ``MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH=1``: this rank's share (a short
    request's share rounded up to whole interleave groups can pass its global
    count, which bounds it too). The ids are the same."""
    import vllm.envs as envs

    if world > 1 and envs.MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH:
        return min(max_seqlen_k, local_logits_width(max_seqlen_k, world, interleave))
    return max_seqlen_k


def prefill_logits_bytes(rows: int, width: int, max_seqlen_k: int, cap: int) -> int:
    """Bytes to allocate for ``rows`` logits rows of ``width`` local columns:
    the next power of two, so a growing prompt asks for few different sizes.

    With exact sizes each chunk of a long prompt needs a slightly larger buffer
    than the last one, which no cached block fits: the caching allocator adds a
    device segment per chunk until the size reaches ``cap`` and keeps them all.
    Half-width rows take twice as many chunks to get there (measured: 584 MiB
    less free memory). Never more than ``cap`` or the full-width rows
    of the same chunk, which is what the switch off allocates."""
    need = rows * width * 4
    if need <= 0:
        return 0
    return max(need, min(1 << (need - 1).bit_length(), rows * max_seqlen_k * 4, cap))


def replan_query_slices(
    specs: list[tuple[slice, slice]],
    seq_lens_cpu: torch.Tensor,
    request_offset: int,
    max_logits_bytes: int,
    world: int,
    interleave: int,
) -> list[tuple[slice, slice]]:
    """The planner's (requests, query rows) chunks with the row-split ones (one
    long request each) re-cut for ``prefill_width`` columns. Request packing,
    which the key-gather workspace bounds, stays as planned."""
    from vllm.v1.attention.backends.mla.indexer import dense_logits_rows

    out: list[tuple[slice, slice]] = []
    i = 0
    while i < len(specs):
        req = specs[i][0]
        j = i + 1
        while j < len(specs) and specs[j][0] == req:
            j += 1
        if j - i == 1:
            out.append(specs[i])
        else:
            assert req.stop - req.start == 1, "only single requests are row-split"
            keys = int(seq_lens_cpu[req.start - request_offset])
            width = prefill_width(keys, world, interleave)
            rows = dense_logits_rows(width, max_logits_bytes)
            total = specs[j - 1][1].stop
            # No arguments: info_once repeats a message for each new set of them.
            logger.info_once(
                "NemoChonk sm_8x indexer prefill: logits rows as wide as this "
                "rank's share of the context"
            )
            out += [
                (req, slice(q, min(q + rows, total))) for q in range(0, total, rows)
            ]
        i = j
    return out


def encode_key(score_key: torch.Tensor, global_ids: torch.Tensor) -> torch.Tensor:
    """``ordered_u32`` keys and global ids (>= 0) -> int64 candidate keys."""
    return (score_key - _TWO31) * _TWO32 + (global_ids.to(torch.int64) + 1)


def decode_ids(keys: torch.Tensor) -> torch.Tensor:
    """In place on ``keys``: candidate keys -> global ids, ``PAD_KEY`` -> -1."""
    return keys.bitwise_and_(_LOW32).sub_(1)


@triton.jit
def _pack_keys_kernel(
    logits_ptr,
    logits_stride,
    ids_ptr,
    ids_stride,
    out_ptr,
    k,
    width,
    rank,
    world,
    interleave,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    inb = cols < k
    ids = tl.load(ids_ptr + row * ids_stride + cols, mask=inb, other=-1).to(tl.int64)
    valid = inb & (ids >= 0)
    # Predicated: no load for padding (an empty row's logits may be unwritten).
    score = tl.load(
        logits_ptr + row * logits_stride + ids, mask=valid & (ids < width), other=0.0
    )
    bits = score.to(tl.int32, bitcast=True)
    # convert_to_uint32_v2(x) - 2**31 as a signed 32-bit value.
    s = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    g = (ids // interleave) * (interleave * world) + rank * interleave + ids % interleave
    key = (s << 32) + g + 1
    key = tl.where(valid, key, PAD)
    tl.store(out_ptr + row * k + cols, key, mask=inb)


_PACK_BLOCK = 1024


def _use_triton_pack(logits: torch.Tensor) -> bool:
    return logits.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"


def pack_keys(
    logits: torch.Tensor | None,
    local_topk: torch.Tensor,
    rank: int,
    world: int,
    interleave: int,
) -> torch.Tensor:
    """This rank's candidates as int64 keys ``[rows, k]`` (a new contiguous
    tensor).

    ``local_topk`` holds local column ids of ``logits`` (-1 padded); a None
    ``logits`` (no local keys this step) gives all padding. Validity comes
    from the index, never from the score (a -inf score still outranks
    padding), and only valid candidates' scores are read.
    """
    rows, k = local_topk.shape
    if logits is None or logits.shape[1] == 0:
        return torch.full((rows, k), PAD_KEY, dtype=torch.int64, device=local_topk.device)
    width = logits.shape[1]
    # local_to_global(width - 1) < width * N + N * I: ids stay int32.
    assert (width + interleave) * world <= MAX_GLOBAL_ID, (
        f"DCP top-k merge: {width} local columns exceed int32 global ids"
    )
    assert logits.dtype == torch.float32 and logits.stride(1) == 1
    if _use_triton_pack(logits):
        out = torch.empty((rows, k), dtype=torch.int64, device=local_topk.device)
        if rows and k:
            _pack_keys_kernel[(rows, triton.cdiv(k, _PACK_BLOCK))](
                logits, logits.stride(0), local_topk, local_topk.stride(0), out,
                k, width, rank, world, interleave,
                PAD=PAD_KEY, BLOCK=_PACK_BLOCK,
            )  # fmt: skip
        return out
    # CPU without Triton: the same predicated load with boolean indexing
    # (data-dependent shapes; never on CUDA, where the kernel is graph-safe).
    ids = local_topk.to(torch.int64)
    valid = ids >= 0
    key = torch.full((rows, k), PAD_KEY, dtype=torch.int64, device=ids.device)
    r, c = valid.nonzero(as_tuple=True)
    loc = ids[r, c]
    key[r, c] = encode_key(ordered_u32(logits[r, loc]), local_to_global(loc, rank, world, interleave))
    return key


def select_keys(union: torch.Tensor, topk: int, out: torch.Tensor) -> None:
    """``[rows, n*k]`` candidate keys -> the k largest per row as global ids in
    ``out`` (``[rows, topk]`` int32, ascending, -1 last). The caller's
    reference keeps ``union`` alive until this returns; a caller that loops
    (``merge_dcp_topk``) drops it right after, so the next block's union never
    overlaps this one."""
    rows, width = union.shape
    if rows == 0:
        return
    top = union.topk(min(topk, width), dim=1, largest=True, sorted=False).values
    ids = decode_ids(top).to(torch.int32)  # -1 for padding
    del top
    ids.masked_fill_(ids < 0, _INT32_MAX)
    ids = ids.sort(dim=1).values
    ids.masked_fill_(ids == _INT32_MAX, -1)
    out[:, : ids.shape[1]] = ids
    if ids.shape[1] < out.shape[1]:
        out[:, ids.shape[1] :] = -1


def _union(gathered: torch.Tensor, world: int, rows: int, k: int) -> torch.Tensor:
    """Rank-major ``[N * rows * k]`` gather -> ``[rows, N * k]`` (a copy)."""
    return gathered.view(world, rows, k).permute(1, 0, 2).reshape(rows, world * k)


FUSED_SELECT_ENV = "MERLIN_NEMOCHONK_DCP_FUSED_SELECT"


def fused_select_enabled() -> bool:
    """1 = ``select_gathered``'s one-kernel exact selection replaces
    ``_union`` + ``select_keys`` on CUDA (lane ``DCP_SELECT=fused``)."""
    return os.environ.get(FUSED_SELECT_ENV, "0").strip() == "1"


@triton.jit
def _select_gathered_kernel(
    keys_ptr,
    rank_stride,
    out_ptr,
    out_stride,
    K: tl.constexpr,
    WORLD: tl.constexpr,
    WP: tl.constexpr,
    PAD: tl.constexpr,
):
    """One program per row: the K largest of the row's ``WORLD * K`` gathered
    keys (rank-major: ``keys[r, row, c]`` at ``r * rank_stride + row * K + c``)
    as ascending global ids, -1 last; the bytes ``_union`` + ``select_keys``
    write.

    1. Threshold: keys -> unsigned order (``key ^ 2**63``); the K-th largest
       value P is built from the top bit down (keep a bit while at least K
       keys are >= the prefix). Valid keys are unique (distinct global ids),
       so ``>= P`` picks exactly the K largest when P is a valid key; when
       fewer than K keys are valid, P is ``PAD_KEY`` and every valid key plus
       padding is picked, and padding decodes to -1 either way.
    2. Decode (low word - 1), unpicked and padding -> INT32_MAX, sort the row
       in registers, store the first K with INT32_MAX -> -1.
    Lanes past ``WORLD * K`` (the power-of-two pad) load ``PAD_KEY``."""
    row = tl.program_id(0)
    offs = tl.arange(0, WP)
    live = offs < WORLD * K
    r = offs // K
    c = offs - r * K
    key = tl.load(
        keys_ptr + r.to(tl.int64) * rank_stride + row.to(tl.int64) * K + c,
        mask=live,
        other=PAD,
    )
    u = (key ^ tl.full((), PAD, tl.int64)).to(tl.uint64, bitcast=True)
    p = tl.full((), 0, tl.uint64)
    for b in tl.static_range(63, -1, -1):
        cand = p | (tl.full((), 1, tl.uint64) << b)
        cnt = tl.sum((u >= cand).to(tl.int32), axis=0)
        p = tl.where(cnt >= K, cand, p)
    ids = ((key & 0xFFFFFFFF) - 1).to(tl.int32)
    big = tl.full((), 2147483647, tl.int32)
    v = tl.where((u >= p) & (ids >= 0), ids, big)
    v = tl.sort(v)
    v = tl.where(v == big, -1, v)
    tl.store(
        out_ptr + row.to(tl.int64) * out_stride + offs,
        v.to(out_ptr.dtype.element_ty),
        mask=offs < K,
    )


def _use_fused_select(gathered: torch.Tensor) -> bool:
    return fused_select_enabled() and _use_triton_pack(gathered)


def select_gathered(
    gathered: torch.Tensor, world: int, rows: int, k: int, out: torch.Tensor
) -> None:
    """``[N, rows, k]`` rank-major candidate keys (rows contiguous; any rank
    stride, e.g. the phase-A payload buffer) -> ``out`` (``[rows, k]`` int32
    or int64, unit column stride): ``select_keys(_union(gathered, ...), k, out)`` in one
    launch, bit-identical (no union copy, no torch top-k / sort)."""
    if rows == 0:
        return
    assert gathered.dtype == torch.int64 and gathered.shape == (world, rows, k)
    assert gathered.stride(2) == 1 and gathered.stride(1) == k
    assert out.dtype in (torch.int32, torch.int64)
    assert out.shape == (rows, k) and out.stride(1) == 1
    _select_gathered_kernel[(rows,)](
        gathered, gathered.stride(0), out, out.stride(0),
        K=k, WORLD=world, WP=triton.next_power_of_2(world * k), PAD=PAD_KEY,
        num_warps=8,
    )  # fmt: skip


def gather_keys_with_payload(
    keys: torch.Tensor, payload: torch.Tensor, world: int, all_gather: AllGather
) -> tuple[torch.Tensor, torch.Tensor]:
    """One all-gather of ``[keys bytes | payload bytes]`` (DCP phase A).

    ``keys`` ``[rows, k]`` int64, ``payload`` flat uint8 (the attention query
    heads). Returns ``([N, rows, k]`` int64, ``[N, payload bytes]`` uint8),
    both byte copies of what each rank sent: the keys stay byte-exact."""
    kb = keys.numel() * 8
    assert payload.dtype == torch.uint8 and payload.dim() == 1
    assert payload.numel() % 8 == 0, "payload must keep the int64 view aligned"
    packed = torch.cat((keys.contiguous().view(-1).view(torch.uint8), payload))
    gathered = all_gather(packed).view(world, kb + payload.numel())
    got_keys = gathered[:, :kb].view(torch.int64).view(world, *keys.shape)
    return got_keys, gathered[:, kb:]


def merge_dcp_topk(
    logits: torch.Tensor | None,
    topk_indices: torch.Tensor,
    topk: int,
    rank: int,
    world: int,
    interleave: int,
    all_gather: AllGather,
    payload: torch.Tensor | None = None,
    payload_sink: Callable[[torch.Tensor], None] | None = None,
) -> bool:
    """In place: ``topk_indices`` (``[rows, topk]`` local ids of ``logits``) ->
    the global top-k as global request-relative ids. One collective per
    ``MERGE_ROWS`` rows; ``rows`` must be the same on every rank.

    ``payload`` (flat uint8, same size on every rank) rides the first block's
    collective (phase A: the attention query heads with the candidates);
    ``payload_sink`` gets the rank-major gathered payload ``[N, bytes]`` (a
    view: copy it out) before the gather buffer is released, so it never
    lives through the top-k. Returns whether the payload was sent (False with
    no payload or no row: the caller then gathers it)."""
    rows = topk_indices.shape[0]
    sent = False
    for start in range(0, rows, MERGE_ROWS):
        block = slice(start, min(start + MERGE_ROWS, rows))
        n = block.stop - block.start
        keys = pack_keys(
            None if logits is None else logits[block],
            topk_indices[block, :topk],
            rank,
            world,
            interleave,
        )
        if payload is not None and not sent:
            assert payload_sink is not None
            gathered, got_payload = gather_keys_with_payload(keys, payload, world, all_gather)
            payload_sink(got_payload)
            del got_payload
            sent = True
        else:
            gathered = all_gather(keys)
        del keys
        if _use_fused_select(gathered):
            g = gathered if gathered.dim() == 3 else gathered.view(world, n, topk)
            select_gathered(g, world, n, topk, topk_indices[block, :topk])
            del gathered
            continue
        union = _union(gathered, world, n, topk)
        del gathered
        select_keys(union, topk, topk_indices[block, :topk])
        # Drop the union now: kept bound to the loop, it would still be alive
        # while the next block gathers and builds its own union (3 x 8NC, not
        # the 2 x 8NC union phase that ``merge_transient_bytes`` documents).
        del union
    return sent


def dcp_all_gather(ipc: bool | None = None) -> AllGather:
    """Runtime all-gather over this tree's DCP group (rank-major).

    With the NemoChonk DCP IPC workspace installed (lane ``DCP_COMM=ipc``,
    ``dcp_ipc_sm86``) the gather runs on peer buffers when the call fits it
    and on NCCL otherwise (the same bytes either way). ``ipc``: None = the
    installed workspace if any, False = NCCL, True = the workspace (required)."""
    from vllm.distributed import get_dcp_group

    group = get_dcp_group()

    def _gather(x: torch.Tensor) -> torch.Tensor:
        return group.all_gather(x.unsqueeze(0), dim=0)

    if ipc is False:
        return _gather
    from vllm.merlin.nemochonk import dcp_ipc_sm86 as IPC

    ws = IPC.active(group.device)
    if ws is None:
        assert not ipc, "dcp_all_gather(ipc=True) without an installed workspace"
        return _gather
    return IPC.make_gather(ws, _gather)


def local_gather_rows(total_rows: int, world: int, interleave: int, max_reqs: int) -> int:
    """Upper bound of one rank's gathered prefill keys for a chunk planned at
    ``total_rows`` global keys over at most ``max_reqs`` requests: each request
    holds at most ``ceil(L / (N * I)) * I <= L / N + I`` keys on a rank."""
    if world <= 1:
        return total_rows
    return -(-total_rows // world) + max_reqs * interleave


def merge_transient_bytes(topk: int, world: int, rows: int = MERGE_ROWS) -> int:
    """Derived upper bound of one merge block's live bytes beside the logits
    (``rows`` x ``topk``, ``world`` ranks), by phase (C = rows * topk):

    - gather: local keys 8C + gathered 8NC;
    - union: gathered 8NC + union copy 8NC (local keys freed; the previous
      block's union is already freed, see ``merge_dcp_topk``);
    - top-k: union 8NC + values 8C + int64 indices 8C + selection scratch,
      bounded by a full segmented sort of the union (sorted keys 8NC, int64
      indices 8NC, double buffers 16NC);
    - ids: union 8NC (alive until ``select_keys`` returns) + int32 ids 4C +
      bool mask C + sorted values 4C + int64 indices 8C + the sort's double
      buffers 12C.

    The top-k phase is the largest: 40NC + 16C. Allocator rounding is per
    tensor (512 B), covered by a 1 MiB margin. The bound is per block and
    holds across blocks: nothing of block b is alive when block b+1 starts."""
    c = rows * topk
    phases = (
        8 * c + 8 * world * c,
        16 * world * c,
        40 * world * c + 16 * c,
        8 * world * c + 4 * c + c + 4 * c + 8 * c + 12 * c,
    )
    return max(phases) + (1 << 20)


def _fake_all_gather(world: int) -> AllGather:
    """Collective-free stand-in for ``dcp_all_gather``: the same output shape
    and allocation (``[N, rows, k]``), every rank's keys equal to this one's."""

    def _gather(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(0).repeat(world, 1, 1)

    return _gather


def profile_merge_peak(
    topk: int, world: int, rows: int, device: torch.device, logits_width: int = 1
) -> None:
    """Run the runtime merge (``merge_dcp_topk``) on a fake gather (no
    collective), for the memory profile: the profiler then measures torch's
    real top-k and sort scratch and the hand-over between blocks. Up to two
    blocks (``2 * MERGE_ROWS`` rows): enough for any cross-block overlap, as
    later blocks repeat the second. Collective-free, so it is safe in the
    profile run on any rank."""
    rows = max(1, min(rows, 2 * MERGE_ROWS))
    logits = torch.zeros((rows, max(1, logits_width)), dtype=torch.float32, device=device)
    ids = torch.arange(topk, dtype=torch.int32, device=device).remainder_(logits.shape[1])
    ids = ids.expand(rows, topk).contiguous()
    merge_dcp_topk(logits, ids, topk, 0, world, 1, _fake_all_gather(world))


def reserve_merge_peak(topk: int, world: int, rows: int, device: torch.device) -> int:
    """The merge's share of the memory profile, beside the live logits: first
    RESERVE the derived per-block bound (``merge_transient_bytes``, allocated
    and freed), then run the multi-block dry merge (``profile_merge_peak``).
    The profiled high-water mark is the larger of the two, so it covers the
    derived bound even where a dry run's scratch comes in below it. Returns
    the reserved bytes."""
    bound = merge_transient_bytes(topk, world, max(1, min(rows, MERGE_ROWS)))
    reserve = torch.empty(bound, dtype=torch.uint8, device=device)
    del reserve
    profile_merge_peak(topk, world, rows, device)
    return bound


def ordered_topk_ref(logits: torch.Tensor, lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """The persistent kernel's selection: by ``ordered_u32`` then most recent,
    over ``[0, lengths[m])``; ascending ids, -1 padded."""
    rows, width = logits.shape
    lengths = lengths.reshape(-1).to(torch.int64).clamp(min=0, max=width)
    cols = torch.arange(width, device=logits.device)
    valid = cols[None, :] < lengths[:, None]
    key = encode_key(ordered_u32(logits), cols[None, :].expand(rows, width))
    key = torch.where(valid, key, torch.full_like(key, PAD_KEY))
    out = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
    select_keys(key, topk, out)
    return out
