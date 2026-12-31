# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 long-context prefill QSA indexer: TP row split + fused exact top-512.

At long context the prefill indexer is the N^2 term of Qwen4
time-to-first-token (39 % of the 1M TTFT on 2x/4x RTX 3090): for every prefill
row it scores every visible compressed key (L/4 of them) in each of the 10 QSA
layers, writes the fp32 logits and runs a radix top-512 over them, and both TP
ranks do the whole thing (the indexer weights and the compressed-K cache are
replicated). Two independent switches. The TP split is default on for the
official Qwen 4 (=0 opts out) and default off for Flash-Next
(``qwen4_exp``), where only an explicit =1 turns it on. The fused top-k is for the
official Qwen 4 only and default off:

``MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT`` (strict 0/1): when the step's longest
context is at least ``MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN`` tokens
(default 65536) and TP > 1, each TP rank selects only a 64-row-aligned share of
the prefill rows and the int32 ``block_indices`` are all-gathered over the TP
group. Every row's selection is still computed whole, on one rank, by the same
kernels with the same launch config. With the default 512 MiB logits cap and a
4096-token chunk (Qwen 4) the per-rank shares are unions of the stock row
sub-launches at 262K and 1M, so each sub-launch is byte-for-byte one the stock
path makes. With Flash-Next's 1024-token chunk the stock path scores a chunk in
one launch and each rank makes a shorter one instead: the same selections,
because a row's scores and its top-512 read only that row's query, its request's
pages and its own visible count, never the other rows of the launch. A chunk of
at most 64 rows is not split (one rank would do all of it). The MTP drafter's
layer follows its target. Never during CUDA graph capture (prefill runs eager
inside the opaque QSA op).

``MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK`` (strict 0/1): the scorer keeps a
per-(row, column segment) candidate list of packed 64-bit keys
``VALID | ord(score) << 28 | column`` (``ord`` = ``convert_to_uint32_v2``, the
persistent_topk order; the column in the low bits is its most-recent-wins tie
break), appending only keys above the row's running 512th-best key and
compacting with ``tl.topk`` when the list fills, so the fp32 logits are never
written or re-read. A merge kernel takes the exact top-512 over the segments and
emits the canonical order (ascending, -1 padding last). A key below a row's
running threshold has 512 keys above it in the same row, so it can never be
selected: the selected set and its order equal the stock path's. The score
computation is the stock kernel's code at the stock ladder rung's TILE_R,
BLOCK_N and num_warps (resolved by one tiny stock launch), so the scores are
the same fp32 values. Falls back to the stock path when the fused kernel does
not fit the GPU, when the stock order would not be canonical, or on sm_90+
(cooperative_topk rows).
"""

from __future__ import annotations

import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.stand_down import stand_down
from vllm.triton_utils import tl, triton
from vllm.v1.worker import guard_telemetry

logger = init_logger(__name__)

ENV_SPLIT = "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT"
ENV_SPLIT_MIN_LEN = "MERLIN_QWEN4_QSA_INDEXER_TP_SPLIT_MIN_LEN"
ENV_FUSED = "MERLIN_QWEN4_QSA_INDEXER_FUSED_TOPK"

# Install proof: the reference-host spec greps the installed tree for this string.
INSTALL_PROOF = "qwen4-qsa-prefill split+fused-topk v1"

SPLIT_ROW_ALIGN = 64
FUSED_CAP = 1024  # candidate slots per (row, segment); power of two
FUSED_BLOCK_TOPK = 512
FUSED_MIN_SEG_COLS = 8192
FUSED_MAX_SEGS = 32
FUSED_CTAS_PER_SM = 4
_ID_BITS = 28
_MAX_FUSED_COLS = 1 << _ID_BITS

_GUARD_BIAS = tl.constexpr(guard_telemetry.GUARD_BIAS)
_VALID_BIT = tl.constexpr(1 << 60)
_ID_MASK = tl.constexpr((1 << _ID_BITS) - 1)
_INT32_MAX = tl.constexpr(2**31 - 1)

# Per scorer-config key: fused kernel STAGES that fit, or -1 (never fits).
_fused_stages: dict[tuple, int] = {}
_logged: set[str] = set()


def _info_once(tag: str, msg: str, *args) -> None:
    if tag in _logged:
        return
    _logged.add(tag)
    logger.info(msg, *args)


def _warn_once(tag: str, msg: str, *args) -> None:
    if tag in _logged:
        return
    _logged.add(tag)
    logger.warning(msg, *args)


def _fused_refused(reason: str, detail: str = "") -> bool:
    """The switch is on and the boot line said so: name each stand-down once."""
    stand_down(logger, ENV_FUSED, reason, "the stock indexer top-k", detail=detail)
    return False


# ---------------------------------------------------------------------------
# Switches (read once per QSAIndexer at model build).
# Official Qwen 4: TP split default on, fused top-k default off.
# Flash-Next (qwen4_exp): TP split opt-in only (=1); fused top-k official only.
# ---------------------------------------------------------------------------
def _official_qwen4() -> bool:
    from vllm.merlin import qwen4_decode_step as step

    official = step.official_qwen4_process()
    if official is not None:
        return bool(official)
    return bool(step.qwen4_official_built())


def _flash_next() -> bool:
    """Flash-Next (``qwen4_exp``) or its MTP drafter is being built.

    Ask after ``_official_qwen4``: the family table also holds the official
    names. A drafter whose checkpoint nests its text config keeps the target's
    type there; one with a flat config carries MTP_MODEL_TYPE."""
    from vllm import flashnext_family
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    text = getattr(getattr(cfg, "model_config", None), "hf_text_config", None)
    model_type = str(getattr(text, "model_type", "") or "")
    return (
        model_type in flashnext_family.model_types()
        or model_type == flashnext_family.MTP_MODEL_TYPE
    )


def split_requested() -> bool:
    on = bool(getattr(envs, ENV_SPLIT))  # first: a bad value is refused everywhere
    if not on or _official_qwen4():
        return on
    # Flash-Next: the switch's default (on) is Qwen 4's, so only a value that
    # somebody set counts.
    return ENV_SPLIT in os.environ and _flash_next()


def split_min_len() -> int:
    return int(getattr(envs, ENV_SPLIT_MIN_LEN))


def fused_requested() -> bool:
    return bool(getattr(envs, ENV_FUSED)) and _official_qwen4()


def log_boot_state(split: bool, fused: bool) -> None:
    """INFO at model build (a non-exit point): the reference-host spec greps these."""
    if split:
        tp = _tp_world_size()
        _info_once(
            "boot-split",
            "Qwen4 QSA prefill indexer TP split: ON (%s=1, min_len %d tokens, "
            "tp %d) [%s]",
            ENV_SPLIT,
            split_min_len(),
            tp,
            INSTALL_PROOF,
        )
    if fused:
        _info_once(
            "boot-fused",
            "Qwen4 QSA prefill indexer fused top-k: ON (%s=1, cap %d, top %d) [%s]",
            ENV_FUSED,
            FUSED_CAP,
            FUSED_BLOCK_TOPK,
            INSTALL_PROOF,
        )


# ---------------------------------------------------------------------------
# Identity probe (a diagnostic, off unless set): MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR
# ---------------------------------------------------------------------------
_digest_steps: dict[int, int] = {}


def digest_dir() -> str:
    return str(getattr(envs, "MERLIN_QWEN4_QSA_INDEXER_DIGEST_DIR", "") or "")


def write_digest(
    directory: str, layer_id: int, block_indices: torch.Tensor, max_seq_len: int
) -> None:
    """Append ``layer step rows max_seq_len blake2b`` of one prefill
    selection to <dir>/qsa-idx-rank<rank>.txt (host copy: probe rows only)."""
    import hashlib
    import os

    if block_indices.is_cuda and torch.cuda.is_current_stream_capturing():
        return
    rank = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
    step = _digest_steps.get(layer_id, 0)
    _digest_steps[layer_id] = step + 1
    data = block_indices.contiguous().cpu().numpy().tobytes()
    sha = hashlib.blake2b(data, digest_size=16).hexdigest()
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"qsa-idx-rank{rank}.txt"), "a") as f:
        f.write(
            f"layer={layer_id} step={step} rows={block_indices.shape[0]} "
            f"max_seq_len={max_seq_len} b2={sha}\n"
        )


# ---------------------------------------------------------------------------
# TP row split
# ---------------------------------------------------------------------------
def _tp_world_size() -> int:
    try:
        from vllm.distributed.parallel_state import get_tp_group

        return int(get_tp_group().world_size)
    except (AssertionError, AttributeError, RuntimeError):
        return 1


def split_rows(
    rows: int, world: int, rank: int, align: int = SPLIT_ROW_ALIGN
) -> tuple[int, int, int]:
    """(lo, hi, per): rank's row range of ``rows`` and the padded share size.

    ``per`` is ``cdiv(rows, world)`` rounded up to ``align``; the last ranks
    may get fewer (or zero) rows. Pure arithmetic; rank-identical inputs give
    every rank the same partition.
    """
    assert rows >= 0 and world >= 1 and 0 <= rank < world and align >= 1
    per = -(-rows // world) if rows else 0
    per = -(-per // align) * align
    lo = min(rows, rank * per)
    hi = min(rows, lo + per)
    return lo, hi, per


def split_plan(
    rows: int, max_seq_len: int, device: torch.device
) -> tuple[int, int, int, object] | None:
    """(lo, hi, per, group) when this prefill selection is split, else None.

    Every input is identical on all ranks of the TP group (scheduler output,
    env), so every rank takes the same branch and the all-gather never hangs.
    """
    # Up to SPLIT_ROW_ALIGN rows the first rank would select every row and the
    # others wait for it: no rank has less to do, and the gather comes on top.
    if rows <= SPLIT_ROW_ALIGN or max_seq_len < split_min_len():
        return None
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    from vllm.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    world = int(group.world_size)
    if world <= 1:
        return None
    lo, hi, per = split_rows(rows, world, int(group.rank_in_group))
    _info_once(
        "first-split",
        "Qwen4 QSA prefill indexer TP split: first split step (%d rows, max_seq_len "
        "%d, tp %d, %d rows per rank)",
        rows,
        max_seq_len,
        world,
        per,
    )
    return lo, hi, per, group


def gather_block_indices(
    block_indices: torch.Tensor, lo: int, hi: int, per: int, group
) -> None:
    """All-gather each rank's ``block_indices[lo:hi]`` into every rank's rows."""
    rows, width = block_indices.shape
    if hi - lo == per:
        local = block_indices[lo:hi]
    else:
        local = torch.full(
            (per, width), -1, dtype=block_indices.dtype, device=block_indices.device
        )
        local[: hi - lo].copy_(block_indices[lo:hi])
    comm = getattr(group, "device_communicator", None)
    if comm is not None:
        gathered = comm.all_gather(local.contiguous(), 0)
    else:
        gathered = torch.empty(
            (per * group.world_size, width),
            dtype=local.dtype,
            device=local.device,
        )
        torch.distributed.all_gather_into_tensor(
            gathered, local.contiguous(), group=group.device_group
        )
    block_indices.copy_(gathered[:rows])


# ---------------------------------------------------------------------------
# Fused scorer + running exact top-512
# ---------------------------------------------------------------------------
@triton.jit
def _ord_key(score, columns):
    """VALID | convert_to_uint32_v2(score) << 28 | column, as int64.

    Larger key == selected first by persistent_topk: larger ordered value, and
    on equal values the larger column (most-recent-wins). Keys are unique per
    row; every valid key is > 0.
    """
    bits = score.to(tl.int32, bitcast=True)
    sign = (bits * 0 + 1) << 31
    ordered = tl.where(bits < 0, bits ^ (-1), bits ^ sign)
    ord64 = ordered.to(tl.uint32, bitcast=True).to(tl.int64)
    return _VALID_BIT | (ord64 << 28) | columns.to(tl.int64)


@triton.jit(do_not_specialize=["num_rows", "query_offset", "seg_cols"])
def _qsa_prefill_fused_select_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    cand_ptr,
    count_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    num_rows,
    query_offset,
    page_table_width,
    num_cache_blocks,  # bounds-guard instrumentation
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    seg_cols,
    NUM_SEGS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    # Row / visibility setup: as _qsa_mqa_paged_prefill_kernel.
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    seg = tl.program_id(2)
    seg_start = seg * seg_cols
    if seg_start >= max_visible:
        return  # counts stay 0 (zeroed by the host)
    k_tile_start = seg_start // BLOCK_N
    k_tile_end = tl.minimum(
        tl.cdiv(seg_start + seg_cols, BLOCK_N), tl.cdiv(max_visible, BLOCK_N)
    )
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    # Candidate list of each (row, segment): int64[CAP] at
    # cand_ptr + (row * NUM_SEGS + seg) * CAP. int64: rows * segs * CAP can
    # pass 2**31 at long context (the vllm#71980 class of overflow).
    row_base = (rows.to(tl.int64) * NUM_SEGS + seg) * CAP
    count = tl.zeros([TILE_R], dtype=tl.int32)
    threshold = tl.zeros([TILE_R], dtype=tl.int64)
    cap_offsets = tl.arange(0, CAP)
    top_offsets = tl.arange(0, BLOCK_TOPK)
    guard_bad_n = tl.zeros([BLOCK_N], dtype=tl.int32)
    guard_bad_col = tl.full([BLOCK_N], -1, tl.int32)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        # Make room for one tile: compact each full list to its top BLOCK_TOPK
        # and raise that row's threshold to its BLOCK_TOPK-th key.
        if tl.max(count, axis=0) > CAP - BLOCK_N:
            tl.debug_barrier()  # appends by other threads are visible
            for r in range(TILE_R):
                count_r = tl.sum(tl.where(lanes == r, count, 0), axis=0)
                if count_r > CAP - BLOCK_N:
                    base_r = tl.sum(tl.where(lanes == r, row_base, 0), axis=0)
                    keys = tl.load(
                        cand_ptr + base_r + cap_offsets,
                        mask=cap_offsets < count_r,
                        other=0,
                    )
                    top = tl.topk(keys, BLOCK_TOPK)
                    tl.debug_barrier()  # every load before the overwrite
                    tl.store(cand_ptr + base_r + top_offsets, top)
                    count = tl.where(lanes == r, BLOCK_TOPK, count)
                    threshold = tl.where(lanes == r, tl.min(top, axis=0), threshold)
            tl.debug_barrier()

        # Scores: the stock scorer's code, unchanged.
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=-1,
        )
        page_bad = live & ((physical_page < 0) | (physical_page >= num_cache_blocks))
        guard_bad_n += page_bad.to(tl.int32)
        guard_bad_col = tl.maximum(
            guard_bad_col, tl.where(page_bad, logical_page, -1).to(tl.int32)
        )
        live = live & (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys_tile = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys_tile, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        # The stock store mask = the columns the stock top-k may read
        # (persistent_topk reads [0, visible) of each row).
        in_row = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
            & (columns[:, None] < seg_start + seg_cols)
        )
        packed = _ord_key(score, columns[:, None] + rows[None, :] * 0)
        take = in_row & (packed > threshold[None, :])
        take_i = take.to(tl.int32)
        n_take = tl.sum(take_i, axis=0)
        if tl.max(n_take, axis=0) > 0:
            # Ascending column order inside the row's list (not required for
            # exactness -- keys carry the column -- but deterministic).
            slot = count[None, :] + tl.cumsum(take_i, axis=0) - take_i
            tl.store(cand_ptr + row_base[None, :] + slot, packed, mask=take)
            count += n_take

    tl.store(count_ptr + rows.to(tl.int64) * NUM_SEGS + seg, count, mask=valid_rows)
    guard_n = tl.sum(guard_bad_n, axis=0)
    if guard_n > 0:
        tl.atomic_add(guard_ctr, guard_n.to(tl.int64))
        tl.atomic_max(guard_ctr + 1, (request).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(
            guard_ctr + 2, (tl.max(guard_bad_col, axis=0)).to(tl.int64) + _GUARD_BIAS
        )


@triton.jit
def _qsa_prefill_fused_merge_kernel(
    cand_ptr,
    count_ptr,
    out_ptr,
    stride_out_row,
    NUM_SEGS: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Exact top-BLOCK_TOPK over a row's segment lists; canonical emission."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_TOPK)
    top = tl.zeros([BLOCK_TOPK], dtype=tl.int64)
    for seg in range(NUM_SEGS):
        n = tl.load(count_ptr + row * NUM_SEGS + seg)
        base = (row * NUM_SEGS + seg) * CAP
        for start in range(0, n, BLOCK_TOPK):
            idx = start + offs
            keys = tl.load(cand_ptr + base + idx, mask=idx < n, other=0)
            top = tl.topk(tl.cat(top, keys, can_reorder=True), BLOCK_TOPK)
    valid = (top & _VALID_BIT) != 0
    columns = tl.where(valid, (top & _ID_MASK).to(tl.int32), _INT32_MAX)
    columns = tl.sort(columns)
    columns = tl.where(columns == _INT32_MAX, -1, columns)
    tl.store(out_ptr + row * stride_out_row + offs, columns)


def fused_num_segments(
    num_row_tiles: int, logits_width: int, block_n: int, num_sms: int
) -> tuple[int, int]:
    """(segments, seg_cols): enough programs to fill the GPU, segments of at
    least FUSED_MIN_SEG_COLS columns (a running top-512 over a short segment
    keeps most of it), at most FUSED_MAX_SEGS."""
    want = -(-(FUSED_CTAS_PER_SM * max(1, num_sms)) // max(1, num_row_tiles))
    most = max(1, logits_width // FUSED_MIN_SEG_COLS)
    segs = max(1, min(want, most, FUSED_MAX_SEGS))
    seg_cols = -(-logits_width // segs)
    seg_cols = -(-seg_cols // block_n) * block_n
    segs = -(-logits_width // seg_cols)
    return segs, seg_cols


def fused_row_bytes(segs: int) -> int:
    """Scratch bytes per row: segs int64[FUSED_CAP] lists + segs int32 counts."""
    return segs * (FUSED_CAP * 8 + 4)


def fused_launch_rows(rows_total: int, segs: int, scratch_numel: int, tile_r: int) -> int:
    """Rows per fused launch that fit ``scratch_numel`` fp32 elements (a whole
    number of row tiles when at least one tile fits); 0 = not even one row."""
    fit = scratch_numel * 4 // fused_row_bytes(segs)
    if fit >= tile_r:
        fit = fit // tile_r * tile_r
    return max(0, min(rows_total, fit))


def fused_carve(
    scratch: torch.Tensor, launch_rows: int, segs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """(cand int64[launch_rows, segs, FUSED_CAP], counts int32[launch_rows,
    segs]) as views of the fp32 ``scratch`` (lists first, counts after)."""
    cand_numel = launch_rows * segs * FUSED_CAP * 2  # fp32 elements
    count_numel = launch_rows * segs
    assert scratch.dtype == torch.float32 and scratch.dim() == 1
    assert scratch.numel() >= cand_numel + count_numel
    cand = scratch[:cand_numel].view(torch.int64).view(launch_rows, segs, FUSED_CAP)
    counts = scratch[cand_numel : cand_numel + count_numel].view(torch.int32)
    return cand, counts.view(launch_rows, segs)


def fused_eligible(
    q: torch.Tensor, token_topk: int, compress_ratio: int, logits_width: int
) -> bool:
    """Shapes and policies the fused path reproduces exactly."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops
    from vllm.platforms import current_platform

    if q.device.type != "cuda":
        return _fused_refused("it needs CUDA", f"the device is {q.device.type}")
    if torch.cuda.is_current_stream_capturing():
        return False  # expected on every captured call: not a stand-down to report
    if token_topk // compress_ratio != FUSED_BLOCK_TOPK:
        return _fused_refused(
            f"the fused path reproduces only {FUSED_BLOCK_TOPK} blocks",
            f"the block top-k is {token_topk // compress_ratio}",
        )
    if logits_width > _MAX_FUSED_COLS:
        return _fused_refused(
            f"a packed key holds {_MAX_FUSED_COLS} columns",
            f"the selection width is {logits_width}",
        )
    # sm_90+ sends <= 64-row launches to cooperative_topk: not reproduced here.
    if current_platform.has_device_capability(90):
        return _fused_refused(
            "this GPU is sm_90 or newer, whose stock top-k is not reproduced"
        )
    # The stock emission must be canonical (MERLIN_QSA_SORT, or the kernel's
    # sorted emission); otherwise its order is the radix kernel's.
    if not (ops._QSA_SORT or ops.kernel_sorted_emit()):
        return _fused_refused(
            "the stock top-k order is not canonical (MERLIN_QSA_SORT is off and "
            "the kernel does not emit sorted)"
        )
    if not _tie_recent():
        return _fused_refused(
            "this build's persistent top-k resolves ties oldest-first"
        )
    return True


def _tie_recent() -> bool:
    """persistent_topk's tie direction is most-recent-wins (fixed in this
    build); refuse if a build ever reports oldest-wins."""
    op = getattr(torch.ops._C, "merlin_persistent_topk_toggle_state", None)
    if op is None:
        return True
    from vllm.v1.worker.e2_toggles import decode_topk_state

    decoded = decode_topk_state(int(op()))
    if isinstance(decoded, str):
        return True
    return not (decoded.get("det_ties") == "1" and decoded.get("tie_recent") == "0")


def _stock_rung(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    max_query_len: int,
    query_offset: int,
) -> tuple[tuple, tuple[int, int, int, int]]:
    """(config key, the stock ladder rung this GPU runs). The first time a key
    is seen, one 1-row x 64-column stock launch walks the ladder exactly as a
    stock call would (OutOfResources is raised before launching).

    The probe launch sees zero visible blocks, so it stores
    nothing. The stock kernel's store mask is ``column < visible`` (the stock
    path always sizes the logits for the widest visible row), so with the real
    ``visible_blocks`` this 64-column probe wrote up to K_TILES x BLOCK_N
    columns (4 KiB per row at BLOCK_N 64) past its 256-byte buffer, into
    whatever the caching allocator had placed next to it. The ladder walk is
    unchanged: OutOfResources depends only on the compiled config, not on the
    data."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    key = ops._prefill_config_key(q, k_cache)
    if key not in _fused_stages:
        ops._prefill_logits(
            q,
            k_cache,
            page_table,
            query_start_loc,
            torch.zeros_like(visible_blocks),
            max_query_len,
            64,
            query_offset=query_offset,
            num_queries=1,
        )
    candidates = ops._prefill_configs(k_cache.dtype, q.shape[1])
    return key, candidates[ops._prefill_config_index.get(key, 0)]


def launch_fused(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    max_query_len: int,
    block_indices: torch.Tensor,
    logits_width: int,
    row_start: int,
    row_end: int,
    *,
    tile_r: int,
    block_n: int,
    num_warps: int,
    stage_options: list[int],
    num_sms: int,
    scratch_numel: int,
    alloc_fp32,
    guard: torch.Tensor,
    out_of_resources: type[BaseException],
) -> int | None:
    """Launch the fused select + merge kernels for rows [row_start, row_end)
    of ``block_indices``. Returns the STAGES that fit (the first of
    ``stage_options`` that does), None when none fits (nothing written), or 0
    when ``scratch_numel`` cannot hold one row's lists (nothing allocated or
    written; the caller runs the stock path).

    Memory: exactly one fp32 buffer of ``scratch_numel`` elements
    -- the caller passes the size of the logits backing the stock path makes
    for the same rows -- and the candidate lists and their counts are carved
    out of it, as many rows per launch as fit. So the fused path asks the
    caching allocator for the stock block size and never for more.
    Device-agnostic (the CPU tests run it under the Triton interpreter)."""
    if row_end <= row_start:
        return stage_options[0] if stage_options else None
    rows_total = row_end - row_start
    segs, seg_cols = fused_num_segments(
        triton.cdiv(min(rows_total, max_query_len), tile_r),
        logits_width,
        block_n,
        num_sms,
    )
    launch_rows = fused_launch_rows(rows_total, segs, scratch_numel, tile_r)
    if launch_rows <= 0:
        return 0
    scratch = alloc_fp32((scratch_numel,))
    cand, counts = fused_carve(scratch, launch_rows, segs)
    used: int | None = None
    for start in range(row_start, row_end, launch_rows):
        n = min(launch_rows, row_end - start)
        counts[:n].zero_()
        grid = (
            page_table.shape[0],
            triton.cdiv(min(n, max_query_len), tile_r),
            segs,
        )
        options = [used] if used is not None else stage_options
        for st in options:
            try:
                _qsa_prefill_fused_select_kernel[grid](
                    q,
                    k_cache,
                    page_table,
                    query_start_loc,
                    visible_blocks,
                    cand,
                    counts,
                    *q.stride()[:-1],
                    *k_cache.stride()[:2],
                    *page_table.stride()[:-1],
                    n,
                    start,
                    page_table.shape[1],
                    k_cache.shape[0],
                    guard,
                    seg_cols,
                    NUM_SEGS=segs,
                    CAP=FUSED_CAP,
                    BLOCK_TOPK=FUSED_BLOCK_TOPK,
                    PAGE_SIZE=k_cache.shape[1],
                    NUM_HEADS=q.shape[1],
                    HEAD_DIM=q.shape[2],
                    TILE_R=tile_r,
                    BLOCK_N=block_n,
                    STAGES=st,
                    num_warps=num_warps,
                )
            except out_of_resources as exc:
                # Raised by the launcher before any launch, so nothing ran.
                reason = str(exc)
                del exc
                logger.info(
                    "Qwen4 QSA prefill fused top-k: STAGES=%d at TILE_R=%d "
                    "BLOCK_N=%d num_warps=%d does not fit this GPU (%s)",
                    st,
                    tile_r,
                    block_n,
                    num_warps,
                    reason,
                )
                continue
            used = st
            break
        if used is None:
            return None
        out = block_indices[start : start + n]
        _qsa_prefill_fused_merge_kernel[(n,)](
            cand,
            counts,
            out,
            out.stride(0),
            NUM_SEGS=segs,
            CAP=FUSED_CAP,
            BLOCK_TOPK=FUSED_BLOCK_TOPK,
            num_warps=4,
        )
    if used is not None:
        _info_once(
            "first-fused",
            "Qwen4 QSA prefill indexer fused top-k: active (stock rung TILE_R=%d "
            "BLOCK_N=%d num_warps=%d, fused STAGES=%d, %d segments x %d columns; "
            "scratch %.1f MiB = the stock logits block, %d rows per launch)",
            tile_r,
            block_n,
            num_warps,
            used,
            segs,
            seg_cols,
            scratch_numel * 4 / 2**20,
            launch_rows,
        )
    return used


def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def qsa_select_paged_prefill_fused(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    max_query_len: int,
    block_indices: torch.Tensor,
    logits_width: int,
    row_start: int,
    row_end: int,
    scratch_numel: int,
    use_workspace: bool,
) -> bool:
    """Select rows [row_start, row_end) with the fused kernels at the stock
    ladder rung. False (nothing written) when the fused kernel does not fit
    this GPU, or ``scratch_numel`` (the stock logits backing for these rows,
    fp32 elements) cannot hold one row's lists; the caller then runs the stock
    path."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

    if row_end <= row_start:
        return True
    key, (tile_r, stages, num_warps, block_n) = _stock_rung(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        max_query_len,
        row_start,
    )
    fitted = _fused_stages.get(key)
    if fitted == -1:
        return False
    used = launch_fused(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        max_query_len,
        block_indices,
        logits_width,
        row_start,
        row_end,
        tile_r=tile_r,
        block_n=block_n,
        num_warps=num_warps,
        stage_options=[fitted] if fitted is not None else list(range(stages, 0, -1)),
        num_sms=_num_sms(q.device),
        scratch_numel=scratch_numel,
        alloc_fp32=lambda shape: ops._selection_logits(
            shape, q.device, use_workspace
        ),
        guard=guard_telemetry.counter(guard_telemetry.SITE_QSA_PREFILL, q.device),
        out_of_resources=ops._TritonOutOfResources,
    )
    if used == 0:
        _warn_once(
            "fused-small-scratch",
            "Qwen4 QSA prefill indexer fused top-k: the logits backing (%d fp32) "
            "holds no fused row; using the stock path for this call",
            scratch_numel,
        )
        return False
    if used is None:
        _fused_stages[key] = -1
        stand_down(
            logger,
            ENV_FUSED,
            "no fused kernel fits this GPU",
            "the stock indexer top-k",
            detail=f"TILE_R={tile_r} BLOCK_N={block_n} num_warps={num_warps}",
        )
        return False
    _fused_stages[key] = used
    return True


__all__ = [
    "ENV_FUSED",
    "ENV_SPLIT",
    "ENV_SPLIT_MIN_LEN",
    "INSTALL_PROOF",
    "fused_carve",
    "fused_eligible",
    "fused_launch_rows",
    "fused_requested",
    "fused_row_bytes",
    "gather_block_indices",
    "launch_fused",
    "log_boot_state",
    "qsa_select_paged_prefill_fused",
    "split_plan",
    "split_requested",
    "split_rows",
]
