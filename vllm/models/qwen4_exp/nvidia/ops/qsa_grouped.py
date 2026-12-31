# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``MERLIN_QWEN4_QSA_SPARSE_PREFILL`` (strict 0/1, default 1): grouped-row
QSA sparse attention for prefill launches.

The stock kernel (``_qsa_sparse_paged_gqa_splitk_kernel``) runs one program
per (query row, KV head). Each program gathers its row's ~2,051 selected K/V
tokens, decodes the E4M3 bytes on the ALUs (sm_86 has no FP8 type) and runs
the two dots with M = GROUP_SIZE (8) padded to the 16-row MMA tile. In a
1K-row prefill chunk adjacent rows of one request select largely the same
compressed blocks, so most of that gather and decode is repeated per row.

This path groups ``ROWS`` consecutive query rows into one program (8; 4 when
more than 8 query heads share a KV head, see ``grouped_rows_for``):

1. ``_qsa_group_keys_kernel``: each row's selected compressed blocks (the
   columns ``k * CR`` of the expand kernel's packed buffer, ``k < count // CR``)
   become ``physical_block * ROWS + row_in_group`` keys. The physical block is
   resolved through the row's own request block table, so rows of different
   requests never alias (a shared prefix page is shared data: still exact).
   Invalid entries (stock masks them) become INT32_MAX.
2. ``torch.sort`` per group (4,096 keys for 8 rows x 512 blocks).
3. ``_qsa_group_union_kernel``: the sorted keys collapse into the group's
   union of physical blocks, each with an exact ROWS-bit row mask.
4. ``_qsa_sparse_grouped_kernel``: one program per (group, KV head, split)
   loads each union block's K/V once for all 8 rows x 8 heads (M = 64), and
   row r keeps column c only if bit r of the block's mask is set: every row
   attends to exactly its own selected set. The causal tail (count % CR
   tokens per row, never a complete selected block of that row) runs as one
   extra block-diagonal tile in split 0.
5. Splits > 1 merge with the stock ``_qsa_merge_splitk_kernel``.

Exactness: the per-row token set, the masks, the scaling formula, the FP8
decode and the BF16 rounding before the gate are the stock ones. The tile
partition and the order in which a row's tokens enter the online softmax
differ (union order, split-K), so the result matches stock up to FP32
summation order, not bit for bit.

``MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER`` (strict 0/1, default 1):
the union is ordered by (request, logical block) instead of by physical
block. With physical keys the softmax order, and so the FP32 bits, followed
where the KV allocator happened to place the request's pages: the same prompt
gave different output depending on what ran before it in the boot (
pages [26, 18] vs [10, 11]). Logical keys make the order a function of the
request's own selection only. Steps 1-3 change: the key is
``(request * LB_SPAN + logical_block) * ROWS + row_in_group`` (LB_SPAN = the
block table's compressed blocks per request), and the union kernel resolves
each union entry's physical block through the request's block table before it
stores it, so the attention kernel is unchanged. When a request's pages are
in ascending physical order the two orders coincide and the output is
bit-identical to the physical-order kernel. ``=0`` restores physical order.
"""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    _decode_e4m3_to_bf16,
    _qsa_merge_splitk_kernel,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

#: Query rows per program. ROWS x GROUP_SIZE is the MMA M (8 x 8 = 64 on
#: Qwen4-35B TP2).
GROUP_ROWS = 8
#: Union blocks per tile (BLOCK_N = BLOCK_U x CR tokens).
DEFAULT_BLOCK_U = 8
DEFAULT_NUM_WARPS = 8
DEFAULT_NUM_STAGES = 1
#: Below this many rows the stock per-row kernel runs (decode, verify, the
#: MTP draft's short calls).
MIN_GROUPED_ROWS = 256
_INT32_MAX = 2**31 - 1
#: Largest MMA M (rows x padded query heads) of one program. Its FP32
#: accumulator is M x HEAD_DIM over 8 warps: 64 x 256 (Qwen4-35B, 8 heads per
#: KV head) is 64 values per thread. Flash-Next on TP2 has 12 heads per KV head,
#: padded to 16: 8 rows would be M = 128 and 128 values per thread for the
#: accumulator alone, so it groups 4 rows.
MAX_BLOCK_M = 64


def grouped_rows_for(group_size: int) -> int:
    """Query rows per program for ``group_size`` query heads per KV head."""
    padded = 1 << max(group_size - 1, 0).bit_length()
    return max(1, min(GROUP_ROWS, MAX_BLOCK_M // padded))


@lru_cache(maxsize=1)
def grouped_prefill_on() -> bool:
    """MERLIN_QWEN4_QSA_SPARSE_PREFILL, read once and frozen."""
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_QSA_SPARSE_PREFILL)


@lru_cache(maxsize=1)
def grouped_prefill_explicit_on() -> bool:
    """Whether ``MERLIN_QWEN4_QSA_SPARSE_PREFILL`` was explicitly set to 1.

    Official Qwen 4 uses ``grouped_prefill_on()`` (default on). Flash-Next
    (``qwen4_exp``) stays on the stock kernel when unset until a box A/B
    flips its default, and enters the grouped kernel only when set to 1."""
    import os

    import vllm.envs as envs

    on = bool(envs.MERLIN_QWEN4_QSA_SPARSE_PREFILL)
    return on and os.environ.get("MERLIN_QWEN4_QSA_SPARSE_PREFILL") == "1"


@lru_cache(maxsize=1)
def grouped_logical_order_on() -> bool:
    """MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER, read once and frozen."""
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER)


def logical_key_fits(
    num_requests: int,
    page_table_width: int,
    page_size: int,
    compress_ratio: int,
    rows_per_group: int = GROUP_ROWS,
) -> bool:
    """Whether ``(request * LB_SPAN + logical_block) * ROWS + row`` stays below
    INT32_MAX for every request of the block table (CPU only)."""
    lb_span = page_table_width * (page_size // compress_ratio)
    return num_requests * lb_span * rows_per_group < _INT32_MAX


def block_topk_of(selection_width: int, compress_ratio: int) -> int | None:
    """Blocks per row behind an expand-kernel buffer of ``selection_width``
    columns (``BT * CR + CR - 1``), or None if the width is not that shape."""
    if compress_ratio < 2 or selection_width + 1 < 2 * compress_ratio:
        return None
    if (selection_width + 1) % compress_ratio:
        return None
    return (selection_width + 1) // compress_ratio - 1


def grouped_supported(
    *,
    num_rows: int,
    use_prefill_config: bool,
    compress_ratio: int | None,
    selection_width: int,
    page_size: int,
    num_cache_blocks: int,
    group_size: int,
    head_dim: int,
    rows_per_group: int | None = None,
    min_rows: int = MIN_GROUPED_ROWS,
) -> bool:
    """CPU-only dispatch predicate (no device reads)."""
    if rows_per_group is None:
        rows_per_group = grouped_rows_for(group_size)
    if not use_prefill_config or compress_ratio is None or num_rows < min_rows:
        return False
    if compress_ratio & (compress_ratio - 1) or page_size % compress_ratio:
        return False
    if block_topk_of(selection_width, compress_ratio) is None:
        return False
    if rows_per_group * compress_ratio < 16 or rows_per_group > 32:
        return False
    if group_size < 1 or group_size > 16 or head_dim < 16 or head_dim & (head_dim - 1):
        return False
    # tl.dot needs M = BLOCK_M = rows_per_group * next_pow2(group_size) >= 16 (group_size 1 is 8 at GROUP_ROWS).
    if rows_per_group * (1 << (group_size - 1).bit_length()) < 16:
        return False
    # physical_block * ROWS + row must fit int32.
    blocks = num_cache_blocks * (page_size // compress_ratio)
    return blocks * rows_per_group < _INT32_MAX


def default_num_splits(num_programs: int) -> int:
    """Split-K factor: a 1K-row chunk on one KV head is 128 programs, under
    two waves on 82 SMs at one 8-warp CTA per SM; four splits give 512."""
    if num_programs >= 512:
        return 1
    if num_programs >= 256:
        return 2
    return 4


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_group_keys_kernel(
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    keys_ptr,
    stride_indices_row,
    stride_table_req,
    stride_keys_group,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_BT: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    LOGICAL_ORDER: tl.constexpr = False,
) -> None:
    group = tl.program_id(0)
    row_in_group = tl.program_id(1)
    row = group * ROWS + row_in_group
    ranks = tl.arange(0, BLOCK_BT)
    row_ok = row < num_rows
    safe_row = tl.minimum(row, num_rows - 1)
    request = tl.load(token_to_req_ptr + safe_row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    count = tl.load(indices_ptr + safe_row * stride_indices_row + TOPK)
    complete = tl.minimum(count, TOPK) // COMPRESS_RATIO
    in_row = (ranks < BLOCK_TOPK) & (ranks < complete) & row_ok
    # Column k * CR holds block_k * CR (the expand kernel's layout); the
    # CR tokens of a block share one page because PAGE_SIZE % CR == 0.
    token = tl.load(
        indices_ptr + safe_row * stride_indices_row + ranks * COMPRESS_RATIO,
        mask=in_row,
        other=-1,
    )
    safe_token = tl.maximum(token, 0)
    logical_page = safe_token // PAGE_SIZE
    valid = (
        in_row
        & (request >= 0)
        & (request < num_requests)
        & (token >= 0)
        & (logical_page < PAGE_TABLE_WIDTH)
    )
    physical_page = tl.load(
        block_table_ptr
        + safe_request * stride_table_req
        + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
        mask=valid,
        other=-1,
    )
    valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
    BLOCKS_PER_PAGE: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO
    physical_block = (
        tl.maximum(physical_page, 0) * BLOCKS_PER_PAGE
        + (safe_token % PAGE_SIZE) // COMPRESS_RATIO
    )
    if LOGICAL_ORDER:
        # Order by (request,
        # logical block): independent of where the allocator put the pages.
        # The physical checks above still decide validity.
        LB_SPAN: tl.constexpr = PAGE_TABLE_WIDTH * BLOCKS_PER_PAGE
        logical_block = safe_token // COMPRESS_RATIO
        unit = safe_request * LB_SPAN + logical_block
    else:
        unit = physical_block
    key = tl.where(valid, unit * ROWS + row_in_group, 2147483647)
    tl.store(
        keys_ptr + group * stride_keys_group + row_in_group * BLOCK_TOPK + ranks,
        key,
        mask=ranks < BLOCK_TOPK,
    )


@triton.jit
def _qsa_group_union_kernel(
    sorted_keys_ptr,
    union_block_ptr,
    union_mask_ptr,
    union_count_ptr,
    stride_keys_group,
    stride_union_group,
    NUM_KEYS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
    ROWS: tl.constexpr,
    # Keys hold (request,
    # logical block) units; resolve each union entry's physical block here.
    block_table_ptr=None,
    stride_table_req=0,
    LOGICAL_ORDER: tl.constexpr = False,
    LB_SPAN: tl.constexpr = 1,
    BLOCKS_PER_PAGE: tl.constexpr = 1,
) -> None:
    group = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_KEYS)
    base = sorted_keys_ptr + group * stride_keys_group
    keys = tl.load(base + offsets, mask=offsets < NUM_KEYS, other=2147483647)
    valid = keys != 2147483647
    block = keys // ROWS
    previous = tl.load(base + offsets - 1, mask=offsets > 0, other=-1)
    previous_block = tl.where(previous >= 0, previous // ROWS, -1)
    head = valid & ((offsets == 0) | (block != previous_block))
    # Keys sort as (block, row): a block's rows are the next <= ROWS keys, each
    # (block, row) at most once, so OR-ing their row bits is exact.
    mask = tl.where(valid, 1 << (keys % ROWS), 0)
    for step in tl.static_range(1, ROWS):
        ahead = tl.load(
            base + offsets + step,
            mask=offsets + step < NUM_KEYS,
            other=2147483647,
        )
        same = (ahead != 2147483647) & ((ahead // ROWS) == block)
        mask |= tl.where(same, 1 << (ahead % ROWS), 0)
    head_i = head.to(tl.int32)
    slot = tl.cumsum(head_i, axis=0) - 1
    out = group * stride_union_group + tl.maximum(slot, 0)
    if LOGICAL_ORDER:
        # The keys kernel already checked this page is in the table and the
        # cache, so the lookup is the one it validated.
        unit = tl.maximum(block, 0)
        request = unit // LB_SPAN
        logical_block = unit % LB_SPAN
        physical_page = tl.load(
            block_table_ptr
            + request.to(tl.int64) * stride_table_req
            + logical_block // BLOCKS_PER_PAGE,
            mask=head,
            other=0,
        )
        block = physical_page * BLOCKS_PER_PAGE + logical_block % BLOCKS_PER_PAGE
    tl.store(union_block_ptr + out, block, mask=head)
    tl.store(union_mask_ptr + out, mask, mask=head)
    tl.store(union_count_ptr + group, tl.sum(head_i, axis=0))


@triton.jit
def _qsa_grouped_tile(
    query,
    k_cache_ptr,
    v_cache_ptr,
    k_base,
    v_base,
    column_valid,
    valid,
    max_value,
    normalizer,
    accumulator,
    k_scale_value,
    HEAD_DIM: tl.constexpr,
    KV_DTYPE: tl.constexpr,
):
    """One online-softmax step; the arithmetic is the stock kernel's tile body."""
    dim_offsets = tl.arange(0, HEAD_DIM)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    k_ptrs = k_cache_ptr + k_base[None, :] + dim_offsets[:, None]
    v_ptrs = v_cache_ptr + v_base[:, None] + dim_offsets[None, :]
    if KV_DTYPE == 0:
        keys = tl.load(k_ptrs, mask=column_valid[None, :], other=0.0)
        values = tl.load(v_ptrs, mask=column_valid[:, None], other=0.0)
    elif KV_DTYPE == 1:
        keys = _decode_e4m3_to_bf16(
            tl.load(k_ptrs, mask=column_valid[None, :], other=0)
        )
    else:
        keys = tl.load(k_ptrs, mask=column_valid[None, :], other=0.0).to(tl.bfloat16)
    scores = tl.dot(query, keys)
    if KV_DTYPE == 0:
        scores *= softmax_scale_log2
    else:
        scores *= softmax_scale_log2 * k_scale_value
    scores = tl.where(valid, scores, -1.0e20)
    next_max = tl.maximum(max_value, tl.max(scores, axis=1))
    alpha = tl.math.exp2(max_value - next_max)
    probabilities = tl.where(valid, tl.math.exp2(scores - next_max[:, None]), 0.0)
    if KV_DTYPE == 1:
        values = _decode_e4m3_to_bf16(
            tl.load(v_ptrs, mask=column_valid[:, None], other=0)
        )
    elif KV_DTYPE == 2:
        values = tl.load(v_ptrs, mask=column_valid[:, None], other=0.0).to(
            tl.bfloat16
        )
    elif KV_DTYPE == 3:
        values = tl.load(v_ptrs, mask=column_valid[:, None], other=0.0).to(
            tl.float16
        )
    accumulator = tl.dot(
        probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None]
    )
    normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
    return next_max, normalizer, accumulator


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _qsa_sparse_grouped_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    block_table_ptr,
    token_to_req_ptr,
    union_block_ptr,
    union_mask_ptr,
    union_count_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_table_req,
    stride_union_group,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    KV_DTYPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_U: tl.constexpr,
) -> None:
    group = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    BLOCK_M: tl.constexpr = ROWS * BLOCK_H
    BLOCK_N: tl.constexpr = BLOCK_U * COMPRESS_RATIO
    TAIL_N: tl.constexpr = ROWS * COMPRESS_RATIO
    BLOCKS_PER_PAGE: tl.constexpr = PAGE_SIZE // COMPRESS_RATIO

    m = tl.arange(0, BLOCK_M)
    m_row = m // BLOCK_H
    m_head = m % BLOCK_H
    rows = group * ROWS + m_row
    first_head = kv_head * GROUP_SIZE
    query_mask = (rows < num_rows) & (m_head < GROUP_SIZE)
    dim_offsets = tl.arange(0, HEAD_DIM)
    query = tl.load(
        q_ptr
        + rows[:, None].to(tl.int64) * stride_q_row
        + (first_head + m_head[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=query_mask[:, None],
        other=0.0,
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    k_scale_value = 1.0
    if KV_DTYPE != 0:
        k_scale_value = tl.load(k_scale_ptr)

    columns = tl.arange(0, BLOCK_N)
    column_block = columns // COMPRESS_RATIO
    column_offset = columns % COMPRESS_RATIO
    union_count = tl.load(union_count_ptr + group)
    num_tiles = tl.cdiv(union_count, BLOCK_U)
    for tile in range(split_id, num_tiles, NUM_SPLITS):
        slot = tile * BLOCK_U + column_block
        in_union = slot < union_count
        union_block = tl.load(
            union_block_ptr + group * stride_union_group + slot,
            mask=in_union,
            other=0,
        )
        row_bits = tl.load(
            union_mask_ptr + group * stride_union_group + slot,
            mask=in_union,
            other=0,
        )
        page = (union_block // BLOCKS_PER_PAGE).to(tl.int64)
        page_offset = (union_block % BLOCKS_PER_PAGE) * COMPRESS_RATIO + column_offset
        k_base = page * stride_k_block + page_offset * stride_k_token + kv_head * stride_k_head
        v_base = page * stride_v_block + page_offset * stride_v_token + kv_head * stride_v_head
        valid = in_union[None, :] & (((row_bits[None, :] >> m_row[:, None]) & 1) != 0)
        max_value, normalizer, accumulator = _qsa_grouped_tile(
            query,
            k_cache_ptr,
            v_cache_ptr,
            k_base,
            v_base,
            in_union,
            valid,
            max_value,
            normalizer,
            accumulator,
            k_scale_value,
            HEAD_DIM,
            KV_DTYPE,
        )

    # Causal tail: count % CR tokens per row after its complete blocks (the
    # open compressed group, never one of that row's selected blocks).
    if split_id == 0:
        tail_columns = tl.arange(0, TAIL_N)
        tail_row_in_group = tail_columns // COMPRESS_RATIO
        tail_offset = tail_columns % COMPRESS_RATIO
        tail_row = group * ROWS + tail_row_in_group
        tail_row_ok = tail_row < num_rows
        safe_tail_row = tl.minimum(tail_row, num_rows - 1)
        count = tl.load(
            indices_ptr + safe_tail_row * stride_indices_row + TOPK,
            mask=tail_row_ok,
            other=0,
        )
        count = tl.minimum(count, TOPK)
        tail_column = (count // COMPRESS_RATIO) * COMPRESS_RATIO + tail_offset
        tail_ok = tail_row_ok & (tail_offset < count % COMPRESS_RATIO) & (tail_column < TOPK)
        token = tl.load(
            indices_ptr + safe_tail_row * stride_indices_row + tail_column,
            mask=tail_ok,
            other=-1,
        )
        request = tl.load(token_to_req_ptr + safe_tail_row, mask=tail_row_ok, other=-1)
        safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
        safe_token = tl.maximum(token, 0)
        logical_page = safe_token // PAGE_SIZE
        tail_ok &= (
            (request >= 0)
            & (request < num_requests)
            & (token >= 0)
            & (logical_page < PAGE_TABLE_WIDTH)
        )
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(logical_page, PAGE_TABLE_WIDTH - 1),
            mask=tail_ok,
            other=-1,
        )
        tail_ok &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        token_offset = safe_token % PAGE_SIZE
        k_base = safe_page * stride_k_block + token_offset * stride_k_token + kv_head * stride_k_head
        v_base = safe_page * stride_v_block + token_offset * stride_v_token + kv_head * stride_v_head
        valid = tail_ok[None, :] & (m_row[:, None] == tail_row_in_group[None, :])
        max_value, normalizer, accumulator = _qsa_grouped_tile(
            query,
            k_cache_ptr,
            v_cache_ptr,
            k_base,
            v_base,
            tail_ok,
            valid,
            max_value,
            normalizer,
            accumulator,
            k_scale_value,
            HEAD_DIM,
            KV_DTYPE,
        )

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    if KV_DTYPE != 0:
        normalized_output *= tl.load(v_scale_ptr)
    heads = first_head + m_head
    if NUM_SPLITS == 1:
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + rows[:, None].to(tl.int64) * stride_output_gate_row
            + heads[:, None] * stride_output_gate_head
            + dim_offsets[None, :],
            mask=query_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + rows[:, None].to(tl.int64) * stride_output_row
            + heads[:, None] * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=query_mask[:, None],
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_rows + rows
        tl.store(
            partial_output_ptr
            + (partial_row[:, None] * NUM_QUERY_HEADS + heads[:, None]) * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=query_mask[:, None],
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + heads,
            partial_lse,
            mask=query_mask,
        )


def qsa_sparse_grouped_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    k_scale_ptr: torch.Tensor,
    v_scale_ptr: torch.Tensor,
    kv_dtype: int,
    compress_ratio: int,
    *,
    rows_per_group: int | None = None,
    block_u: int = DEFAULT_BLOCK_U,
    num_splits: int | None = None,
    num_warps: int = DEFAULT_NUM_WARPS,
    num_stages: int = DEFAULT_NUM_STAGES,
    logical_order_override: bool | None = None,
) -> torch.Tensor:
    """Grouped-row launch. Inputs are the stock dispatch's, already
    dtype-normalized (``kv_dtype``, byte views, scale pointers).
    ``logical_order_override`` (tests) replaces the frozen switch."""
    num_rows = q.shape[0]
    num_kv_heads = k_cache.shape[2]
    group_size = q.shape[1] // num_kv_heads
    head_dim = q.shape[2]
    if rows_per_group is None:
        rows_per_group = grouped_rows_for(group_size)
    selection_width = logical_indices.shape[1] - 1
    block_topk = block_topk_of(selection_width, compress_ratio)
    assert block_topk is not None
    num_groups = triton.cdiv(num_rows, rows_per_group)
    num_keys = rows_per_group * block_topk
    device = q.device
    page_size = k_cache.shape[1]
    blocks_per_page = page_size // compress_ratio
    logical_order = (
        logical_order_override
        if logical_order_override is not None
        else grouped_logical_order_on()
    )
    if logical_order and not logical_key_fits(
        block_table.shape[0], block_table.shape[1], page_size, compress_ratio,
        rows_per_group,
    ):
        logger.warning_once(
            "MERLIN_QWEN4_QSA_GROUPED_LOGICAL_ORDER: %d requests x %d table "
            "pages overflow the int32 group key; this launch uses physical order.",
            block_table.shape[0],
            block_table.shape[1],
        )
        logical_order = False
    logger.info_once(
        "MERLIN_QWEN4_QSA_SPARSE_PREFILL: grouped-row QSA sparse prefill active "
        "(%d rows per group, compress ratio %d, union order %s).",
        rows_per_group,
        compress_ratio,
        "logical" if logical_order else "physical",
    )

    keys = torch.empty((num_groups, num_keys), dtype=torch.int32, device=device)
    _qsa_group_keys_kernel[(num_groups, rows_per_group)](
        logical_indices,
        block_table,
        token_to_req,
        keys,
        logical_indices.stride(0),
        block_table.stride(0),
        keys.stride(0),
        num_rows,
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        BLOCK_BT=triton.next_power_of_2(block_topk),
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        ROWS=rows_per_group,
        LOGICAL_ORDER=logical_order,
        num_warps=4,
    )
    sorted_keys = torch.sort(keys, dim=1).values
    union_block = torch.empty_like(keys)
    union_mask = torch.empty_like(keys)
    union_count = torch.empty((num_groups,), dtype=torch.int32, device=device)
    _qsa_group_union_kernel[(num_groups,)](
        sorted_keys,
        union_block,
        union_mask,
        union_count,
        sorted_keys.stride(0),
        union_block.stride(0),
        NUM_KEYS=num_keys,
        BLOCK_KEYS=triton.next_power_of_2(num_keys),
        ROWS=rows_per_group,
        block_table_ptr=block_table,
        stride_table_req=block_table.stride(0),
        LOGICAL_ORDER=logical_order,
        LB_SPAN=block_table.shape[1] * blocks_per_page,
        BLOCKS_PER_PAGE=blocks_per_page,
        num_warps=8,
    )

    if num_splits is None:
        num_splits = default_num_splits(num_groups * num_kv_heads)
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, q.shape[1]), dtype=torch.float32, device=device
        )
    # MERLIN_QWEN4_QSA_INT16_UNPACK (off: the kernel itself)
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int16

    attention_kernel = qsa_int16.grouped(
        _qsa_sparse_grouped_kernel,
        kv_dtype,
        q.stride()[:2],
        k_cache,
        v_cache,
        num_rows=num_rows,
        use_prefill_config=True,
    )
    attention_kernel[(num_groups, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        k_scale_ptr,
        v_scale_ptr,
        logical_indices,
        block_table,
        token_to_req,
        union_block,
        union_mask,
        union_count,
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        logical_indices.stride(0),
        block_table.stride(0),
        union_block.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        KV_DTYPE=kv_dtype,
        BLOCK_H=triton.next_power_of_2(group_size),
        ROWS=rows_per_group,
        COMPRESS_RATIO=compress_ratio,
        BLOCK_U=block_u,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if num_splits == 1:
        return out
    _qsa_merge_splitk_kernel[(num_rows, q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out


def grouped_split_profiles(
    num_kv_heads: int, max_num_rows: int, rows_per_group: int = GROUP_ROWS
) -> tuple[int, ...]:
    """Every split count dispatch can pick for MIN_GROUPED_ROWS..max_num_rows."""
    if max_num_rows < MIN_GROUPED_ROWS:
        return ()
    return tuple(
        sorted(
            {
                default_num_splits(triton.cdiv(rows, rows_per_group) * num_kv_heads)
                for rows in range(MIN_GROUPED_ROWS, max_num_rows + 1, rows_per_group)
            }
            | {
                default_num_splits(
                    triton.cdiv(max_num_rows, rows_per_group) * num_kv_heads
                )
            }
        )
    )


def warmup_grouped(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
    compress_ratio: int,
    kv_dtype: int,
    max_num_rows: int,
) -> tuple[int, ...]:
    """Compile (by launching on one empty group: every selection is -1, so
    nothing is read from the cache) each split specialization serving can
    reach. ``key_cache``/``value_cache`` are the serving dtype views."""
    num_kv_heads = key_cache.shape[2]
    head_dim = key_cache.shape[3]
    if not grouped_supported(
        num_rows=max(max_num_rows, MIN_GROUPED_ROWS),
        use_prefill_config=True,
        compress_ratio=compress_ratio,
        selection_width=selection_width,
        page_size=key_cache.shape[1],
        num_cache_blocks=key_cache.shape[0],
        group_size=num_query_heads // num_kv_heads,
        head_dim=head_dim,
    ):
        logger.info(
            "MERLIN_QWEN4_QSA_SPARSE_PREFILL: %d query heads over %d KV heads, "
            "head dim %d is not a grouped shape; prefill keeps the per-row kernel.",
            num_query_heads,
            num_kv_heads,
            head_dim,
        )
        return ()
    rows = grouped_rows_for(num_query_heads // num_kv_heads)
    splits = grouped_split_profiles(num_kv_heads, max_num_rows, rows)
    device = key_cache.device
    q = torch.zeros(
        (rows, num_query_heads, head_dim), dtype=torch.bfloat16, device=device
    )
    gate = torch.zeros_like(q)
    out = torch.empty_like(q)
    indices = torch.full(
        (rows, selection_width + 1), -1, dtype=torch.int32, device=device
    )
    indices[:, -1] = 0
    # Serving passes the row-to-request map as a slice at the chunk's first
    # row, so its pointer is 16-byte aligned only for starts that are
    # multiples of 4; Triton keys both group kernels on that alignment.
    token_maps = (
        torch.zeros((rows,), dtype=torch.int32, device=device),
        torch.zeros((rows + 1,), dtype=torch.int32, device=device)[1:],
    )
    scale = torch.ones((), dtype=torch.float32, device=device)
    scale_ptr = q if kv_dtype == 0 else scale
    for token_to_req in token_maps:
        for num_splits in splits:
            qsa_sparse_grouped_attention(
                q,
                key_cache,
                value_cache,
                indices,
                block_table,
                token_to_req,
                out,
                gate,
                scale_ptr,
                scale_ptr,
                kv_dtype,
                compress_ratio,
                num_splits=num_splits,
            )
    logger.info(
        "Warmed up Qwen4 grouped-row QSA sparse prefill (%d rows per group, splits %s).",
        rows,
        splits,
    )
    return splits
