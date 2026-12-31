# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""QSA attention on RTX 30 cards with the FP8 (E4M3) K/V read as 16-bit pairs
(``MERLIN_QWEN4_QSA_INT16_UNPACK``, strict 0/1, default off).

sm_86 has no FP8 type, so the stock kernels read the cache byte by byte. Here a
pair of neighbouring columns is one 16-bit load; the even and the odd columns go
through two products of half the width and are joined once, after the loop.

Two kernels, each the text of its stock kernel with the tile body replaced:
``_paged_int16_kernel`` (``qsa.py``: decode, verify, short prompts) and
``_grouped_int16_kernel`` (``qsa_grouped.py``: long prompts). They are separate
functions so that the stock kernels keep their source, and with it their
compiled binaries, while the switch is off. ``paged`` and ``grouped`` stand in
for the stock kernel at its launch and take the same arguments.

Numbers: the decoded values are the stock ones (all 256 codes, NaN included)
times 2^-8, an exact factor that returns in the two scalar scales. The value
product adds up the same terms in the same loop as the stock kernel. The score is
the sum of two half-length FP32 sums, another order than the stock one, with
fewer additions in a row: its rounding error bound is no larger.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.qwen4_exp.nvidia.ops.qsa import _decode_e4m3_to_bf16_unscaled
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit
def _split_query(pairs):
    """BF16 query rows read as int32 pairs -> their even and their odd columns."""
    even = (pairs & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    odd = ((pairs >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    return even, odd


@triton.jit
def _decode_pair(pairs, ODD: tl.constexpr, USE_ASM: tl.constexpr):
    """One byte of each pair as BF16 x 2^-8. ``prmt`` takes two pairs at once;
    without it (the interpreter) the same byte comes from a shift or a mask."""
    u16 = pairs.to(tl.uint16, bitcast=True)
    if USE_ASM:
        if ODD:
            code = tl.inline_asm_elementwise(
                asm="prmt.b32 $0, $1, 0, 0x4341;",
                constraints="=r,r",
                args=[u16],
                dtype=tl.uint16,
                is_pure=True,
                pack=2,
            )
        else:
            code = tl.inline_asm_elementwise(
                asm="prmt.b32 $0, $1, 0, 0x4240;",
                constraints="=r,r",
                args=[u16],
                dtype=tl.uint16,
                is_pure=True,
                pack=2,
            )
    else:
        if ODD:
            code = u16 >> 8
        else:
            code = u16 & 0xFF
    return _decode_e4m3_to_bf16_unscaled(code)


@triton.jit
def _int16_tile(
    q_even,
    q_odd,
    k_cache_ptr,
    v_cache_ptr,
    k_base,
    v_base,
    column_valid,
    valid,
    max_value,
    normalizer,
    acc_even,
    acc_odd,
    score_scale,
    HALF: tl.constexpr,
    USE_ASM: tl.constexpr,
):
    """One online-softmax step; the arithmetic is the stock kernels' tile body."""
    pair_offsets = tl.arange(0, HALF)
    key_pairs = tl.load(
        k_cache_ptr + k_base[None, :] + pair_offsets[:, None],
        mask=column_valid[None, :],
        other=0,
    )
    scores = tl.dot(q_even, _decode_pair(key_pairs, False, USE_ASM))
    scores += tl.dot(q_odd, _decode_pair(key_pairs, True, USE_ASM))
    scores *= score_scale
    scores = tl.where(valid, scores, -1.0e20)
    next_max = tl.maximum(max_value, tl.max(scores, axis=1))
    alpha = tl.math.exp2(max_value - next_max)
    probabilities = tl.where(valid, tl.math.exp2(scores - next_max[:, None]), 0.0)
    value_pairs = tl.load(
        v_cache_ptr + v_base[:, None] + pair_offsets[None, :],
        mask=column_valid[:, None],
        other=0,
    )
    weights = probabilities.to(tl.bfloat16)
    acc_even = tl.dot(weights, _decode_pair(value_pairs, False, USE_ASM), acc=acc_even * alpha[:, None])
    acc_odd = tl.dot(weights, _decode_pair(value_pairs, True, USE_ASM), acc=acc_odd * alpha[:, None])
    normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
    return next_max, normalizer, acc_even, acc_odd


@triton.jit(do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"])
def _paged_int16_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    indices_ptr,
    valid_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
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
    stride_valid_counts,
    stride_table_req,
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
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    USE_ASM: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    HALF: tl.constexpr = HEAD_DIM // 2
    q_even, q_odd = _split_query(
        tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + tl.arange(0, HALF)[None, :],
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0,
        )
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    # The decoder leaves out the format's factor 2^8; it goes in here and below.
    score_scale = softmax_scale_log2 * tl.load(k_scale_ptr) * 256.0
    output_scale = tl.load(v_scale_ptr) * 256.0

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = tl.load(
            indices_ptr + row * stride_indices_row + columns,
            mask=columns < TOPK,
            other=-1,
        )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            # HiSparse encodes rows using the backing block stride, including padding.
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_base = safe_page * stride_k_block + page_offset * stride_k_token + kv_head * stride_k_head
        v_base = safe_page * stride_v_block + page_offset * stride_v_token + kv_head * stride_v_head
        max_value, normalizer, acc_even, acc_odd = _int16_tile(
            q_even,
            q_odd,
            k_cache_ptr,
            v_cache_ptr,
            k_base,
            v_base,
            valid,
            valid[None, :],
            max_value,
            normalizer,
            acc_even,
            acc_odd,
            score_scale,
            HALF,
            USE_ASM,
        )

    accumulator = tl.reshape(tl.join(acc_even, acc_odd), (BLOCK_M, HEAD_DIM))
    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    normalized_output *= output_scale
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )


@triton.jit(do_not_specialize=["num_rows", "num_requests"])
def _grouped_int16_kernel(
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
    BLOCK_H: tl.constexpr,
    ROWS: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_U: tl.constexpr,
    USE_ASM: tl.constexpr,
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
    HALF: tl.constexpr = HEAD_DIM // 2
    q_even, q_odd = _split_query(
        tl.load(
            q_ptr
            + rows[:, None].to(tl.int64) * stride_q_row
            + (first_head + m_head[:, None]) * stride_q_head
            + tl.arange(0, HALF)[None, :],
            mask=query_mask[:, None],
            other=0,
        )
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634
    # The decoder leaves out the format's factor 2^8; it goes in here and below.
    score_scale = softmax_scale_log2 * tl.load(k_scale_ptr) * 256.0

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
        max_value, normalizer, acc_even, acc_odd = _int16_tile(
            q_even,
            q_odd,
            k_cache_ptr,
            v_cache_ptr,
            k_base,
            v_base,
            in_union,
            valid,
            max_value,
            normalizer,
            acc_even,
            acc_odd,
            score_scale,
            HALF,
            USE_ASM,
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
        max_value, normalizer, acc_even, acc_odd = _int16_tile(
            q_even,
            q_odd,
            k_cache_ptr,
            v_cache_ptr,
            k_base,
            v_base,
            tail_ok,
            valid,
            max_value,
            normalizer,
            acc_even,
            acc_odd,
            score_scale,
            HALF,
            USE_ASM,
        )

    accumulator = tl.reshape(tl.join(acc_even, acc_odd), (BLOCK_M, HEAD_DIM))
    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    normalized_output *= tl.load(v_scale_ptr) * 256.0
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


#: Launch arguments between (Q, K, V) and the eight Q/K/V strides, per kernel.
PAGED_FIRST_STRIDE = 10
GROUPED_FIRST_STRIDE = 12
_NUM_STRIDES = 8

_paged_warmed = False
_stock_paged_warmed = False
_fn_active_logged = False


def begin_warmup() -> None:
    """Reset per-warmup kernel flags before ``warmup_qsa_sparse_paged_attention``."""
    global _paged_warmed, _stock_paged_warmed
    _paged_warmed = False
    _stock_paged_warmed = False


def note_stock_paged_warmed() -> None:
    """Record that the stock split-K paged kernel was warmed."""
    global _stock_paged_warmed
    _stock_paged_warmed = True


def _log_fn_pair_active(
    model_tag: str, num_rows: int, q_heads: int, kv_heads: int
) -> None:
    """Log the once-per-process active line on the first real Flash-Next pair
    kernel launch (never during ``fn_qsa_int16_unpack_on`` or ``warmup``)."""
    global _fn_active_logged
    if _fn_active_logged or torch.compiler.is_compiling():
        return
    _fn_active_logged = True
    from vllm.merlin.stand_down import _speaks_for_the_engine

    if not _speaks_for_the_engine():
        return
    logger.info(
        "MERLIN_FN_QSA_INT16_UNPACK active: model=%s rows=%d q_heads=%d kv_heads=%d",
        model_tag,
        num_rows,
        q_heads,
        kv_heads,
    )


def pairs_fit(q_stride: tuple[int, ...], k_cache: torch.Tensor, v_cache: torch.Tensor) -> bool:
    """True when half a head is at least the 16 columns ``tl.dot`` needs
    (``head_dim % 32 == 0``), last-dim K/V strides are 1, leading Q/K/V strides
    are even, and tensor K/V base pointers are 2-byte aligned."""
    strides = (*q_stride, *k_cache.stride()[:3], *v_cache.stride()[:3])
    if (
        isinstance(k_cache, torch.Tensor)
        and isinstance(v_cache, torch.Tensor)
        and ((k_cache.data_ptr() & 1) or (v_cache.data_ptr() & 1))
    ):
        return False
    return (
        k_cache.shape[3] % 32 == 0
        and k_cache.stride(3) == v_cache.stride(3) == 1
        and all(s % 2 == 0 for s in strides)
    )


def _pairs(t: Any, dtype: torch.dtype) -> Any:
    """A tensor (or a warm-up stand-in for one) with its last axis in pairs."""
    if isinstance(t, torch.Tensor):
        return t.view(dtype)
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

    *outer, dim = t.shape
    strides = None if t.strides is None else (*(s // 2 for s in t.strides[:-1]), t.strides[-1])
    return TritonWarmupTensor(dtype, aligned=t.aligned, shape=(*outer, dim // 2), strides=strides)


class _PairLaunch:
    """Takes a stock kernel's launch and starts the pair kernel instead."""

    def __init__(
        self,
        kernel: Any,
        first_stride: int,
        use_asm: bool,
        *,
        switch_name: str = "",
        model_tag: str = "",
        num_rows: int = 0,
    ) -> None:
        self.kernel = kernel
        self.first_stride = first_stride
        self.use_asm = use_asm
        self.switch_name = switch_name
        self.model_tag = model_tag
        self.num_rows = num_rows

    def _convert(self, q: Any, k: Any, v: Any, rest: tuple[Any, ...], kwargs: dict[str, Any]):
        a, b = self.first_stride, self.first_stride + _NUM_STRIDES
        rest = (*rest[:a], *(s // 2 for s in rest[a:b]), *rest[b:])
        assert kwargs.pop("KV_DTYPE") == 1 and not kwargs.pop("launch_pdl", False)
        kwargs.pop("E4M3_FOLD", None)  # always folded here
        args = (_pairs(q, torch.int32), _pairs(k, torch.int16), _pairs(v, torch.int16), *rest)
        return args, {**kwargs, "USE_ASM": self.use_asm}

    def __getitem__(self, grid: tuple[int, ...]) -> Any:
        def launch(q: Any, k: Any, v: Any, *rest: Any, **kwargs: Any) -> Any:
            if (
                self.switch_name == "MERLIN_FN_QSA_INT16_UNPACK"
                and not _fn_active_logged
            ):
                q_heads = (
                    int(q.shape[1])
                    if isinstance(q, torch.Tensor) and q.ndim >= 2
                    else int(kwargs.get("NUM_QUERY_HEADS", 0))
                )
                kv_heads = (
                    int(grid[1])
                    if len(grid) > 1
                    else (
                        int(k.shape[2])
                        if isinstance(k, torch.Tensor) and k.ndim >= 3
                        else 0
                    )
                )
                num_rows = self.num_rows or (int(grid[0]) if len(grid) > 0 else 0)
                _log_fn_pair_active(
                    self.model_tag or "qwen4_exp", num_rows, q_heads, kv_heads
                )
            args, kwargs = self._convert(q, k, v, rest, kwargs)
            return self.kernel[grid](*args, **kwargs)

        return launch

    def warmup(self, q: Any, k: Any, v: Any, *rest: Any, **kwargs: Any) -> Any:
        global _paged_warmed
        _paged_warmed = True
        args, kwargs = self._convert(q, k, v, rest, kwargs)
        return self.kernel.warmup(*args, **kwargs)


def _choose(
    stock: Any, kernel: Any, first_stride: int, kv_dtype: int,
    q_stride: tuple[int, ...], k_cache: torch.Tensor, v_cache: torch.Tensor,
    *,
    use_prefill_config: bool = False,
    num_rows: int = 0,
    allow_flashnext: bool = False,
    use_pdl: bool = False,
) -> Any:
    if kv_dtype != 1 or use_pdl:
        return stock
    from vllm.merlin.qwen4_sm86_kernels import (
        QWEN4_QSA_INT16_MAX_ROWS,
        QWEN4_QSA_INT16_MIN_ROWS,
        fn_qsa_int16_unpack_on,
        qsa_int16_unpack_on,
    )

    if qsa_int16_unpack_on():
        if use_prefill_config:
            return stock
        if num_rows > 0 and not (
            QWEN4_QSA_INT16_MIN_ROWS <= num_rows <= QWEN4_QSA_INT16_MAX_ROWS
        ):
            return stock
        switch_name = "MERLIN_QWEN4_QSA_INT16_UNPACK"
    elif allow_flashnext and fn_qsa_int16_unpack_on(num_rows, use_prefill_config):
        switch_name = "MERLIN_FN_QSA_INT16_UNPACK"
    else:
        return stock
    if not pairs_fit(q_stride, k_cache, v_cache):
        logger.warning_once(
            "%s=1 is not used for this cache layout: "
            "K strides %s, V strides %s.",
            switch_name, tuple(k_cache.stride()), tuple(v_cache.stride()),
        )
        return stock
    model_tag = ""
    if switch_name == "MERLIN_FN_QSA_INT16_UNPACK":
        from vllm.merlin import qwen4_decode_step as _step

        model_tag = _step._QWEN4_MODEL_TYPE or "qwen4_exp"
    use_asm = k_cache.is_cuda and not triton.knobs.runtime.interpret
    return _PairLaunch(
        kernel,
        first_stride,
        use_asm,
        switch_name=switch_name,
        model_tag=model_tag,
        num_rows=num_rows,
    )


def paged(
    stock: Any, kv_dtype: int, q_stride: tuple[int, ...],
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    *,
    use_prefill_config: bool = False,
    num_rows: int = 0,
    allow_flashnext: bool = False,
    use_pdl: bool = False,
) -> Any:
    """``stock``, or its pair version where the switch is on and the cache is FP8 bytes."""
    return _choose(
        stock, _paged_int16_kernel, PAGED_FIRST_STRIDE, kv_dtype,
        q_stride, k_cache, v_cache,
        use_prefill_config=use_prefill_config,
        num_rows=num_rows,
        allow_flashnext=allow_flashnext,
        use_pdl=use_pdl,
    )


def paged_pair(
    kv_dtype: int, q_stride: tuple[int, ...], k_cache: torch.Tensor, v_cache: torch.Tensor,
    *,
    use_asm: bool | None = None,
) -> _PairLaunch | None:
    """Direct pair launcher for Flash-Next warmup/benchmarks when layout fits."""
    if kv_dtype != 1 or not pairs_fit(q_stride, k_cache, v_cache):
        return None
    if use_asm is None:
        use_asm = k_cache.is_cuda and not triton.knobs.runtime.interpret
    return _PairLaunch(_paged_int16_kernel, PAGED_FIRST_STRIDE, use_asm)


def grouped(
    stock: Any,
    kv_dtype: int,
    q_stride: tuple[int, ...],
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_rows: int = 0,
    use_prefill_config: bool = False,
) -> Any:
    # Grouped prefill stays official-Qwen4-only; MERLIN_FN_QSA_INT16_UNPACK is decode-only.
    return _choose(
        stock,
        _grouped_int16_kernel,
        GROUPED_FIRST_STRIDE,
        kv_dtype,
        q_stride,
        k_cache,
        v_cache,
        use_prefill_config=use_prefill_config,
        num_rows=num_rows,
    )


def warmed_paged_kernel(stock: Any) -> Any:
    """The paged kernel the warm-up compiled, for the boot-time binary load."""
    return _paged_int16_kernel if _paged_warmed else stock


def warmed_paged_kernels(stock: Any) -> tuple[Any, ...]:
    """Every paged kernel the warm-up compiled, for the boot-time binary load."""
    if _paged_warmed and _stock_paged_warmed:
        return (stock, _paged_int16_kernel)
    if _paged_warmed:
        return (_paged_int16_kernel,)
    return (stock,)
