# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Triton kernels for Qwen4Exp QSA sparse attention and cache updates."""

from __future__ import annotations

from functools import lru_cache

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.models.qwen4_exp.common.qsa_config import (
    QSA_SM86_QWEN4_CAPABILITY,
    QSA_TUNED_CAPABILITIES,
    qsa_sparse_warmup_profiles,
)
from vllm.models.qwen4_exp.common.qsa_config import (
    select_qsa_sparse_config as _select_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.models.qwen4_exp.nvidia.ops.qsa_launch import qsa_partial_num_stages  # noqa: I001


@lru_cache(maxsize=1)
def qsa_e4m3_uses_native_cast() -> bool:
    """True on SM89+: E4M3 K/V take upstream's native float8 cast (vllm#55557).

    SM80/SM86 read E4M3 as bytes (no fp8e4nv).
    ``_decode_e4m3_to_bf16`` is the Merlin reader; E4M3 is admitted only
    on SM80/SM86 or SM89+.
    """
    capability = current_platform.get_device_capability()
    return capability is not None and capability.to_int() >= 89


# Upstream tuning tables apply only on sm_90/sm_120;
# sm_86/89 keep the default table.
@lru_cache(maxsize=1)
def qsa_tuning_capability() -> int | None:
    """The capability whose upstream tuning table QSA dispatch uses.

    sm_90 and sm_120 get upstream's arch tables (vllm#57273); everything else,
    sm_86 and sm_89 included, returns None and keeps the default table.
    """
    capability = current_platform.get_device_capability()
    if capability is None:
        return None
    value = capability.to_int()
    return value if value in QSA_TUNED_CAPABILITIES else None


# MERLIN_QWEN4_SM86_QSA_DECODE
def qsa_dispatch_capability() -> int | None:
    """``qsa_tuning_capability()``, or the Qwen 4 sm_86 decode table's
    pseudo-capability where that switch applies (read at every launch and
    warm-up, so both pick the same table)."""
    capability = qsa_tuning_capability()
    if capability is None:
        from vllm.merlin.qwen4_sm86_kernels import qsa_sm86_decode_table_on

        if qsa_sm86_decode_table_on():
            return QSA_SM86_QWEN4_CAPABILITY
    return capability


# MERLIN_QWEN4_QSA_E4M3_FOLD
def qsa_e4m3_fold() -> bool:
    from vllm.merlin.qwen4_sm86_kernels import qsa_e4m3_fold_on

    return qsa_e4m3_fold_on()


# E4M3 byte decode for sm_8x, which has no fp8e4nv
# on sm_86.
@triton.jit
def _decode_e4m3_to_bf16(b):
    # Shifting the 7 magnitude bits left by 7 lands the E4M3 exponent in the
    # FP16 exponent field and the 3 mantissa bits at the top of the FP16
    # mantissa field, giving the right number under the wrong exponent bias
    # (E4M3 7 vs FP16 15). That is a constant factor of 2^8. E4M3 subnormals
    # land on FP16 subnormals and the same factor renormalizes them, which is
    # only true because sm_86 does not flush FP16 subnormals -- verified on
    # device, not assumed.
    #
    # Bit-exact against torch on all 254 finite codepoints: every E4M3 value
    # fits in BF16's 7 mantissa bits, and x256 is exact in FP16.
    #
    # 0x7F/0xFF are NaN in e4m3fn (there is no infinity). The shift trick would
    # read them as +-480, so they are selected to NaN explicitly, matching the
    # sm_89+ native cast: a NaN K/V must stay visible on every architecture.
    b = b.to(tl.uint16)
    bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    decoded = bits.to(tl.uint16).to(tl.float16, bitcast=True) * 256.0
    decoded = tl.where((b & 0x7F) == 0x7F, float("nan"), decoded)
    return decoded.to(tl.bfloat16)


# MERLIN_QWEN4_QSA_E4M3_FOLD
@triton.jit
def _decode_e4m3_to_bf16_unscaled(b):
    # _decode_e4m3_to_bf16 without its x256: E4M3 value * 2^-8, as BF16. The
    # FP16 bit pattern holds that value exactly (FP16 subnormals included,
    # magnitudes 2^-17 .. 1.75), and BF16 holds it exactly too (3 significant
    # bits, exponent far inside BF16's normal range), so this is the stock
    # decode divided by exactly 2^8, for all 256 codes (NaN stays NaN). The
    # kernel puts the 2^8 back in its scalar score and V epilogue scales.
    # Multiplying by a power of two only moves the exponent, so scores and
    # outputs are bit-identical to the stock decode as long as no FP32
    # intermediate (a q*k or p*v product, a partial sum) drops below the FP32
    # normal range 2^-126 where the stock one did not: that needs |q| < 2^-109
    # against a nonzero key, or an output partial that small.
    b = b.to(tl.uint16)
    bits = ((b & 0x80) << 8) | ((b & 0x7F) << 7)
    decoded = bits.to(tl.uint16).to(tl.float16, bitcast=True)
    decoded = tl.where((b & 0x7F) == 0x7F, float("nan"), decoded)
    return decoded.to(tl.bfloat16)


@triton.jit(do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"])
def _qsa_sparse_paged_gqa_splitk_kernel(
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
    KV_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    # x256 of the E4M3 byte decode in the scalars
    E4M3_FOLD: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    valid_count = tl.load(valid_counts_ptr + row * stride_valid_counts)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    # (quality rule) - Q is always BF16 here; the
    # upstream FP8-Q upcast (#70349) is not taken.

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    softmax_scale_log2: tl.constexpr = (HEAD_DIM**-0.5) * 1.4426950408889634

    if KV_DTYPE != 0:
        k_scale_value = tl.load(k_scale_ptr)
        v_scale_value = tl.load(v_scale_ptr)
    # The decode's 2^8, once per program
    if KV_DTYPE == 1 and E4M3_FOLD:
        score_scale = softmax_scale_log2 * k_scale_value * 256.0
        output_scale = v_scale_value * 256.0
    elif KV_DTYPE != 0:
        score_scale = softmax_scale_log2 * k_scale_value
        output_scale = v_scale_value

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

        if KV_DTYPE == 0:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
        elif KV_DTYPE == 1:
            key_bytes = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0,
            )
            # UNSCALED: k_scale is folded into the score scaling below.
            if E4M3_FOLD:
                keys = _decode_e4m3_to_bf16_unscaled(key_bytes)
            else:
                keys = _decode_e4m3_to_bf16(key_bytes)
        else:
            # KV_DTYPE 2 (E5M2) and 3 (native E4M3, SM89+; vllm#55557): the
            # fp8 -> BF16 cast is exact and the QK dot stays in Q's dtype.
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            ).to(tl.bfloat16)
        scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16.
        if KV_DTYPE == 0:
            scores *= softmax_scale_log2
        else:
            # k_scale is a scalar, so scaling each SCORE is equivalent to
            # scaling every key element -- but costs one multiply per score
            # instead of one per element, and skips the fp32 round trip and
            # the BF16 re-quantization of the scaled key (which for a
            # non-power-of-two scale also lost mantissa bits). Strictly fewer
            # roundings than the per-element form it replaces.
            scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )

        if KV_DTYPE == 1:
            value_bytes = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0,
            )
            # UNSCALED: v_scale is folded into the epilogue below.
            if E4M3_FOLD:
                values = _decode_e4m3_to_bf16_unscaled(value_bytes)
            else:
                values = _decode_e4m3_to_bf16(value_bytes)
        elif KV_DTYPE == 2:
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.bfloat16)
        elif KV_DTYPE == 3:
            # Upstream's native E4M3 path (vllm#55557, SM89+ only: SM86 has no
            # fp8e4nv): V dequantized to FP16 for the PV dot (P <= 1 fits FP16,
            # whose wider mantissa is more accurate). v_scale is in the epilogue.
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float16)
        accumulator = tl.dot(
            probabilities.to(values.dtype),
            values,
            acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    normalized_output = tl.where(
        has_values[:, None],
        accumulator / tl.maximum(normalizer[:, None], 1.0e-20),
        0.0,
    )
    if KV_DTYPE != 0:
        # v_scale folded out of the per-element V decode: the attention output
        # is linear in V, so one multiply per output element replaces one per
        # cache element per tile. Safe under split-K too -- every partial is
        # scaled by the same constant before the LSE merge, which is itself
        # linear in the partial outputs.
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
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block >= 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


# The launch profile comes from
# qsa_tuning_capability(); upstream's per-arch selectors are not used.
def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    use_prefill_config: bool,
    out: torch.Tensor | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    _force_num_warps: int | None = None,
    *,
    output_gate: torch.Tensor,
    valid_counts: torch.Tensor | None = None,
    compress_ratio: int | None = None,
) -> torch.Tensor:
    """Run sparse GQA over paged BF16 or FP8 (E4M3 via static scalar scales) K/V caches.

    ``_force_num_warps`` overrides the tuned
    launch profile (a test hook); production callers leave it None. Hardware
    policy (E4M3 only on CUDA sm_80/sm_86 or sm_89+) is enforced once at
    Qwen4ExpQSAAttention / Qwen4ExpQSAImpl construction, not per
    call. E4M3 storage is read by the Merlin byte decoder on sm_80/sm_86 and by
    upstream's native float8 cast (vllm#55557) on sm_89+; both take the scalar
    scale tensors.

    By default, `indices` is the PACKED logical selection buffer:
    `[rows, selection_width + 1]` with the trailing column holding each row's
    valid-entry count (written by the expand kernel; never a token index). The
    kernel reads it as the tile-loop bound. use_prefill_config steers the top
    of the config table (see _select_config). With `valid_counts`, `indices`
    instead holds `[rows, selection_width]` resolved physical rows of the
    supplied cache view, which split-K reads without the block table.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if valid_counts is None:
        if indices.shape[1] < 2:
            raise ValueError(
                "QSA packed indices need selection columns plus the count column"
            )
    elif valid_counts.shape != (q.shape[0],) or valid_counts.dtype != torch.int32:
        raise ValueError("QSA valid counts must be one int32 count per query")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    # Dispatch on K/V dtype: BF16, E4M3 bytes
    # (sm_8x) or native E4M3 (sm_89+).
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA sparse attention requires BF16 queries")
    if k_cache.dtype != v_cache.dtype:
        raise ValueError("QSA sparse attention requires matching K/V dtypes")
    fp8_dtype = current_platform.fp8_dtype()
    if k_cache.dtype == torch.bfloat16:
        kv_dtype = 0
    elif k_cache.dtype in (torch.uint8, fp8_dtype):
        if qsa_e4m3_uses_native_cast():
            # SM89+: upstream's native E4M3 path (vllm#55557).
            kv_dtype = 3
            k_cache = k_cache.view(torch.float8_e4m3fn)
            v_cache = v_cache.view(torch.float8_e4m3fn)
        else:
            # Present platform E4M3 storage as
            # uint8 bytes so Triton never materializes the unsupported fp8e4nv
            # type on SM86.
            kv_dtype = 1
            if k_cache.dtype == fp8_dtype:
                k_cache = k_cache.view(torch.uint8)
                v_cache = v_cache.view(torch.uint8)
    elif k_cache.dtype == torch.float8_e5m2:
        kv_dtype = 2
    else:
        # Unsupported cache dtypes are refused
        # rather than run unscaled.
        raise ValueError(
            "QSA supports only BF16, uint8/E4M3, and E5M2 K/V caches"
        )
    assert indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == torch.bfloat16 and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    if kv_dtype == 0:
        # Scale pointers are compile-time dead in the unchanged BF16 kernel.
        k_scale_ptr = q
        v_scale_ptr = q
    else:
        if k_scale is None:
            k_scale = torch.tensor(1.0, dtype=torch.float32, device=q.device)
        if v_scale is None:
            v_scale = torch.tensor(1.0, dtype=torch.float32, device=q.device)
        if (
            k_scale.numel() != 1
            or v_scale.numel() != 1
            or k_scale.dtype != torch.float32
            or v_scale.dtype != torch.float32
            or k_scale.device != q.device
            or v_scale.device != q.device
        ):
            raise ValueError(
                "QSA K/V scales must be scalar float32 tensors on the query device"
            )
        k_scale_ptr = k_scale
        v_scale_ptr = v_scale

    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    physical_indices = valid_counts is not None
    if valid_counts is None:
        valid_counts = indices[:, -1]
        selection_width = indices.shape[1] - 1
    else:
        selection_width = indices.shape[1]
    # MERLIN_QWEN4_QSA_SPARSE_PREFILL:
    # prefill launches run the grouped-row kernel (qsa_grouped.py) when the
    # caller passes the indexer's compress ratio.
    # The HiSparse physical-row variant (valid_counts given) keeps the stock
    # kernel; the grouped kernel reads logical rows with the trailing count.
    if compress_ratio is not None and not physical_indices:
        from vllm.models.qwen4_exp.nvidia.ops import qsa_grouped
        if qsa_grouped.grouped_prefill_on() and qsa_grouped.grouped_supported(
            num_rows=q.shape[0],
            use_prefill_config=use_prefill_config,
            compress_ratio=compress_ratio,
            selection_width=selection_width,
            page_size=k_cache.shape[1],
            num_cache_blocks=k_cache.shape[0],
            group_size=group_size,
            head_dim=q.shape[2],
        ):
            return qsa_grouped.qsa_sparse_grouped_attention(
                q, k_cache, v_cache, indices, block_table, token_to_req,
                out, output_gate_view, k_scale_ptr, v_scale_ptr, kv_dtype,
                compress_ratio,
            )
    block_n, partial_warps, num_tiles, num_splits = _select_config(
        q.shape[0],
        k_cache.shape[2],
        use_prefill_config,
        selection_width,
        is_fp8=kv_dtype != 0,
        capability=qsa_dispatch_capability(),
    )
    if _force_num_warps is not None:
        partial_warps = _force_num_warps

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    # MERLIN_QWEN4_QSA_INT16_UNPACK / MERLIN_FN_QSA_INT16_UNPACK
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int16

    partial_kernel = qsa_int16.paged(
        _qsa_sparse_paged_gqa_splitk_kernel,
        kv_dtype,
        q.stride()[:2],
        k_cache,
        v_cache,
        use_prefill_config=use_prefill_config,
        num_rows=q.shape[0],
        allow_flashnext=True,
        use_pdl=use_pdl,
    )
    partial_kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        k_scale_ptr,
        v_scale_ptr,
        indices,
        valid_counts,
        block_table,
        token_to_req,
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
        indices.stride(0),
        valid_counts.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        KV_DTYPE=kv_dtype,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)
        if physical_indices
        else 0,
        E4M3_FOLD=kv_dtype == 1 and qsa_e4m3_fold(),
        num_warps=partial_warps,
        num_stages=qsa_partial_num_stages(
            block_n, partial_warps, num_splits, qsa_dispatch_capability()
        ),
        launch_pdl=use_pdl,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    selection_width: int,
    max_num_rows: int = 8192,
    max_num_decode_rows: int | None = None,
    physical_indices: bool = False,
    compress_ratio: int | None = None,
) -> tuple[tuple[int | str, ...], ...]:
    """Compile every production-reachable split-K/merge specialization.

    `physical_indices` warms the HiSparse physical-row variant instead."""
    head_dim = kv_cache.shape[-1] // 2
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    # Warm-up uses the same byte-view cache as
    # serving.
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)

    # FP8 storage (uint8 / E4M3 / E5M2) selects the arch tables' FP8 column;
    # the default table (sm_8x) ignores it.
    profiles = qsa_sparse_warmup_profiles(
        num_kv_heads,
        selection_width,
        max_num_rows=max_num_rows,
        max_num_decode_rows=max_num_decode_rows,
        is_fp8=key_cache.dtype != torch.bfloat16,
        capability=qsa_dispatch_capability(),
    )

    # Preserve stride specialization. Batch and cache-pool sizes are runtime
    # bounds, so do_not_specialize lets warmup cover their different values.
    num_rows = 16
    num_requests = 16
    # (quality rule) - warm the BF16 query the
    # serving path launches with any cache dtype.
    q_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # Mirror qsa_sparse_paged_attention's dtype dispatch: E4M3 storage is launched
    # as a uint8 view (SM86 byte decoder) or a float8_e4m3fn view (SM89+ native
    # cast), with scalar float32 scale pointers either way.
    if key_cache.dtype == torch.bfloat16:
        warm_kv_dtype = 0
        warm_cache_dtype = key_cache.dtype
    elif key_cache.dtype in (torch.uint8, current_platform.fp8_dtype()):
        if qsa_e4m3_uses_native_cast():
            warm_kv_dtype = 3
            warm_cache_dtype = torch.float8_e4m3fn
        else:
            warm_kv_dtype = 1
            warm_cache_dtype = torch.uint8
    elif key_cache.dtype == torch.float8_e5m2:
        warm_kv_dtype = 2
        warm_cache_dtype = key_cache.dtype
    else:
        raise ValueError("QSA warmup: unsupported K/V cache dtype")
    if warm_kv_dtype == 0:
        k_scale_ptr = q_ptr
        v_scale_ptr = q_ptr
    else:
        k_scale_ptr = TritonWarmupTensor(torch.float32)
        v_scale_ptr = TritonWarmupTensor(torch.float32)
    k_cache_ptr = TritonWarmupTensor(
        warm_cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        warm_cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    # Counts are always the packed logical buffer's trailing column; physical
    # rows come from a separate buffer without it.
    packed_width = selection_width + 1
    indices_width = selection_width if physical_indices else packed_width
    indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, indices_width))
    valid_counts_ptr = TritonWarmupTensor(
        torch.int32,
        aligned=selection_width * torch.int32.itemsize % 16 == 0,
        shape=(num_rows,),
        strides=(packed_width,),
    )
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    # A step with prefill and decode rows
    # passes the row-to-request map sliced at its first prefill row, 16-byte
    # aligned only when the decode rows are a multiple of 4. Triton keys on
    # that, so the prefill configs are warmed unaligned too (the last round).
    mixed_profiles = set()
    if not physical_indices:
        for rows in range(1, max_num_rows + 1):
            mixed_profiles.add(
                _select_config(
                    rows,
                    num_kv_heads,
                    True,
                    selection_width,
                    is_fp8=key_cache.dtype != torch.bfloat16,
                    capability=qsa_dispatch_capability(),
                )
            )
    output_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = kv_cache.shape[0]
    # The partial kernel(s) serving will launch
    from vllm.merlin.qwen4_sm86_kernels import (
        FN_QSA_INT16_MAX_ROWS,
        FN_QSA_INT16_MIN_ROWS,
        QWEN4_QSA_INT16_MAX_ROWS,
        QWEN4_QSA_INT16_MIN_ROWS,
        fn_qsa_int16_unpack_on,
    )
    from vllm.models.qwen4_exp.nvidia.ops import qsa_int16

    qsa_int16.begin_warmup()
    official_kernel = qsa_int16.paged(
        _qsa_sparse_paged_gqa_splitk_kernel,
        warm_kv_dtype,
        (row_stride, head_stride),
        key_cache,
        value_cache,
    )
    pair_launcher = None  # dual-warm pair window + stock
    pair_min_rows = 0
    pair_max_rows = 0
    if official_kernel is not _qsa_sparse_paged_gqa_splitk_kernel:
        if not current_platform.is_arch_support_pdl():
            pair_launcher = official_kernel
            pair_min_rows = QWEN4_QSA_INT16_MIN_ROWS
            pair_max_rows = QWEN4_QSA_INT16_MAX_ROWS
    elif (
        warm_kv_dtype == 1
        and not current_platform.is_arch_support_pdl()
        and fn_qsa_int16_unpack_on(FN_QSA_INT16_MIN_ROWS, False)
    ):
        pair_launcher = qsa_int16.paged_pair(
            warm_kv_dtype, (row_stride, head_stride), key_cache, value_cache
        )
        pair_min_rows = FN_QSA_INT16_MIN_ROWS
        pair_max_rows = FN_QSA_INT16_MAX_ROWS

    warmed: list[tuple[int | str, ...]] = []
    warmed_merges: set[int] = set()
    if pair_launcher is not None:
        decode_limit = (
            max_num_rows if max_num_decode_rows is None else max_num_decode_rows
        )
        is_fp8_warm = key_cache.dtype != torch.bfloat16
        dispatch_cap = qsa_dispatch_capability()
        pair_decode_profiles: set[tuple[int, int, int, int]] = set()
        stock_profiles: set[tuple[int, int, int, int]] = set()
        for rows in range(1, decode_limit + 1):
            cfg = _select_config(
                rows, num_kv_heads, False, selection_width,
                is_fp8=is_fp8_warm, capability=dispatch_cap,
            )
            if pair_min_rows <= rows <= pair_max_rows:
                pair_decode_profiles.add(cfg)
            else:
                stock_profiles.add(cfg)
        for rows in range(1, max_num_rows + 1):
            stock_profiles.add(
                _select_config(
                    rows, num_kv_heads, True, selection_width,
                    is_fp8=is_fp8_warm, capability=dispatch_cap,
                )
            )
        round_specs = (
            [(cfg, pair_launcher, True) for cfg in sorted(pair_decode_profiles)]
            + [
                (cfg, _qsa_sparse_paged_gqa_splitk_kernel, True)
                for cfg in sorted(stock_profiles)
            ]
            + [
                (cfg, _qsa_sparse_paged_gqa_splitk_kernel, False)
                for cfg in sorted(mixed_profiles)
            ]
        )
        if stock_profiles or mixed_profiles:
            qsa_int16.note_stock_paged_warmed()
    else:
        qsa_int16.note_stock_paged_warmed()
        num_aligned = len(profiles)
        round_specs = [
            (cfg, _qsa_sparse_paged_gqa_splitk_kernel, i < num_aligned)
            for i, cfg in enumerate(sorted(profiles) + sorted(mixed_profiles))
        ]

    token_to_req_aligned = TritonWarmupTensor(torch.int32)
    token_to_req_unaligned = TritonWarmupTensor(torch.int32, aligned=False)
    for (block_n, warps, num_tiles, num_splits), partial_kernel, is_aligned in round_specs:
        token_to_req_ptr = token_to_req_aligned if is_aligned else token_to_req_unaligned
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        partial_kernel.warmup(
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
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            indices_width,
            packed_width,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            KV_DTYPE=warm_kv_dtype,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)
            if physical_indices
            else 0,

            E4M3_FOLD=warm_kv_dtype == 1 and qsa_e4m3_fold(),
            num_warps=warps,
            num_stages=qsa_partial_num_stages(
                block_n, warps, num_splits, qsa_dispatch_capability()
            ),
            launch_pdl=use_pdl,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1 and num_splits not in warmed_merges:
            warmed_merges.add(num_splits)
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                launch_pdl=use_pdl,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, warps))
    # The grouped-row prefill kernels.
    if compress_ratio is not None:
        from vllm.models.qwen4_exp.nvidia.ops import qsa_grouped
        if qsa_grouped.grouped_prefill_on():
            qsa_grouped.warmup_grouped(
                key_cache.view(warm_cache_dtype),
                value_cache.view(warm_cache_dtype),
                block_table,
                num_query_heads=num_query_heads,
                selection_width=selection_width,
                compress_ratio=compress_ratio,
                kv_dtype=warm_kv_dtype,
                max_num_rows=max_num_rows,
            )
    # Load the binaries now, not mid-forward.
    from vllm.merlin.triton_preload import preload_qsa_sparse_kernels
    preload_qsa_sparse_kernels(warmed)
    return tuple(warmed)


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        num_warps=4,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_cuda or not HAS_TRITON:
        raise RuntimeError("QSA CUDA compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_qsa_sparse_paged_attention",
]
