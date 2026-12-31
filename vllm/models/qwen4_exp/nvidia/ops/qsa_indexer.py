# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Triton kernels for Qwen4Exp QSA index selection."""

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer_topk_varlen_gvr2
from vllm.utils.math_utils import round_up
from vllm.v1.worker import guard_telemetry

logger = init_logger(__name__)

_GUARD_BIAS = tl.constexpr(guard_telemetry.GUARD_BIAS)


_TOPK_WORKSPACE_BYTES = 1024 * 1024
_FP32_BYTES = 4
_DECODE_BLOCK_N = 64


_QSA_SORT = envs.MERLIN_QSA_SORT

_kernel_sorted_emit_state: bool | None = None  # None: not read yet


def _canonical(block_indices: torch.Tensor) -> torch.Tensor:
    """Ascending, padding last as -1 -- THE definition of the canonical order,
    shared by the Python sort and the debug check (and the reference the
    kernel's sorted emission is tested against)."""
    big = torch.iinfo(block_indices.dtype).max
    tmp = torch.where(
        block_indices < 0, torch.full_like(block_indices, big), block_indices
    )
    tmp = torch.sort(tmp, dim=-1).values
    return torch.where(tmp == big, torch.full_like(tmp, -1), tmp)


def _qsa_canonicalise(block_indices: torch.Tensor) -> None:
    """Sort selected block indices ascending, padding last. In place, same shape."""
    if not _QSA_SORT:
        return
    block_indices.copy_(_canonical(block_indices))


def kernel_sorted_emit() -> bool:
    """True iff this process's persistent_topk emits canonical order.

    Host-only (a tensor-free query op; no CUDA call), so it is safe inside a
    capture. Latches once the C++ static is known; an uninitialised static
    (no launch yet) answers False without latching.
    """
    global _kernel_sorted_emit_state
    if _kernel_sorted_emit_state is not None:
        return _kernel_sorted_emit_state
    op = getattr(torch.ops._C, "merlin_persistent_topk_toggle_state", None)
    if op is None:
        _kernel_sorted_emit_state = False
        return False
    from vllm.v1.worker.e2_toggles import decode_topk_state

    decoded = decode_topk_state(int(op()))
    if isinstance(decoded, str) or "sorted_emit" not in decoded:
        # Unknown layout, or layout 1 (no field 6): this build cannot sort.
        _kernel_sorted_emit_state = False
        return False
    value = decoded["sorted_emit"]
    if value == "uninit":
        return False  # not latched: ask again after a launch
    _kernel_sorted_emit_state = value == "1"
    return _kernel_sorted_emit_state


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_cache_blocks,  # bounds-guard instrumentation
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    # Bounds-guard instrumentation: accumulate in registers inside the pipelined loop
    # and do the cross-lane reduction + atomics once after it, so an
    # atomic-bearing conditional does not sit in the loop body.
    guard_bad_n = tl.zeros([BLOCK_N], dtype=tl.int32)
    guard_bad_col = tl.full([BLOCK_N], -1, tl.int32)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=-1,
        )
        # Mirror of the page bound in ``_qsa_sparse_attention``: the VALUE read out of
        # the page table is untrusted and must be bounded before it becomes an
        # address. Folds into the existing live mask.
        page_bad = live & ((physical_page < 0) | (physical_page >= num_cache_blocks))
        guard_bad_n += page_bad.to(tl.int32)
        guard_bad_col = tl.maximum(
            guard_bad_col, tl.where(page_bad, logical_page, -1).to(tl.int32)
        )
        live = live & (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )

    # Bounds-guard instrumentation: one reduction and at most one atomic per program.
    guard_n = tl.sum(guard_bad_n, axis=0)
    if guard_n > 0:
        tl.atomic_add(guard_ctr, guard_n.to(tl.int64))
        tl.atomic_max(guard_ctr + 1, (request).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(
            guard_ctr + 2, (tl.max(guard_bad_col, axis=0)).to(tl.int64) + _GUARD_BIAS
        )


@triton.jit(do_not_specialize=["num_rows", "query_offset"])
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    num_cache_blocks,  # bounds-guard instrumentation
    guard_ctr,  # bounds-guard instrumentation: persistent int64[3]
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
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
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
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
    # Bounds-guard instrumentation, accumulated as in the kernel above.
    guard_bad_n = tl.zeros([BLOCK_N], dtype=tl.int32)
    guard_bad_col = tl.full([BLOCK_N], -1, tl.int32)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=-1,
        )
        # Same untrusted page-table bound as in the kernel above.
        page_bad = live & ((physical_page < 0) | (physical_page >= num_cache_blocks))
        guard_bad_n += page_bad.to(tl.int32)
        guard_bad_col = tl.maximum(
            guard_bad_col, tl.where(page_bad, logical_page, -1).to(tl.int32)
        )
        live = live & (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        keys = tl.load(
            k_cache_ptr
            + safe_page[:, None] * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )

    guard_n = tl.sum(guard_bad_n, axis=0)
    if guard_n > 0:
        tl.atomic_add(guard_ctr, guard_n.to(tl.int64))
        tl.atomic_max(guard_ctr + 1, (request).to(tl.int64) + _GUARD_BIAS)
        tl.atomic_max(
            guard_ctr + 2, (tl.max(guard_bad_col, axis=0)).to(tl.int64) + _GUARD_BIAS
        )


@triton.jit
def _expand_qsa_indices_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
) -> None:
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    query_position = tl.load(query_positions_ptr + row)
    visible_blocks = tl.load(visible_blocks_ptr + row)
    complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    # TRAILING COUNT COLUMN: the packed buffer is OUTPUT_WIDTH+1 wide; the
    # last column holds this row's valid-entry count (expanded blocks plus
    # causal tail). It is NOT a token index — the sparse attention kernel
    # reads it as the row's tile-loop bound.
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            expanded_count + tail_count,
        )


def _decode_tiles_per_program(num_requests: int, columns: int) -> int:
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N)
    if programs < 16384:
        return 1
    if programs < 32768:
        return 2
    if programs < 131072:
        return 4
    return 8


def _qsa_decode_warmup_profiles(
    max_dql: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    columns: int,
) -> tuple[tuple[int, int], ...]:
    profiles: list[tuple[int, int]] = []
    for dql in range(1, max_dql + 1):
        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)
        requests_by_grouping: dict[int, int] = {}
        for num_requests in range(1, max_reqs + 1):
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            requests_by_grouping.setdefault(tiles_per_program, num_requests)
        profiles.extend(
            (dql, num_requests) for num_requests in requests_by_grouping.values()
        )
    return tuple(profiles)


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """Compile every reachable decode specialization without launching it."""
    page_size = k_cache.shape[1]
    page_table_width = page_table.shape[1]
    columns = page_table_width * page_size
    profiles = _qsa_decode_warmup_profiles(
        max_decode_query_len,
        max_num_reqs,
        max_num_batched_tokens,
        columns,
    )
    if not profiles:
        return ()

    k_cache_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
    page_table_ptr = TritonWarmupTensor(
        page_table.dtype,
        shape=(max_num_reqs, page_table_width),
    )
    visible_blocks_ptr = TritonWarmupTensor(torch.int32)

    for decode_query_len, num_requests in profiles:
        num_rows = decode_query_len * num_requests
        q_ptr = TritonWarmupTensor(
            k_cache.dtype,
            shape=(num_rows, num_heads, head_dim),
        )
        logits_ptr = TritonWarmupTensor(
            torch.float32,
            shape=(num_rows, columns),
        )
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        _qsa_mqa_paged_uniform_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            page_table_ptr,
            visible_blocks_ptr,
            logits_ptr,
            num_heads * head_dim,
            head_dim,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            k_cache.shape[0],
            TritonWarmupTensor(torch.int64),
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table_width,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=_DECODE_BLOCK_N,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            # tuned on GB300
            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
            grid=(
                num_requests,
                triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
            ),
        )
    # Load the binaries now, not mid-forward.
    from vllm.merlin.triton_preload import preload_qsa_indexer_decode_kernels
    preload_qsa_indexer_decode_kernels(len(profiles))
    return profiles


# Serving sizes; the profile bound in
# vllm/merlin/qsa_scratch.py is checked against them.
def _prefill_workspace_bytes(
    max_num_batched_tokens: int,
    max_model_len: int,
    compress_ratio: int,
    page_cap: int,
    max_logits_bytes: int,
) -> int:
    """Size the per-call backing from serving bounds, independent of this step."""
    columns = triton.cdiv(triton.cdiv(max_model_len, compress_ratio), 64) * 64
    max_width = min(max(64, columns), page_cap)
    return min(max_logits_bytes, max_num_batched_tokens * max_width * _FP32_BYTES)


def _prefill_backing_numel(
    num_queries: int, logits_width: int, granule_mb: int, max_logits_bytes: int
) -> int:
    """Elements of the logits backing for a chunk of ``num_queries`` rows.

    Exactly what the chunk needs, rounded up to a multiple of ``granule_mb``
    MiB, so steps whose need differs by less than a granule ask the caching
    allocator for the same size and reuse one block instead of reserving a new
    segment about every second step. The rounding stays inside the
    VLLM_SPARSE_INDEXER_MAX_LOGITS_MB cap when the need does, and is never below
    the need.
    """
    need = num_queries * logits_width
    granule = granule_mb * 2**20 // _FP32_BYTES
    rounded = -(-need // granule) * granule
    return max(need, min(rounded, max_logits_bytes // _FP32_BYTES))


def _prefill_backing_request(
    rows: int,
    logits_width: int,
    backing_bytes: int | None,
    granule_mb: int,
    max_logits_bytes: int,
    rows_per_chunk: int,
) -> tuple[int | None, int]:
    """(backing elements, or None for per-chunk logits; rows per chunk)."""
    if backing_bytes is not None and granule_mb == 0:
        # Retain the existing one-row exception if a row exceeds the cap.
        backing_numel = max(backing_bytes // _FP32_BYTES, logits_width)
        return backing_numel, max(1, backing_numel // logits_width)
    if granule_mb > 0:
        numel = _prefill_backing_numel(
            min(rows, rows_per_chunk), logits_width, granule_mb, max_logits_bytes
        )
        return numel, rows_per_chunk
    return None, rows_per_chunk


def _fused_scratch_numel(
    rows: int, logits_width: int, backing_bytes: int | None
) -> int:
    """fp32 elements
    of the logits backing the stock path of ``qsa_select_paged_prefill`` asks
    for when it selects ``rows`` rows at ``logits_width`` (its one backing, or
    its first per-chunk logits when there is no backing). The fused top-k path
    carves its candidate lists out of one buffer of exactly this size, so it
    asks the caching allocator for the stock block size and never for more."""
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))
    backing_numel, rows_per_chunk = _prefill_backing_request(
        rows,
        logits_width,
        backing_bytes,
        envs.VLLM_E2_QSA_LOGITS_GRANULE_MB,
        max_logits_bytes,
        rows_per_chunk,
    )
    if backing_numel is None:
        return min(rows, rows_per_chunk) * logits_width
    return backing_numel


def _selection_logits(
    shape: tuple[int, ...],
    device: torch.device,
    use_workspace: bool,
    workspace_in_graph: bool = False,
) -> torch.Tensor:
    """fp32 selection logits of ``shape``.

    With ``use_workspace`` (VLLM_MERLIN_QSA_SCRATCH=workspace or graph) a view of the
    shared MRV2 workspace that the profile run reserved, when it already holds
    the request and no CUDA graph is being captured; otherwise (and in the
    other modes) a fresh allocation. Same shape, stride and dtype
    either way, so the kernels see identical inputs.

    ``workspace_in_graph`` (mode ``graph``) takes the view during capture
    as well: the buffer is not grown here and is locked after capture, so the
    address the graph records stays valid, as for the MoE caches.
    """
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if use_workspace and (workspace_in_graph or not capturing):
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized():
            manager = current_workspace_manager()
            spec = (shape, torch.float32)
            fits = manager.fits_without_growth(spec)
            if capturing:  # boot-log proof of mode graph; at most two lines
                logger.info_once(
                    "QSA decode logits of captured graphs: %s",
                    "shared workspace" if fits else "graph pool (they do not fit it)",
                )
            if fits:
                return manager.get_simultaneous(spec)[0]
    return torch.empty(shape, dtype=torch.float32, device=device)


# Prefill logits configs, (TILE_R, STAGES, num_warps, BLOCK_N), largest first.
# The first entry per dtype is the GB300 tuning and is what every GPU with the
# shared memory for it runs (unchanged there). With indexer_head_dim 256 it
# needs ~168 KiB of shared memory, over the ~99 KiB of sm_86/sm_89 (RTX
# 3090/3060/4090), where Triton refuses it with OutOfResources before
# launching; the launcher then steps down this ladder and remembers the first
# config that fits per kernel specialization (_prefill_config_key).
_PREFILL_K_TILES = 16
_PREFILL_CONFIGS_FP8 = (
    (32, 2, 8, 64),
    (16, 2, 4, 64),
    (16, 1, 4, 64),
    (16, 1, 4, 32),
    (8, 1, 4, 32),
    (4, 1, 4, 32),
)
_PREFILL_CONFIGS_BF16 = (
    (64, 2, 4, 64),
    (32, 2, 4, 64),
    (16, 2, 4, 64),
    (16, 1, 4, 32),
    (8, 1, 4, 32),
    (4, 1, 4, 32),
)
_prefill_config_index: dict[tuple, int] = {}

try:
    from triton.runtime.errors import OutOfResources as _TritonOutOfResources
except ImportError:  # placeholder triton (CPU-only installs)

    class _TritonOutOfResources(Exception):  # type: ignore[no-redef]
        pass


def _prefill_configs(
    kv_dtype: torch.dtype, num_heads: int
) -> tuple[tuple[int, int, int, int], ...]:
    configs = (
        _PREFILL_CONFIGS_FP8
        if kv_dtype == torch.float8_e4m3fn
        else _PREFILL_CONFIGS_BF16
    )
    # tl.dot needs N = TILE_R * next_pow2(NUM_HEADS) >= 16; the first config
    # is always kept.
    heads_padded = 1 << max(num_heads - 1, 0).bit_length()
    return configs[:1] + tuple(c for c in configs[1:] if c[0] * heads_padded >= 16)


def _prefill_config_key(q: torch.Tensor, k_cache: torch.Tensor) -> tuple:
    """The remembered ladder rung's scope: the device, the tensor dtypes and
    every Triton constexpr of the kernel that is not a ladder knob (PAGE_SIZE,
    NUM_HEADS, HEAD_DIM, K_TILES). A rung found for one specialization never
    skips the GB300 tuning for another one, where that tuning may fit."""
    return (
        q.device.type,
        q.device.index,
        q.dtype,
        k_cache.dtype,
        k_cache.shape[1],  # PAGE_SIZE
        q.shape[1],  # NUM_HEADS
        q.shape[2],  # HEAD_DIM
        _PREFILL_K_TILES,  # K_TILES
    )


def _prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
    backing: torch.Tensor | None = None,
) -> torch.Tensor:
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]

    if backing is None:
        logits = torch.empty(
            (num_queries, logits_width), dtype=torch.float32, device=q.device
        )
    else:
        need = num_queries * logits_width
        assert backing.dtype == torch.float32 and backing.dim() == 1
        assert backing.numel() >= need
        logits = backing[:need].view(num_queries, logits_width)

    key = _prefill_config_key(q, k_cache)
    candidates = _prefill_configs(k_cache.dtype, q.shape[1])
    start = _prefill_config_index.get(key, 0)
    for index in range(start, len(candidates)):
        tile_r, stages, num_warps, block_n = candidates[index]
        grid = (
            page_table.shape[0],
            triton.cdiv(min(num_queries, max_query_len), tile_r),
            triton.cdiv(logits_width, block_n * _PREFILL_K_TILES),
        )
        try:
            _qsa_mqa_paged_prefill_kernel[grid](
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible_blocks,
                logits,
                *q.stride()[:-1],
                *k_cache.stride()[:2],
                *page_table.stride()[:-1],
                *logits.stride()[:-1],
                num_queries,
                query_offset,
                page_table.shape[1],
                k_cache.shape[0],
                guard_telemetry.counter(guard_telemetry.SITE_QSA_PREFILL, q.device),
                PAGE_SIZE=k_cache.shape[1],
                NUM_HEADS=q.shape[1],
                HEAD_DIM=q.shape[2],
                TILE_R=tile_r,
                BLOCK_N=block_n,
                K_TILES=_PREFILL_K_TILES,
                STAGES=stages,
                num_warps=num_warps,
            )
        except _TritonOutOfResources as exc:
            # Raised by the launcher before any launch, so nothing ran.
            if index + 1 == len(candidates):
                raise
            # Log the text only: the exception's traceback holds this call's
            # frames and with them the KV cache views (a logged or cached
            # exception object would keep the profiling KV cache allocated).
            reason = str(exc)
            del exc
            logger.info(
                "QSA prefill logits: config TILE_R=%d STAGES=%d num_warps=%d "
                "BLOCK_N=%d does not fit this GPU (%s); trying the next one",
                tile_r,
                stages,
                num_warps,
                block_n,
                reason,
            )
            continue
        if index != start:
            _prefill_config_index[key] = index
        return logits
    raise AssertionError("unreachable")


def expand_qsa_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
) -> None:
    """Expand compressed blocks and compact the causal tail of the open group."""
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert visible_blocks.shape == query_positions.shape
    # +1: the packed buffer's trailing column holds each row's valid-entry
    # count (never a token index); the index region below only writes
    # columns [0, output_width).
    assert out.shape == (block_indices.shape[0], output_width + 1)
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    _expand_qsa_indices_kernel[grid](
        block_indices,
        query_positions,
        visible_blocks,
        out,
        *block_indices.stride(),
        *out.stride(),
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        num_warps=4,
    )


def qsa_prefill_logits_width(
    max_seq_len: int, compress_ratio: int, max_columns: int
) -> int:
    """Compressed columns any prefill row can score, rounded up to 64 for
    the top-k kernels' row alignment."""
    width = round_up(triton.cdiv(max_seq_len, compress_ratio), 64)
    return min(max(64, width), max_columns)


# sparse_indexer_topk_backend values QSA supports; "auto" prefers gvr_2.
QSA_TOPK_BACKENDS = ("auto", "flashinfer_gvr2", "cooperative", "persistent")


def use_gvr2_topk(topk_backend: str, block_topk: int, width: int) -> bool:
    """Whether _topk uses gvr_2. QSA logits are contiguous fp32, so only k
    and the width can rule it out."""
    if topk_backend not in ("auto", "flashinfer_gvr2"):
        return False
    supported = (
        current_platform.is_device_capability_family(100)
        and block_topk in (512, 1024, 2048)
        and width % 4 == 0
        and has_flashinfer_topk_varlen_gvr2()
    )
    if topk_backend == "flashinfer_gvr2" and not supported:
        raise RuntimeError(
            "sparse_indexer_topk_backend='flashinfer_gvr2' needs SM100, "
            "FlashInfer gvr_2, k in (512, 1024, 2048) and a width divisible "
            f"by 4; got k={block_topk}, width={width}"
        )
    return supported


def warmup_gvr2_topk(
    topk_backend: str,
    block_topk: int,
    decode_width: int,
    max_decode_rows: int,
    prefill_width: int,
) -> None:
    """Pre-compile gvr_2 for every serving geometry. Decode compiles per
    exact width, prefill per pow2 width bucket, so prefill_width covers
    every narrower chunk."""
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import (
        warmup_prefill,
        warmup_varlen,
    )

    if use_gvr2_topk(topk_backend, block_topk, decode_width):
        warmup_varlen(
            top_k=block_topk,
            max_seq_len=decode_width,
            num_rows_list=range(1, max_decode_rows + 1),
            row_stride=decode_width,
        )
    if use_gvr2_topk(topk_backend, block_topk, prefill_width):
        warmup_prefill(top_k=block_topk, max_cols=prefill_width)


# Zero row_starts for the prefill kernel (QSA windows start at column 0).
# Allocated at model init so serving only slices it.
_gvr2_prefill_zero_starts: torch.Tensor | None = None


def init_gvr2(max_num_tokens: int) -> None:
    global _gvr2_prefill_zero_starts
    if (
        _gvr2_prefill_zero_starts is None
        or _gvr2_prefill_zero_starts.numel() < max_num_tokens
    ):
        _gvr2_prefill_zero_starts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device="cuda"
        )


def _gvr2_topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    block_indices: torch.Tensor,
    prefill: bool,
) -> None:
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

    # One request per token (next_n=1); visible blocks are already in
    # compressed units. max_seq_len=width avoids a host sync.
    row_starts = None
    if prefill:
        # The windowed kernel compiles per pow2 width bucket, not per exact
        # width, which suits varying chunk widths.
        num_tokens = logits.shape[0]
        assert (
            _gvr2_prefill_zero_starts is not None
            and _gvr2_prefill_zero_starts.numel() >= num_tokens
        ), "call init_gvr2(max_num_batched_tokens) first"
        row_starts = _gvr2_prefill_zero_starts[:num_tokens]
    # -1-fills tokens shorter than block_topk itself.
    run_varlen(
        logits,
        None,
        visible_blocks,
        block_indices,
        next_n=1,
        compress_ratio=1,
        max_seq_len=logits.shape[1],
        top_k=block_topk,
        row_starts=row_starts,
    )


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor,
    topk_backend: str,
    prefill: bool,
) -> None:
    # gvr_2 where it can run, else the cooperative/persistent chain.
    block_topk = token_topk // compress_ratio
    if use_gvr2_topk(topk_backend, block_topk, logits.shape[1]):
        _gvr2_topk(logits, visible_blocks, block_topk, block_indices, prefill)
        return
    cooperative_supported = (
        logits.shape[0] <= 64
        and logits.stride(0) % 4 == 0
        and current_platform.has_device_capability(90)
        and not current_platform.is_device_capability_family(110)
        and not current_platform.is_device_capability_family(120)
    )
    # Explicit persistent forces it for decode; prefill keeps the chain.
    use_cooperative_topk = cooperative_supported and (
        prefill or topk_backend != "persistent"
    )
    topk_op = (
        torch.ops._C.cooperative_topk
        if use_cooperative_topk
        else torch.ops._C.merlin_persistent_topk
    )
    topk_op(
        logits,
        visible_blocks,
        block_indices,
        topk_workspace,
        block_topk,
        logits.shape[1],
    )
    # MERLIN_TOPK_SORTED_EMIT: the kernel already emitted the canonical order,
    # so the Python sort would be a no-op -- skip it.
    if not use_cooperative_topk and kernel_sorted_emit():
        return
    _qsa_canonicalise(block_indices)


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
    topk_backend: str = "auto",
    *,
    use_workspace: bool = False,
    workspace_in_graph: bool = False,
) -> None:
    """Score and select compressed blocks for a request-major decode batch.

    Args:
        q: Query tensor shaped `[num_requests * decode_query_len, heads,
            head_dim]`.
        k_cache: Compressed key cache shaped `[blocks, page_size, 1,
            head_dim]`.
        page_table: Request block table shaped `[num_requests, max_pages]`.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        decode_query_len: Number of query tokens per request.
        block_indices: Compressed-index output buffer.
        topk_backend: One of QSA_TOPK_BACKENDS.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)

    columns = page_table.shape[1] * k_cache.shape[1]
    # Uses the shared workspace when it
    # fits.
    logits = _selection_logits(
        (q.shape[0], columns), q.device, use_workspace, workspace_in_graph
    )
    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        k_cache.shape[0],
        guard_telemetry.counter(guard_telemetry.SITE_QSA_DECODE, q.device),
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        # tuned on GB300
        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
    )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
        topk_backend,
        prefill=False,
    )


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
    topk_backend: str = "auto",
    backing_bytes: int | None = None,
    *,
    use_workspace: bool = False,
    # Select (write) only
    # rows [row_start, row_end) (the TP row split; the others are untouched);
    # default: every row.
    row_start: int = 0,
    row_end: int | None = None,
    # The fused scorer
    # + exact running top-512 (vllm/merlin/qwen4_qsa_prefill.py) when eligible.
    fused_topk: bool = False,
    # vllm/merlin/qsa_cut_topk.py when eligible.
    cut_topk: bool = False,
) -> None:
    """Score and select compressed prefill blocks in bounded chunks.

    Args:
        q: Packed prefill query tensor shaped `[num_tokens, heads, head_dim]`.
        k_cache: Compressed key cache shaped `[blocks, page_size, 1,
            head_dim]`.
        page_table: Block table shaped `[num_requests, max_pages]`.
        query_start_loc: Packed prefill query offsets with a terminal offset.
            Offsets may share the base of a larger backing tensor.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        max_query_len: Maximum number of query tokens in one request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Longest context length in the batch this step.
        topk_backend: One of QSA_TOPK_BACKENDS.
        backing_bytes: Fixed size of the logits backing buffer in bytes,
            computed at indexer initialization. A nonzero granule knob
            overrides this size.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    rows = q.shape[0]

    row_end = rows if row_end is None else row_end
    assert 0 <= row_start <= row_end <= rows
    logits_width = qsa_prefill_logits_width(
        max_seq_len, compress_ratio, page_table.shape[1] * k_cache.shape[1]
    )
    # No fp32 logits.
    if fused_topk:
        from vllm.merlin import qwen4_qsa_prefill as q4pf

        if q4pf.fused_eligible(
            q, token_topk, compress_ratio, logits_width
        ) and q4pf.qsa_select_paged_prefill_fused(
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
            # The stock backing's size, so C's block == B's block.
            _fused_scratch_numel(row_end - row_start, logits_width, backing_bytes),
            use_workspace,
        ):
            return

    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))
    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )
    # One sizing for serving and the
    # profile bound; the backing comes from the shared workspace when it fits.
    # A fixed backing (as upstream vLLM #57105), sized from the serving bounds.
    granule_mb = envs.VLLM_E2_QSA_LOGITS_GRANULE_MB
    if granule_mb > 0:
        logger.info_once(
            "QSA prefill logits backing: granule %d MiB (VLLM_E2_QSA_LOGITS_GRANULE_MB)",
            granule_mb,
        )
    backing_numel, rows_per_chunk = _prefill_backing_request(
        # Rows selected here
        row_end - row_start,
        logits_width,
        backing_bytes,
        granule_mb,
        max_logits_bytes,
        rows_per_chunk,
    )
    # Its lists share the scores' buffer
    cut_plan = None
    if cut_topk:
        from vllm.merlin import qsa_cut_topk

        cut_plan = qsa_cut_topk.plan(
            q.device,
            token_topk // compress_ratio,
            logits_width,
            row_end - row_start,
            rows_per_chunk,
            backing_numel,
        )
        if cut_plan is not None:
            backing_numel, rows_per_chunk = cut_plan
    backing = None
    if backing_numel is not None:
        backing = _selection_logits((backing_numel,), q.device, use_workspace)

    # [row_start, row_end)
    for query_start in range(row_start, row_end, rows_per_chunk):
        query_end = min(query_start + rows_per_chunk, row_end)
        query_slice = slice(query_start, query_end)
        logits = _prefill_logits(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            max_query_len,
            logits_width,
            query_offset=query_start,
            num_queries=query_end - query_start,
            backing=backing,
        )
        if cut_plan is not None:
            qsa_cut_topk.select(
                logits, visible_blocks[query_slice], block_indices[query_slice], backing
            )
            continue
        _topk(
            logits,
            visible_blocks[query_slice],
            token_topk,
            compress_ratio,
            block_indices[query_slice],
            topk_workspace,
            topk_backend,
            prefill=True,
        )
        del logits


__all__ = [
    "expand_qsa_block_indices",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "warmup_qsa_mqa_paged_decode",
]
