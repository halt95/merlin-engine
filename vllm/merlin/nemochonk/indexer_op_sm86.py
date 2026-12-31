# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DSA indexer op for sm_8x: FP8 indexer without DeepGEMM.

Upstream's `sparse_attn_indexer` op scores with DeepGEMM `fp8_mqa_logits` /
`fp8_paged_mqa_logits` (SM90+) and writes the FP8 key cache with `fp8e4nv`
Triton kernels (SM89+). This op keeps the trained FP8 indexer (E4M3 codes with
power-of-two fp32 scales, the DSv3.2 cache layout) and runs, in one opaque
custom op per layer:

1. LayerNorm + FP8 quant + paged write of the keys
   (`indexer_k_norm_cache_write_sm86`), FP8 quant of the queries with the Q
   scale folded into the head weights (`indexer_q_quant_sm86`);
2. prefill: the chunk's keys gathered from the paged cache
   (`cp_gather_indexer_k_quant_cache`, byte copies), ragged logits
   (`fp8_mqa_logits_sm86`, row `m` scores keys `[ks[m], ke[m])` into columns
   from 0), top-k relative to the request start;
3. decode: paged logits (`fp8_paged_mqa_logits_sm86`, native `next_n` rows,
   per-row or per-request lengths, each key tile read once for all `next_n`
   rows; width = the batch's max_seq_len rounded to the key tile, which is
   max_model_len under a CUDA graph capture), top-k over request positions;
4. top-k with Merlin's `merlin_persistent_topk` (k in 512/1024/2048). The
   serving op has no CUDA fallback (the torch reference materialises several
   full-width int64 tensors the memory profile never budgeted): a missing op
   or another k fails at the profile run. `indexer_topk` keeps the reference
   for CPU and kernel-level callers.

The metadata handling (chunks, decode lengths, profile reservation) follows
upstream's `sparse_attn_indexer` contract. Ragged decode pack/unpack uses
host-known `next_n` and device `query_start_loc` (zero `.item()` host syncs).

Decode context parallelism (DCP2): each rank scores its own
KV shard (local prefill bounds and local per-row decode bounds come from the
upstream indexer metadata builder), takes its local top-k with the same
kernel, and `dcp_topk_sm86.merge_dcp_topk` merges the candidates into the
single-rank selection exactly (same order key, same most-recent-wins ties).

Not supported (refused at construction): prefill context parallelism,
ShardQ, FP4 caches, candidate selection.
"""

import functools

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.merlin.nemochonk import mtp_prefill_kv
from vllm.merlin.nemochonk.dcp_qfuse_sm86 import exchange_for
from vllm.merlin.nemochonk.dcp_topk_sm86 import (
    MERGE_ROWS,
    dcp_all_gather,
    local_gather_rows,
    local_logits_width,
    merge_dcp_topk,
    prefill_logits_bytes,
    prefill_width,
    reserve_merge_peak,
)
from vllm.merlin.nemochonk.indexer_sm86 import (
    INDEX_HEAD_DIM,
    fp8_mqa_logits_sm86,
    fp8_paged_mqa_logits_sm86,
    indexer_k_norm_cache_write_sm86,
    indexer_q_quant_sm86,
    indexer_topk_ref,
)
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
    direct_register_custom_op,
)

logger = init_logger(__name__)

PERSISTENT_TOPK_KS = (512, 1024, 2048)
# vllm.model_executor.layers.indexer_topk.RADIX_TOPK_WORKSPACE_SIZE
TOPK_WORKSPACE_BYTES = 1024 * 1024
TOPK_FAST_ENV = "MERLIN_NEMOCHONK_TOPK_FAST"


@triton.jit
def _pack_ragged_qw_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    query_start_loc_ptr,
    q_out_ptr,
    q_out_s0,
    q_out_s1,
    w_out_ptr,
    w_out_s0,
    w_out_s1,
    next_n,
    HEAD_DIM: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    pos = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_len = tl.load(query_start_loc_ptr + req + 1).to(tl.int64) - q_start
    valid = pos < q_len
    src_tok = tl.where(valid, q_start + pos, 0)
    dst_row = req * next_n + pos

    d_offs = tl.arange(0, HEAD_DIM)
    d_mask = valid & (d_offs < HEAD_DIM)
    q_vals = tl.load(
        q_ptr + src_tok * q_s0 + head * q_s1 + d_offs, mask=d_mask, other=0
    )
    tl.store(q_out_ptr + dst_row * q_out_s0 + head * q_out_s1 + d_offs, q_vals)

    w_val = tl.load(w_ptr + src_tok * w_s0 + head * w_s1, mask=valid, other=0.0)
    tl.store(w_out_ptr + dst_row * w_out_s0 + head * w_out_s1, w_val)


def pack_ragged_qw_sm86(
    q8: torch.Tensor,
    w: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: int,
    next_n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ragged `[num_tokens, H, D]` Q codes and `[num_tokens, H]` weights
    into `[num_reqs, next_n, H, D]` and `[num_reqs * next_n, H]` with zero
    padding and zero device-to-host synchronization."""
    num_heads, head_dim = q8.shape[1], q8.shape[2]
    assert head_dim == INDEX_HEAD_DIM
    q_out = torch.empty(
        (num_reqs, next_n, num_heads, head_dim), dtype=q8.dtype, device=q8.device
    )
    w_out = torch.empty(
        (num_reqs * next_n, num_heads), dtype=w.dtype, device=w.device
    )
    if num_reqs == 0 or next_n == 0:
        return q_out, w_out
    q_flat = q_out.view(num_reqs * next_n, num_heads, head_dim)
    _pack_ragged_qw_kernel[(num_reqs, next_n, num_heads)](
        q8,
        q8.stride(0),
        q8.stride(1),
        w,
        w.stride(0),
        w.stride(1),
        query_start_loc,
        q_flat,
        q_flat.stride(0),
        q_flat.stride(1),
        w_out,
        w_out.stride(0),
        w_out.stride(1),
        next_n,
        HEAD_DIM=INDEX_HEAD_DIM,
        num_warps=4,
    )
    return q_out, w_out


@triton.jit
def _unpack_ragged_topk_kernel(
    src_ptr,
    src_s0,
    query_start_loc_ptr,
    dst_ptr,
    dst_s0,
    next_n,
    topk_tokens,
    BLOCK_K: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    pos = tl.program_id(1).to(tl.int64)
    k_blk = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    q_len = tl.load(query_start_loc_ptr + req + 1).to(tl.int64) - q_start
    if pos >= q_len:
        return

    src_row = req * next_n + pos
    dst_tok = q_start + pos
    k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < topk_tokens
    vals = tl.load(src_ptr + src_row * src_s0 + k_offs, mask=k_mask)
    tl.store(dst_ptr + dst_tok * dst_s0 + k_offs, vals, mask=k_mask)


def unpack_ragged_topk_sm86(
    src: torch.Tensor,
    query_start_loc: torch.Tensor,
    dst: torch.Tensor,
    num_reqs: int,
    next_n: int,
) -> None:
    """Scatter valid `[num_reqs * next_n, topk]` top-k rows directly into
    `dst` at `query_start_loc[r] + j` with zero device-to-host sync."""
    topk_tokens = src.shape[1]
    if num_reqs == 0 or next_n == 0 or topk_tokens == 0:
        return
    block_k = 256
    _unpack_ragged_topk_kernel[(num_reqs, next_n, triton.cdiv(topk_tokens, block_k))](
        src,
        src.stride(0),
        query_start_loc,
        dst,
        dst.stride(0),
        next_n,
        topk_tokens,
        BLOCK_K=block_k,
        num_warps=4,
    )


def _persistent_topk_op(logits: torch.Tensor):
    """`merlin_persistent_topk`, or None off CUDA / without the op."""
    if not logits.is_cuda:
        return None
    return getattr(torch.ops._C, "merlin_persistent_topk", None)


def _is_sm86_device(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    return tuple(torch.cuda.get_device_capability(device)) == (8, 6)


def _select_topk_op(logits: torch.Tensor):
    """Select the NemoChonk top-k op for this launch.

    With ``MERLIN_NEMOCHONK_TOPK_FAST=0`` (the default), returns
    ``_C::merlin_persistent_topk`` unchanged. With ``=1``, uses
    ``_C::merlin_nemochonk_persistent_topk`` only on sm_86 when the op is
    present; otherwise logs ``stand_down`` once and stays on
    ``_C::merlin_persistent_topk``.
    """
    base_op = _persistent_topk_op(logits)
    if base_op is None:
        return None
    import vllm.envs as envs

    if not envs.MERLIN_NEMOCHONK_TOPK_FAST:
        return base_op
    if not _is_sm86_device(logits.device):
        from vllm.merlin.stand_down import stand_down

        cc = (
            torch.cuda.get_device_capability(logits.device)
            if logits.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        stand_down(
            logger,
            TOPK_FAST_ENV,
            "not an sm_86 GPU",
            "the stock merlin_persistent_topk path",
            detail=f"compute capability {cc}" if cc is not None else logits.device.type,
        )
        return base_op
    fast_op = getattr(torch.ops._C, "merlin_nemochonk_persistent_topk", None)
    if fast_op is None:
        from vllm.merlin.stand_down import stand_down

        stand_down(
            logger,
            TOPK_FAST_ENV,
            "merlin_nemochonk_persistent_topk is not in this build",
            "the stock merlin_persistent_topk path",
        )
        return base_op
    logger.info_once(
        "NemoChonk top-k fast path: ACTIVE on sm_86 "
        "(MERLIN_NEMOCHONK_TOPK_FAST=1, merlin_nemochonk_persistent_topk)",
        scope="process",
    )
    return fast_op


def _cuda_topk_op_available() -> bool:
    return getattr(torch.ops._C, "merlin_persistent_topk", None) is not None


@functools.cache
def _require_persistent_topk_cached(device_type: str, topk: int) -> None:
    if device_type != "cuda":
        return
    if not _cuda_topk_op_available():
        raise RuntimeError(
            "NemoChonk sm_8x indexer: merlin_persistent_topk is not built into "
            "this tree (CUDA has no torch top-k fallback: its memory is not "
            "in the profile)"
        )
    if topk not in PERSISTENT_TOPK_KS:
        raise RuntimeError(
            f"NemoChonk sm_8x indexer: top-k {topk} is not one of "
            f"{PERSISTENT_TOPK_KS} (merlin_persistent_topk); CUDA has no torch "
            "top-k fallback"
        )


def _require_persistent_topk(device: torch.device, topk: int) -> None:
    """Fail closed on CUDA: the serving op (and its profile run) never takes
    the unbudgeted torch top-k. Kernel-level callers (tests, box tools) may
    still call `indexer_topk` with the reference."""
    _require_persistent_topk_cached(device.type, topk)


def indexer_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    topk: int,
    max_seq_len: int,
    workspace: torch.Tensor | None = None,
) -> None:
    """Top-k columns of each row within `[0, lengths[r])` into `out`
    ([rows, topk] int32, -1 past a short row).

    `merlin_persistent_topk` zeroes the start of its workspace before every
    launch. A caller that still holds other views of the shared workspace
    (the prefill's gathered keys) must pass `workspace`: a
    `TOPK_WORKSPACE_BYTES` view reserved in the same `get_simultaneous` call,
    so the top-k never overlaps them. Without it the top-k takes the
    workspace from offset 0."""
    if logits.shape[0] == 0:
        return
    lengths = lengths.to(torch.int32).reshape(-1).contiguous()
    op = _select_topk_op(logits)
    if op is not None and topk in PERSISTENT_TOPK_KS:
        if workspace is None:
            from vllm.v1.worker.workspace import current_workspace_manager

            (workspace,) = current_workspace_manager().get_simultaneous(
                ((TOPK_WORKSPACE_BYTES,), torch.uint8),
            )
        op(logits, lengths, out, workspace, topk, max(1, int(max_seq_len)))
        return
    logger.warning_once(
        "NemoChonk sm_8x indexer: torch reference top-k on %s (k=%d)",
        logits.device.type,
        topk,
    )
    out.copy_(indexer_topk_ref(logits, lengths, topk))


# Largest prefill slice count logged so far in this process.
_slice_log_max = 0


def prefill_slice_line(prefill_rows: int, max_seqlen_k: int, dense_rows: int) -> str:
    """The INFO line `_prefill` logs when a chunk needs more row slices than
    any chunk before it in this process."""
    slices = -(-prefill_rows // dense_rows)
    return (
        f"NemoChonk sm_8x indexer prefill: {prefill_rows} query rows over "
        f"{max_seqlen_k} keys, {dense_rows} rows per slice, {slices} "
        f"slice{'s' if slices != 1 else ''} (new max)"
    )


def _note_prefill_slices(prefill_rows: int, max_seqlen_k: int, dense_rows: int) -> None:
    """Log once per new maximum slice count (not per step or per layer)."""
    global _slice_log_max
    slices = -(-prefill_rows // dense_rows)
    if slices > _slice_log_max:
        _slice_log_max = slices
        logger.info(prefill_slice_line(prefill_rows, max_seqlen_k, dense_rows))


def _reserve_profile_memory(
    device: torch.device,
    max_model_len: int,
    total_seq_lens: int,
    topk_tokens: int = 2048,
    dcp_world: int = 1,
    dcp_interleave: int = 1,
) -> None:
    """Peak transient memory of one call, allocated once for the memory
    profile: the key-gather workspace, the top-k workspace and the larger of
    a prefill chunk's and a decode step's FP32 logits. Under DCP the decode
    logits cover the local shard only, and beside the live logits the top-k
    merge RESERVES its derived per-block bound (`merge_transient_bytes`) and
    then runs the runtime merge over two blocks on a fake gather
    (`reserve_merge_peak`, no collective): the profiled peak is at least the
    bound, and covers torch's real top-k and sort scratch and the hand-over
    between blocks."""
    import vllm.envs as envs
    from vllm.v1.worker.workspace import current_workspace_manager

    cfg = get_current_vllm_config_or_none()
    # Under DCP a rank gathers only its own share of a chunk's keys
    # (`max_local_total_seq_lens`, the largest over the ranks).
    gather_rows = local_gather_rows(
        total_seq_lens,
        dcp_world,
        dcp_interleave,
        cfg.scheduler_config.max_num_seqs if cfg is not None else total_seq_lens,
    )
    current_workspace_manager().get_simultaneous(
        ((gather_rows, INDEX_HEAD_DIM), torch.uint8),
        ((gather_rows, 4), torch.uint8),
        ((TOPK_WORKSPACE_BYTES,), torch.uint8),
    )
    max_decode_tokens = 0
    if cfg is not None:
        max_decode_tokens = min(
            cfg.scheduler_config.max_num_seqs,
            cfg.scheduler_config.max_num_batched_tokens,
        ) * (1 + cfg.num_speculative_tokens)
    logits_bytes = max(
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024,
        max_decode_tokens
        * max(local_logits_width(max_model_len, dcp_world, dcp_interleave), 1)
        * 4,
    )
    logits = torch.empty(logits_bytes, dtype=torch.uint8, device=device)
    if dcp_world > 1:
        max_rows = MERGE_ROWS
        if cfg is not None:
            max_rows = max(max_decode_tokens, cfg.scheduler_config.max_num_batched_tokens)
        reserve_merge_peak(topk_tokens, dcp_world, max_rows, device)
    del logits


def prefill_logits_out(
    rows: int, width: int, max_seqlen_k: int, world: int, device: torch.device
) -> torch.Tensor | None:
    """The ``[rows, width]`` fp32 view the prefill scorer writes, in a buffer of
    ``prefill_logits_bytes`` that lives as long as the view (one row slice).
    None with the switch off: the scorer allocates its exact size."""
    import vllm.envs as envs

    if world <= 1 or not envs.MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH:
        return None
    cap = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    size = prefill_logits_bytes(rows, width, max_seqlen_k, cap)
    buf = torch.empty(size // 4, dtype=torch.float32, device=device)
    return buf[: rows * width].view(rows, width)


def _prefill(
    meta,
    kv_cache: torch.Tensor,
    q8: torch.Tensor,
    w: torch.Tensor,
    topk_tokens: int,
    topk_indices_buffer: torch.Tensor,
    dcp: tuple[int, int, int] = (0, 1, 1),
    all_gather=None,
    payload: torch.Tensor | None = None,
    payload_sink=None,
) -> bool:
    """Prefill chunks. Under DCP (`dcp` = (rank, world, interleave)) the chunk
    bounds are this rank's local ones; every rank walks the same chunks and
    row slices (both are planned from rank-independent sizes) and merges each
    slice, sending padding where it holds no keys. ``payload`` (phase A query
    bytes) rides the first merge into ``payload_sink``; returns whether it
    was sent (False if no merge ran)."""
    from vllm import _custom_ops as ops
    from vllm.v1.attention.backends.mla.indexer import dense_logits_rows
    from vllm.v1.worker.workspace import current_workspace_manager

    prefill = meta.prefill
    assert prefill.shardq_gather_indices is None, "sm_8x indexer: no ShardQ"
    chunks = prefill.chunks
    dcp_rank, dcp_world, dcp_interleave = dcp
    rows_max = max(c.max_local_total_seq_lens for c in chunks)
    sent = False
    # The gathered keys are reused by every row slice of a chunk (and by a
    # chunk with skip_kv_gather): the top-k scratch is reserved beside them,
    # as the profile reservation does, so its per-launch zeroing never
    # reaches them.
    k_all, s_all, topk_ws = current_workspace_manager().get_simultaneous(
        ((rows_max, INDEX_HEAD_DIM), torch.uint8),
        ((rows_max, 4), torch.uint8),
        ((TOPK_WORKSPACE_BYTES,), torch.uint8),
    )
    for chunk in chunks:
        assert chunk.pcp_deinterleave_idx is None, "sm_8x indexer: no PCP"
        row_start, row_end = chunk.token_start, chunk.token_end
        if row_end <= row_start:
            continue  # the rows stay -1 (the same on every DCP rank)
        has_keys = chunk.local_total_seq_lens > 0
        if not has_keys and dcp_world == 1:
            continue  # the rows stay -1
        k_codes = k_all[: chunk.max_local_total_seq_lens]
        k_scale = s_all[: chunk.max_local_total_seq_lens]
        if has_keys and not chunk.skip_kv_gather:
            assert chunk.local_cu_seq_lens is not None
            ops.cp_gather_indexer_k_quant_cache(
                kv_cache, k_codes, k_scale, chunk.block_table, chunk.local_cu_seq_lens
            )
        k_scale_f32 = k_scale.view(torch.float32).reshape(-1)
        width = prefill_width(chunk.max_seqlen_k, dcp_world, dcp_interleave)
        dense_rows = dense_logits_rows(width)
        _note_prefill_slices(row_end - row_start, width, dense_rows)
        for sub in range(0, row_end - row_start, dense_rows):
            rows = slice(sub, min(sub + dense_rows, row_end - row_start))
            tokens = slice(row_start + rows.start, row_start + rows.stop)
            out = topk_indices_buffer[tokens, :topk_tokens]
            logits = None
            if has_keys:
                ks = chunk.cu_seqlen_ks[rows]
                ke = chunk.cu_seqlen_ke[rows]
                logits = fp8_mqa_logits_sm86(
                    q8[tokens],
                    (k_codes, k_scale_f32),
                    w[tokens],
                    ks,
                    ke,
                    width,
                    out=prefill_logits_out(
                        ks.shape[0], width, chunk.max_seqlen_k, dcp_world, q8.device
                    ),
                )
                indexer_topk(
                    logits,
                    ke - ks,
                    out,
                    topk_tokens,
                    width,
                    workspace=topk_ws,
                )
            if dcp_world > 1:
                # Local columns are request-relative local positions.
                if merge_dcp_topk(
                    logits, out, topk_tokens, dcp_rank, dcp_world, dcp_interleave,
                    all_gather, None if sent else payload, payload_sink,
                ):  # fmt: skip
                    sent = True
            del logits
    return sent


def _decode(
    meta,
    kv_cache: torch.Tensor,
    q8: torch.Tensor,
    w: torch.Tensor,
    topk_tokens: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    dcp: tuple[int, int, int] = (0, 1, 1),
    all_gather=None,
    payload: torch.Tensor | None = None,
    payload_sink=None,
) -> bool:
    """Decode rows. Under DCP the builder hands each rank per-row local
    bounds (localized after the spec expansion) and its local block table:
    the logits cover the local shard, then the candidates are merged."""
    decode = meta.decode
    dcp_rank, dcp_world, dcp_interleave = dcp
    if dcp_world == 1:
        assert decode.global_seq_lens is None, "DCP metadata on a DCP=1 indexer"
    else:
        assert decode.global_seq_lens is not None, (
            "sm_8x indexer under DCP needs the builder's localized decode bounds"
        )
    num_decode_tokens = meta.num_decode_tokens
    decode_lens = decode.decode_lens
    num_reqs = decode_lens.shape[0]
    num_heads = q8.shape[1]
    if num_reqs == 0 or num_decode_tokens == 0:
        return False

    if decode.seq_lens.ndim == 2:
        next_n = decode.seq_lens.shape[1]
    elif getattr(decode, "write_max_decode_len", 0):
        next_n = int(decode.write_max_decode_len)
    elif not decode.requires_padding and num_decode_tokens % num_reqs == 0:
        next_n = num_decode_tokens // num_reqs
    else:
        raise RuntimeError(
            "NemoChonk sm_8x indexer decode requires 2D decode.seq_lens or "
            "write_max_decode_len for ragged batches (no device->host sync)"
        )

    padded = decode.requires_padding or (num_decode_tokens != num_reqs * next_n)
    query_start_loc = getattr(decode, "query_start_loc", None)
    if padded:
        if query_start_loc is None:
            query_start_loc = torch.zeros(
                num_reqs + 1, dtype=torch.int32, device=decode_lens.device
            )
            torch.cumsum(decode_lens, dim=0, out=query_start_loc[1:])
        q_dec, w_dec = pack_ragged_qw_sm86(
            q8[:num_decode_tokens],
            w[:num_decode_tokens],
            query_start_loc,
            num_reqs,
            next_n,
        )
    else:
        q_dec = q8[:num_decode_tokens].reshape(num_reqs, next_n, *q8.shape[1:])
        w_dec = w[:num_decode_tokens].reshape(num_reqs * next_n, num_heads).contiguous()

    batch = num_reqs
    rows = batch * next_n
    seq_lens = decode.seq_lens[:batch]
    if seq_lens.numel() == rows:
        # Per-row lengths ([B, next_n] native spec decode, or [B, 1]).
        context_lens = seq_lens.reshape(batch, next_n)
        row_ends = context_lens.reshape(-1)
    else:
        # Per-request lengths: row j of request r (decode_len d_r) sees
        # len - d_r + j + 1 for j < d_r, and 0 for inactive slots j >= d_r.
        # Global positions only: under DCP the builder localizes each row's
        # bound itself (P0-b), so per-request lengths are refused there.
        assert dcp_world == 1 or next_n == 1, (
            "sm_8x indexer under DCP needs per-row decode bounds"
        )
        req_seq_lens = seq_lens.reshape(-1)[:batch].to(torch.int32)
        d_lens = decode_lens[:batch].to(torch.int32)
        offs = torch.arange(next_n, dtype=torch.int32, device=q8.device)
        active = offs.unsqueeze(0) < d_lens.unsqueeze(1)
        row_lens = ((req_seq_lens - d_lens + 1).unsqueeze(1) + offs).clamp_(min=0)
        context_lens = torch.where(
            active, row_lens, torch.zeros((), dtype=torch.int32, device=q8.device)
        )
        row_ends = context_lens.reshape(-1)
    # Under DCP a row scores only its rank's shard: local widths.
    width_cap = local_logits_width(max_model_len, dcp_world, dcp_interleave)
    max_seq_len = local_logits_width(meta.max_seq_len, dcp_world, dcp_interleave)
    logits = fp8_paged_mqa_logits_sm86(
        q_dec,
        kv_cache,
        w_dec,
        context_lens.to(torch.int32),
        decode.block_table[:batch],
        width_cap,
        # Width from the batch's longest sequence (a capture passes
        # max_model_len here, so graph shapes stay fixed per capture size);
        # the kernel's work follows the device lengths either way.
        max_seq_len=max_seq_len,
    )
    sent = False
    if padded:
        assert query_start_loc is not None
        out = torch.full((rows, topk_tokens), -1, dtype=torch.int32, device=q8.device)
        indexer_topk(logits, row_ends, out, topk_tokens, max_seq_len)
        if dcp_world > 1:
            sent = merge_dcp_topk(
                logits, out, topk_tokens, dcp_rank, dcp_world, dcp_interleave,
                all_gather, payload, payload_sink,
            )  # fmt: skip
        unpack_ragged_topk_sm86(
            out,
            query_start_loc,
            topk_indices_buffer[:, :topk_tokens],
            num_reqs,
            next_n,
        )
    else:
        out = topk_indices_buffer[:rows, :topk_tokens]
        indexer_topk(logits, row_ends, out, topk_tokens, max_seq_len)
        if dcp_world > 1:
            sent = merge_dcp_topk(
                logits, out, topk_tokens, dcp_rank, dcp_world, dcp_interleave,
                all_gather, payload, payload_sink,
            )  # fmt: skip
    return sent


def nemochonk_indexer_sm86(
    hidden_states: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    kv_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    weights_scale: float,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    dcp_rank: int = 0,
    dcp_world: int = 1,
    dcp_interleave: int = 1,
    attn_query: torch.Tensor | None = None,
    dcp_query_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """One indexer layer on sm_8x: key cache write, scores and top-k into
    `topk_indices_buffer` (request-relative token ids, -1 filled).

    Phase A (``DCP_COMM=a2a2``): with ``attn_query`` (this rank's
    sparse-MQA query heads) and ``dcp_query_buffer`` given, the query bytes
    ride the first candidate merge (one collective for both) and the gathered
    heads land in the buffer for the attention call that follows; a call with
    no merge sends them in one all-gather of their own."""
    _require_persistent_topk(hidden_states.device, topk_tokens)
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        # Phase A (a2a2) beside the merge peak: this rank's query bytes, a
        # contiguous copy of them in the packed send, and the gathered bytes
        # (N x) until they are stored; the merge budget covers the keys.
        phase_a = None
        if dcp_world > 1 and dcp_query_buffer is not None:
            per_rank = dcp_query_buffer.numel() * dcp_query_buffer.element_size()
            phase_a = torch.empty(
                per_rank // dcp_world * (2 + dcp_world),
                dtype=torch.uint8,
                device=hidden_states.device,
            )
        _reserve_profile_memory(
            hidden_states.device,
            max_model_len,
            total_seq_lens,
            topk_tokens,
            dcp_world,
            dcp_interleave,
        )
        del phase_a
        return topk_indices_buffer
    meta = attn_metadata[_resolve_layer_name(k_cache_prefix)]
    slot_mapping = meta.slot_mapping
    num_tokens = slot_mapping.shape[0]
    assert kv_cache.dtype == torch.uint8 and kv_cache.numel() > 0, (
        "NemoChonk sm_8x indexer needs the bound FP8 (uint8) key cache"
    )
    if num_tokens:
        indexer_k_norm_cache_write_sm86(
            k[:num_tokens],
            ln_weight,
            ln_bias,
            ln_eps,
            kv_cache,
            slot_mapping,
            k_amax_floor,
        )
    topk_indices_buffer[: hidden_states.shape[0]] = -1
    if mtp_prefill_kv.active():
        return topk_indices_buffer  # the keys are written; nothing reads the ids
    q8, w = indexer_q_quant_sm86(q, weights, weights_scale, q_amax_floor)
    dcp = (dcp_rank, dcp_world, dcp_interleave)
    all_gather = dcp_all_gather() if dcp_world > 1 else None
    exchange, payload, sink, sent = None, None, None, False
    if dcp_world > 1 and attn_query is not None and dcp_query_buffer is not None:
        exchange = exchange_for(dcp_query_buffer)
        q_rows = attn_query.shape[0]
        if exchange is not None and exchange.fits(q_rows):
            payload = exchange.payload(attn_query)
            sink = lambda g, _ex=exchange, _n=q_rows: _ex.store(g, _n)  # noqa: E731
        elif exchange is not None:
            exchange.rows = -1  # past the buffer: the attention's stock gather
            exchange = None
    if meta.prefill is not None and meta.prefill.chunks:
        sent = _prefill(
            meta, kv_cache, q8, w, topk_tokens, topk_indices_buffer, dcp, all_gather,
            payload, sink,
        )  # fmt: skip
    if meta.num_decodes > 0 and meta.decode is not None:
        sent |= _decode(
            meta, kv_cache, q8, w, topk_tokens, max_model_len, topk_indices_buffer,
            dcp, all_gather, None if sent else payload, sink,
        )  # fmt: skip
    if exchange is not None and not sent:
        # No merge ran this call (same on every rank): the query alone.
        exchange.store(all_gather(payload).view(dcp_world, -1), q_rows)
    return topk_indices_buffer


def nemochonk_indexer_sm86_fake(
    hidden_states: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    ln_eps: float,
    kv_cache: torch.Tensor,
    k_cache_prefix: LayerNameType,
    weights_scale: float,
    q_amax_floor: float,
    k_amax_floor: float,
    topk_tokens: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    dcp_rank: int = 0,
    dcp_world: int = 1,
    dcp_interleave: int = 1,
    attn_query: torch.Tensor | None = None,
    dcp_query_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    return topk_indices_buffer


direct_register_custom_op(
    op_name="merlin_nemochonk_indexer_sm86",
    op_func=nemochonk_indexer_sm86,
    mutates_args=["kv_cache", "topk_indices_buffer", "dcp_query_buffer"],
    fake_impl=nemochonk_indexer_sm86_fake,
)
