# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Sparse MQA (one KV head, head dim 256) for sm_86, BF16 and FP8 KV.

Ported from Mistral5-NemoChonk-Preview @16916ca8d8
`vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_triton.py` and
`sparse_mqa_fp8_cache.py` (Apache-2.0; the same files are in vLLM PR #75326).

Upstream's FP8 kernels view the cache as `float8_e4m3fn` and cast with
`.to(tl.float8e4nv)`, which Triton rejects below SM89. Here the cache stays
`uint8` and E4M3 is decoded / encoded with integer ops
(`vllm.merlin.inkling2_fp8kv_sw`), bit-exact with the SM89+ conversions, so
the FP8 rows written here are byte-identical to upstream's and every score is
the same BF16 x BF16 product upstream computes after its exact FP8 -> BF16
upcast.

Row format (`FP8_ROW_BYTES` = 528 per token):
`[K e4m3 (256) | V e4m3 (256) | 4 fp32 power-of-two scales (K0 K1 V0 V1)]`,
one scale per 128 values. BF16 rows are `[K (256) | V (256)]`.

Other changes against upstream: one kernel per path (split and final share
the body, `SPLIT` constexpr), `num_stages=1` and `BLOCK_N=32` by default so
the K/V tiles of a 256-dim head stay inside sm_86's 99 KiB of shared memory
(untested on the GPU yet: the block sizes are the first microbench knob),
and no PDL.
"""

import math
import os

import torch

from vllm.logger import init_logger
from vllm.merlin.nemochonk.e4m3 import e4m3_to_f32_sw, f32_to_e4m3
from vllm.merlin.stand_down import stand_down
from vllm.triton_utils import LOG2E, LOGE2, tl, triton

logger = init_logger(__name__)

FP8_ROW_BYTES = 528
HEAD_DIM = 256
GROUP = 128
_MAX_NUM_HEADS = 128
_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256
# sm_86 defaults (see module docstring); keyword-overridable per call.
DEFAULT_BLOCK_N = 32
DEFAULT_NUM_STAGES = 1
# Opt-in BLOCK_N=64 for FP8 h_q=64 (GitHub #68, brandon-nuttall, Apache-2.0).
# Active only when MERLIN_NEMOCHONK_SPARSE_MQA_BN64=1 on sm_86.
SPARSE_MQA_BN64_ENV = "MERLIN_NEMOCHONK_SPARSE_MQA_BN64"
_BN64_BLOCK_N = 64
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
# MMA operand type: BF16 on the GPU. Triton's CPU interpreter computes BF16
# tl.dot wrongly (Triton 3.8 + numpy 2.4: garbage), so interpreted tests
# multiply the same BF16-exact values in fp32.
MMA_TY = tl.float32 if _INTERPRET else tl.bfloat16


def _is_sm86(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major == 8 and minor == 6


def sparse_mqa_bn64_enabled(device: torch.device | None = None) -> bool:
    """True when MERLIN_NEMOCHONK_SPARSE_MQA_BN64=1 on sm_86 outside
    TRITON_INTERPRET. Logs one ACTIVE proof line (scope='process') when active
    and calls stand_down once when explicitly set on an unsupported device."""
    import vllm.envs as envs

    if not envs.MERLIN_NEMOCHONK_SPARSE_MQA_BN64:
        return False
    instead = f"BLOCK_N={DEFAULT_BLOCK_N}"
    if _INTERPRET:
        stand_down(
            logger,
            SPARSE_MQA_BN64_ENV,
            "TRITON_INTERPRET=1 does not enable the sm_86 BLOCK_N=64 path",
            instead,
        )
        return False
    if device is not None and device.type != "cuda":
        stand_down(
            logger,
            SPARSE_MQA_BN64_ENV,
            "tensor is not on CUDA",
            instead,
            detail=f"device={device}",
        )
        return False
    if not _is_sm86(device):
        cap = "unavailable"
        if torch.cuda.is_available():
            try:
                major, minor = torch.cuda.get_device_capability(device)
                cap = f"sm_{major}{minor}"
            except Exception:
                cap = "unknown"
        stand_down(
            logger,
            SPARSE_MQA_BN64_ENV,
            "requires an sm_86 CUDA device",
            instead,
            detail=cap,
        )
        return False
    logger.info_once(
        "NemoChonk sm_86 sparse MQA BLOCK_N=64 ACTIVE "
        "(%s=1; applied when is_fp8=True and block_h=64; else BLOCK_N=%d)",
        SPARSE_MQA_BN64_ENV,
        DEFAULT_BLOCK_N,
        scope="process",
    )
    return True


def resolve_block_n(
    is_fp8: bool,
    block_h: int,
    device: torch.device | None = None,
    block_n: int | None = None,
) -> int:
    """Resolve sparse_mqa BLOCK_N, preserving explicit caller overrides."""
    if block_n is not None:
        return block_n
    if is_fp8 and block_h == 64 and sparse_mqa_bn64_enabled(device):
        return _BN64_BLOCK_N
    if is_fp8 and block_h != 64:
        import vllm.envs as envs

        if envs.MERLIN_NEMOCHONK_SPARSE_MQA_BN64:
            stand_down(
                logger,
                SPARSE_MQA_BN64_ENV,
                "needs more than 32 attention heads per card",
                f"BLOCK_N={DEFAULT_BLOCK_N}",
                detail=f"head tile {block_h}",
            )
    return DEFAULT_BLOCK_N


def resolve_num_stages(block_h: int, device: torch.device | None = None) -> int:
    """Pipeline stages of sparse_mqa when the caller names none.

    Two stages (brandon-nuttall, GitHub #67, Apache-2.0) gain 1 to 5 % with 64
    heads per card, but lose 1.6 % on long prompts with 32. NemoChonk 95B has
    8 or 16 and keeps one stage."""
    from vllm.merlin.nemochonk.indexer_sm86 import (
        _F16_SPARSE_MQA_NUM_STAGES,
        indexer_f16_enabled,
    )

    if block_h == 64 and indexer_f16_enabled(device):
        return _F16_SPARSE_MQA_NUM_STAGES
    return DEFAULT_NUM_STAGES


# ------------------------------------------------------------------ writer


@triton.jit
def _write_fp8_rows_sm86_kernel(
    key_ptr,
    value_ptr,
    key_stride,
    value_stride,
    cache_ptr,
    block_stride,
    slot_mapping_ptr,
    block_size,
    amax_floor,
    HEAD_SIZE: tl.constexpr,
    GRP: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_mapping_ptr + token).to(tl.int64)
    if slot < 0:
        return
    row = cache_ptr + (slot // block_size) * block_stride + (slot % block_size) * ROW_BYTES
    scales = (row + 2 * HEAD_SIZE).to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, GRP)
    for part in tl.static_range(2):
        if part == 0:
            src = key_ptr + token * key_stride
        else:
            src = value_ptr + token * value_stride
        for group in tl.static_range(HEAD_SIZE // GRP):
            x = tl.load(src + group * GRP + cols).to(tl.float32)
            amax = tl.maximum(tl.max(tl.abs(x), axis=0), amax_floor)
            scale = amax / 448.0
            # Round the scale up to a power of two (upstream's bit trick).
            scale = ((scale.to(tl.uint32, bitcast=True) + 0x7FFFFF) & 0x7F800000).to(
                tl.float32, bitcast=True
            )
            quant_scale = tl.where(scale == 0.0, 0.0, 1.0 / scale)
            q = tl.clamp(x * quant_scale, -448.0, 448.0)
            tl.store(row + part * HEAD_SIZE + group * GRP + cols, f32_to_e4m3(q))
            tl.store(scales + part * (HEAD_SIZE // GRP) + group, scale)


def write_fp8_rows_sm86(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 0.0,
) -> None:
    """Quantize `key`/`value` ([tokens, 256], 16-bit) into 528-byte rows of
    `cache` ([blocks, block_size, 528] uint8) at `slot_mapping` (-1 skips)."""
    assert math.isfinite(scale_floor) and scale_floor >= 0.0
    assert cache.dtype == torch.uint8 and cache.shape[-1] == FP8_ROW_BYTES
    assert cache.stride(1) == FP8_ROW_BYTES and cache.stride(2) == 1
    assert key.shape[-1] == value.shape[-1] == HEAD_DIM
    key, value = key.reshape(-1, HEAD_DIM), value.reshape(-1, HEAD_DIM)
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    _write_fp8_rows_sm86_kernel[(num_tokens,)](
        key,
        value,
        key.stride(0),
        value.stride(0),
        cache,
        cache.stride(0),
        slot_mapping,
        cache.shape[1],
        448.0 * float(scale_floor),
        HEAD_SIZE=HEAD_DIM,
        GRP=GROUP,
        ROW_BYTES=FP8_ROW_BYTES,
        num_warps=1,
    )


# --------------------------------------------------------------- attention


@triton.jit
def _online_softmax_update(qk, mask_h, mask_kv, e_max, e_sum):
    """Exact online-softmax step in base 2 (upstream, unchanged)."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0)
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


# Credit: brandon-nuttall (GitHub #67, Apache-2.0).
@triton.jit(do_not_specialize=["topk_length_ptr", "seq_kv", "h_q", "index_topk", "sm_scale_log2"])
def _sparse_mqa_sm86_kernel(
    q_ptr,
    kv_ptr,
    indices_ptr,
    topk_length_ptr,
    out_ptr,
    out_lse_ptr,
    out_max_ptr,
    seq_kv,
    h_q,
    index_topk,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_indices_token,
    stride_out_token,
    stride_out_head,
    stride_out_split,
    stride_lse_token,
    stride_lse_head,
    stride_lse_split,
    sm_scale_log2,
    IS_FP8: tl.constexpr,
    SPLIT: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRP: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
    MMA: tl.constexpr,
):
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    split_id = tl.program_id(2)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)
    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    offs_g = tl.arange(0, GRP)
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0).to(MMA)
    q1 = tl.load(q_base + (GRP + offs_g)[None, :], mask=mask_h[:, None], other=0.0).to(MMA)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GRP], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GRP], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token
        if IS_FP8:
            sbase = (kv_ptr + row_offs + 4 * GRP).to(tl.pointer_type(tl.float32))
            sk0 = tl.load(sbase, mask=mask_kv, other=0.0)
            sk1 = tl.load(sbase + 1, mask=mask_kv, other=0.0)
            sv0 = tl.load(sbase + 2, mask=mask_kv, other=0.0)
            sv1 = tl.load(sbase + 3, mask=mask_kv, other=0.0)
            k0 = e4m3_to_f32_sw(
                tl.load(kv_ptr + row_offs[None, :] + offs_g[:, None], mask=mask_kv[None, :], other=0)
            ).to(MMA)
            k1 = e4m3_to_f32_sw(
                tl.load(
                    kv_ptr + row_offs[None, :] + (GRP + offs_g)[:, None],
                    mask=mask_kv[None, :],
                    other=0,
                )
            ).to(MMA)
            qk = (tl.dot(q0, k0) * sk0[None, :] + tl.dot(q1, k1) * sk1[None, :]) * sm_scale_log2
        else:
            k0 = tl.load(kv_ptr + row_offs[None, :] + offs_g[:, None], mask=mask_kv[None, :], other=0.0)
            k1 = tl.load(
                kv_ptr + row_offs[None, :] + (GRP + offs_g)[:, None], mask=mask_kv[None, :], other=0.0
            )
            qk = (tl.dot(q0, k0.to(MMA)) + tl.dot(q1, k1.to(MMA))) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(qk, mask_h, mask_kv, e_max, e_sum)
        if IS_FP8:
            v0 = e4m3_to_f32_sw(
                tl.load(
                    kv_ptr + row_offs[:, None] + (2 * GRP + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0,
                )
            ).to(MMA)
            v1 = e4m3_to_f32_sw(
                tl.load(
                    kv_ptr + row_offs[:, None] + (3 * GRP + offs_g)[None, :],
                    mask=mask_kv[:, None],
                    other=0,
                )
            ).to(MMA)
            acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(MMA), v0)
            acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(MMA), v1)
        else:
            v0 = tl.load(
                kv_ptr + row_offs[:, None] + (2 * GRP + offs_g)[None, :], mask=mask_kv[:, None], other=0.0
            )
            v1 = tl.load(
                kv_ptr + row_offs[:, None] + (3 * GRP + offs_g)[None, :], mask=mask_kv[:, None], other=0.0
            )
            pb = p.to(MMA)
            acc0 = acc0 * re_scale[:, None] + tl.dot(pb, v0.to(MMA))
            acc1 = acc1 * re_scale[:, None] + tl.dot(pb, v1.to(MMA))

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    o0 = tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0)
    o1 = tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0)
    out_base = (
        out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head + split_id * stride_out_split
    )
    tl.store(out_base + offs_g[None, :], o0.to(out_ptr.dtype.element_ty), mask=mask_h[:, None])
    tl.store(out_base + (GRP + offs_g)[None, :], o1.to(out_ptr.dtype.element_ty), mask=mask_h[:, None])
    # Natural-log LSE; an empty row is +inf (final) or -inf (split partial).
    empty_lse = -float("inf") if SPLIT else float("inf")
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, empty_lse)
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head + split_id * stride_lse_split
    tl.store(out_lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(out_max_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(do_not_specialize=["h_q"])
def _sparse_mqa_merge_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    mid_max_ptr,
    out_ptr,
    max_logits_ptr,
    lse_ptr,
    h_q,
    stride_mid_token,
    stride_mid_head,
    stride_mid_split,
    stride_mlse_token,
    stride_mlse_head,
    stride_mlse_split,
    stride_out_token,
    stride_out_head,
    stride_lse_token,
    stride_lse_head,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DV_TILE: tl.constexpr,
):
    """Merge split partials (upstream's merge kernel, unchanged)."""
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cur_dv_tile = tl.program_id(2)
    mask_h = cur_head < h_q
    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)
    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)
    mid_base = mid_out_ptr + cur_q * stride_mid_token + cur_head[:, None] * stride_mid_head
    mlse_base = cur_q * stride_mlse_token + cur_head * stride_mlse_head
    for s in tl.static_range(NUM_KV_SPLITS):
        tv = tl.load(mid_base + s * stride_mid_split + offs_dv[None, :], mask=mask_h[:, None], other=0.0)
        tlogic = tl.load(mid_lse_ptr + mlse_base + s * stride_mlse_split, mask=mask_h, other=-float("inf"))
        tmax = tl.load(mid_max_ptr + mlse_base + s * stride_mlse_split, mask=mask_h, other=-float("inf"))
        max_l = tl.maximum(max_l, tmax)
        n_e_max = tl.maximum(tlogic, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        old_scale = tl.exp(e_max - safe_max)
        exp_logic = tl.exp(tlogic - safe_max)
        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
        e_sum = e_sum * old_scale + exp_logic
        e_max = n_e_max
    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    tl.store(
        out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head + offs_dv[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(out_ptr.dtype.element_ty),
        mask=mask_h[:, None],
    )
    if cur_dv_tile == 0:
        lse = tl.where(has_valid, e_max + tl.log(e_sum_safe), float("inf"))
        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
        tl.store(lse_ptr + lse_off, lse, mask=mask_h)
        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


def choose_num_kv_splits(num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int) -> int:
    """Upstream's split heuristic (decode parallelism), unchanged."""
    baseline = num_tokens * num_head_groups
    if baseline <= 0 or index_topk <= _MIN_TOPK_PER_SPLIT:
        return 1
    max_useful = min(
        triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT)),
        max(_KV_SPLITS_CANDIDATES),
    )
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (baseline * num_splits < 2 * sm_count and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT)
    ):
        num_splits *= 2
    return num_splits


def _block_h_for(num_heads: int) -> int:
    # tl.dot needs M >= 16 on sm_80/86.
    return min(64, max(16, triton.next_power_of_2(num_heads)))


_WARMED_SPLITS: set[tuple] = set()


def _runs_on_gpu(t: torch.Tensor) -> bool:
    return t.is_cuda and not torch.cuda.is_current_stream_capturing()


def reachable_num_splits(h_q: int, index_topk: int, sm_count: int) -> list[int]:
    """Every split count a batch of any size can get."""
    groups = triton.cdiv(h_q, _block_h_for(h_q))
    return sorted({choose_num_kv_splits(n, groups, index_topk, sm_count) for n in range(1, 2 * sm_count + 1)})


def warm_split_variants(q, kv, indices, sm_scale, topk_length, *, block_n, num_stages, sm_count) -> list[int]:
    """Run the batch's first token with every reachable split count, once per layout. Each count is a kernel
    of its own, picked from the batch's token count: without this the first small batch loads one while
    serving, when a long prompt may have left no memory for it."""
    if block_n is None:
        block_n = resolve_block_n(kv.dtype == torch.uint8, _block_h_for(q.shape[1]), q.device)
    key = (q.device, q.shape[1], q.stride(0), q.stride(1), kv.dtype, kv.stride(0), indices.shape[2], indices.stride(0),
           topk_length is not None, block_n, num_stages, sm_count)
    if key in _WARMED_SPLITS:
        return []
    _WARMED_SPLITS.add(key)
    splits = reachable_num_splits(q.shape[1], indices.shape[2], sm_count)
    for n in splits:
        sparse_mqa_fwd_sm86(
            q[:1], kv, indices[:1], sm_scale, None if topk_length is None else topk_length[:1], num_splits=n,
            block_n=block_n, num_stages=num_stages, sm_count=sm_count,
        )  # fmt: skip
    return splits


def sparse_mqa_fwd_sm86(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    *,
    block_n: int | None = None,
    num_stages: int | None = None,
    sm_count: int = 82,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse MQA over the KV rows that `indices` selects.

    Args:
        q: [tokens, heads, 256] BF16.
        kv: [rows, 1, 512] BF16 `[K | V]`, or [rows, 1, 528] uint8 FP8 rows.
        indices: [tokens, 1, topk] int32 row ids; -1 / out of range are masked.
        sm_scale: softmax scale.
        topk_length: optional [tokens] int32, valid prefix of each index row.
        out: optional [tokens, heads, 256] output buffer.
        num_splits: KV splits (None picks upstream's heuristic for `sm_count`,
            82 = RTX 3090).
        block_n: key tile width (None selects 64 when
            `MERLIN_NEMOCHONK_SPARSE_MQA_BN64=1` on sm_86 with FP8 KV and
            `block_h == 64`, else `DEFAULT_BLOCK_N=32`).
        num_stages: pipeline stages (None selects 2 when
            `MERLIN_NEMOCHONK_INDEXER_F16=1` on sm_86, else
            `DEFAULT_NUM_STAGES=1`).

    Returns:
        (out, max_logits, lse), natural-log LSE with +inf on empty rows, as
        upstream's `triton_sparse_mqa_(fp8_)fwd`.
    """
    assert q.ndim == 3 and kv.ndim == 3 and indices.ndim == 3
    assert q.dtype == torch.bfloat16
    s_q, h_q, d = q.shape
    assert d == HEAD_DIM and 1 <= h_q <= _MAX_NUM_HEADS
    assert kv.shape[1] == 1, "MQA: one KV head"
    assert indices.shape[0] == s_q and indices.shape[1] == 1
    assert q.stride(-1) == 1 and kv.stride(-1) == 1 and indices.stride(-1) == 1
    is_fp8 = kv.dtype == torch.uint8
    if is_fp8:
        assert kv.shape[2] == FP8_ROW_BYTES and kv.stride(0) % 4 == 0
    else:
        assert kv.dtype == torch.bfloat16 and kv.shape[2] == 2 * HEAD_DIM
    if out is None:
        out = torch.empty((s_q, h_q, HEAD_DIM), dtype=q.dtype, device=q.device)
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, max_logits, lse
    block_h = _block_h_for(h_q)
    if num_stages is None:
        num_stages = resolve_num_stages(block_h, q.device)
    # Credit: brandon-nuttall (GitHub #68, Apache-2.0).
    block_n = resolve_block_n(is_fp8, block_h, q.device, block_n)
    num_head_groups = triton.cdiv(h_q, block_h)
    index_topk = indices.shape[2]
    if num_splits is None or num_splits <= 0:
        if _runs_on_gpu(q):
            warm_split_variants(
                q, kv, indices, sm_scale, topk_length, block_n=block_n, num_stages=num_stages, sm_count=sm_count
            )
        num_splits = choose_num_kv_splits(s_q, num_head_groups, index_topk, sm_count)
    num_splits = min(num_splits, max(_KV_SPLITS_CANDIDATES))
    has_topk_length = topk_length is not None
    topk_arg = topk_length if has_topk_length else indices
    num_warps = 4 if block_h <= 32 else 8
    common = dict(
        IS_FP8=is_fp8,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        GRP=GROUP,
        HAS_TOPK_LENGTH=has_topk_length,
        LOGE2_VAL=LOGE2,
        MMA=MMA_TY,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    sm_scale_log2 = float(sm_scale) * LOG2E
    if num_splits == 1:
        _sparse_mqa_sm86_kernel[(s_q, num_head_groups, 1)](
            q, kv, indices, topk_arg, out, lse, max_logits,
            kv.shape[0], h_q, index_topk,
            q.stride(0), q.stride(1), kv.stride(0), indices.stride(0),
            out.stride(0), out.stride(1), 0,
            lse.stride(0), lse.stride(1), 0,
            sm_scale_log2,
            SPLIT=False, NUM_KV_SPLITS=1, **common,
        )  # fmt: skip
        return out, max_logits, lse
    mid_out = torch.empty((s_q, h_q, num_splits, HEAD_DIM), dtype=torch.float32, device=q.device)
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    _sparse_mqa_sm86_kernel[(s_q, num_head_groups, num_splits)](
        q, kv, indices, topk_arg, mid_out, mid_lse, mid_max,
        kv.shape[0], h_q, index_topk,
        q.stride(0), q.stride(1), kv.stride(0), indices.stride(0),
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        sm_scale_log2,
        SPLIT=True, NUM_KV_SPLITS=num_splits, **common,
    )  # fmt: skip
    _sparse_mqa_merge_kernel[(s_q, num_head_groups, HEAD_DIM // GROUP)](
        mid_out, mid_lse, mid_max, out, max_logits, lse, h_q,
        mid_out.stride(0), mid_out.stride(1), mid_out.stride(2),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        out.stride(0), out.stride(1), lse.stride(0), lse.stride(1),
        NUM_KV_SPLITS=num_splits, BLOCK_H=block_h, BLOCK_DV_TILE=GROUP, num_warps=4,
    )  # fmt: skip
    return out, max_logits, lse


# ------------------------------------------------------------------ gather


@triton.jit(do_not_specialize=["s_kv", "num_rows"])
def _gather_fp8_rows_sm86_kernel(
    kv_ptr, kv_row_stride, s_kv, rows_ptr, num_rows, out_ptr, out_row_stride, GRP: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    idx = tl.load(rows_ptr + row)
    valid = (idx >= 0) & (idx < s_kv)
    src = kv_ptr + idx.to(tl.int64) * kv_row_stride
    dst = out_ptr + row * out_row_stride
    cols = tl.arange(0, GRP)
    for g in tl.static_range(4):
        scale = tl.load((src + 4 * GRP + g * 4).to(tl.pointer_type(tl.float32)), mask=valid, other=0.0)
        vals = e4m3_to_f32_sw(tl.load(src + g * GRP + cols, mask=valid, other=0))
        tl.store(dst + g * GRP + cols, (vals * scale).to(tl.bfloat16))


def gather_fp8_rows_bf16_sm86(kv: torch.Tensor, rows: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Dequantize selected 528-byte rows into BF16 `[K | V]` rows (prefill
    workspace); rows outside `[0, kv.shape[0])` become zeros."""
    assert kv.ndim == 3 and kv.shape[1] == 1 and kv.shape[2] == FP8_ROW_BYTES and kv.dtype == torch.uint8
    assert rows.ndim == 1 and rows.dtype == torch.int32
    n = rows.shape[0]
    if out is None:
        out = torch.empty((n, 1, 2 * HEAD_DIM), dtype=torch.bfloat16, device=kv.device)
    if n:
        _gather_fp8_rows_sm86_kernel[(n,)](kv, kv.stride(0), kv.shape[0], rows, n, out, out.stride(0), GRP=GROUP, num_warps=2)
    return out


# --------------------------------------------------------- CPU references


def write_fp8_rows_ref(key: torch.Tensor, value: torch.Tensor, scale_floor: float = 0.0) -> torch.Tensor:
    """Torch reference of the 528-byte rows: [tokens, 528] uint8."""
    from vllm.merlin.inkling2_fp8kv_sw import encode_e4m3_ref

    rows = []
    for x in (key.float(), value.float()):
        g = x.reshape(-1, HEAD_DIM // GROUP, GROUP)
        amax = g.abs().amax(-1).clamp_min(448.0 * scale_floor)
        scale = amax / 448.0
        bits = (scale.view(torch.int32).to(torch.int64) + 0x7FFFFF) & 0x7F800000
        scale = bits.to(torch.int32).view(torch.float32)
        qs = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
        codes = encode_e4m3_ref((g * qs[..., None]).clamp(-448.0, 448.0))
        rows.append((codes.reshape(-1, HEAD_DIM), scale))
    (kc, ks), (vc, vs) = rows
    scales = torch.cat([ks, vs], dim=-1).contiguous().view(torch.uint8)
    return torch.cat([kc, vc, scales], dim=-1)


def decode_fp8_rows_ref(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[n, 528] uint8 -> (K, V) fp32 [n, 256] each."""
    from vllm.merlin.inkling2_fp8kv_sw import decode_e4m3_ref

    scales = rows[:, 2 * HEAD_DIM :].contiguous().view(torch.float32)
    vals = decode_e4m3_ref(rows[:, : 2 * HEAD_DIM]).reshape(-1, 4, GROUP) * scales[..., None]
    vals = vals.reshape(-1, 2 * HEAD_DIM)
    return vals[:, :HEAD_DIM], vals[:, HEAD_DIM:]


def sparse_mqa_ref(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor, sm_scale: float, topk_length=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp64 reference: q [T,H,256], k/v [S,256], indices [T,1,K]. Returns
    (out [T,H,256] fp32, lse [T,H] natural log, +inf on empty rows)."""
    t, h, _ = q.shape
    out = torch.zeros(t, h, HEAD_DIM, dtype=torch.float64)
    lse = torch.full((t, h), float("inf"), dtype=torch.float64)
    for i in range(t):
        idx = indices[i, 0].long()
        if topk_length is not None:
            idx = idx[: int(topk_length[i])]
        idx = idx[(idx >= 0) & (idx < k.shape[0])]
        if idx.numel() == 0:
            continue
        s = (q[i].double() @ k[idx].double().T) * sm_scale
        lse[i] = torch.logsumexp(s, dim=-1)
        out[i] = torch.softmax(s, dim=-1) @ v[idx].double()
    return out.float(), lse.float()
