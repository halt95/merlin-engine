# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: TP2 prefill all-reduce overlapped on copy engines with
compiled row-halves between undivided attentions (``MERLIN_MUSE_PREFILL_OVERLAP``,
strict 0/1, default off).

Design (v3):

* Attention runs ONCE over the entire undivided chunk ``[0:T]``, using the
  chunk's exact KV slot mappings, block tables, positions, prefix hits, and
  sliding windows. No request can ever read KV that another half has not
  written yet.
* Everything between two attentions is strictly row-wise independent and runs
  in two halves ``A = [0:mid]`` and ``B = [mid:T]`` (``mid = T // 2``):

    compute: o_A  o_B  | [wait 1A] MLP_A | [wait 1B] MLP_B | [wait 2A] qkvg+qk_A | [wait 2B] qkvg+qk_B | attn [0:T]
    copy:         1A     1B                2A                2B

* **Peer reads (v3):** a 3090 has no ``CU_STREAM_WAIT_VALUE_FLUSH``, so the
  driver does not promise that the peer's last bytes are visible when the wait
  on its flag ends. ``needs_volatile_peer_load`` then makes the block-end step
  read the peer half with ``ld.global.cv`` (``_fused_ar_block_end_cv``). That is
  not a proof: ``.cv`` re-reads system memory, and this buffer is card memory.
  Nor does it explain v2's difference from the normal path (2026-12-23): the
  host-memory transport, which reads no memory the peer wrote, had the same one.
  What does check it is ``self_test`` at start, and a comparison of the
  ranks in our own bench. One gain is certain from the code: both
  cards run the same block-end kernel instead of one Inductor tuned per card.
* **Fixed persistent workspace (v3 fix #2):** ``_OverlapWorkspace`` allocates
  ``q_buf``, ``k_buf``, ``v_buf``, ``gate_buf``, ``norm_buf``, and two
  persistent ``send_bufs`` once during ``warmup()`` and reuses them across
  every layer and every chunk (``~56 MiB`` at ``CHUNK=2048``, ``~112 MiB`` at
  ``CHUNK=4096``). ``qkvg[:, -q_size:]`` is copied into ``gate_buf`` inside
  ``_run_qk_rope_scatter`` and ``qkvg`` is deleted before attention. Partials
  are copied into ``send_bufs[slot]`` (guarded by ``_send_done_events[slot]``)
  so ``begin_exchange(..., pinned_src=True)`` never calls
  ``record_stream(copy_stream)`` on PyTorch caching-allocator blocks. In v2 those
  calls kept every sent half (13 MiB, four per layer) blocked until the copy had
  run, while the host was already queueing later layers: the card filled up and
  the MLP's own 40 and 20 MiB outputs failed to allocate. The MLP, attention and
  QKV outputs still come from PyTorch's pool, freed and reused layer by layer
  on this module's compute stream.
* **Phase-labeled timeline (v3 fix #3):** Every exchange carries a phase label
  (``L{i}_attn_A``, ``L{i}_attn_B``, ``L{i}_mlp_A``, ``L{i}_mlp_B``) recorded
  on ``trace_events`` so copy vs wait bottlenecks are attributed cleanly.
  All sizing derives from ``max_half_rows`` for seamless ``CHUNK=2048`` and
  ``CHUNK=4096`` operation.
* Row-wise norm + residual + local/peer add (when volatile reads are not
  needed) and QK-norm + RoPE + scatter run through shared ``torch.compile``
  Inductor graphs compiled once across all decoder layers before READY.
* Decode and verify steps (``T < MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS``,
  default 1024), CUDA graph captures, and PP > 1 never take this path:
  ``MuseGlimmerModel`` keeps its exact compiled graph, AOT cache key, and
  decode CUDA graphs unchanged.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.merlin import muse_rope_once
from vllm.merlin.muse_glimmer_kernels import (
    MAX_FUSED_BLOCK_END_COLS,
    dense_rotate,
    fused_gemma_block_end,
    sigmoid_mul,
    silu_and_mul_rotate,
)

try:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tldevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_PREFILL_OVERLAP"
MIN_TOKENS_ENV = "MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS"

_NUM_SLOTS = 2
_FULL_OFFSETS = (0, 8)
_EMPTY_OFFSETS = (16, 24)
_STAGE_FULL_OFFSETS = (32, 40)
_STAGE_EMPTY_OFFSETS = (48, 56)
_DATA_OFFSET = 256


class CopyEngineUnavailable(RuntimeError):
    """Copy-engine TP2 all-reduce cannot run in this configuration."""


@dataclass(slots=True)
class _ExchangeHandle:
    slot: int
    seq: int
    local: torch.Tensor
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    label: str = ""


class HalfExchangeTransport(Protocol):
    """Async half-chunk TP2 all-reduce interface (copy-engine GPU or CPU mock)."""

    def begin_exchange(self, partial: torch.Tensor, slot: int) -> _ExchangeHandle: ...

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor: ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# Peer-load Triton kernels for cards without CU_STREAM_WAIT_VALUE_FLUSH
# ---------------------------------------------------------------------------


def _ar_add_volatile_ref(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Reference elementwise ``out = local_part + peer_part`` in input dtype."""
    torch.add(local_part, peer_part, out=out)
    return out


def _gemma_rms_norm_tensor(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    w_f32 = weight.to(torch.float32) + 1.0
    return (x_f32 * torch.rsqrt(variance + eps) * w_f32).to(orig_dtype)


def _fused_ar_block_end_cv_ref(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    norm_out: torch.Tensor,
) -> None:
    """Bit-accurate reference for ``_fused_ar_block_end_cv`` (next pre-norm)."""
    x = local_part + peer_part
    norm1 = _gemma_rms_norm_tensor(x, w_post, eps_post)
    new_res = residual_inout + norm1
    residual_inout.copy_(new_res)
    norm_out.copy_(_gemma_rms_norm_tensor(new_res, w_pre, eps_pre))


def _fused_ar_block_end_last_cv_ref(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
) -> None:
    """Bit-accurate reference for ``_fused_ar_block_end_last_cv`` (final layer)."""
    x = local_part + peer_part
    norm1 = _gemma_rms_norm_tensor(x, w_post, eps_post)
    residual_inout.copy_(residual_inout + norm1)


if _TRITON_AVAILABLE:

    @triton.jit
    def _cv_rne_bf16_bits(v):
        bits = tl.where(
            v != v, tl.full((), 0x7FFF0000, tl.uint32), v.to(tl.uint32, bitcast=True)
        )
        rounded = (bits + (0x7FFF + ((bits >> 16) & 1))) >> 16
        return rounded.to(tl.uint16)

    @triton.jit
    def _cv_rne_bf16_in_fp32(v):
        return (_cv_rne_bf16_bits(v).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _cv_cast_to_dst(
        v,
        dst_dtype,
        OUT_BF16: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        if OUT_BF16 and (not USE_HW_BF16_CVT):
            return _cv_rne_bf16_bits(v).to(tl.bfloat16, bitcast=True)
        return v.to(dst_dtype)

    @triton.jit
    def _cv_round_in_fp32(
        v,
        OUT_BF16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        if OUT_BF16:
            if USE_HW_BF16_CVT:
                return v.to(tl.bfloat16).to(tl.float32)
            return _cv_rne_bf16_in_fp32(v)
        if OUT_FP16:
            return v.to(tl.float16).to(tl.float32)
        return v

    @triton.jit
    def _ar_add_volatile_kernel(
        local_ptr,
        peer_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        local_val = tl.load(local_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        peer_val = tl.load(
            peer_ptr + offs, mask=mask, other=0.0, cache_modifier=".cv"
        ).to(tl.float32)
        summed = _cv_cast_to_dst(
            local_val + peer_val,
            out_ptr.dtype.element_ty,
            OUT_BF16,
            USE_HW_BF16_CVT,
        )
        tl.store(out_ptr + offs, summed, mask=mask)

    @triton.jit
    def _fused_ar_block_end_cv_kernel(
        local_ptr,
        peer_ptr,
        res_ptr,
        w_post_ptr,
        w_pre_ptr,
        norm_out_ptr,
        n_rows,
        local_stride_m,
        peer_stride_m,
        res_stride_m,
        norm_out_stride_m,
        eps_post,
        eps_pre,
        N_COLS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_PRE_NORM: tl.constexpr,
        OUT_BF16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N_COLS
        row64 = row.to(tl.int64)
        cols64 = cols.to(tl.int64)
        n_cols_f32 = tl.full((), N_COLS, tl.float32)

        # 1. Coherent peer read bypassing stale L1/L2 (ld.global.cv) + local add,
        #    rounded once to activation dtype to match (local + peer).
        loc_f32 = tl.load(
            local_ptr + row64 * local_stride_m + cols64, mask=mask, other=0.0
        ).to(tl.float32)
        peer_f32 = tl.load(
            peer_ptr + row64 * peer_stride_m + cols64,
            mask=mask,
            other=0.0,
            cache_modifier=".cv",
        ).to(tl.float32)
        x_f32 = _cv_round_in_fp32(
            loc_f32 + peer_f32, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT
        )
        x_f32 = tl.where(mask, x_f32, 0.0)

        # 2. Post-norm: GemmaRMSNorm(x, w_post, eps_post), rounded to act dtype.
        sum1 = tl.sum(x_f32 * x_f32, axis=0)
        if USE_LIBDEVICE:
            var1 = tldevice.div_rn(sum1, n_cols_f32)
            inv_rms1 = tldevice.rsqrt(var1 + eps_post)
        else:
            var1 = (sum1 / n_cols_f32).to(tl.float32)
            inv_rms1 = (1.0 / tl.sqrt((var1 + eps_post).to(tl.float32))).to(tl.float32)
        w1 = tl.load(w_post_ptr + cols64, mask=mask, other=0.0).to(tl.float32) + 1.0
        n1_r = _cv_round_in_fp32(
            (x_f32 * inv_rms1) * w1, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT
        )

        # 3. Residual add in-place: residual += norm1 (in activation dtype).
        res_f32 = tl.load(
            res_ptr + row64 * res_stride_m + cols64, mask=mask, other=0.0
        ).to(tl.float32)
        new_res_f32 = res_f32 + n1_r
        new_res_dst = _cv_cast_to_dst(
            new_res_f32, res_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(
            res_ptr + row64 * res_stride_m + cols64,
            new_res_dst,
            mask=mask,
        )

        if HAS_PRE_NORM:
            # 4. Next pre-norm: GemmaRMSNorm(new_residual, w_pre, eps_pre).
            r_f32 = _cv_round_in_fp32(
                new_res_f32, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT
            )
            r_f32 = tl.where(mask, r_f32, 0.0)
            sum2 = tl.sum(r_f32 * r_f32, axis=0)
            if USE_LIBDEVICE:
                var2 = tldevice.div_rn(sum2, n_cols_f32)
                inv_rms2 = tldevice.rsqrt(var2 + eps_pre)
            else:
                var2 = (sum2 / n_cols_f32).to(tl.float32)
                inv_rms2 = (1.0 / tl.sqrt((var2 + eps_pre).to(tl.float32))).to(
                    tl.float32
                )
            w2 = tl.load(w_pre_ptr + cols64, mask=mask, other=0.0).to(tl.float32) + 1.0
            n2_dst = _cv_cast_to_dst(
                (r_f32 * inv_rms2) * w2,
                norm_out_ptr.dtype.element_ty,
                OUT_BF16,
                USE_HW_BF16_CVT,
            )
            tl.store(
                norm_out_ptr + row64 * norm_out_stride_m + cols64,
                n2_dst,
                mask=mask,
            )


def _ar_add_volatile(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Compute ``out = local_part + peer_part`` using ``ld.global.cv`` on
    ``peer_part`` when running on CUDA with Triton so stale L2 lines from a
    prior PCIe DMA write are never read."""
    if local_part.numel() == 0:
        return out
    if not (local_part.is_cuda and peer_part.is_cuda and out.is_cuda):
        return _ar_add_volatile_ref(local_part, peer_part, out)
    if not _TRITON_AVAILABLE:
        raise RuntimeError(
            f"{SWITCH}=1 requires Triton for volatile (.cv) peer loads when "
            "CU_STREAM_WAIT_VALUE_FLUSH is unsupported"
        )
    if not (
        local_part.is_contiguous()
        and peer_part.is_contiguous()
        and out.is_contiguous()
    ):
        raise ValueError("_ar_add_volatile requires contiguous CUDA tensors")
    from vllm.merlin.moe_rotation_fp32 import _is_triton_interpret, _use_hw_bf16_cvt

    n_elements = int(local_part.numel())
    block = 1024
    grid = ((n_elements + block - 1) // block,)
    is_interp = _is_triton_interpret()
    launch_kw = {} if is_interp else {"enable_fp_fusion": False}
    _ar_add_volatile_kernel[grid](
        local_part,
        peer_part,
        out,
        n_elements,
        BLOCK=block,
        OUT_BF16=local_part.dtype == torch.bfloat16,
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(local_part),
        num_warps=4,
        **launch_kw,
    )
    return out


def _as_2d_row_strided(t: torch.Tensor) -> tuple[int, int, int] | None:
    if t.ndim != 2 or t.stride(1) != 1:
        return None
    return int(t.shape[0]), int(t.shape[1]), int(t.stride(0))


def _can_use_triton_ar_block_end_cv(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor | None = None,
    norm_out: torch.Tensor | None = None,
) -> bool:
    if not (
        _TRITON_AVAILABLE
        and local_part.is_cuda
        and peer_part.is_cuda
        and residual_inout.is_cuda
        and local_part.shape == peer_part.shape == residual_inout.shape
        and local_part.dtype == peer_part.dtype == residual_inout.dtype
        and local_part.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and w_post.ndim == 1
        and w_post.shape[0] == local_part.shape[-1]
        and 0 < local_part.shape[-1] <= MAX_FUSED_BLOCK_END_COLS
        and _as_2d_row_strided(local_part) is not None
        and _as_2d_row_strided(peer_part) is not None
        and _as_2d_row_strided(residual_inout) is not None
    ):
        return False
    if w_pre is not None or norm_out is not None:
        if (
            w_pre is None
            or norm_out is None
            or norm_out.shape != local_part.shape
            or norm_out.dtype != local_part.dtype
            or w_pre.ndim != 1
            or w_pre.shape[0] != local_part.shape[-1]
            or _as_2d_row_strided(norm_out) is None
        ):
            return False
    return True


def _launch_fused_ar_block_end_cv(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor | None,
    eps_pre: float,
    norm_out: torch.Tensor | None,
) -> None:
    from vllm.merlin.moe_rotation_fp32 import _is_triton_interpret, _use_hw_bf16_cvt

    loc_layout = _as_2d_row_strided(local_part)
    peer_layout = _as_2d_row_strided(peer_part)
    res_layout = _as_2d_row_strided(residual_inout)
    assert loc_layout is not None and peer_layout is not None and res_layout is not None
    n_rows, n_cols, loc_stride_m = loc_layout
    _, _, peer_stride_m = peer_layout
    _, _, res_stride_m = res_layout
    if n_rows == 0 or n_cols == 0:
        return
    has_pre = w_pre is not None and norm_out is not None
    if has_pre:
        assert norm_out is not None and w_pre is not None
        out_layout = _as_2d_row_strided(norm_out)
        assert out_layout is not None
        _, _, norm_out_stride_m = out_layout
        w2 = w_pre if w_pre.is_contiguous() else w_pre.contiguous()
        out_arg = norm_out
    else:
        norm_out_stride_m = 0
        w2 = w_post
        out_arg = residual_inout
    w1 = w_post if w_post.is_contiguous() else w_post.contiguous()
    block_n = max(16, triton.next_power_of_2(n_cols))
    num_warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
    is_interp = _is_triton_interpret()
    launch_kw = {} if is_interp else {"enable_fp_fusion": False}
    _fused_ar_block_end_cv_kernel[(n_rows,)](
        local_part,
        peer_part,
        residual_inout,
        w1,
        w2,
        out_arg,
        n_rows,
        loc_stride_m,
        peer_stride_m,
        res_stride_m,
        norm_out_stride_m,
        float(eps_post),
        float(eps_pre),
        N_COLS=n_cols,
        BLOCK_N=block_n,
        HAS_PRE_NORM=has_pre,
        OUT_BF16=local_part.dtype == torch.bfloat16,
        OUT_FP16=local_part.dtype == torch.float16,
        USE_LIBDEVICE=local_part.is_cuda and not is_interp,
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(local_part),
        num_warps=num_warps,
        **launch_kw,
    )


def _fused_ar_block_end_cv(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    norm_out: torch.Tensor,
) -> None:
    if _can_use_triton_ar_block_end_cv(
        local_part, peer_part, residual_inout, w_post, w_pre, norm_out
    ):
        _launch_fused_ar_block_end_cv(
            local_part,
            peer_part,
            residual_inout,
            w_post,
            eps_post,
            w_pre,
            eps_pre,
            norm_out,
        )
        return
    if local_part.is_cuda and peer_part.is_cuda:
        raise RuntimeError(
            f"{SWITCH}=1: fused volatile (.cv) block-end kernel unavailable for "
            f"shape={tuple(local_part.shape)} dtype={local_part.dtype}"
        )
    _fused_ar_block_end_cv_ref(
        local_part,
        peer_part,
        residual_inout,
        w_post,
        eps_post,
        w_pre,
        eps_pre,
        norm_out,
    )


def _fused_ar_block_end_last_cv(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
) -> None:
    if _can_use_triton_ar_block_end_cv(
        local_part, peer_part, residual_inout, w_post
    ):
        _launch_fused_ar_block_end_cv(
            local_part,
            peer_part,
            residual_inout,
            w_post,
            eps_post,
            None,
            0.0,
            None,
        )
        return
    if local_part.is_cuda and peer_part.is_cuda:
        raise RuntimeError(
            f"{SWITCH}=1: fused volatile (.cv) final block-end kernel unavailable for "
            f"shape={tuple(local_part.shape)} dtype={local_part.dtype}"
        )
    _fused_ar_block_end_last_cv_ref(
        local_part, peer_part, residual_inout, w_post, eps_post
    )


# ---------------------------------------------------------------------------
# Preallocated persistent workspace
# ---------------------------------------------------------------------------


class _OverlapWorkspace:
    """Fixed workspace preallocated once during ``warmup()`` and reused across
    every layer and every prefill chunk. Layer outputs are not part of it."""

    def __init__(
        self,
        max_half_rows: int,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        allocate_reduced_buf: bool = False,
    ) -> None:
        if max_half_rows < 1 or hidden_size < 1 or q_size < 1 or kv_size < 1:
            raise ValueError(
                f"invalid workspace dims: max_half_rows={max_half_rows}, "
                f"hidden_size={hidden_size}, q_size={q_size}, kv_size={kv_size}"
            )
        self.max_half_rows = int(max_half_rows)
        self.max_tokens = 2 * self.max_half_rows
        self.hidden_size = int(hidden_size)
        self.q_size = int(q_size)
        self.kv_size = int(kv_size)
        self.dtype = dtype
        self.device = device
        self.q_buf = torch.empty(
            (self.max_tokens, self.q_size), dtype=dtype, device=device
        )
        self.k_buf = torch.empty(
            (self.max_tokens, self.kv_size), dtype=dtype, device=device
        )
        self.v_buf = torch.empty(
            (self.max_tokens, self.kv_size), dtype=dtype, device=device
        )
        self.gate_buf = torch.empty(
            (self.max_tokens, self.q_size), dtype=dtype, device=device
        )
        self.norm_buf = torch.empty(
            (self.max_half_rows, self.hidden_size), dtype=dtype, device=device
        )
        self.send_bufs = (
            torch.empty(
                (self.max_half_rows, self.hidden_size), dtype=dtype, device=device
            ),
            torch.empty(
                (self.max_half_rows, self.hidden_size), dtype=dtype, device=device
            ),
        )
        self.reduced_buf: torch.Tensor | None = (
            torch.empty(
                (self.max_half_rows, self.hidden_size), dtype=dtype, device=device
            )
            if allocate_reduced_buf
            else None
        )

    def nbytes(self) -> int:
        tensors: list[torch.Tensor] = [
            self.q_buf,
            self.k_buf,
            self.v_buf,
            self.gate_buf,
            self.norm_buf,
            self.send_bufs[0],
            self.send_bufs[1],
        ]
        if self.reduced_buf is not None:
            tensors.append(self.reduced_buf)
        return sum(t.numel() * t.element_size() for t in tensors)

    def matches(
        self,
        num_tokens: int,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> bool:
        half = (num_tokens + 1) // 2
        return (
            half <= self.max_half_rows
            and num_tokens <= self.max_tokens
            and self.hidden_size == hidden_size
            and self.q_size == q_size
            and self.kv_size == kv_size
            and self.dtype == dtype
            and self.device == device
        )


# ---------------------------------------------------------------------------
# CUDA helpers & TP2 transports
# ---------------------------------------------------------------------------


def _cuda_check(result: Any) -> Any:
    err, *rest = result if isinstance(result, tuple) else (result,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed with status {err}")
    return rest[0] if len(rest) == 1 else rest


def _device_bytes(ptr: int, nbytes: int) -> torch.Tensor:
    cai = dict(shape=(nbytes,), typestr="|u1", data=(ptr, False), version=3)
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


def _begin_exchange_compat(
    transport: Any,
    partial: torch.Tensor,
    slot: int,
    *,
    label: str = "",
    pinned_src: bool = False,
) -> _ExchangeHandle:
    if getattr(transport, "supports_v3_exchange_args", False):
        return transport.begin_exchange(
            partial, slot, label=label, pinned_src=pinned_src
        )
    return transport.begin_exchange(partial, slot)


def _wait_send_slot_free_compat(transport: Any, slot: int) -> None:
    wait_fn = getattr(transport, "wait_send_slot_free", None)
    if wait_fn is not None:
        wait_fn(slot)


class CopyEngineTP2AllReduce:
    """Double-buffered zero-SM copy-engine all-reduce between two P2P GPUs.

    Layout of each rank's IPC-shared buffer (256-byte aligned data regions):
      * ``[0..15]``   ``full[0], full[1]`` (uint64, written by peer after copy)
      * ``[16..31]``  ``empty[0], empty[1]`` (uint64, written by peer after read)
      * ``[32..63]``  local 8-byte staging words for remote flag DMA writes
      * ``[256..]``   two contiguous ``slot_bytes`` receive buffers
    """

    supports_v3_exchange_args = True

    def __init__(
        self,
        max_half_rows: int,
        hidden_size: int,
        element_size: int = 2,
        timeout_s: float = 30.0,
    ) -> None:
        from cuda.bindings import driver as cu
        from cuda.bindings import runtime as cudart
        from vllm import _custom_ops as ops
        from vllm.distributed import get_tp_group
        from vllm.distributed.device_communicators.all_reduce_utils import (
            gpu_p2p_access_check,
        )

        if not torch.cuda.is_available():
            raise CopyEngineUnavailable(f"{SWITCH}=1 requires CUDA GPUs")
        tp_group = get_tp_group()
        if tp_group.world_size != 2:
            raise CopyEngineUnavailable(
                f"{SWITCH}=1 supports TP2 only (got tp_size={tp_group.world_size})"
            )
        if max_half_rows < 1 or hidden_size < 1 or element_size < 1:
            raise ValueError(
                f"invalid buffer sizing: max_half_rows={max_half_rows}, "
                f"hidden_size={hidden_size}, element_size={element_size}"
            )

        self.rank = int(tp_group.rank_in_group)
        self.peer = 1 - self.rank
        self.timeout_s = float(timeout_s)
        self.max_half_rows = int(max_half_rows)
        self.slot_bytes = (
            (max_half_rows * hidden_size * element_size + 255) // 256
        ) * 256
        self.total_bytes = _DATA_OFFSET + _NUM_SLOTS * self.slot_bytes
        self._closed = False
        self._local_ptr: int = 0
        self._peer_ptr: int = 0

        local_dev = int(torch.cuda.current_device())
        memops_ok = True
        memops_err = ""
        try:
            dev = _cuda_check(cu.cuDeviceGet(local_dev))
            attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
            if not _cuda_check(cu.cuDeviceGetAttribute(attr, dev)):
                memops_ok = False
                memops_err = f"GPU {local_dev} lacks 64-bit stream memory ops"
        except Exception as exc:
            memops_ok = False
            memops_err = str(exc)

        cap_info: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            cap_info, (local_dev, memops_ok, memops_err), group=tp_group.cpu_group
        )
        for r_idx, (_, ok, err) in enumerate(cap_info):
            if not ok:
                raise CopyEngineUnavailable(
                    f"{SWITCH}=1: rank {r_idx} unavailable: {err}"
                )

        peer_dev = int(cap_info[self.peer][0])
        local_p2p = bool(
            gpu_p2p_access_check(local_dev, peer_dev)
            and gpu_p2p_access_check(peer_dev, local_dev)
        )
        p2p_info: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            p2p_info, local_p2p, group=tp_group.cpu_group
        )
        if not all(p2p_info):
            raise CopyEngineUnavailable(
                f"{SWITCH}=1 requires bidirectional CUDA P2P between GPUs "
                f"{local_dev} and {peer_dev}"
            )

        self._local_ptr, local_handle = ops.allocate_shared_buffer_and_handle(
            self.total_bytes
        )
        handles: list[Any] = [None, None]
        try:
            torch.distributed.all_gather_object(
                handles, local_handle, group=tp_group.cpu_group
            )
            self._peer_ptr = int(ops.open_mem_handle(handles[self.peer]))
            torch.distributed.barrier(group=tp_group.cpu_group)
        except Exception:
            self.close()
            raise

        self._local_dev = int(local_dev)
        self._peer_dev = int(peer_dev)
        self._recv_bytes = (
            _device_bytes(self._local_ptr + _DATA_OFFSET, self.slot_bytes),
            _device_bytes(
                self._local_ptr + _DATA_OFFSET + self.slot_bytes, self.slot_bytes
            ),
        )
        self.copy_stream = torch.cuda.Stream()
        self.ack_stream = torch.cuda.Stream()
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event())
        self._send_done_events = (torch.cuda.Event(), torch.cuda.Event())
        self._send_done_pending = [False, False]
        self._read_done_events = (torch.cuda.Event(), torch.cuda.Event())
        self._seq = [0, 0]
        self._trace: list[tuple[str, torch.cuda.Event]] | None = None

        # Cache driver/runtime bindings and fixed device pointers once so
        # hot-path exchanges perform zero per-call imports or wrapper builds.
        self._cu = cu
        self._cudart = cudart
        wait_flags = int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
        flush_flag = int(
            getattr(cu.CUstreamWaitValue_flags, "CU_STREAM_WAIT_VALUE_FLUSH", 1 << 30)
        )
        can_flush = True
        try:
            flush_attr = getattr(
                cu.CUdevice_attribute, "CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES", None
            )
            if flush_attr is not None:
                can_flush = bool(_cuda_check(cu.cuDeviceGetAttribute(flush_attr, dev)))
        except Exception:
            can_flush = True
        self._wait_flush_enabled = can_flush
        # On RTX 3090 (sm_86) CU_STREAM_WAIT_VALUE_FLUSH is unsupported, so
        # peer payload reads MUST use ld.global.cv to avoid stale L2 lines.
        self.needs_volatile_peer_load: bool = not self._wait_flush_enabled
        self._wait_geq = wait_flags | (flush_flag if can_flush else 0)
        self._memcpy_default = cudart.cudaMemcpyKind.cudaMemcpyDefault
        self._use_peer_async = bool(
            self._peer_dev != self._local_dev
            and hasattr(cudart, "cudaMemcpyPeerAsync")
        )
        self._copy_stream_raw = self.copy_stream.cuda_stream
        self._ack_stream_raw = self.ack_stream.cuda_stream
        self._cu_copy_stream = cu.CUstream(self._copy_stream_raw)
        self._cu_ack_stream = cu.CUstream(self._ack_stream_raw)
        self._cached_compute_raw: int = 0
        self._cached_cu_compute: Any = None
        self._local_full_ptrs = (
            cu.CUdeviceptr(self._local_ptr + _FULL_OFFSETS[0]),
            cu.CUdeviceptr(self._local_ptr + _FULL_OFFSETS[1]),
        )
        self._local_empty_ptrs = (
            cu.CUdeviceptr(self._local_ptr + _EMPTY_OFFSETS[0]),
            cu.CUdeviceptr(self._local_ptr + _EMPTY_OFFSETS[1]),
        )
        self._stage_full_ptrs = (
            cu.CUdeviceptr(self._local_ptr + _STAGE_FULL_OFFSETS[0]),
            cu.CUdeviceptr(self._local_ptr + _STAGE_FULL_OFFSETS[1]),
        )
        self._stage_empty_ptrs = (
            cu.CUdeviceptr(self._local_ptr + _STAGE_EMPTY_OFFSETS[0]),
            cu.CUdeviceptr(self._local_ptr + _STAGE_EMPTY_OFFSETS[1]),
        )
        self._peer_data_addrs = (
            self._peer_ptr + _DATA_OFFSET,
            self._peer_ptr + _DATA_OFFSET + self.slot_bytes,
        )
        self._peer_full_addrs = (
            self._peer_ptr + _FULL_OFFSETS[0],
            self._peer_ptr + _FULL_OFFSETS[1],
        )
        self._peer_empty_addrs = (
            self._peer_ptr + _EMPTY_OFFSETS[0],
            self._peer_ptr + _EMPTY_OFFSETS[1],
        )
        self._stage_full_addrs = (
            self._local_ptr + _STAGE_FULL_OFFSETS[0],
            self._local_ptr + _STAGE_FULL_OFFSETS[1],
        )
        self._stage_empty_addrs = (
            self._local_ptr + _STAGE_EMPTY_OFFSETS[0],
            self._local_ptr + _STAGE_EMPTY_OFFSETS[1],
        )
        atexit.register(self.close)

    @property
    def trace_events(self) -> list[tuple[str, torch.cuda.Event]] | None:
        return self._trace

    @trace_events.setter
    def trace_events(
        self, value: list[tuple[str, torch.cuda.Event]] | None
    ) -> None:
        self._trace = value

    def _cu_compute_stream(self, stream: torch.cuda.Stream) -> Any:
        raw = stream.cuda_stream
        if raw != self._cached_compute_raw:
            self._cached_compute_raw = raw
            self._cached_cu_compute = self._cu.CUstream(raw)
        return self._cached_cu_compute

    def _copy_to_peer(
        self, dst_addr: int, src_addr: int, nbytes: int, stream_raw: int
    ) -> None:
        if self._use_peer_async:
            _cuda_check(
                self._cudart.cudaMemcpyPeerAsync(
                    dst_addr,
                    self._peer_dev,
                    src_addr,
                    self._local_dev,
                    nbytes,
                    stream_raw,
                )
            )
        else:
            _cuda_check(
                self._cudart.cudaMemcpyAsync(
                    dst_addr,
                    src_addr,
                    nbytes,
                    self._memcpy_default,
                    stream_raw,
                )
            )

    def _trace_mark(self, label: str, stream: torch.cuda.Stream) -> None:
        if self._trace is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            self._trace.append((label, ev))

    def wait_send_slot_free(self, slot: int) -> None:
        """Ensure ``copy_stream`` has finished reading a persistent ``send_bufs[slot]``
        before ``compute_stream`` overwrites it."""
        if self._send_done_pending[slot]:
            torch.cuda.current_stream().wait_event(self._send_done_events[slot])
            self._send_done_pending[slot] = False

    def begin_exchange(
        self,
        partial: torch.Tensor,
        slot: int,
        *,
        label: str = "",
        pinned_src: bool = False,
    ) -> _ExchangeHandle:
        if self._closed:
            raise RuntimeError("CopyEngineTP2AllReduce is closed")
        if slot not in (0, 1):
            raise ValueError(f"slot must be 0 or 1, got {slot}")
        src = partial if partial.is_contiguous() else partial.contiguous()
        nbytes = src.nbytes
        if nbytes > self.slot_bytes:
            raise ValueError(
                f"half tensor ({nbytes} B) exceeds copy-engine slot ({self.slot_bytes} B)"
            )
        seq = self._seq[slot] + 1
        self._seq[slot] = seq
        compute_stream = torch.cuda.current_stream()
        ready = self._ready_events[slot]
        ready.record(compute_stream)
        if not pinned_src:
            src.record_stream(self.copy_stream)

        self.copy_stream.wait_event(ready)
        cu = self._cu
        if seq > 1:
            _cuda_check(
                cu.cuStreamWaitValue64(
                    self._cu_copy_stream,
                    self._local_empty_ptrs[slot],
                    cu.cuuint64_t(seq - 1),
                    self._wait_geq,
                )
            )
        prefix = f"{label}_" if label else ""
        self._trace_mark(f"{prefix}copy_start_s{slot}_q{seq}", self.copy_stream)
        if nbytes > 0:
            self._copy_to_peer(
                self._peer_data_addrs[slot],
                int(src.data_ptr()),
                nbytes,
                self._copy_stream_raw,
            )
        if pinned_src:
            self._send_done_events[slot].record(self.copy_stream)
            self._send_done_pending[slot] = True
        _cuda_check(
            cu.cuStreamWriteValue64(
                self._cu_copy_stream,
                self._stage_full_ptrs[slot],
                cu.cuuint64_t(seq),
                0,
            )
        )
        self._copy_to_peer(
            self._peer_full_addrs[slot],
            self._stage_full_addrs[slot],
            8,
            self._copy_stream_raw,
        )
        self._trace_mark(f"{prefix}copy_end_s{slot}_q{seq}", self.copy_stream)
        return _ExchangeHandle(
            slot=slot,
            seq=seq,
            local=src,
            nbytes=nbytes,
            shape=tuple(src.shape),
            dtype=src.dtype,
            label=label,
        )

    def wait_exchange(
        self, handle: _ExchangeHandle
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Wait for the peer's payload on ``compute_stream`` and return
        ``(local, peer_view)`` so a consumer can fuse the add (with ``.cv`` when
        ``needs_volatile_peer_load`` is True)."""
        if self._closed:
            raise RuntimeError("CopyEngineTP2AllReduce is closed")
        slot, seq = handle.slot, handle.seq
        compute_stream = torch.cuda.current_stream()
        prefix = f"{handle.label}_" if handle.label else ""
        self._trace_mark(f"{prefix}wait_start_s{slot}_q{seq}", compute_stream)
        cu = self._cu
        _cuda_check(
            cu.cuStreamWaitValue64(
                self._cu_compute_stream(compute_stream),
                self._local_full_ptrs[slot],
                cu.cuuint64_t(seq),
                self._wait_geq,
            )
        )
        self._trace_mark(f"{prefix}wait_end_s{slot}_q{seq}", compute_stream)
        if handle.nbytes == 0:
            return handle.local, torch.zeros_like(handle.local)
        peer_view = (
            self._recv_bytes[slot][: handle.nbytes]
            .view(handle.dtype)
            .view(handle.shape)
        )
        return handle.local, peer_view

    def ack_exchange(self, handle: _ExchangeHandle) -> None:
        """Signal ``empty[slot] = seq`` to the peer after ``compute_stream``
        has finished reading ``peer_view``."""
        if self._closed:
            raise RuntimeError("CopyEngineTP2AllReduce is closed")
        slot, seq = handle.slot, handle.seq
        read_done = self._read_done_events[slot]
        read_done.record(torch.cuda.current_stream())
        self.ack_stream.wait_event(read_done)
        cu = self._cu
        _cuda_check(
            cu.cuStreamWriteValue64(
                self._cu_ack_stream,
                self._stage_empty_ptrs[slot],
                cu.cuuint64_t(seq),
                0,
            )
        )
        self._copy_to_peer(
            self._peer_empty_addrs[slot],
            self._stage_empty_addrs[slot],
            8,
            self._ack_stream_raw,
        )

    def peer_view(
        self, slot: int, shape: tuple[int, int], dtype: torch.dtype
    ) -> torch.Tensor:
        """The receive buffer of ``slot`` as the consumer sees it, without any traffic."""
        nbytes = shape[0] * shape[1] * dtype.itemsize
        return self._recv_bytes[slot][:nbytes].view(dtype).view(shape)

    def agree(self, value: Any) -> list[Any]:
        """``value`` of both ranks. A chunk that only one of them overlaps never ends."""
        from vllm.distributed import get_tp_group

        values: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            values, value, group=get_tp_group().cpu_group
        )
        return values

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor:
        local, peer_view = self.wait_exchange(handle)
        if handle.nbytes == 0:
            reduced = local.clone()
        elif self.needs_volatile_peer_load:
            reduced = torch.empty_like(local)
            _ar_add_volatile(local, peer_view, reduced)
        else:
            reduced = local + peer_view
        self.ack_exchange(handle)
        return reduced

    def wait_step_complete(self, timeout_s: float | None = None) -> None:
        """Bounded host wait for all queued copy-engine work on this rank."""
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        deadline = time.monotonic() + limit
        while not ev.query():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{SWITCH}: TP2 copy-engine exchange timed out after {limit:.2f}s"
                )
            time.sleep(0.0005)

    def self_test(self, rounds: int = 4) -> None:
        """Full slots there and back before READY, including back-to-back rounds
        without a host barrier between them so stale L2 lines or flag races fail
        at startup instead of drifting mid-answer. When
        ``needs_volatile_peer_load`` is True, verifies ``_ar_add_volatile``
        (``ld.global.cv``) reads."""
        n = self.slot_bytes // 4
        base = torch.arange(n, device="cuda", dtype=torch.float32).remainder_(1000)
        all_sums: list[tuple[int, int, torch.Tensor]] = []
        for i in range(rounds):
            halves = [base + 10 * i + 100 * slot + self.rank for slot in (0, 1)]
            handles = [
                self.begin_exchange(h, slot, label=f"selftest_r{i}_s{slot}")
                for slot, h in enumerate(halves)
            ]
            for slot, h in enumerate(handles):
                all_sums.append((i, slot, self.finish_exchange(h)))
        self.wait_step_complete()
        for i, slot, got in all_sums:
            want = 2 * (base + 10 * i + 100 * slot) + 1
            if not torch.equal(got, want):
                raise RuntimeError(
                    f"{SWITCH}=1: wrong rows after a copy between the two cards "
                    f"(round {i}, slot {slot}, {int((got != want).sum())} of {n}, "
                    f"flush={self._wait_flush_enabled}, "
                    f"volatile_cv={self.needs_volatile_peer_load})"
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._peer_ptr:
            try:
                from vllm.distributed.device_communicators.cuda_wrapper import (
                    CudaRTLibrary,
                )

                CudaRTLibrary().cudaIpcCloseMemHandle(ctypes.c_void_p(self._peer_ptr))
            except Exception:
                pass
            self._peer_ptr = 0
        if self._local_ptr:
            try:
                from vllm import _custom_ops as ops

                ops.free_shared_buffer(self._local_ptr)
            except Exception:
                pass
            self._local_ptr = 0


class PinnedHostTP2AllReduce:
    """Zero-SM TP2 all-reduce via POSIX shared pinned host RAM (D2H + H2D DMA).

    Uses hardware D2H and H2D Copy Engines exclusively (zero SMs, zero P2P BAR1
    or SM copy-kernel contention with dense GEMMs) and local GPU VRAM receive
    buffers (zero remote L2 flush needed for payload data).
    """

    supports_v3_exchange_args = True
    needs_volatile_peer_load = False

    def __init__(
        self,
        max_half_rows: int,
        hidden_size: int,
        element_size: int = 2,
        timeout_s: float = 30.0,
    ) -> None:
        import mmap
        import os
        import uuid

        from cuda.bindings import driver as cu
        from cuda.bindings import runtime as cudart
        from vllm.distributed import get_tp_group

        if not torch.cuda.is_available():
            raise CopyEngineUnavailable(f"{SWITCH}=1 requires CUDA GPUs")
        tp_group = get_tp_group()
        if tp_group.world_size != 2:
            raise CopyEngineUnavailable(
                f"{SWITCH}=1 supports TP2 only (got tp_size={tp_group.world_size})"
            )

        self.rank = int(tp_group.rank_in_group)
        self.peer = 1 - self.rank
        self.timeout_s = float(timeout_s)
        self.max_half_rows = int(max_half_rows)
        self.slot_bytes = (
            (max_half_rows * hidden_size * element_size + 255) // 256
        ) * 256
        # Shared host layout: [256B flags | r0_s0 | r0_s1 | r1_s0 | r1_s1]
        # Flags (uint64):
        #   [0..15]  tx_full[rank=0][0..1]
        #   [16..31] tx_full[rank=1][0..1]
        #   [32..47] tx_empty[rank=0][0..1]
        #   [48..63] tx_empty[rank=1][0..1]
        self.total_host_bytes = _DATA_OFFSET + 4 * self.slot_bytes
        self.total_bytes = 2 * self.slot_bytes
        self._closed = False
        self._shm_path = ""
        self._shm_fd = -1
        self._mm: mmap.mmap | None = None
        self._host_ptr: int = 0
        self._host_dev_ptr: int = 0
        self._registered = False

        shm_name = f"/dev/shm/merlin_ovl_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        names: list[Any] = [None, None]
        torch.distributed.all_gather_object(names, shm_name, group=tp_group.cpu_group)
        self._shm_path = str(names[0])

        try:
            if self.rank == 0:
                self._shm_fd = os.open(
                    self._shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600
                )
                os.ftruncate(self._shm_fd, self.total_host_bytes)
            torch.distributed.barrier(group=tp_group.cpu_group)
            if self.rank == 1:
                self._shm_fd = os.open(self._shm_path, os.O_RDWR)
            torch.distributed.barrier(group=tp_group.cpu_group)
            if self.rank == 0:
                try:
                    os.unlink(self._shm_path)
                except OSError:
                    pass
            self._mm = mmap.mmap(
                self._shm_fd,
                self.total_host_bytes,
                mmap.MAP_SHARED,
                mmap.PROT_READ | mmap.PROT_WRITE,
            )
            buf = (ctypes.c_char * self.total_host_bytes).from_buffer(self._mm)
            self._host_buf_ref = buf
            self._host_ptr = ctypes.addressof(buf)
            reg_flags = int(
                getattr(cudart, "cudaHostRegisterPortable", 1)
                | getattr(cudart, "cudaHostRegisterMapped", 2)
            )
            _cuda_check(
                cudart.cudaHostRegister(self._host_ptr, self.total_host_bytes, reg_flags)
            )
            self._registered = True
            self._host_dev_ptr = int(
                _cuda_check(cudart.cudaHostGetDevicePointer(self._host_ptr, 0))
            )
            torch.distributed.barrier(group=tp_group.cpu_group)
        except Exception:
            self.close()
            raise

        self._recv_gpu = (
            torch.empty(self.slot_bytes, dtype=torch.uint8, device="cuda"),
            torch.empty(self.slot_bytes, dtype=torch.uint8, device="cuda"),
        )
        # Local GPU uint64 flags: [0..1] recv_gpu_full, [2..3] recv_gpu_empty
        self._local_gpu_flags = torch.zeros(4, dtype=torch.int64, device="cuda")
        lg_base = int(self._local_gpu_flags.data_ptr())

        self.copy_stream = torch.cuda.Stream()
        self.recv_stream = torch.cuda.Stream()
        self.ack_stream = torch.cuda.Stream()
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event())
        self._send_done_events = (torch.cuda.Event(), torch.cuda.Event())
        self._send_done_pending = [False, False]
        self._read_done_events = (torch.cuda.Event(), torch.cuda.Event())
        self._seq = [0, 0]
        self._trace: list[tuple[str, torch.cuda.Event]] | None = None

        self._cu = cu
        self._cudart = cudart
        self._wait_geq = int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ)
        self._memcpy_d2h = cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        self._memcpy_h2d = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        self._copy_stream_raw = self.copy_stream.cuda_stream
        self._recv_stream_raw = self.recv_stream.cuda_stream
        self._ack_stream_raw = self.ack_stream.cuda_stream
        self._cu_copy_stream = cu.CUstream(self._copy_stream_raw)
        self._cu_recv_stream = cu.CUstream(self._recv_stream_raw)
        self._cu_ack_stream = cu.CUstream(self._ack_stream_raw)
        self._cached_compute_raw: int = 0
        self._cached_cu_compute: Any = None

        my_tx_base = _DATA_OFFSET + self.rank * 2 * self.slot_bytes
        peer_tx_base = _DATA_OFFSET + self.peer * 2 * self.slot_bytes
        self._my_tx_host = (
            self._host_ptr + my_tx_base,
            self._host_ptr + my_tx_base + self.slot_bytes,
        )
        self._peer_tx_host = (
            self._host_ptr + peer_tx_base,
            self._host_ptr + peer_tx_base + self.slot_bytes,
        )
        self._my_tx_full_ptrs = (
            cu.CUdeviceptr(self._host_dev_ptr + self.rank * 16 + 0),
            cu.CUdeviceptr(self._host_dev_ptr + self.rank * 16 + 8),
        )
        self._peer_tx_full_ptrs = (
            cu.CUdeviceptr(self._host_dev_ptr + self.peer * 16 + 0),
            cu.CUdeviceptr(self._host_dev_ptr + self.peer * 16 + 8),
        )
        self._my_tx_empty_ptrs = (
            cu.CUdeviceptr(self._host_dev_ptr + 32 + self.rank * 16 + 0),
            cu.CUdeviceptr(self._host_dev_ptr + 32 + self.rank * 16 + 8),
        )
        self._peer_tx_empty_ptrs = (
            cu.CUdeviceptr(self._host_dev_ptr + 32 + self.peer * 16 + 0),
            cu.CUdeviceptr(self._host_dev_ptr + 32 + self.peer * 16 + 8),
        )
        self._local_full_ptrs = (
            cu.CUdeviceptr(lg_base + 0),
            cu.CUdeviceptr(lg_base + 8),
        )
        self._local_empty_ptrs = (
            cu.CUdeviceptr(lg_base + 16),
            cu.CUdeviceptr(lg_base + 24),
        )
        atexit.register(self.close)

    @property
    def trace_events(self) -> list[tuple[str, torch.cuda.Event]] | None:
        return self._trace

    @trace_events.setter
    def trace_events(
        self, value: list[tuple[str, torch.cuda.Event]] | None
    ) -> None:
        self._trace = value

    def _cu_compute_stream(self, stream: torch.cuda.Stream) -> Any:
        raw = stream.cuda_stream
        if raw != self._cached_compute_raw:
            self._cached_compute_raw = raw
            self._cached_cu_compute = self._cu.CUstream(raw)
        return self._cached_cu_compute

    def _trace_mark(self, label: str, stream: torch.cuda.Stream) -> None:
        if self._trace is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record(stream)
            self._trace.append((label, ev))

    def wait_send_slot_free(self, slot: int) -> None:
        if self._send_done_pending[slot]:
            torch.cuda.current_stream().wait_event(self._send_done_events[slot])
            self._send_done_pending[slot] = False

    def begin_exchange(
        self,
        partial: torch.Tensor,
        slot: int,
        *,
        label: str = "",
        pinned_src: bool = False,
    ) -> _ExchangeHandle:
        if self._closed:
            raise RuntimeError("PinnedHostTP2AllReduce is closed")
        src = partial if partial.is_contiguous() else partial.contiguous()
        nbytes = src.nbytes
        if nbytes > self.slot_bytes:
            raise ValueError(
                f"half tensor ({nbytes} B) exceeds pinned slot ({self.slot_bytes} B)"
            )
        seq = self._seq[slot] + 1
        self._seq[slot] = seq
        compute_stream = torch.cuda.current_stream()
        ready = self._ready_events[slot]
        ready.record(compute_stream)
        if not pinned_src:
            src.record_stream(self.copy_stream)

        cu = self._cu
        cudart = self._cudart
        prefix = f"{label}_" if label else ""
        # 1. Sender D2H DMA on copy_stream -> shared pinned host buffer.
        self.copy_stream.wait_event(ready)
        if seq > 1:
            _cuda_check(
                cu.cuStreamWaitValue64(
                    self._cu_copy_stream,
                    self._my_tx_empty_ptrs[slot],
                    cu.cuuint64_t(seq - 1),
                    self._wait_geq,
                )
            )
        self._trace_mark(f"{prefix}d2h_start_s{slot}_q{seq}", self.copy_stream)
        if nbytes > 0:
            _cuda_check(
                cudart.cudaMemcpyAsync(
                    self._my_tx_host[slot],
                    int(src.data_ptr()),
                    nbytes,
                    self._memcpy_d2h,
                    self._copy_stream_raw,
                )
            )
        if pinned_src:
            self._send_done_events[slot].record(self.copy_stream)
            self._send_done_pending[slot] = True
        _cuda_check(
            cu.cuStreamWriteValue64(
                self._cu_copy_stream,
                self._my_tx_full_ptrs[slot],
                cu.cuuint64_t(seq),
                0,
            )
        )
        self._trace_mark(f"{prefix}d2h_end_s{slot}_q{seq}", self.copy_stream)

        # 2. Receiver H2D DMA on recv_stream -> local GPU VRAM (starts as soon as peer D2H lands).
        _cuda_check(
            cu.cuStreamWaitValue64(
                self._cu_recv_stream,
                self._peer_tx_full_ptrs[slot],
                cu.cuuint64_t(seq),
                self._wait_geq,
            )
        )
        if seq > 1:
            _cuda_check(
                cu.cuStreamWaitValue64(
                    self._cu_recv_stream,
                    self._local_empty_ptrs[slot],
                    cu.cuuint64_t(seq - 1),
                    self._wait_geq,
                )
            )
        self._trace_mark(f"{prefix}h2d_start_s{slot}_q{seq}", self.recv_stream)
        if nbytes > 0:
            _cuda_check(
                cudart.cudaMemcpyAsync(
                    int(self._recv_gpu[slot].data_ptr()),
                    self._peer_tx_host[slot],
                    nbytes,
                    self._memcpy_h2d,
                    self._recv_stream_raw,
                )
            )
        # Release peer's host TX slot immediately once our H2D DMA finishes.
        _cuda_check(
            cu.cuStreamWriteValue64(
                self._cu_recv_stream,
                self._peer_tx_empty_ptrs[slot],
                cu.cuuint64_t(seq),
                0,
            )
        )
        _cuda_check(
            cu.cuStreamWriteValue64(
                self._cu_recv_stream,
                self._local_full_ptrs[slot],
                cu.cuuint64_t(seq),
                0,
            )
        )
        self._trace_mark(f"{prefix}h2d_end_s{slot}_q{seq}", self.recv_stream)

        return _ExchangeHandle(
            slot=slot,
            seq=seq,
            local=src,
            nbytes=nbytes,
            shape=tuple(src.shape),
            dtype=src.dtype,
            label=label,
        )

    def wait_exchange(
        self, handle: _ExchangeHandle
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._closed:
            raise RuntimeError("PinnedHostTP2AllReduce is closed")
        slot, seq = handle.slot, handle.seq
        compute_stream = torch.cuda.current_stream()
        prefix = f"{handle.label}_" if handle.label else ""
        self._trace_mark(f"{prefix}wait_start_s{slot}_q{seq}", compute_stream)
        _cuda_check(
            self._cu.cuStreamWaitValue64(
                self._cu_compute_stream(compute_stream),
                self._local_full_ptrs[slot],
                self._cu.cuuint64_t(seq),
                self._wait_geq,
            )
        )
        self._trace_mark(f"{prefix}wait_end_s{slot}_q{seq}", compute_stream)
        if handle.nbytes == 0:
            return handle.local, torch.zeros_like(handle.local)
        peer_view = (
            self._recv_gpu[slot][: handle.nbytes]
            .view(handle.dtype)
            .view(handle.shape)
        )
        return handle.local, peer_view

    def ack_exchange(self, handle: _ExchangeHandle) -> None:
        if self._closed:
            raise RuntimeError("PinnedHostTP2AllReduce is closed")
        slot, seq = handle.slot, handle.seq
        read_done = self._read_done_events[slot]
        read_done.record(torch.cuda.current_stream())
        self.ack_stream.wait_event(read_done)
        _cuda_check(
            self._cu.cuStreamWriteValue64(
                self._cu_ack_stream,
                self._local_empty_ptrs[slot],
                self._cu.cuuint64_t(seq),
                0,
            )
        )

    def peer_view(
        self, slot: int, shape: tuple[int, int], dtype: torch.dtype
    ) -> torch.Tensor:
        nbytes = shape[0] * shape[1] * dtype.itemsize
        return self._recv_gpu[slot][:nbytes].view(dtype).view(shape)

    def agree(self, value: Any) -> list[Any]:
        from vllm.distributed import get_tp_group

        values: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            values, value, group=get_tp_group().cpu_group
        )
        return values

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor:
        local, peer_view = self.wait_exchange(handle)
        reduced = local.clone() if handle.nbytes == 0 else (local + peer_view)
        self.ack_exchange(handle)
        return reduced

    def wait_step_complete(self, timeout_s: float | None = None) -> None:
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        deadline = time.monotonic() + limit
        while not ev.query():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{SWITCH}: TP2 pinned-host exchange timed out after {limit:.2f}s"
                )
            time.sleep(0.0005)

    def self_test(self, rounds: int = 4) -> None:
        n = self.slot_bytes // 4
        base = torch.arange(n, device="cuda", dtype=torch.float32).remainder_(1000)
        all_sums: list[tuple[int, int, torch.Tensor]] = []
        for i in range(rounds):
            halves = [base + 10 * i + 100 * slot + self.rank for slot in (0, 1)]
            handles = [
                self.begin_exchange(h, slot, label=f"selftest_r{i}_s{slot}")
                for slot, h in enumerate(halves)
            ]
            for slot, h in enumerate(handles):
                all_sums.append((i, slot, self.finish_exchange(h)))
        self.wait_step_complete()
        for i, slot, got in all_sums:
            want = 2 * (base + 10 * i + 100 * slot) + 1
            if not torch.equal(got, want):
                raise RuntimeError(
                    f"{SWITCH}=1 (pinned): wrong rows (round {i}, slot {slot}, "
                    f"{int((got != want).sum())} of {n})"
                )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._registered and self._host_ptr:
            try:
                from cuda.bindings import runtime as cudart

                cudart.cudaHostUnregister(self._host_ptr)
            except Exception:
                pass
            self._registered = False
        self._host_buf_ref = None
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._shm_fd >= 0:
            try:
                import os

                os.close(self._shm_fd)
            except Exception:
                pass
            self._shm_fd = -1


class InProcessPairTransport:
    """Two-rank in-process transport exercising the exact 2-slot ``full``/``empty``
    protocol with real timeouts for CPU unit tests."""

    supports_v3_exchange_args = True

    class _Shared:
        def __init__(self, timeout_s: float) -> None:
            self.timeout_s = timeout_s
            self.lock = threading.Lock()
            self.cond = threading.Condition(self.lock)
            self.full = [[0, 0], [0, 0]]
            self.empty = [[0, 0], [0, 0]]
            self.recv: list[list[torch.Tensor | None]] = [[None, None], [None, None]]

    def __init__(
        self,
        shared: _Shared,
        rank: int,
        copy_delay_s: float = 0.0,
        *,
        needs_volatile_peer_load: bool = False,
    ) -> None:
        self._shared = shared
        self.rank = rank
        self.peer = 1 - rank
        self.copy_delay_s = float(copy_delay_s)
        self.needs_volatile_peer_load = bool(needs_volatile_peer_load)
        self._seq = [0, 0]
        self.trace_events: list[tuple[str, float]] | None = None

    @classmethod
    def create_pair(
        cls,
        timeout_s: float = 5.0,
        copy_delay_s: tuple[float, float] = (0.0, 0.0),
        *,
        needs_volatile_peer_load: bool = False,
    ) -> tuple[InProcessPairTransport, InProcessPairTransport]:
        shared = cls._Shared(timeout_s=timeout_s)
        return (
            cls(
                shared,
                0,
                copy_delay_s[0],
                needs_volatile_peer_load=needs_volatile_peer_load,
            ),
            cls(
                shared,
                1,
                copy_delay_s[1],
                needs_volatile_peer_load=needs_volatile_peer_load,
            ),
        )

    def _wait_until(self, predicate: Callable[[], bool], what: str) -> None:
        deadline = time.monotonic() + self._shared.timeout_s
        with self._shared.cond:
            while not predicate():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"InProcessPairTransport rank {self.rank} timed out waiting for {what}"
                    )
                self._shared.cond.wait(timeout=remaining)

    def wait_send_slot_free(self, slot: int) -> None:
        del slot

    def begin_exchange(
        self,
        partial: torch.Tensor,
        slot: int,
        *,
        label: str = "",
        pinned_src: bool = False,
    ) -> _ExchangeHandle:
        del pinned_src
        if slot not in (0, 1):
            raise ValueError(f"slot must be 0 or 1, got {slot}")
        src = partial.contiguous().clone()
        seq = self._seq[slot] + 1
        self._seq[slot] = seq
        if seq > 1:
            self._wait_until(
                lambda: self._shared.empty[self.rank][slot] >= seq - 1,
                f"empty[slot={slot}] >= {seq - 1}",
            )
        prefix = f"{label}_" if label else ""
        if self.trace_events is not None:
            self.trace_events.append((f"{prefix}copy_start_s{slot}_q{seq}", time.monotonic()))
        if self.copy_delay_s > 0:
            time.sleep(self.copy_delay_s)
        with self._shared.cond:
            self._shared.recv[self.peer][slot] = src.clone()
            self._shared.full[self.peer][slot] = seq
            self._shared.cond.notify_all()
        if self.trace_events is not None:
            self.trace_events.append((f"{prefix}copy_end_s{slot}_q{seq}", time.monotonic()))
        return _ExchangeHandle(
            slot=slot,
            seq=seq,
            local=src,
            nbytes=src.nbytes,
            shape=tuple(src.shape),
            dtype=src.dtype,
            label=label,
        )

    def wait_exchange(
        self, handle: _ExchangeHandle
    ) -> tuple[torch.Tensor, torch.Tensor]:
        slot, seq = handle.slot, handle.seq
        prefix = f"{handle.label}_" if handle.label else ""
        if self.trace_events is not None:
            self.trace_events.append((f"{prefix}wait_start_s{slot}_q{seq}", time.monotonic()))
        self._wait_until(
            lambda: self._shared.full[self.rank][slot] >= seq,
            f"full[slot={slot}] >= {seq}",
        )
        with self._shared.cond:
            peer_tensor = self._shared.recv[self.rank][slot]
            assert peer_tensor is not None
            peer_copy = peer_tensor.clone()
        if self.trace_events is not None:
            self.trace_events.append((f"{prefix}wait_end_s{slot}_q{seq}", time.monotonic()))
        return handle.local, peer_copy

    def ack_exchange(self, handle: _ExchangeHandle) -> None:
        with self._shared.cond:
            self._shared.empty[self.peer][handle.slot] = handle.seq
            self._shared.cond.notify_all()

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor:
        local, peer_copy = self.wait_exchange(handle)
        self.ack_exchange(handle)
        return local + peer_copy

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Stateless local RowParallelLinear execution (no mutation of reduce_results)
# ---------------------------------------------------------------------------


def _row_linear_local(proj: Any, x: torch.Tensor) -> torch.Tensor:
    """Run ``RowParallelLinear``'s local shard GEMM without TP all-reduce and
    without mutating ``proj.reduce_results``."""
    quant_method = getattr(proj, "quant_method", None)
    if quant_method is None:
        return F.linear(x, proj.weight)
    if getattr(proj, "input_is_parallel", True):
        input_parallel = x
    else:
        from vllm.distributed import split_tensor_along_last_dim

        split_input = split_tensor_along_last_dim(x, num_partitions=proj.tp_size)
        input_parallel = split_input[proj.tp_rank].contiguous()
    bias = (
        None
        if (getattr(proj, "tp_rank", 0) > 0 or getattr(proj, "skip_bias_add", False))
        else getattr(proj, "bias", None)
    )
    from vllm.model_executor.layers.linear import apply_flattened

    return apply_flattened(
        lambda inp: quant_method.apply(proj, inp, bias=bias),
        input_parallel,
    )


def _mlp_local(mlp: Any, x: torch.Tensor) -> torch.Tensor:
    """Run ``MuseGlimmerMLP`` locally without TP all-reduce on ``down_proj``."""
    rot = getattr(mlp, "dense_rotation", None)
    if rot is not None and rot.pre_block:
        x = dense_rotate(x, rot.pre_block)
    gate_up, _ = mlp.gate_up_proj(x)
    if getattr(mlp, "_fuse_silu_rot", False) and rot is not None and rot.post_block:
        x = silu_and_mul_rotate(gate_up, rot.post_block)
    else:
        x = mlp.act_fn(gate_up)
        if rot is not None and rot.post_block:
            x = dense_rotate(x, rot.post_block)
    return _row_linear_local(mlp.down_proj, x)


def _post_attn_o_local(
    attn: Any, attn_out_half: torch.Tensor, gate_half: torch.Tensor
) -> torch.Tensor:
    """Row-wise sigmoid gate + optional output rotation + local ``o_proj``."""
    gated = sigmoid_mul(gate_half, attn_out_half)
    if getattr(attn, "rotate_out", 0):
        gated = dense_rotate(gated, attn.rotate_out)
    return _row_linear_local(attn.o_proj, gated)


# ---------------------------------------------------------------------------
# Compiled shared row-wise kernels (one compiled graph shared by all layers)
# ---------------------------------------------------------------------------


def _rms_norm_tensor(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    out = x_f32 * torch.rsqrt(variance + eps)
    if weight is not None:
        out = out.to(weight.dtype) * weight
    return out.to(orig_dtype)


def _ar_block_end_next_impl(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    norm_out: torch.Tensor,
) -> None:
    x = local_part + peer_part
    norm1 = _gemma_rms_norm_tensor(x, w_post, eps_post)
    new_res = residual_inout + norm1
    residual_inout.copy_(new_res)
    norm_out.copy_(_gemma_rms_norm_tensor(new_res, w_pre, eps_pre))


def _ar_block_end_next_single_impl(
    reduced: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    norm_out: torch.Tensor,
) -> None:
    norm1 = _gemma_rms_norm_tensor(reduced, w_post, eps_post)
    new_res = residual_inout + norm1
    residual_inout.copy_(new_res)
    norm_out.copy_(_gemma_rms_norm_tensor(new_res, w_pre, eps_pre))


def _ar_block_end_fused_next_impl(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_pre: torch.Tensor,
    eps_pre: float,
    norm_out: torch.Tensor,
) -> None:
    x = local_part + peer_part
    next_normed, new_res = fused_gemma_block_end(
        x, residual_inout, w_post, eps_post, w_pre, eps_pre
    )
    residual_inout.copy_(new_res)
    norm_out.copy_(next_normed)


def _ar_block_end_last_impl(
    local_part: torch.Tensor,
    peer_part: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
) -> None:
    x = local_part + peer_part
    norm1 = _gemma_rms_norm_tensor(x, w_post, eps_post)
    residual_inout.copy_(residual_inout + norm1)


def _ar_block_end_last_single_impl(
    reduced: torch.Tensor,
    residual_inout: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
) -> None:
    norm1 = _gemma_rms_norm_tensor(reduced, w_post, eps_post)
    residual_inout.copy_(residual_inout + norm1)


def _gemma_rms_norm_into_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    out.copy_(_gemma_rms_norm_tensor(x, weight, eps))


def _final_rms_norm_impl(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return _rms_norm_tensor(x, weight, eps)


def _final_gemma_rms_norm_impl(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return _gemma_rms_norm_tensor(x, weight, eps)


def _apply_rope_neox_into(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
    head_dim: int,
) -> None:
    half_rot = cos.shape[-1]
    rotary_dim = 2 * half_rot
    xh = x.view(cos.shape[0], -1, head_dim)
    oh = out.view(cos.shape[0], -1, head_dim)
    c = cos.unsqueeze(-2).to(xh.dtype)
    s = sin.unsqueeze(-2).to(xh.dtype)
    x1 = xh[..., :half_rot]
    x2 = xh[..., half_rot:rotary_dim]
    oh[..., :half_rot].copy_(x1 * c - x2 * s)
    oh[..., half_rot:rotary_dim].copy_(x2 * c + x1 * s)
    if rotary_dim < head_dim:
        oh[..., rotary_dim:].copy_(xh[..., rotary_dim:])


def _qk_norm_scatter_nope_impl(
    qkvg: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    scale_query_by: float,
) -> None:
    q = qkvg[:, :q_size]
    k = qkvg[:, q_size : q_size + kv_size]
    v = qkvg[:, q_size + kv_size : q_size + 2 * kv_size]
    orig_dtype = v.dtype

    qf = q.reshape(-1, head_dim).to(torch.float32)
    qf = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)
    q_out.copy_((qf.reshape(-1, q_size) * scale_query_by).to(orig_dtype))

    kf = k.reshape(-1, head_dim).to(torch.float32)
    kf = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)
    k_out.copy_(kf.reshape(-1, kv_size))

    v_out.copy_(v)


def _qk_norm_scatter_nope_gate_impl(
    qkvg: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    gate_out: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    scale_query_by: float,
) -> None:
    _qk_norm_scatter_nope_impl(
        qkvg, q_out, k_out, v_out, q_size, kv_size, head_dim, eps, scale_query_by
    )
    gate_out.copy_(qkvg[:, -q_size:])


def _qk_norm_rope_scatter_cos_sin_impl(
    qkvg: torch.Tensor,
    cos_sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    scale_query_by: float,
) -> None:
    q = qkvg[:, :q_size]
    k = qkvg[:, q_size : q_size + kv_size]
    v = qkvg[:, q_size + kv_size : q_size + 2 * kv_size]
    orig_dtype = v.dtype

    qf = q.reshape(-1, head_dim).to(torch.float32)
    qf = (qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)
    qf = (qf.reshape(-1, q_size) * scale_query_by).to(orig_dtype)

    kf = k.reshape(-1, head_dim).to(torch.float32)
    kf = (kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)
    kf = kf.reshape(-1, kv_size)

    cos, sin = cos_sin.chunk(2, dim=-1)
    _apply_rope_neox_into(qf, cos, sin, q_out, head_dim)
    _apply_rope_neox_into(kf, cos, sin, k_out, head_dim)
    v_out.copy_(v)


def _qk_norm_rope_scatter_gate_cos_sin_impl(
    qkvg: torch.Tensor,
    cos_sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    gate_out: torch.Tensor,
    q_size: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    scale_query_by: float,
) -> None:
    _qk_norm_rope_scatter_cos_sin_impl(
        qkvg,
        cos_sin,
        q_out,
        k_out,
        v_out,
        q_size,
        kv_size,
        head_dim,
        eps,
        scale_query_by,
    )
    gate_out.copy_(qkvg[:, -q_size:])


class _CompiledRowOps:
    """Shared compiled row-wise helpers (one Inductor graph per op for all layers)."""

    def __init__(self, compile_backend: str | None) -> None:
        self.compile_backend = compile_backend

        def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
            if compile_backend is None:
                return fn
            return torch.compile(
                fn,
                backend=compile_backend,
                dynamic=False,
                fullgraph=True,
            )

        self.ar_block_end_next = _wrap(_ar_block_end_next_impl)
        self.ar_block_end_next_single = _wrap(_ar_block_end_next_single_impl)
        self.ar_block_end_fused_next = _wrap(_ar_block_end_fused_next_impl)
        self.ar_block_end_last = _wrap(_ar_block_end_last_impl)
        self.ar_block_end_last_single = _wrap(_ar_block_end_last_single_impl)
        self.gemma_rms_norm_into = _wrap(_gemma_rms_norm_into_impl)
        self.final_rms_norm = _wrap(_final_rms_norm_impl)
        self.final_gemma_rms_norm = _wrap(_final_gemma_rms_norm_impl)
        self.qk_norm_scatter_nope = _wrap(_qk_norm_scatter_nope_impl)
        self.qk_norm_scatter_nope_gate = _wrap(_qk_norm_scatter_nope_gate_impl)
        self.qk_norm_rope_scatter_cos_sin = _wrap(_qk_norm_rope_scatter_cos_sin_impl)
        self.qk_norm_rope_scatter_gate_cos_sin = _wrap(
            _qk_norm_rope_scatter_gate_cos_sin_impl
        )


def _is_gemma_norm(mod: Any) -> bool:
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm

    return isinstance(mod, GemmaRMSNorm)


def _qk_norm_eps(attn: Any) -> float:
    return float(
        getattr(
            getattr(attn, "qk_norm", None),
            "variance_epsilon",
            getattr(getattr(attn, "config", None), "rms_norm_eps", 1e-6),
        )
    )


def _shared_rope(model: Any) -> Any:
    """The first rotary embedding here (all layers that rotate share one table). The rows are
    looked up once per chunk even without ``MERLIN_MUSE_ROPE_ONCE``: the same BF16 values, and
    the runner's position buffer stays out of the compiled graphs, which it would recompile."""
    for i in range(model.start_layer, model.end_layer):
        rope = getattr(model.layers[i].self_attn, "rotary_emb", None)
        if rope is not None:
            return rope
    return None


def compiled_graphs() -> int:
    """Graphs torch.compile has built in this process so far."""
    from torch._dynamo.utils import counters

    return int(counters["stats"].get("unique_graphs", 0))


def _fail_on_recompile_ctx(active: bool) -> Any:
    if active and hasattr(torch, "compiler") and hasattr(torch.compiler, "set_stance"):
        return torch.compiler.set_stance("fail_on_recompile")
    return contextlib.nullcontext()


class MusePrefillOverlap:
    """TP2 compiled row-halves prefill overlap controller for ``MuseGlimmerForCausalLM`` (v3)."""

    def __init__(
        self,
        transport: HalfExchangeTransport,
        min_tokens: int,
        max_half_rows: int,
        *,
        compile_backend: str | None = None,
        require_warmup: bool = False,
    ) -> None:
        if min_tokens < 2:
            raise ValueError(f"{MIN_TOKENS_ENV} must be >= 2, got {min_tokens}")
        self.transport = transport
        self.min_tokens = int(min_tokens)
        self.max_half_rows = int(max_half_rows)
        self.compile_backend = compile_backend
        self.require_warmup = bool(require_warmup)
        self._ops = _CompiledRowOps(compile_backend)
        self._compiled_ready: bool = not require_warmup
        self._warmed_all_sizes: bool = not require_warmup
        self._min_warmed_half: int = min_tokens // 2
        self._compiled_half_sizes: frozenset[int] = frozenset()
        self._compute_stream: torch.cuda.Stream | None = None
        self._entry_event: torch.cuda.Event | None = None
        self._exit_event: torch.cuda.Event | None = None
        self._workspace: _OverlapWorkspace | None = None
        self.chunks = 0  # overlapped since the start

    def workspace_bytes(self) -> int:
        """Exact byte size of the persistent preallocated workspace (0 if released)."""
        return 0 if self._workspace is None else self._workspace.nbytes()

    def release_workspace(self) -> None:
        """Free the persistent preallocated workspace buffers."""
        self._workspace = None

    def close(self) -> None:
        """Release workspace buffers and close the underlying transport."""
        self.release_workspace()
        close_fn = getattr(self.transport, "close", None)
        if callable(close_fn):
            close_fn()

    def _ensure_workspace(
        self,
        num_tokens: int,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> _OverlapWorkspace:
        ws = self._workspace
        if ws is not None and ws.matches(
            num_tokens, hidden_size, q_size, kv_size, dtype, device
        ):
            return ws
        needs_reduced_fallback = bool(
            getattr(self.transport, "needs_volatile_peer_load", False)
            and hidden_size > MAX_FUSED_BLOCK_END_COLS
        )
        ws = _OverlapWorkspace(
            max_half_rows=self.max_half_rows,
            hidden_size=hidden_size,
            q_size=q_size,
            kv_size=kv_size,
            dtype=dtype,
            device=device,
            allocate_reduced_buf=needs_reduced_fallback,
        )
        self._workspace = ws
        return ws

    def _get_compute_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        """Dedicated non-blocking compute stream so legacy stream 0 never
        serializes against ``copy_stream`` / ``ack_stream``."""
        if device.type != "cuda":
            return None
        if self._compute_stream is None:
            self._compute_stream = torch.cuda.Stream(device=device)
            self._entry_event = torch.cuda.Event()
            self._exit_event = torch.cuda.Event()
        return self._compute_stream

    def _can_run_half_size(self, half_rows: int) -> bool:
        if not self._compiled_ready:
            return False
        if half_rows < 1 or half_rows > self.max_half_rows:
            return False
        if self._warmed_all_sizes:
            return half_rows >= self._min_warmed_half
        return half_rows in self._compiled_half_sizes

    def should_overlap(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        intermediate_tensors: Any,
    ) -> bool:
        if not self._compiled_ready:
            return False
        if intermediate_tensors is not None:
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        ref = inputs_embeds if inputs_embeds is not None else input_ids
        if ref is None or ref.ndim < 1:
            return False
        num_tokens = int(ref.shape[0])
        if num_tokens < self.min_tokens:
            return False
        mid = num_tokens // 2
        rem = num_tokens - mid
        return self._can_run_half_size(mid) and self._can_run_half_size(rem)

    def _run_qk_rope_scatter(
        self,
        attn: Any,
        qkvg_half: torch.Tensor,
        cos_sin_half: torch.Tensor | None,
        q_out_half: torch.Tensor,
        k_out_half: torch.Tensor,
        v_out_half: torch.Tensor,
        gate_out_half: torch.Tensor | None = None,
    ) -> None:
        eps = _qk_norm_eps(attn)
        q_size = int(attn.q_size)
        kv_size = int(attn.kv_size)
        head_dim = int(attn.head_dim)
        scale_q = float(attn.scale_query_by)
        if getattr(attn, "rotary_emb", None) is None:
            if gate_out_half is not None:
                self._ops.qk_norm_scatter_nope_gate(
                    qkvg_half,
                    q_out_half,
                    k_out_half,
                    v_out_half,
                    gate_out_half,
                    q_size,
                    kv_size,
                    head_dim,
                    eps,
                    scale_q,
                )
            else:
                self._ops.qk_norm_scatter_nope(
                    qkvg_half,
                    q_out_half,
                    k_out_half,
                    v_out_half,
                    q_size,
                    kv_size,
                    head_dim,
                    eps,
                    scale_q,
                )
        else:
            assert cos_sin_half is not None
            if gate_out_half is not None:
                self._ops.qk_norm_rope_scatter_gate_cos_sin(
                    qkvg_half,
                    cos_sin_half,
                    q_out_half,
                    k_out_half,
                    v_out_half,
                    gate_out_half,
                    q_size,
                    kv_size,
                    head_dim,
                    eps,
                    scale_q,
                )
            else:
                self._ops.qk_norm_rope_scatter_cos_sin(
                    qkvg_half,
                    cos_sin_half,
                    q_out_half,
                    k_out_half,
                    v_out_half,
                    q_size,
                    kv_size,
                    head_dim,
                    eps,
                    scale_q,
                )

    def _run_ar_block_end_next(
        self,
        layer: Any,
        handle: _ExchangeHandle,
        residual_inout: torch.Tensor,
        post_ln: Any,
        pre_ln: Any,
        norm_out: torch.Tensor,
        reduced_buf: torch.Tensor | None = None,
    ) -> None:
        needs_volatile = bool(
            getattr(self.transport, "needs_volatile_peer_load", False)
        )
        fn = (
            self._ops.ar_block_end_fused_next
            if getattr(layer, "_fuse_block_end", False)
            else self._ops.ar_block_end_next
        )
        if hasattr(self.transport, "wait_exchange") and hasattr(
            self.transport, "ack_exchange"
        ):
            local_part, peer_part = self.transport.wait_exchange(handle)
            if needs_volatile:
                if int(local_part.shape[-1]) <= MAX_FUSED_BLOCK_END_COLS:
                    _fused_ar_block_end_cv(
                        local_part,
                        peer_part,
                        residual_inout,
                        post_ln.weight,
                        float(post_ln.variance_epsilon),
                        pre_ln.weight,
                        float(pre_ln.variance_epsilon),
                        norm_out,
                    )
                else:
                    assert reduced_buf is not None
                    red_sl = reduced_buf[: local_part.shape[0]]
                    _ar_add_volatile(local_part, peer_part, red_sl)
                    self._ops.ar_block_end_next_single(
                        red_sl,
                        residual_inout,
                        post_ln.weight,
                        float(post_ln.variance_epsilon),
                        pre_ln.weight,
                        float(pre_ln.variance_epsilon),
                        norm_out,
                    )
            else:
                fn(
                    local_part,
                    peer_part,
                    residual_inout,
                    post_ln.weight,
                    float(post_ln.variance_epsilon),
                    pre_ln.weight,
                    float(pre_ln.variance_epsilon),
                    norm_out,
                )
            self.transport.ack_exchange(handle)
            return
        reduced = self.transport.finish_exchange(handle)
        self._ops.ar_block_end_next_single(
            reduced,
            residual_inout,
            post_ln.weight,
            float(post_ln.variance_epsilon),
            pre_ln.weight,
            float(pre_ln.variance_epsilon),
            norm_out,
        )

    def _run_ar_block_end_last(
        self,
        handle: _ExchangeHandle,
        residual_inout: torch.Tensor,
        post_ln: Any,
        reduced_buf: torch.Tensor | None = None,
    ) -> None:
        needs_volatile = bool(
            getattr(self.transport, "needs_volatile_peer_load", False)
        )
        if hasattr(self.transport, "wait_exchange") and hasattr(
            self.transport, "ack_exchange"
        ):
            local_part, peer_part = self.transport.wait_exchange(handle)
            if needs_volatile:
                if int(local_part.shape[-1]) <= MAX_FUSED_BLOCK_END_COLS:
                    _fused_ar_block_end_last_cv(
                        local_part,
                        peer_part,
                        residual_inout,
                        post_ln.weight,
                        float(post_ln.variance_epsilon),
                    )
                else:
                    assert reduced_buf is not None
                    red_sl = reduced_buf[: local_part.shape[0]]
                    _ar_add_volatile(local_part, peer_part, red_sl)
                    self._ops.ar_block_end_last_single(
                        red_sl,
                        residual_inout,
                        post_ln.weight,
                        float(post_ln.variance_epsilon),
                    )
            else:
                self._ops.ar_block_end_last(
                    local_part,
                    peer_part,
                    residual_inout,
                    post_ln.weight,
                    float(post_ln.variance_epsilon),
                )
            self.transport.ack_exchange(handle)
            return
        reduced = self.transport.finish_exchange(handle)
        self._ops.ar_block_end_last_single(
            reduced,
            residual_inout,
            post_ln.weight,
            float(post_ln.variance_epsilon),
        )

    def _run_final_norm(self, model: Any, h: torch.Tensor) -> torch.Tensor:
        norm = model.norm
        eps = float(norm.variance_epsilon)
        if _is_gemma_norm(norm):
            return self._ops.final_gemma_rms_norm(h, norm.weight, eps)
        if getattr(norm, "has_weight", True):
            return self._ops.final_rms_norm(h, norm.weight, eps)
        return _rms_norm_tensor(h, None, eps)

    def _warmup_totals(self) -> tuple[list[int], list[int]]:
        max_t = 2 * self.max_half_rows
        min_t = min(self.min_tokens, max_t)
        candidates = [
            max_t,
            max_t - 1,
            max_t - 2,
            max_t - 3,
            max_t - 4,
            max_t - 8,
            max_t - 16,
            min_t,
            min_t + 1,
            min_t + 2,
        ]
        totals = sorted(
            {t for t in candidates if min_t <= t <= max_t and t >= 2},
            reverse=True,
        )
        total_set = set(totals)
        mid_t = (min_t + max_t) // 2
        probes = sorted(
            {
                t
                for t in (mid_t - 1, mid_t, mid_t + 1)
                if min_t < t < max_t and t not in total_set and t >= 2
            }
        )
        return totals, probes

    def armed_sizes(self) -> tuple[Any, ...]:
        return (
            self._compiled_ready,
            self._warmed_all_sizes,
            self._min_warmed_half,
            tuple(sorted(self._compiled_half_sizes)),
        )

    def agree_or_disarm(self, value: Any) -> bool:
        """Whether both ranks hold ``value``. If not, no chunk overlaps on either: one
        rank would wait for the other's copy, which waits in the normal all-reduce."""
        agree = getattr(self.transport, "agree", None)
        values = [value] if agree is None else agree(value)
        if all(v == value for v in values):
            return True
        self._compiled_ready = False
        logger.warning(
            "%s: the two ranks disagree (%s); every chunk takes the normal path",
            SWITCH,
            values,
        )
        return False

    def warmup(self, model: Any) -> int:
        """Preallocate the fixed ``_OverlapWorkspace``, compile all shared
        row-wise graphs, and warm every Triton/GEMM alignment class before READY,
        then arm the sizes both ranks have. No rows are exchanged."""
        try:
            count = self._warmup_local(model)
        except Exception:
            self._compiled_ready = False
            self.agree_or_disarm(self.armed_sizes())  # the other rank waits here
            raise
        return count if self.agree_or_disarm(self.armed_sizes()) else 0

    def _warmup_local(self, model: Any) -> int:
        layers = [model.layers[i] for i in range(model.start_layer, model.end_layer)]
        if not layers:
            self._compiled_ready = False
            return 0

        layer0 = layers[0]
        ln0 = layer0.input_layernorm
        device = ln0.weight.device
        dtype = ln0.weight.dtype
        hidden_size = int(ln0.weight.shape[0])
        q_size = int(layer0.self_attn.q_size)
        kv_size = int(layer0.self_attn.kv_size)

        # Pick one representative layer per distinct kernel/rotation shape
        # (on Muse Glimmer: 1 sliding RoPE layer + 1 full NoPE layer).
        rep_layers: list[Any] = []
        seen_sigs: set[tuple[Any, ...]] = set()
        for lyr in layers:
            rot = getattr(lyr.mlp, "dense_rotation", None)
            sig = (
                lyr.self_attn.rotary_emb is not None,
                int(getattr(lyr.self_attn, "rotate_in", 0)),
                int(getattr(lyr.self_attn, "rotate_out", 0)),
                int(getattr(rot, "pre_block", 0)) if rot is not None else 0,
                int(getattr(rot, "post_block", 0)) if rot is not None else 0,
                bool(getattr(lyr.mlp, "_fuse_silu_rot", False)),
                bool(getattr(lyr, "_fuse_block_end", False)),
            )
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                rep_layers.append(lyr)

        warmup_totals, probe_totals = self._warmup_totals()
        if not warmup_totals:
            self._compiled_ready = False
            return 0

        max_t = 2 * self.max_half_rows
        max_half = self.max_half_rows
        rope_src = _shared_rope(model)
        needs_volatile = bool(
            getattr(self.transport, "needs_volatile_peer_load", False)
        )

        # Allocate the persistent workspace on the dedicated compute stream so
        # every serving chunk reuses the exact same caching-allocator blocks.
        cstream = self._get_compute_stream(device) if device.type == "cuda" else None
        stream_ctx = (
            torch.cuda.stream(cstream)
            if cstream is not None
            else contextlib.nullcontext()
        )
        with stream_ctx, torch.no_grad():
            ws = self._ensure_workspace(
                max_t, hidden_size, q_size, kv_size, dtype, device
            )
            h_buf = torch.zeros((max_t, hidden_size), dtype=dtype, device=device)
            peer_view = getattr(self.transport, "peer_view", None)
            peer_buf = (
                torch.zeros((max_half, hidden_size), dtype=dtype, device=device)
                if peer_view is None
                else None
            )
            attn_out_buf = torch.zeros((max_t, q_size), dtype=dtype, device=device)
            positions = torch.zeros((max_t,), dtype=torch.long, device=device)
            cos_sin_full = (
                muse_rope_once.lookup(rope_src, positions, h_buf)
                if rope_src is not None
                else None
            )

            def _mark_row_dynamic(*tensors: torch.Tensor | None) -> None:
                if self.compile_backend is None:
                    return
                for t in tensors:
                    if t is not None and t.ndim >= 1 and t.shape[0] >= 2:
                        torch._dynamo.mark_dynamic(t, 0)

            def _exercise_total(t_total: int, *, mark_dyn: bool) -> None:
                mid = t_total // 2
                slices = (slice(0, mid), slice(mid, t_total))
                for sl in slices:
                    m = sl.stop - sl.start
                    h_sl = h_buf[sl]
                    n_sl = ws.norm_buf[:m]
                    if mark_dyn:
                        _mark_row_dynamic(h_sl, n_sl)
                    self._ops.gemma_rms_norm_into(
                        h_sl,
                        ln0.weight,
                        float(ln0.variance_epsilon),
                        n_sl,
                    )
                for lyr in rep_layers:
                    attn = lyr.self_attn
                    next_ln = (
                        layers[1].input_layernorm
                        if len(layers) > 1
                        else lyr.input_layernorm
                    )
                    fn_next = (
                        self._ops.ar_block_end_fused_next
                        if getattr(lyr, "_fuse_block_end", False)
                        else self._ops.ar_block_end_next
                    )
                    for slot, sl in enumerate(slices):
                        m = sl.stop - sl.start
                        norm_h = ws.norm_buf[:m]
                        qkvg_h = attn.project_qkvg(norm_h)
                        cs_sl = cos_sin_full[sl] if cos_sin_full is not None else None
                        q_sl = ws.q_buf[sl]
                        k_sl = ws.k_buf[sl]
                        v_sl = ws.v_buf[sl]
                        gate_sl = ws.gate_buf[sl]
                        if mark_dyn:
                            _mark_row_dynamic(qkvg_h, cs_sl, q_sl, k_sl, v_sl, gate_sl)
                        self._run_qk_rope_scatter(
                            attn,
                            qkvg_h,
                            cs_sl,
                            q_sl,
                            k_sl,
                            v_sl,
                            gate_sl,
                        )
                        del qkvg_h
                        _ = _post_attn_o_local(attn, attn_out_buf[sl], gate_sl)
                        loc_sl = ws.send_bufs[slot][:m]
                        peer_sl = (
                            peer_view(slot, (m, hidden_size), dtype)
                            if peer_view is not None
                            else peer_buf[:m]
                        )
                        h_sl = h_buf[sl]
                        if needs_volatile:
                            if hidden_size <= MAX_FUSED_BLOCK_END_COLS:
                                _fused_ar_block_end_cv(
                                    loc_sl,
                                    peer_sl,
                                    h_sl,
                                    lyr.post_attention_layernorm.weight,
                                    float(lyr.post_attention_layernorm.variance_epsilon),
                                    lyr.pre_feedforward_layernorm.weight,
                                    float(lyr.pre_feedforward_layernorm.variance_epsilon),
                                    norm_h,
                                )
                            else:
                                assert ws.reduced_buf is not None
                                red_sl = ws.reduced_buf[:m]
                                _ar_add_volatile(loc_sl, peer_sl, red_sl)
                                if mark_dyn:
                                    _mark_row_dynamic(red_sl, h_sl, norm_h)
                                self._ops.ar_block_end_next_single(
                                    red_sl,
                                    h_sl,
                                    lyr.post_attention_layernorm.weight,
                                    float(lyr.post_attention_layernorm.variance_epsilon),
                                    lyr.pre_feedforward_layernorm.weight,
                                    float(lyr.pre_feedforward_layernorm.variance_epsilon),
                                    norm_h,
                                )
                        else:
                            if mark_dyn:
                                _mark_row_dynamic(loc_sl, peer_sl, h_sl, norm_h)
                            fn_next(
                                loc_sl,
                                peer_sl,
                                h_sl,
                                lyr.post_attention_layernorm.weight,
                                float(lyr.post_attention_layernorm.variance_epsilon),
                                lyr.pre_feedforward_layernorm.weight,
                                float(lyr.pre_feedforward_layernorm.variance_epsilon),
                                norm_h,
                            )
                        _ = _mlp_local(lyr.mlp, norm_h)
                        if needs_volatile:
                            if hidden_size <= MAX_FUSED_BLOCK_END_COLS:
                                _fused_ar_block_end_cv(
                                    loc_sl,
                                    peer_sl,
                                    h_sl,
                                    lyr.post_feedforward_layernorm.weight,
                                    float(lyr.post_feedforward_layernorm.variance_epsilon),
                                    next_ln.weight,
                                    float(next_ln.variance_epsilon),
                                    norm_h,
                                )
                                _fused_ar_block_end_last_cv(
                                    loc_sl,
                                    peer_sl,
                                    h_sl,
                                    lyr.post_feedforward_layernorm.weight,
                                    float(lyr.post_feedforward_layernorm.variance_epsilon),
                                )
                            else:
                                assert ws.reduced_buf is not None
                                red_sl = ws.reduced_buf[:m]
                                _ar_add_volatile(loc_sl, peer_sl, red_sl)
                                if mark_dyn:
                                    _mark_row_dynamic(red_sl, h_sl, norm_h)
                                self._ops.ar_block_end_next_single(
                                    red_sl,
                                    h_sl,
                                    lyr.post_feedforward_layernorm.weight,
                                    float(lyr.post_feedforward_layernorm.variance_epsilon),
                                    next_ln.weight,
                                    float(next_ln.variance_epsilon),
                                    norm_h,
                                )
                                self._ops.ar_block_end_last_single(
                                    red_sl,
                                    h_sl,
                                    lyr.post_feedforward_layernorm.weight,
                                    float(lyr.post_feedforward_layernorm.variance_epsilon),
                                )
                        else:
                            if mark_dyn:
                                _mark_row_dynamic(loc_sl, peer_sl, h_sl, norm_h)
                            fn_next(
                                loc_sl,
                                peer_sl,
                                h_sl,
                                lyr.post_feedforward_layernorm.weight,
                                float(lyr.post_feedforward_layernorm.variance_epsilon),
                                next_ln.weight,
                                float(next_ln.variance_epsilon),
                                norm_h,
                            )
                            if mark_dyn:
                                _mark_row_dynamic(loc_sl, peer_sl, h_sl)
                            self._ops.ar_block_end_last(
                                loc_sl,
                                peer_sl,
                                h_sl,
                                lyr.post_feedforward_layernorm.weight,
                                float(lyr.post_feedforward_layernorm.variance_epsilon),
                            )
                h_full = h_buf[:t_total]
                if mark_dyn:
                    _mark_row_dynamic(h_full)
                _ = self._run_final_norm(model, h_full)

            for t_total in warmup_totals:
                _exercise_total(t_total, mark_dyn=True)

            all_sizes_ok = True
            if probe_totals:
                try:
                    with _fail_on_recompile_ctx(self.compile_backend is not None):
                        for t_total in probe_totals:
                            _exercise_total(t_total, mark_dyn=False)
                except Exception as exc:
                    all_sizes_ok = False
                    logger.warning(
                        "%s: dynamic half-size probe failed (%s: %s); restricting "
                        "overlap strictly to pre-compiled half sizes %s",
                        SWITCH,
                        type(exc).__name__,
                        exc,
                        sorted({h for t in warmup_totals for h in (t // 2, t - t // 2)}),
                    )

            del (
                h_buf,
                peer_buf,
                attn_out_buf,
                positions,
                cos_sin_full,
            )
            if cstream is not None:
                cstream.synchronize()

        if all_sizes_ok and probe_totals:
            self._warmed_all_sizes = True
            self._min_warmed_half = min(warmup_totals) // 2
            self._compiled_half_sizes = frozenset()
            self._compiled_ready = True
        else:
            self._warmed_all_sizes = False
            self._compiled_half_sizes = frozenset(
                h for t in warmup_totals for h in (t // 2, t - t // 2)
            )
            self._compiled_ready = bool(self._compiled_half_sizes)

        ws_mib = self.workspace_bytes() / (1024 * 1024)
        ipc_mib = float(getattr(self.transport, "total_bytes", 0)) / (1024 * 1024)
        logger.info_once(
            "%s: pre-READY compile warmed %d chunk size(s) across %d layer "
            "variant(s) (backend=%s, dynamic_all=%s, half_range=[%d..%d], "
            "volatile_cv=%s, workspace=%.1f MiB, ipc=%.1f MiB, total=%.1f MiB)",
            SWITCH,
            len(warmup_totals),
            len(rep_layers),
            self.compile_backend or "eager",
            self._warmed_all_sizes,
            self._min_warmed_half,
            self.max_half_rows,
            needs_volatile,
            ws_mib,
            ipc_mib,
            ws_mib + ipc_mib,
        )
        return len(warmup_totals)

    def _send_half(
        self,
        ws: _OverlapWorkspace,
        partial: torch.Tensor,
        slot: int,
        label: str,
    ) -> _ExchangeHandle:
        m = int(partial.shape[0])
        _wait_send_slot_free_compat(self.transport, slot)
        send_view = ws.send_bufs[slot][:m]
        send_view.copy_(partial)
        return _begin_exchange_compat(
            self.transport,
            send_view,
            slot,
            label=label,
            pinned_src=True,
        )

    def forward(
        self,
        model: Any,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        assert intermediate_tensors is None
        self.chunks += 1
        ref = inputs_embeds if inputs_embeds is not None else input_ids
        cstream = (
            self._get_compute_stream(ref.device)
            if ref is not None and ref.is_cuda
            else None
        )
        if cstream is None:
            return self._forward_on_current_stream(
                model, input_ids, positions, inputs_embeds
            )
        caller_stream = torch.cuda.current_stream(ref.device)
        if caller_stream.cuda_stream == cstream.cuda_stream:
            return self._forward_on_current_stream(
                model, input_ids, positions, inputs_embeds
            )
        assert self._entry_event is not None and self._exit_event is not None
        self._entry_event.record(caller_stream)
        cstream.wait_event(self._entry_event)
        for inp in (inputs_embeds, input_ids, positions):
            if inp is not None and inp.is_cuda:
                inp.record_stream(cstream)
        with torch.cuda.stream(cstream):
            out = self._forward_on_current_stream(
                model, input_ids, positions, inputs_embeds
            )
        self._exit_event.record(cstream)
        caller_stream.wait_event(self._exit_event)
        if isinstance(out, tuple):
            out[0].record_stream(caller_stream)
            for t in out[1]:
                t.record_stream(caller_stream)
        else:
            out.record_stream(caller_stream)
        return out

    def _forward_on_current_stream(
        self,
        model: Any,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        with torch.no_grad():
            if inputs_embeds is not None:
                # Clone once so in-place residual updates never mutate caller's tensor.
                h_buf = inputs_embeds.contiguous().clone()
            else:
                h_buf = model.embed_input_ids(input_ids).contiguous()

            rope = _shared_rope(model)
            cos_sin = (
                muse_rope_once.lookup(rope, positions, h_buf)
                if rope is not None
                else None
            )

            aux_hidden_states = model._maybe_add_hidden_state(
                [], model.start_layer, h_buf, None
            )
            tap_layers = frozenset(getattr(model, "aux_hidden_state_layers", ()))

            layers = [model.layers[i] for i in range(model.start_layer, model.end_layer)]
            if not layers:
                hidden_states = self._run_final_norm(model, h_buf)
                if len(aux_hidden_states) > 0:
                    return hidden_states, aux_hidden_states
                return hidden_states

            num_tokens = int(h_buf.shape[0])
            mid = num_tokens // 2
            rem = num_tokens - mid
            h_a = h_buf[:mid]
            h_b = h_buf[mid:]
            cos_sin_a = cos_sin[:mid] if cos_sin is not None else None
            cos_sin_b = cos_sin[mid:num_tokens] if cos_sin is not None else None

            layer0 = layers[0]
            q_size = int(layer0.self_attn.q_size)
            kv_size = int(layer0.self_attn.kv_size)
            hidden_size = int(h_buf.shape[1])
            dtype = h_buf.dtype
            device = h_buf.device

            # Persistent preallocated workspace reused across all layers & chunks.
            ws = self._ensure_workspace(
                num_tokens, hidden_size, q_size, kv_size, dtype, device
            )
            q_buf = ws.q_buf[:num_tokens]
            k_buf = ws.k_buf[:num_tokens]
            v_buf = ws.v_buf[:num_tokens]
            gate_a = ws.gate_buf[:mid]
            gate_b = ws.gate_buf[mid:num_tokens]
            norm_a = ws.norm_buf[:mid]
            norm_b = ws.norm_buf[:rem]

            # Layer 0 input norm + QKVg + QK-norm/RoPE + gate copy; delete qkvg before attn.
            ln0 = layer0.input_layernorm
            self._ops.gemma_rms_norm_into(
                h_a, ln0.weight, float(ln0.variance_epsilon), norm_a
            )
            qkvg_a = layer0.self_attn.project_qkvg(norm_a)
            self._run_qk_rope_scatter(
                layer0.self_attn,
                qkvg_a,
                cos_sin_a,
                q_buf[:mid],
                k_buf[:mid],
                v_buf[:mid],
                gate_a,
            )
            del qkvg_a

            self._ops.gemma_rms_norm_into(
                h_b, ln0.weight, float(ln0.variance_epsilon), norm_b
            )
            qkvg_b = layer0.self_attn.project_qkvg(norm_b)
            self._run_qk_rope_scatter(
                layer0.self_attn,
                qkvg_b,
                cos_sin_b,
                q_buf[mid:],
                k_buf[mid:],
                v_buf[mid:],
                gate_b,
            )
            del qkvg_b

            num_layers = len(layers)
            for idx, layer in enumerate(layers):
                layer_idx = model.start_layer + idx
                attn = layer.self_attn

                # 1. Undivided attention over [0:T] from pre-populated q/k/v_buf:
                #    KV writes, prefix hits, multi-request boundaries, images,
                #    and window masks run in one call, identical to stock.
                attn_out = attn.attn(q_buf, k_buf, v_buf)

                # 2. Row-wise post-attn (sigmoid gate + optional rot + local o_proj)
                #    copied into persistent send_bufs[slot] + overlapped AR1.
                o_a_part = _post_attn_o_local(attn, attn_out[:mid], gate_a)
                ex1_a = self._send_half(ws, o_a_part, 0, f"L{layer_idx}_attn_A")
                del o_a_part

                o_b_part = _post_attn_o_local(attn, attn_out[mid:], gate_b)
                del attn_out
                ex1_b = self._send_half(ws, o_b_part, 1, f"L{layer_idx}_attn_B")
                del o_b_part

                # 3. Fused AR1 (volatile .cv when flush=False) + attn block end
                #    + local MLP halves + overlapped AR2.
                self._run_ar_block_end_next(
                    layer,
                    ex1_a,
                    h_a,
                    layer.post_attention_layernorm,
                    layer.pre_feedforward_layernorm,
                    norm_a,
                    ws.reduced_buf,
                )
                del ex1_a
                mlp_a_part = _mlp_local(layer.mlp, norm_a)
                ex2_a = self._send_half(ws, mlp_a_part, 0, f"L{layer_idx}_mlp_A")
                del mlp_a_part

                self._run_ar_block_end_next(
                    layer,
                    ex1_b,
                    h_b,
                    layer.post_attention_layernorm,
                    layer.pre_feedforward_layernorm,
                    norm_b,
                    ws.reduced_buf,
                )
                del ex1_b
                mlp_b_part = _mlp_local(layer.mlp, norm_b)
                ex2_b = self._send_half(ws, mlp_b_part, 1, f"L{layer_idx}_mlp_B")
                del mlp_b_part

                # 4. Fused AR2 + MLP block end + next layer's QKVg + QK-norm/RoPE
                #    + gate copy into reused workspace (overlaps AR2B); delete qkvg before attn.
                if idx + 1 < num_layers:
                    next_layer = layers[idx + 1]
                    next_attn = next_layer.self_attn
                    self._run_ar_block_end_next(
                        layer,
                        ex2_a,
                        h_a,
                        layer.post_feedforward_layernorm,
                        next_layer.input_layernorm,
                        norm_a,
                        ws.reduced_buf,
                    )
                    del ex2_a
                    qkvg_a = next_attn.project_qkvg(norm_a)
                    self._run_qk_rope_scatter(
                        next_attn,
                        qkvg_a,
                        cos_sin_a,
                        q_buf[:mid],
                        k_buf[:mid],
                        v_buf[:mid],
                        gate_a,
                    )
                    del qkvg_a

                    self._run_ar_block_end_next(
                        layer,
                        ex2_b,
                        h_b,
                        layer.post_feedforward_layernorm,
                        next_layer.input_layernorm,
                        norm_b,
                        ws.reduced_buf,
                    )
                    del ex2_b
                    qkvg_b = next_attn.project_qkvg(norm_b)
                    self._run_qk_rope_scatter(
                        next_attn,
                        qkvg_b,
                        cos_sin_b,
                        q_buf[mid:],
                        k_buf[mid:],
                        v_buf[mid:],
                        gate_b,
                    )
                    del qkvg_b
                else:
                    self._run_ar_block_end_last(
                        ex2_a, h_a, layer.post_feedforward_layernorm, ws.reduced_buf
                    )
                    del ex2_a
                    self._run_ar_block_end_last(
                        ex2_b, h_b, layer.post_feedforward_layernorm, ws.reduced_buf
                    )
                    del ex2_b

                if (layer_idx + 1) in tap_layers:
                    model._maybe_add_hidden_state(
                        aux_hidden_states, layer_idx + 1, h_buf, None
                    )

            hidden_states = self._run_final_norm(model, h_buf)
            if len(aux_hidden_states) > 0:
                return hidden_states, aux_hidden_states
            return hidden_states


def maybe_create_prefill_overlap(
    vllm_config: Any,
    model: Any,
) -> MusePrefillOverlap | None:
    """Create ``MusePrefillOverlap`` when ``MERLIN_MUSE_PREFILL_OVERLAP=1``,
    failing closed at startup if the topology cannot run copy-engine overlap."""
    import vllm.envs as envs

    if not envs.MERLIN_MUSE_PREFILL_OVERLAP:
        return None

    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_world_size,
    )

    tp_size = get_tensor_model_parallel_world_size()
    pp_size = get_pp_group().world_size
    if tp_size != 2:
        raise ValueError(
            f"{SWITCH}=1 supports TP2 only (got tp_size={tp_size})"
        )
    if pp_size != 1:
        raise ValueError(
            f"{SWITCH}=1 supports PP1 only (got pp_size={pp_size})"
        )

    min_tokens = int(envs.MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS)
    if min_tokens < 2:
        raise ValueError(f"{MIN_TOKENS_ENV} must be >= 2, got {min_tokens}")

    sched = getattr(vllm_config, "scheduler_config", None)
    max_batched = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
    if max_batched > 0 and max_batched < min_tokens:
        raise ValueError(
            f"{SWITCH}=1: max_num_batched_tokens ({max_batched}) < "
            f"{MIN_TOKENS_ENV} ({min_tokens}); overlap could never run"
        )
    max_half_rows = (max(max_batched, min_tokens) + 1) // 2
    hidden_size = int(model.config.hidden_size)
    model_cfg = getattr(vllm_config, "model_config", None)
    dtype = getattr(model_cfg, "dtype", torch.bfloat16)
    elem_bytes = torch.empty((), dtype=dtype).element_size()

    enforce_eager = bool(getattr(model_cfg, "enforce_eager", False))
    comp_cfg = getattr(vllm_config, "compilation_config", None)
    comp_mode = getattr(comp_cfg, "mode", None)
    use_inductor = (not enforce_eager) and (
        comp_mode is None or int(comp_mode) != 0
    )

    transport = CopyEngineTP2AllReduce(
        max_half_rows=max_half_rows,
        hidden_size=hidden_size,
        element_size=elem_bytes,
    )
    logger.info_once(
        "%s=1 active: TP2 copy-engine compiled row-halves overlap from %d tokens "
        "(max_half_rows=%d, %.1f MiB IPC buffer/card, volatile_cv=%s, "
        "backend=%s, undivided attention)",
        SWITCH,
        min_tokens,
        max_half_rows,
        transport.total_bytes / (1024 * 1024),
        getattr(transport, "needs_volatile_peer_load", False),
        "inductor" if use_inductor else "eager",
    )
    return MusePrefillOverlap(
        transport=transport,
        min_tokens=min_tokens,
        max_half_rows=max_half_rows,
        compile_backend="inductor" if use_inductor else None,
        require_warmup=True,
    )
