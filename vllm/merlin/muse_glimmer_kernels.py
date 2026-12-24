# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Lossless sm_86 helpers for Muse Glimmer attention and dense MLP rotation.

Provides:
  * A fused 2D row-strided ``sigmoid(gate) * attn_output`` Triton CUDA kernel
    that avoids materializing ``sigmoid(gate)`` in HBM while rounding
    ``sigmoid(gate)`` to the input dtype before multiplying (matching PyTorch
    ``torch.sigmoid(gate) * attn_output`` bit-for-bit in BF16/FP16/FP32) and
    handling strided ``qkvg`` gate slices identically for M=1 and M>1.
  * Opt-in, fail-closed ``merlin_dense_rotation`` metadata validation and
    orthonormal block-Sylvester Hadamard activation rotation reusing
    ``vllm.merlin.moe_rotation``. Inert (zero overhead) when the checkpoint
    carries no ``merlin_dense_rotation`` record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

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


DENSE_ROTATION_SCHEMA_KEY = "merlin_dense_rotation"
DENSE_ROTATION_SCHEMA_VERSION = 1
DENSE_ROTATION_KIND = "local_hadamard"
DENSE_ROTATION_TRANSFORM = "sylvester_orthonormal"
_MAX_ROTATION_BLOCK = 1 << 15
MAX_FUSED_BLOCK_END_COLS = 8192
_DECODER_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_NON_TARGET_RE = re.compile(
    r"(?:^|\.)(mtp|mtp_layers|draft|draft_model|dflash\w*|eagle\w*)(?:\.|$)"
)


class DenseRotationError(ValueError):
    """Malformed ``merlin_dense_rotation`` record or incompatible TP shard."""


def _is_pow2(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def _require_pos_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise DenseRotationError(f"{name} must be a positive int, got {value!r}")
    return value


def _require_nonneg_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DenseRotationError(f"{name} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class DenseRotation:
    """Validated ``quantization_config.merlin_dense_rotation`` record."""

    pre_block: int
    post_block: int
    post_tp_max: int
    layers: frozenset[int] | None
    fingerprint: str
    hidden_size: int | None = None
    intermediate_size: int | None = None

    @classmethod
    def from_config(cls, record: object) -> DenseRotation:
        if not isinstance(record, dict):
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY} must be an object, "
                f"got {type(record).__name__}"
            )
        if record.get("version") != DENSE_ROTATION_SCHEMA_VERSION:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.version {record.get('version')!r} "
                f"is not supported (expected {DENSE_ROTATION_SCHEMA_VERSION})"
            )
        if record.get("kind") != DENSE_ROTATION_KIND:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.kind {record.get('kind')!r} "
                f"is not supported (expected {DENSE_ROTATION_KIND!r})"
            )
        if record.get("transform") != DENSE_ROTATION_TRANSFORM:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.transform {record.get('transform')!r} "
                f"is not supported (expected {DENSE_ROTATION_TRANSFORM!r})"
            )
        pre_rec = record.get("pre")
        if pre_rec is None:
            pre_block = 0
        elif isinstance(pre_rec, dict):
            pre_block = _require_nonneg_int(
                f"{DENSE_ROTATION_SCHEMA_KEY}.pre.block", pre_rec.get("block", 0)
            )
        else:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.pre must be an object or null"
            )
        post_rec = record.get("post")
        if post_rec is None:
            post_block = 0
            tp_max = 1
        elif isinstance(post_rec, dict):
            post_block = _require_nonneg_int(
                f"{DENSE_ROTATION_SCHEMA_KEY}.post.block", post_rec.get("block", 0)
            )
            tp_max = _require_pos_int(
                f"{DENSE_ROTATION_SCHEMA_KEY}.post.tp_max", post_rec.get("tp_max", 1)
            )
        else:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.post must be an object or null"
            )
        for label, block in (("pre", pre_block), ("post", post_block)):
            if block != 0 and (not _is_pow2(block) or block > _MAX_ROTATION_BLOCK):
                raise DenseRotationError(
                    f"{DENSE_ROTATION_SCHEMA_KEY}.{label}.block {block} must be a "
                    f"power of two <= {_MAX_ROTATION_BLOCK}"
                )
        if pre_block == 0 and post_block == 0:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY} rotates nothing (pre and post blocks are 0)"
            )
        layers = record.get("layers", "all")
        if layers == "all":
            layer_set: frozenset[int] | None = None
        elif isinstance(layers, (list, tuple)) and all(
            isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in layers
        ):
            layer_set = frozenset(layers)
        else:
            raise DenseRotationError(
                f"{DENSE_ROTATION_SCHEMA_KEY}.layers must be 'all' or a list of "
                "non-negative ints"
            )
        hidden_size = (
            _require_pos_int(
                f"{DENSE_ROTATION_SCHEMA_KEY}.hidden_size", record["hidden_size"]
            )
            if record.get("hidden_size") is not None
            else None
        )
        intermediate_size = (
            _require_pos_int(
                f"{DENSE_ROTATION_SCHEMA_KEY}.intermediate_size",
                record["intermediate_size"],
            )
            if record.get("intermediate_size") is not None
            else None
        )
        canon = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return cls(
            pre_block=pre_block,
            post_block=post_block,
            post_tp_max=tp_max,
            layers=layer_set,
            fingerprint=hashlib.sha256(canon.encode()).hexdigest()[:12],
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        )

    def applies_to(self, layer_name: str) -> bool:
        if _NON_TARGET_RE.search(layer_name):
            return False
        if self.layers is None:
            return True
        m = _DECODER_LAYER_RE.search(layer_name)
        return m is not None and int(m.group(1)) in self.layers

    def validate_shard(
        self,
        hidden_size: int,
        intermediate_local: int,
        tp_size: int = 1,
    ) -> None:
        if tp_size < 1:
            raise DenseRotationError(f"tp_size must be >= 1, got {tp_size}")
        if self.hidden_size is not None and hidden_size != self.hidden_size:
            raise DenseRotationError(
                f"dense rotation record built for hidden_size={self.hidden_size}, "
                f"got {hidden_size}"
            )
        if (
            self.intermediate_size is not None
            and intermediate_local * tp_size != self.intermediate_size
        ):
            raise DenseRotationError(
                f"dense rotation record built for "
                f"intermediate_size={self.intermediate_size}, "
                f"got {intermediate_local} x TP{tp_size}"
            )
        if self.pre_block and hidden_size % self.pre_block != 0:
            raise DenseRotationError(
                f"hidden_size {hidden_size} is not a multiple of "
                f"pre_block {self.pre_block}"
            )
        if self.post_block:
            if tp_size > self.post_tp_max:
                raise DenseRotationError(
                    f"post_block {self.post_block} supports TP <= {self.post_tp_max}, "
                    f"got TP{tp_size}"
                )
            if intermediate_local % self.post_block != 0:
                raise DenseRotationError(
                    f"local intermediate_size {intermediate_local} is not a multiple "
                    f"of post_block {self.post_block} (TP{tp_size})"
                )


def dense_rotation_record_of_hf_config(hf_config: object) -> dict | None:
    """Extract ``quantization_config.merlin_dense_rotation`` if present."""
    return rotation_record_of_hf_config(hf_config, DENSE_ROTATION_SCHEMA_KEY)


def rotation_record_of_hf_config(hf_config: object, key: str) -> dict | None:
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        qc = getattr(cfg, "quantization_config", None) if cfg is not None else None
        if qc is not None and not isinstance(qc, dict):
            qc = qc.to_dict() if hasattr(qc, "to_dict") else getattr(qc, "__dict__", None)
        if isinstance(qc, dict) and key in qc:
            rec = qc[key]
            if rec is None:
                raise DenseRotationError(f"{key} is present but null")
            return rec
    return None


def resolve_dense_rotation(
    record: object | None,
    *,
    layer_name: str,
    hidden_size: int,
    intermediate_local: int,
    tp_size: int = 1,
) -> DenseRotation | None:
    """Validate and resolve the dense rotation for one decoder MLP, or None."""
    if record is None:
        return None
    rot = record if isinstance(record, DenseRotation) else DenseRotation.from_config(record)
    if not rot.applies_to(layer_name):
        return None
    rot.validate_shard(
        hidden_size=hidden_size,
        intermediate_local=intermediate_local,
        tp_size=tp_size,
    )
    return rot


@torch.library.custom_op("vllm::muse_glimmer_dense_rotate", mutates_args=())
def _muse_glimmer_dense_rotate_op(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.numel() == 0:
        return torch.empty_like(x)  # an op's result never aliases its input
    if x.is_cuda:
        from vllm.merlin.moe_rotation import rotate

        return rotate(x, block)
    from vllm.merlin.moe_rotation import fwht_torch

    return fwht_torch(x, block)


@_muse_glimmer_dense_rotate_op.register_fake
def _muse_glimmer_dense_rotate_fake(x: torch.Tensor, block: int) -> torch.Tensor:
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def dense_rotate(x: torch.Tensor, block: int) -> torch.Tensor:
    """Orthonormal block-Sylvester Hadamard transform reusing ``moe_rotation``.

    One opaque op on every device: ``torch.compile`` cannot trace the kernel launch (Triton reads its runtime knobs in a
    C extension) and must not specialise on the number of rows."""
    return torch.ops.vllm.muse_glimmer_dense_rotate(x, block)


if _TRITON_AVAILABLE:

    @triton.jit
    def _sigmoid_mul_kernel(
        gate_ptr,
        out_ptr,
        res_ptr,
        n_rows,
        n_cols,
        gate_stride_m,
        gate_stride_d,
        out_stride_m,
        out_stride_d,
        res_stride_m,
        res_stride_d,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_block = tl.program_id(1)
        if row >= n_rows:
            return
        cols = col_block * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < n_cols
        g_ptrs = (
            gate_ptr
            + row.to(tl.int64) * gate_stride_m
            + cols.to(tl.int64) * gate_stride_d
        )
        o_ptrs = (
            out_ptr
            + row.to(tl.int64) * out_stride_m
            + cols.to(tl.int64) * out_stride_d
        )
        r_ptrs = (
            res_ptr
            + row.to(tl.int64) * res_stride_m
            + cols.to(tl.int64) * res_stride_d
        )
        g = tl.load(g_ptrs, mask=mask, other=0.0)
        o = tl.load(o_ptrs, mask=mask, other=0.0)
        # Round sigmoid(gate) to the input dtype BEFORE multiplying so BF16/FP16
        # matches PyTorch's ``torch.sigmoid(gate) * attn_output`` bit-for-bit.
        sig = tl.sigmoid(g.to(tl.float32)).to(gate_ptr.dtype.element_ty)
        r = sig.to(tl.float32) * o.to(tl.float32)
        tl.store(r_ptrs, r.to(res_ptr.dtype.element_ty), mask=mask)


def _as_2d_strided(t: torch.Tensor) -> tuple[int, int, int, int] | None:
    """Return ``(n_rows, n_cols, stride_m, stride_d)`` if ``t`` is a row-strided
    tensor with unit inner stride and non-negative row stride, else ``None``.
    """
    if t.ndim == 0 or t.stride(-1) != 1:
        return None
    n_cols = int(t.shape[-1])
    if t.ndim == 1:
        return (1, n_cols, n_cols, 1)
    stride_m = int(t.stride(-2))
    if stride_m < 0:
        return None
    if t.ndim == 2:
        return (int(t.shape[0]), n_cols, stride_m, 1)
    n_rows = int(t.shape[-2])
    expected = n_rows * stride_m
    for i in range(t.ndim - 3, -1, -1):
        dim = int(t.shape[i])
        if dim > 1 and int(t.stride(i)) != expected:
            return None
        expected *= dim
        n_rows *= dim
    return (n_rows, n_cols, stride_m, 1)


def _sigmoid_mul_fallback(
    gate: torch.Tensor, attn_output: torch.Tensor
) -> torch.Tensor:
    return torch.sigmoid(gate) * attn_output


def _can_use_triton_sigmoid_mul(
    gate: torch.Tensor, attn_output: torch.Tensor
) -> bool:
    return (
        _TRITON_AVAILABLE
        and gate.is_cuda
        and attn_output.is_cuda
        and gate.device == attn_output.device
        and gate.shape == attn_output.shape
        and gate.dtype == attn_output.dtype
        and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and _as_2d_strided(gate) is not None
        and _as_2d_strided(attn_output) is not None
    )


@torch.library.custom_op("vllm::muse_glimmer_sigmoid_mul", mutates_args=())
def _muse_glimmer_sigmoid_mul_op(
    gate: torch.Tensor, attn_output: torch.Tensor
) -> torch.Tensor:
    if gate.shape != attn_output.shape:
        raise ValueError(
            f"sigmoid_mul shape mismatch: gate={tuple(gate.shape)} vs "
            f"attn_output={tuple(attn_output.shape)}"
        )
    if not _can_use_triton_sigmoid_mul(gate, attn_output):
        return _sigmoid_mul_fallback(gate, attn_output)
    g_layout = _as_2d_strided(gate)
    o_layout = _as_2d_strided(attn_output)
    if g_layout is None or o_layout is None:
        return _sigmoid_mul_fallback(gate, attn_output)
    n_rows, n_cols, g_stride_m, g_stride_d = g_layout
    _, _, o_stride_m, o_stride_d = o_layout
    res = torch.empty(
        attn_output.shape,
        dtype=attn_output.dtype,
        device=attn_output.device,
    )
    if n_rows == 0 or n_cols == 0:
        return res
    block_d = 1024
    grid = (n_rows, (n_cols + block_d - 1) // block_d)
    _sigmoid_mul_kernel[grid](
        gate,
        attn_output,
        res,
        n_rows,
        n_cols,
        g_stride_m,
        g_stride_d,
        o_stride_m,
        o_stride_d,
        n_cols,
        1,
        BLOCK_D=block_d,
    )
    return res


@_muse_glimmer_sigmoid_mul_op.register_fake
def _muse_glimmer_sigmoid_mul_fake(
    gate: torch.Tensor, attn_output: torch.Tensor
) -> torch.Tensor:
    return torch.empty(
        attn_output.shape,
        dtype=attn_output.dtype,
        device=attn_output.device,
    )


def sigmoid_mul(gate: torch.Tensor, attn_output: torch.Tensor) -> torch.Tensor:
    """Compute ``sigmoid(gate) * attn_output`` without extra HBM round-trips.

    Supports any row-strided ``gate`` or ``attn_output`` with ``stride(-1) == 1``
    (e.g. ``gate`` sliced out of a fused ``qkvg`` projection for both M=1 and
    M>1) so decode, verify, and prefill share the exact same kernel path with
    BF16/FP16 intermediate rounding matching PyTorch bit-for-bit. Falls back to
    ``torch.sigmoid(gate) * attn_output`` on CPU, non-CUDA devices, mismatched
    dtypes/shapes, non-unit inner stride, or when Triton is unavailable.
    All of that is decided inside the op: layout checks in traced code would
    pin the number of rows the compiled model accepts.
    """
    return torch.ops.vllm.muse_glimmer_sigmoid_mul(gate, attn_output)


# ---------------------------------------------------------------------------
# Lever 6: fused SiluAndMul + post-SiLU FP32 FWHT (one opaque custom op)
# ---------------------------------------------------------------------------


@torch.library.custom_op("vllm::muse_glimmer_silu_and_mul_rotate", mutates_args=())
def _muse_glimmer_silu_and_mul_rotate_op(
    gate_up: torch.Tensor, block: int
) -> torch.Tensor:
    if gate_up.ndim < 1 or gate_up.shape[-1] % 2 != 0:
        raise ValueError(
            f"silu_and_mul_rotate expects last dim divisible by 2, "
            f"got {tuple(gate_up.shape)}"
        )
    d = gate_up.shape[-1] // 2
    if not _is_pow2(block) or d % block != 0:
        raise ValueError(
            f"silu_and_mul_rotate: block {block} must be a power of two dividing {d}"
        )
    out_shape = (*gate_up.shape[:-1], d)
    if gate_up.numel() == 0:
        return torch.empty(out_shape, dtype=gate_up.dtype, device=gate_up.device)
    if gate_up.is_cuda:
        from vllm.merlin import moe_rotation

        backend = moe_rotation._pick_backend(gate_up)
        flat_in = gate_up.contiguous().reshape(-1, 2 * d)
        flat_out = torch.empty(
            (flat_in.shape[0], d), dtype=gate_up.dtype, device=gate_up.device
        )
        if (
            _TRITON_AVAILABLE
            and backend == "fp32"
            and gate_up.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            from vllm.merlin import moe_rotation_fp32

            moe_rotation_fp32.silu_and_mul_fwht_fp32(flat_out, flat_in, block)
            return flat_out.reshape(out_shape)
        torch.ops._C.silu_and_mul(flat_out, flat_in)
        return moe_rotation.rotate(flat_out, block).reshape(out_shape)
    from vllm.merlin.moe_rotation import fwht_torch

    act = F.silu(gate_up[..., :d]) * gate_up[..., d:]
    return fwht_torch(act, block)


@_muse_glimmer_silu_and_mul_rotate_op.register_fake
def _muse_glimmer_silu_and_mul_rotate_fake(
    gate_up: torch.Tensor, block: int
) -> torch.Tensor:
    if gate_up.ndim < 1 or gate_up.shape[-1] % 2 != 0:
        raise ValueError(
            f"silu_and_mul_rotate expects last dim divisible by 2, "
            f"got {tuple(gate_up.shape)}"
        )
    d = gate_up.shape[-1] // 2
    if not _is_pow2(block) or d % block != 0:
        raise ValueError(
            f"silu_and_mul_rotate: block {block} must be a power of two dividing {d}"
        )
    return torch.empty((*gate_up.shape[:-1], d), dtype=gate_up.dtype, device=gate_up.device)


def silu_and_mul_rotate(gate_up: torch.Tensor, block: int) -> torch.Tensor:
    """Fused ``SiluAndMul`` + post-SiLU FP32 block Hadamard rotation.

    One opaque custom op for ``torch.compile``: dispatches to
    ``moe_rotation_fp32.silu_and_mul_fwht_fp32`` on CUDA (FP32 backend),
    bit-identical to ``SiluAndMul`` followed by ``dense_rotate``.
    """
    return torch.ops.vllm.muse_glimmer_silu_and_mul_rotate(gate_up, block)


# ---------------------------------------------------------------------------
# Lever 6: fused Gemma block end (post-norm + residual add + next pre-norm)
# ---------------------------------------------------------------------------


def _gemma_rms_norm_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    """Exact ``GemmaRMSNorm`` reference matching ``vllm.ir.ops.rms_norm``."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    w_f32 = weight.to(torch.float32) + 1.0
    return (x_f32 * torch.rsqrt(variance + eps) * w_f32).to(orig_dtype)


def _fused_gemma_block_end_fallback(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    norm1 = _gemma_rms_norm_ref(x, post_weight, post_eps)
    new_residual = residual + norm1
    next_normed = _gemma_rms_norm_ref(new_residual, pre_weight, pre_eps)
    return next_normed, new_residual


if _TRITON_AVAILABLE:

    @triton.jit
    def _mg_rne_bf16_bits(v):
        bits = tl.where(
            v != v, tl.full((), 0x7FFF0000, tl.uint32), v.to(tl.uint32, bitcast=True)
        )
        rounded = (bits + (0x7FFF + ((bits >> 16) & 1))) >> 16
        return rounded.to(tl.uint16)

    @triton.jit
    def _mg_rne_bf16_in_fp32(v):
        return (_mg_rne_bf16_bits(v).to(tl.uint32) << 16).to(tl.float32, bitcast=True)

    @triton.jit
    def _mg_cast_to_dst(
        v,
        dst_dtype,
        OUT_BF16: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        if OUT_BF16 and (not USE_HW_BF16_CVT):
            return _mg_rne_bf16_bits(v).to(tl.bfloat16, bitcast=True)
        return v.to(dst_dtype)

    @triton.jit
    def _mg_round_in_fp32(
        v,
        OUT_BF16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        if OUT_BF16:
            if USE_HW_BF16_CVT:
                return v.to(tl.bfloat16).to(tl.float32)
            return _mg_rne_bf16_in_fp32(v)
        if OUT_FP16:
            return v.to(tl.float16).to(tl.float32)
        return v

    @triton.jit
    def _fused_gemma_block_end_kernel(
        x_ptr,
        res_ptr,
        w1_ptr,
        w2_ptr,
        out_norm_ptr,
        out_res_ptr,
        n_rows,
        x_stride_m,
        res_stride_m,
        out_norm_stride_m,
        out_res_stride_m,
        eps1,
        eps2,
        N_COLS: tl.constexpr,
        BLOCK_N: tl.constexpr,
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

        # 1. Post-norm: GemmaRMSNorm(x, w1, eps1), rounded once to activation dtype.
        x_f32 = tl.load(
            x_ptr + row64 * x_stride_m + cols64, mask=mask, other=0.0
        ).to(tl.float32)
        sum1 = tl.sum(x_f32 * x_f32, axis=0)
        if USE_LIBDEVICE:
            var1 = tldevice.div_rn(sum1, n_cols_f32)
            inv_rms1 = tldevice.rsqrt(var1 + eps1)
        else:
            var1 = (sum1 / n_cols_f32).to(tl.float32)
            inv_rms1 = (1.0 / tl.sqrt((var1 + eps1).to(tl.float32))).to(tl.float32)
        w1 = tl.load(w1_ptr + cols64, mask=mask, other=0.0).to(tl.float32) + 1.0
        n1_f32 = (x_f32 * inv_rms1) * w1
        n1_r = _mg_round_in_fp32(n1_f32, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT)

        # 2. Residual add: new_residual = residual + norm1 (exact activation dtype add).
        res_f32 = tl.load(
            res_ptr + row64 * res_stride_m + cols64, mask=mask, other=0.0
        ).to(tl.float32)
        new_res_f32 = res_f32 + n1_r
        new_res_dst = _mg_cast_to_dst(
            new_res_f32, out_res_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(
            out_res_ptr + row64 * out_res_stride_m + cols64,
            new_res_dst,
            mask=mask,
        )
        r_f32 = _mg_round_in_fp32(new_res_f32, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT)
        r_f32 = tl.where(mask, r_f32, 0.0)

        # 3. Pre-norm: GemmaRMSNorm(new_residual, w2, eps2).
        sum2 = tl.sum(r_f32 * r_f32, axis=0)
        if USE_LIBDEVICE:
            var2 = tldevice.div_rn(sum2, n_cols_f32)
            inv_rms2 = tldevice.rsqrt(var2 + eps2)
        else:
            var2 = (sum2 / n_cols_f32).to(tl.float32)
            inv_rms2 = (1.0 / tl.sqrt((var2 + eps2).to(tl.float32))).to(tl.float32)
        w2 = tl.load(w2_ptr + cols64, mask=mask, other=0.0).to(tl.float32) + 1.0
        n2_f32 = (r_f32 * inv_rms2) * w2
        n2_dst = _mg_cast_to_dst(
            n2_f32, out_norm_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT
        )
        tl.store(
            out_norm_ptr + row64 * out_norm_stride_m + cols64,
            n2_dst,
            mask=mask,
        )


def _fused_gemma_block_end_triton(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``_fused_gemma_block_end_kernel`` (CUDA or ``TRITON_INTERPRET=1``)."""
    from vllm.merlin.moe_rotation_fp32 import _is_triton_interpret, _use_hw_bf16_cvt

    x_layout = _as_2d_strided(x)
    r_layout = _as_2d_strided(residual)
    if x_layout is None or r_layout is None:
        raise ValueError("fused_gemma_block_end_triton requires row-strided unit-inner tensors")
    n_rows, n_cols, x_stride_m, _ = x_layout
    _, _, r_stride_m, _ = r_layout
    out_norm = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    out_res = torch.empty(residual.shape, dtype=residual.dtype, device=residual.device)
    if n_rows == 0 or n_cols == 0:
        return out_norm, out_res
    if n_cols > MAX_FUSED_BLOCK_END_COLS:
        raise ValueError(
            f"fused_gemma_block_end_triton supports at most {MAX_FUSED_BLOCK_END_COLS} "
            f"columns, got {n_cols}"
        )
    w1 = post_weight.contiguous()
    w2 = pre_weight.contiguous()
    block_n = max(16, triton.next_power_of_2(n_cols))
    num_warps = 8 if block_n >= 4096 else (4 if block_n >= 1024 else 2)
    is_interp = _is_triton_interpret()
    launch_kw = {} if is_interp else {"enable_fp_fusion": False}
    _fused_gemma_block_end_kernel[(n_rows,)](
        x,
        residual,
        w1,
        w2,
        out_norm,
        out_res,
        n_rows,
        x_stride_m,
        r_stride_m,
        n_cols,
        n_cols,
        float(post_eps),
        float(pre_eps),
        N_COLS=n_cols,
        BLOCK_N=block_n,
        OUT_BF16=x.dtype == torch.bfloat16,
        OUT_FP16=x.dtype == torch.float16,
        USE_LIBDEVICE=x.is_cuda and not is_interp,
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(x),
        num_warps=num_warps,
        **launch_kw,
    )
    return out_norm, out_res


def _can_use_triton_fused_block_end(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
) -> bool:
    return (
        _TRITON_AVAILABLE
        and x.is_cuda
        and residual.is_cuda
        and post_weight.device == x.device
        and pre_weight.device == x.device
        and residual.device == x.device
        and x.shape == residual.shape
        and x.dtype == residual.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and post_weight.ndim == 1
        and pre_weight.ndim == 1
        and post_weight.shape[0] == x.shape[-1]
        and pre_weight.shape[0] == x.shape[-1]
        and 0 < x.shape[-1] <= MAX_FUSED_BLOCK_END_COLS
        and _as_2d_strided(x) is not None
        and _as_2d_strided(residual) is not None
    )


@torch.library.custom_op("vllm::muse_glimmer_fused_block_end", mutates_args=())
def _muse_glimmer_fused_block_end_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape != residual.shape:
        raise ValueError(
            f"fused_gemma_block_end shape mismatch: x={tuple(x.shape)} vs "
            f"residual={tuple(residual.shape)}"
        )
    if x.dtype != residual.dtype:
        raise ValueError(
            f"fused_gemma_block_end dtype mismatch: x={x.dtype} vs residual={residual.dtype}"
        )
    if x.ndim < 1 or post_weight.shape != (x.shape[-1],) or pre_weight.shape != (x.shape[-1],):
        raise ValueError(
            f"fused_gemma_block_end weight mismatch: x={tuple(x.shape)}, "
            f"post_weight={tuple(post_weight.shape)}, pre_weight={tuple(pre_weight.shape)}"
        )
    if x.numel() == 0:
        return (
            torch.empty(x.shape, dtype=x.dtype, device=x.device),
            torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
        )
    if _can_use_triton_fused_block_end(x, residual, post_weight, pre_weight):
        return _fused_gemma_block_end_triton(
            x, residual, post_weight, post_eps, pre_weight, pre_eps
        )
    return _fused_gemma_block_end_fallback(
        x, residual, post_weight, post_eps, pre_weight, pre_eps
    )


@_muse_glimmer_fused_block_end_op.register_fake
def _muse_glimmer_fused_block_end_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape != residual.shape:
        raise ValueError(
            f"fused_gemma_block_end shape mismatch: x={tuple(x.shape)} vs "
            f"residual={tuple(residual.shape)}"
        )
    if x.dtype != residual.dtype:
        raise ValueError(
            f"fused_gemma_block_end dtype mismatch: x={x.dtype} vs residual={residual.dtype}"
        )
    if x.ndim < 1 or post_weight.shape != (x.shape[-1],) or pre_weight.shape != (x.shape[-1],):
        raise ValueError(
            f"fused_gemma_block_end weight mismatch: x={tuple(x.shape)}, "
            f"post_weight={tuple(post_weight.shape)}, pre_weight={tuple(pre_weight.shape)}"
        )
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(residual.shape, dtype=residual.dtype, device=residual.device),
    )


def fused_gemma_block_end(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    post_eps: float,
    pre_weight: torch.Tensor,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``post_norm(x) -> + residual -> pre_norm(new_residual)`` in one op.

    Returns ``(next_normed, new_residual)`` where ``new_residual`` is the exact
    un-normed residual (for the next block's residual and DFlash aux taps) and
    ``next_normed`` is the GemmaRMSNorm output for the following block. One
    opaque custom op for ``torch.compile``.
    """
    return torch.ops.vllm.muse_glimmer_fused_block_end(
        x, residual, post_weight, post_eps, pre_weight, pre_eps
    )
