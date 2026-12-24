# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Standalone dense qrecipe adapter for Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B).

Supports:
  * Schemes ``w4_g128``, ``w4_w5dn_g128``, and ``w5_g128`` for the 52 dense
    decoder MLP blocks (``gate_proj``, ``up_proj``, ``down_proj``; ``H=6656``,
    ``I=19968``).
  * Exact ``Fraction(32, 5)`` dense LSB-first ``uint5`` packing/unpacking
    matching Humming ``0.1.20`` (32 elements -> 5 ``int32`` words, ``5.125 bpw``
    including ``g128`` FP16 scales), with portable ``int64 <-> int32`` masking
    (no ``view(torch.uint32)`` assumptions).
  * TP1/TP2/TP4-aligned R3 Hadamard rotation (``pre_block=512``,
    ``post_block=128``, ``post_tp_max=4``) emitting the exact
    ``quantization_config.merlin_dense_rotation`` schema consumed by
    ``MuseGlimmerMLP`` in ``vllm/model_executor/models/muse_glimmer.py``.
  * Hard BF16 dtype locks on all 52L attention projections, ``lm_head``,
    ``embed_tokens``, and the 50L vision tower (preserving FP32 norms cleanly).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import torch

MODEL_ID = "meta-models/Muse-Glimmer-1.5-30B"
DRAFTER_ID = "meta-models/Muse-Glimmer-1.5-30B-assistant"

NUM_HIDDEN_LAYERS = 52
HIDDEN_SIZE = 6656  # 13 * 512
INTERMEDIATE_SIZE = 19968  # 4 * 39 * 128
VOCAB_SIZE = 202048
NUM_ATTENTION_HEADS = 32
NUM_KEY_VALUE_HEADS = 2
HEAD_DIM = 128
NUM_VISION_LAYERS = 50

DEFAULT_PRE_BLOCK = 512
DEFAULT_POST_BLOCK = 128
DEFAULT_POST_TP_MAX = 4
DEFAULT_GROUP_SIZE = 128

UINT5_ELEMENTS_PER_WORD = Fraction(32, 5)
UINT4_ELEMENTS_PER_WORD = Fraction(32, 4)

DENSE_ROTATION_SCHEMA_KEY = "merlin_dense_rotation"
DENSE_ROTATION_SCHEMA_VERSION = 1
DENSE_ROTATION_KIND = "local_hadamard"
DENSE_ROTATION_TRANSFORM = "sylvester_orthonormal"
SIGN_ALGO = "sha256-ctr-bits-v1"
_MAX_ROTATION_BLOCK = 1 << 15

_MLP_TARGET_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"
)
_VISION_RE = re.compile(
    r"(?:^|\.)(vision_tower|vision_encoder|vision_adapter|vision_projection)(?:\.|$)"
)
_PROTECTED_ATTN_RE = re.compile(
    r"(?:^|\.)self_attn\.(q_proj|k_proj|v_proj|o_proj|qkv_proj|qkvg_proj|"
    r"output_gate_proj|gate_proj)(?:\.|$)"
)
_NORM_RE = re.compile(
    r"(?:^|\.)(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
    r"post_feedforward_layernorm|qk_norm|embed_norm|perception_emb_norm|"
    r"output_norm|output_norm_enc|norm|norm1|norm2|ln_1|ln_2|ln_pre|ln_post)(?:\.|$)"
)


@dataclass(frozen=True)
class SchemeSpec:
    name: str
    gate_bits: int
    up_bits: int
    down_bits: int
    group_size: int = DEFAULT_GROUP_SIZE

    def bits_for(self, proj: str) -> int:
        if proj == "gate_proj":
            return self.gate_bits
        if proj == "up_proj":
            return self.up_bits
        if proj == "down_proj":
            return self.down_bits
        raise ValueError(f"Unknown dense MLP projection: {proj!r}")


SCHEMES: dict[str, SchemeSpec] = {
    "w4_g128": SchemeSpec("w4_g128", 4, 4, 4, DEFAULT_GROUP_SIZE),
    "w4_w5dn_g128": SchemeSpec("w4_w5dn_g128", 4, 4, 5, DEFAULT_GROUP_SIZE),
    "w5_g128": SchemeSpec("w5_g128", 5, 5, 5, DEFAULT_GROUP_SIZE),
}


def _is_pow2(n: int) -> bool:
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def _u32_to_i32(x: torch.Tensor) -> torch.Tensor:
    """Portably reinterpret uint32 bit patterns stored in int64 as signed int32."""
    x = x & 0xFFFFFFFF
    return torch.where(x >= 0x80000000, x - 0x100000000, x).to(torch.int32)


def bits_per_weight_exact(bits: int, group_size: int = DEFAULT_GROUP_SIZE) -> Fraction:
    """Exact effective bits/weight including FP16 group scales."""
    if bits not in (4, 5):
        raise ValueError(f"Unsupported bit-width {bits}; expected 4 or 5")
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")
    return Fraction(bits, 1) + Fraction(16, group_size)


def packed_uint5_word_count(in_features: int) -> int:
    """Exact ``int32`` word count per row for LSB-first dense ``uint5`` packing."""
    if in_features < 0:
        raise ValueError(f"in_features must be non-negative, got {in_features}")
    return (in_features * 5 + 31) // 32


def packed_uint4_word_count(in_features: int) -> int:
    """Exact ``int32`` word count per row for LSB-first dense ``uint4b8`` packing."""
    if in_features < 0:
        raise ValueError(f"in_features must be non-negative, got {in_features}")
    return (in_features * 4 + 31) // 32


def packed_uint5_byte_count(out_features: int, in_features: int) -> int:
    """Exact packed payload byte count for a ``[out_features, in_features]`` uint5 matrix."""
    if out_features < 0 or in_features < 0:
        raise ValueError(f"Invalid shape ({out_features}, {in_features})")
    return out_features * packed_uint5_word_count(in_features) * 4


# ---------------------------------------------------------------------------
# Bitstream packing/unpacking (LSB-first, Humming 0.1.20 layout)
# ---------------------------------------------------------------------------


def reference_pack_uint5_row_lsb(values: Sequence[int]) -> list[int]:
    """Independent pure-Python arbitrary-precision integer LSB-first uint5 packer.

    Packs ``values[j]`` (each in ``[0, 31]``) at bit offset ``5 * j`` into a
    single integer and extracts little-endian 32-bit words (signed ``int32``).
    """
    acc = 0
    for j, raw in enumerate(values):
        v = int(raw)
        if not (0 <= v <= 31):
            raise ValueError(f"uint5 value out of range at index {j}: {v}")
        acc |= v << (5 * j)
    n_words = packed_uint5_word_count(len(values))
    words: list[int] = []
    for w in range(n_words):
        u = (acc >> (32 * w)) & 0xFFFFFFFF
        words.append(u - 0x100000000 if u >= 0x80000000 else u)
    return words


def reference_unpack_uint5_row_lsb(words: Sequence[int], in_features: int) -> list[int]:
    """Independent pure-Python arbitrary-precision integer LSB-first uint5 unpacker."""
    expected = packed_uint5_word_count(in_features)
    if len(words) != expected:
        raise ValueError(f"Expected {expected} words for {in_features} elems, got {len(words)}")
    acc = 0
    for w, raw in enumerate(words):
        acc |= (int(raw) & 0xFFFFFFFF) << (32 * w)
    return [(acc >> (5 * j)) & 0x1F for j in range(in_features)]


def pack_uint5_dense(q: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 5-bit codes ``[out_f, in_f]`` in ``[0, 31]`` LSB-first into ``int32``.

    Every 32 consecutive elements map onto exactly 5 ``int32`` words (160 bits),
    matching Humming ``0.1.20``'s dense ``uint5`` word layout across word
    boundaries (indices 6, 12, 19, and 25).
    """
    if q.ndim != 2:
        raise ValueError(f"pack_uint5_dense expects 2D tensor, got shape {tuple(q.shape)}")
    q_cpu = q.detach().cpu()
    if q_cpu.is_floating_point() or q_cpu.dtype == torch.bool:
        raise ValueError(f"pack_uint5_dense expects integer tensor, got {q_cpu.dtype}")
    q_i64 = q_cpu.to(torch.int64)
    if q_i64.numel() > 0 and (int(q_i64.min()) < 0 or int(q_i64.max()) > 31):
        raise ValueError("uint5 codes must lie in [0, 31]")
    out_f, in_f = q_i64.shape
    expected_words = packed_uint5_word_count(in_f)
    if out_f == 0 or in_f == 0:
        return torch.empty((out_f, expected_words), dtype=torch.int32)
    n_blocks = (in_f + 31) // 32
    padded_in_f = n_blocks * 32
    if padded_in_f != in_f:
        padded = torch.zeros((out_f, padded_in_f), dtype=torch.int64)
        padded[:, :in_f] = q_i64
        q_i64 = padded
    q_blk = q_i64.reshape(out_f, n_blocks, 32)
    words = torch.zeros((out_f, n_blocks, 5), dtype=torch.int64)
    for j in range(32):
        bit_off = j * 5
        w0 = bit_off // 32
        b0 = bit_off % 32
        v = q_blk[:, :, j]
        words[:, :, w0] |= (v << b0) & 0xFFFFFFFF
        if b0 > 27:
            words[:, :, w0 + 1] |= v >> (32 - b0)
    packed = words.reshape(out_f, n_blocks * 5)[:, :expected_words]
    return _u32_to_i32(packed)


def unpack_uint5_dense(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Unpack LSB-first ``int32`` dense ``uint5`` payload back to ``uint8`` in ``[0, 31]``."""
    out_f, in_f = shape
    expected_words = packed_uint5_word_count(in_f)
    if packed.ndim != 2 or tuple(packed.shape) != (out_f, expected_words):
        raise ValueError(
            f"Packed uint5 shape {tuple(packed.shape)} != expected {(out_f, expected_words)}"
        )
    if out_f == 0 or in_f == 0:
        return torch.empty((out_f, in_f), dtype=torch.uint8)
    p = packed.detach().cpu().to(torch.int64) & 0xFFFFFFFF
    n_blocks = (in_f + 31) // 32
    padded_words = n_blocks * 5
    if padded_words != expected_words:
        padded = torch.zeros((out_f, padded_words), dtype=torch.int64)
        padded[:, :expected_words] = p
        p = padded
    p_blk = p.reshape(out_f, n_blocks, 5)
    out = torch.empty((out_f, n_blocks, 32), dtype=torch.int64)
    for j in range(32):
        bit_off = j * 5
        w0 = bit_off // 32
        b0 = bit_off % 32
        val = p_blk[:, :, w0] >> b0
        if b0 > 27:
            val = val | (p_blk[:, :, w0 + 1] << (32 - b0))
        out[:, :, j] = val & 0x1F
    return out.reshape(out_f, n_blocks * 32)[:, :in_f].to(torch.uint8)


def pack_uint4b8(q: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit codes ``[out_f, in_f]`` in ``[0, 15]`` LSB-first into ``int32``."""
    if q.ndim != 2:
        raise ValueError(f"pack_uint4b8 expects 2D tensor, got shape {tuple(q.shape)}")
    q_cpu = q.detach().cpu()
    if q_cpu.is_floating_point() or q_cpu.dtype == torch.bool:
        raise ValueError(f"pack_uint4b8 expects integer tensor, got {q_cpu.dtype}")
    q_i64 = q_cpu.to(torch.int64)
    if q_i64.numel() > 0 and (int(q_i64.min()) < 0 or int(q_i64.max()) > 15):
        raise ValueError("uint4b8 codes must lie in [0, 15]")
    out_f, in_f = q_i64.shape
    expected_words = packed_uint4_word_count(in_f)
    if out_f == 0 or in_f == 0:
        return torch.empty((out_f, expected_words), dtype=torch.int32)
    padded_in_f = expected_words * 8
    if padded_in_f != in_f:
        padded = torch.zeros((out_f, padded_in_f), dtype=torch.int64)
        padded[:, :in_f] = q_i64
        q_i64 = padded
    q_blk = q_i64.reshape(out_f, expected_words, 8)
    words = torch.zeros((out_f, expected_words), dtype=torch.int64)
    for j in range(8):
        words |= (q_blk[:, :, j] & 0xF) << (4 * j)
    return _u32_to_i32(words)


def unpack_uint4b8(packed: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Unpack LSB-first ``int32`` dense ``uint4b8`` payload back to ``uint8`` in ``[0, 15]``."""
    out_f, in_f = shape
    expected_words = packed_uint4_word_count(in_f)
    if packed.ndim != 2 or tuple(packed.shape) != (out_f, expected_words):
        raise ValueError(
            f"Packed uint4b8 shape {tuple(packed.shape)} != expected {(out_f, expected_words)}"
        )
    if out_f == 0 or in_f == 0:
        return torch.empty((out_f, in_f), dtype=torch.uint8)
    p = packed.detach().cpu().to(torch.int64) & 0xFFFFFFFF
    out = torch.empty((out_f, expected_words, 8), dtype=torch.int64)
    for j in range(8):
        out[:, :, j] = (p >> (4 * j)) & 0xF
    return out.reshape(out_f, expected_words * 8)[:, :in_f].to(torch.uint8)


# ---------------------------------------------------------------------------
# Hard BF16 precision locks (FP32 norms preserved)
# ---------------------------------------------------------------------------


def is_norm_tensor(name: str) -> bool:
    return bool(_NORM_RE.search(name))


def is_mlp_target_tensor(name: str) -> bool:
    """True strictly for decoder MLP ``gate_proj`` / ``up_proj`` / ``down_proj``."""
    if _VISION_RE.search(name) or _PROTECTED_ATTN_RE.search(name):
        return False
    return bool(_MLP_TARGET_RE.search(name))


def is_protected_bf16_tensor(name: str) -> bool:
    """True for tensors locked strictly to ``torch.bfloat16`` (non-norm)."""
    if is_norm_tensor(name):
        return False
    if _VISION_RE.search(name):
        return True
    if "embed_tokens" in name or "lm_head" in name:
        return True
    if _PROTECTED_ATTN_RE.search(name):
        return True
    return False


def validate_quantizable_name(name: str) -> None:
    """Fail closed if a caller attempts to quantize any protected tensor."""
    if is_norm_tensor(name):
        raise ValueError(f"Refusing to quantize norm tensor {name!r}")
    if is_protected_bf16_tensor(name):
        raise ValueError(
            f"Refusing to quantize BF16-locked tensor {name!r} "
            "(attention, lm_head, embed_tokens, and vision tower stay BF16)"
        )
    if not is_mlp_target_tensor(name):
        raise ValueError(
            f"Tensor {name!r} is not a Muse Glimmer decoder MLP weight target"
        )


def validate_protected_dtypes(state_dict: Mapping[str, torch.Tensor]) -> None:
    """Validate protected tensors are strictly ``torch.bfloat16`` and norms are BF16/FP32."""
    for name, tensor in state_dict.items():
        if is_norm_tensor(name):
            if tensor.dtype not in (torch.float32, torch.bfloat16):
                raise ValueError(
                    f"Norm tensor {name!r} must be torch.float32 or torch.bfloat16, "
                    f"got {tensor.dtype}"
                )
        elif is_protected_bf16_tensor(name):
            if tensor.dtype != torch.bfloat16:
                raise ValueError(
                    f"Protected tensor {name!r} must be torch.bfloat16, "
                    f"got {tensor.dtype}"
                )


# ---------------------------------------------------------------------------
# R3 Hadamard rotation (matches vllm.merlin.moe_rotation.fwht_torch)
# ---------------------------------------------------------------------------


def fwht_blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    """Orthonormal block-Sylvester Hadamard transform of the last dimension."""
    if not _is_pow2(block):
        raise ValueError(f"Hadamard block must be a power of two, got {block}")
    d = x.shape[-1]
    if d % block != 0:
        raise ValueError(f"Last dim {d} is not a multiple of block {block}")
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    y = x.to(work).reshape(-1, block)
    h = 1
    while h < block:
        y = y.view(-1, block // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2)
        h *= 2
    y = y.reshape(-1, block) * (1.0 / math.sqrt(block))
    return y.reshape(x.shape).to(x.dtype)


def sign_vector(seed: int, layer: int, n: int) -> torch.Tensor:
    """Deterministic +-1 ``int8`` vector matching ``hadamard_rotation.sign_vector``."""
    bits: list[int] = []
    counter = 0
    while len(bits) < n:
        digest = hashlib.sha256(
            f"merlin-rot-v1|{seed}|{layer}|{counter}".encode()
        ).digest()
        for byte in digest:
            bits.extend((byte >> i) & 1 for i in range(8))
        counter += 1
    v = torch.tensor(bits[:n], dtype=torch.int8)
    return (v * 2 - 1).to(torch.int8)


def _sign_digest(seed: int, layers: Sequence[int], inter: int) -> str:
    h = hashlib.sha256()
    for layer in layers:
        h.update(sign_vector(seed, layer, inter).numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Symmetric group-wise GPTQ / RTN quantization
# ---------------------------------------------------------------------------


def gptq_quantize_symmetric(
    weight: torch.Tensor,
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    hessian: torch.Tensor | None = None,
    damp_frac: float = 0.01,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise Cholesky GPTQ / RTN quantization.

    Returns ``(q_unsigned, scales)`` where ``scales`` defaults to
    ``torch.bfloat16`` (avoiding FP16 subnormal underflow near ``1e-8``).
    For ``bits=4``: ``zero_point=8``, ``q in [0, 15]`` (signed ``[-8, 7]``).
    For ``bits=5``: ``zero_point=16``, ``q in [0, 31]`` (signed ``[-16, 15]``).
    """
    if bits not in (4, 5):
        raise ValueError(f"Unsupported bits {bits}; expected 4 or 5")
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} is not divisible by group_size {group_size}")
    zp = 1 << (bits - 1)
    q_min = -zp
    q_max = zp - 1
    w = weight.detach().cpu().to(torch.float32).clone()
    n_groups = in_f // group_size
    scales = torch.empty((out_f, n_groups), dtype=torch.float32)

    if hessian is None:
        w_g = w.view(out_f, n_groups, group_size)
        amax = w_g.abs().amax(dim=-1)
        scale = torch.clamp(amax / float(q_max), min=1e-8)
        q_signed = torch.round(w_g / scale.unsqueeze(-1)).clamp(q_min, q_max)
        q_unsigned = (q_signed + zp).to(torch.uint8).reshape(out_f, in_f)
        return q_unsigned, scale.to(scale_dtype)

    h = hessian.detach().cpu().to(torch.float64).clone()
    if tuple(h.shape) != (in_f, in_f):
        raise ValueError(f"Hessian shape {tuple(h.shape)} != {(in_f, in_f)}")
    # Symmetrize and damp; compute exact upper-triangular Cholesky factor of H^{-1}
    # (Frantar et al., 2022 Algorithm 1) so each eliminated column uses the
    # updated Schur complement rather than an unchanging full H^{-1}.
    h = 0.5 * (h + h.T)
    diag = torch.arange(in_f)
    mean_diag = h[diag, diag].mean().item()
    damp = max(damp_frac * abs(mean_diag), 1e-6)
    chol_l = None
    for mult in (1.0, 10.0, 100.0):
        h_try = h.clone()
        h_try[diag, diag] += mult * damp
        try:
            chol_l = torch.linalg.cholesky(h_try)
            break
        except RuntimeError:
            continue
    if chol_l is None:
        raise ValueError("Hessian is not positive definite even after 100x damping")
    h_inv = torch.cholesky_inverse(chol_l)
    h_inv_chol = torch.linalg.cholesky(h_inv, upper=True).to(torch.float32)

    q_out = torch.empty((out_f, in_f), dtype=torch.uint8)
    for g in range(n_groups):
        c0 = g * group_size
        c1 = c0 + group_size
        w_blk = w[:, c0:c1]
        amax = w_blk.abs().amax(dim=-1)
        scale = torch.clamp(amax / float(q_max), min=1e-8)
        scales[:, g] = scale
        err_blk = torch.empty((out_f, group_size), dtype=torch.float32)
        for j in range(group_size):
            col = c0 + j
            wc = w[:, col]
            qs = torch.round(wc / scale).clamp(q_min, q_max)
            q_out[:, col] = (qs + zp).to(torch.uint8)
            err = (wc - qs * scale) / h_inv_chol[col, col]
            err_blk[:, j] = err
            if j + 1 < group_size:
                w[:, col + 1 : c1] -= err.unsqueeze(1) * h_inv_chol[col, col + 1 : c1].unsqueeze(0)
        if c1 < in_f:
            w[:, c1:] -= err_blk @ h_inv_chol[c0:c1, c1:]
    return q_out, scales.to(scale_dtype)


def dequantize_dense_packed(
    packed: torch.Tensor,
    scales: torch.Tensor,
    shape: tuple[int, int],
    bits: int,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> torch.Tensor:
    """Dequantize packed ``uint4b8``/``uint5`` weights back to ``float32``."""
    out_f, in_f = shape
    if bits == 4:
        q = unpack_uint4b8(packed, shape).to(torch.float32) - 8.0
    elif bits == 5:
        q = unpack_uint5_dense(packed, shape).to(torch.float32) - 16.0
    else:
        raise ValueError(f"Unsupported bits {bits}; expected 4 or 5")
    s = scales.detach().cpu().to(torch.float32)
    return (q.view(out_f, in_f // group_size, group_size) * s.unsqueeze(-1)).reshape(
        out_f, in_f
    )


# ---------------------------------------------------------------------------
# MuseGlimmerAdapter
# ---------------------------------------------------------------------------


class MuseGlimmerAdapter:
    """Standalone dense adapter for Muse Glimmer 1.5 MLP quantization & rotation."""

    def __init__(
        self,
        *,
        scheme: str = "w4_g128",
        num_hidden_layers: int = NUM_HIDDEN_LAYERS,
        hidden_size: int = HIDDEN_SIZE,
        intermediate_size: int = INTERMEDIATE_SIZE,
        pre_block: int = DEFAULT_PRE_BLOCK,
        post_block: int = DEFAULT_POST_BLOCK,
        post_tp_max: int = DEFAULT_POST_TP_MAX,
        seed: int = 0,
    ) -> None:
        if scheme not in SCHEMES:
            raise ValueError(f"Unknown scheme {scheme!r}; expected one of {sorted(SCHEMES)}")
        self.scheme_spec = SCHEMES[scheme]
        self.scheme = scheme
        self.num_hidden_layers = int(num_hidden_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.pre_block = int(pre_block)
        self.post_block = int(post_block)
        self.post_tp_max = int(post_tp_max)
        self.seed = int(seed)
        self._check_rotation_geometry()

    def _check_rotation_geometry(self) -> None:
        for label, b in (("pre_block", self.pre_block), ("post_block", self.post_block)):
            if b != 0 and (not _is_pow2(b) or b > _MAX_ROTATION_BLOCK):
                raise ValueError(f"{label} {b} must be a power of two <= {_MAX_ROTATION_BLOCK}")
        if self.pre_block == 0 and self.post_block == 0:
            raise ValueError("At least one of pre_block or post_block must be non-zero")
        if self.pre_block and self.hidden_size % self.pre_block != 0:
            raise ValueError(
                f"hidden_size {self.hidden_size} not divisible by pre_block {self.pre_block}"
            )
        if self.post_block:
            if self.post_tp_max < 1 or self.intermediate_size % self.post_tp_max != 0:
                raise ValueError(
                    f"intermediate_size {self.intermediate_size} does not split "
                    f"evenly over TP{self.post_tp_max}"
                )
            if (self.intermediate_size // self.post_tp_max) % self.post_block != 0:
                raise ValueError(
                    f"post_block {self.post_block} does not divide TP{self.post_tp_max} "
                    f"shard {self.intermediate_size // self.post_tp_max}"
                )

    def rotation_record(self, layers: Sequence[int] | None = None) -> dict[str, Any]:
        """Emit the ``quantization_config.merlin_dense_rotation`` metadata record."""
        layer_list = (
            list(range(self.num_hidden_layers))
            if layers is None
            else sorted({int(i) for i in layers})
        )
        record: dict[str, Any] = {
            "version": DENSE_ROTATION_SCHEMA_VERSION,
            "kind": DENSE_ROTATION_KIND,
            "transform": DENSE_ROTATION_TRANSFORM,
            "layers": layer_list,
            "pre": {"block": self.pre_block},
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
        }
        if self.post_block:
            record["post"] = {
                "block": self.post_block,
                "tp_max": self.post_tp_max,
                "valid_tp": [t for t in (1, 2, 4, 8) if t <= self.post_tp_max],
                "signs": {
                    "algo": SIGN_ALGO,
                    "seed": self.seed,
                    "length": self.intermediate_size,
                    "folded_into": "up_proj rows",
                    "sha256": _sign_digest(self.seed, layer_list, self.intermediate_size),
                },
            }
        self.validate_rotation_record(record)
        return record

    @staticmethod
    def validate_rotation_record(record: Mapping[str, Any]) -> None:
        """Fail closed on unknown/inconsistent ``merlin_dense_rotation`` metadata."""
        if not isinstance(record, Mapping):
            raise ValueError(f"{DENSE_ROTATION_SCHEMA_KEY} must be a mapping")
        if record.get("version") != DENSE_ROTATION_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported {DENSE_ROTATION_SCHEMA_KEY}.version: {record.get('version')!r}"
            )
        if record.get("kind") != DENSE_ROTATION_KIND:
            raise ValueError(
                f"Unsupported {DENSE_ROTATION_SCHEMA_KEY}.kind: {record.get('kind')!r}"
            )
        if record.get("transform") != DENSE_ROTATION_TRANSFORM:
            raise ValueError(
                f"Unsupported {DENSE_ROTATION_SCHEMA_KEY}.transform: "
                f"{record.get('transform')!r}"
            )
        hidden = int(record["hidden_size"])
        inter = int(record["intermediate_size"])
        pre = int((record.get("pre") or {}).get("block", 0))
        post_rec = record.get("post") or {}
        post = int(post_rec.get("block", 0))
        tp_max = int(post_rec.get("tp_max", 1))
        for label, b in (("pre.block", pre), ("post.block", post)):
            if b != 0 and (not _is_pow2(b) or b > _MAX_ROTATION_BLOCK):
                raise ValueError(f"Invalid {label}: {b}")
        if pre == 0 and post == 0:
            raise ValueError("merlin_dense_rotation rotates nothing")
        if pre and hidden % pre != 0:
            raise ValueError(f"hidden_size {hidden} not divisible by pre.block {pre}")
        if post:
            if tp_max < 1 or inter % tp_max != 0 or (inter // tp_max) % post != 0:
                raise ValueError(
                    f"post.block {post} does not tile intermediate_size {inter} at TP{tp_max}"
                )
            signs = post_rec.get("signs") or {}
            if signs.get("algo") != SIGN_ALGO:
                raise ValueError(f"Unsupported sign algo: {signs.get('algo')!r}")
            layers = record.get("layers")
            if isinstance(layers, list):
                want = _sign_digest(int(signs["seed"]), layers, inter)
                if signs.get("sha256") != want:
                    raise ValueError(
                        f"sign digest mismatch: got {signs.get('sha256')!r}, expected {want!r}"
                    )

    def attach_rotation_record(
        self, config: dict[str, Any], layers: Sequence[int] | None = None
    ) -> dict[str, Any]:
        """Attach ``merlin_dense_rotation`` to ``config['quantization_config']``."""
        qc = config.get("quantization_config")
        if qc is None:
            qc = (config.get("text_config") or {}).get("quantization_config")
        if not isinstance(qc, dict):
            raise ValueError("config has no quantization_config dict to attach rotation record")
        qc[DENSE_ROTATION_SCHEMA_KEY] = self.rotation_record(layers=layers)
        return config

    def rotate_mlp_weights(
        self,
        layer_idx: int,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply offline R3 Hadamard rotation matching ``MuseGlimmerMLP`` runtime path.

        Returns ``(gate Q1, diag(s) up Q1, down diag(s) Q2)`` so no online sign
        vector is needed in ``MuseGlimmerMLP``.
        """
        if gate.shape != (self.intermediate_size, self.hidden_size):
            raise ValueError(f"gate shape {tuple(gate.shape)} != {(self.intermediate_size, self.hidden_size)}")
        if up.shape != (self.intermediate_size, self.hidden_size):
            raise ValueError(f"up shape {tuple(up.shape)} != {(self.intermediate_size, self.hidden_size)}")
        if down.shape != (self.hidden_size, self.intermediate_size):
            raise ValueError(f"down shape {tuple(down.shape)} != {(self.hidden_size, self.intermediate_size)}")
        g = gate
        u = up
        d = down
        if self.post_block:
            signs = sign_vector(self.seed, layer_idx, self.intermediate_size)
            u_work = torch.float64 if u.dtype == torch.float64 else torch.float32
            d_work = torch.float64 if d.dtype == torch.float64 else torch.float32
            u = (u.to(u_work) * signs.to(u.device, u_work).unsqueeze(-1)).to(u.dtype)
            d = fwht_blocks(
                (d.to(d_work) * signs.to(d.device, d_work)).to(d.dtype),
                self.post_block,
            )
        if self.pre_block:
            g = fwht_blocks(g, self.pre_block)
            u = fwht_blocks(u, self.pre_block)
        return g, u, d

    def _rotate_hessian(
        self,
        h: torch.Tensor,
        *,
        block: int,
        signs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Transform Hessian ``H = X^T X`` into the rotated weight basis.

        When weights are transformed as ``W' = W diag(s) Q`` (with symmetric
        orthonormal ``Q``), activations enter as ``x' = Q^T diag(s) x``, so
        ``H' = Q^T diag(s) H diag(s) Q``.
        """
        h64 = h.detach().cpu().to(torch.float64)
        if signs is not None:
            s = signs.detach().cpu().to(torch.float64)
            h64 = h64 * s.unsqueeze(1) * s.unsqueeze(0)
        if block:
            h64 = fwht_blocks(fwht_blocks(h64, block).T, block).T
        return h64

    def quantize_mlp_layer(
        self,
        layer_idx: int,
        gate: torch.Tensor,
        up: torch.Tensor,
        down: torch.Tensor,
        *,
        scheme: str | None = None,
        rotate: bool = True,
        h_gate_up: torch.Tensor | None = None,
        h_down: torch.Tensor | None = None,
        hessian_rotated: bool = False,
        allow_rtn: bool = False,
    ) -> dict[str, Any]:
        """Rotate (optional) and quantize one dense MLP layer.

        Production quantization requires calibrated Hessians ``h_gate_up`` and
        ``h_down``; pass ``allow_rtn=True`` only for synthetic unit tests.
        When ``rotate=True`` and ``hessian_rotated=False`` (default), unrotated
        calibration Hessians are automatically transformed into the rotated
        weight basis before Cholesky GPTQ.
        """
        if not rotate and hessian_rotated:
            raise ValueError("hessian_rotated=True is invalid when rotate=False")
        if not allow_rtn and (h_gate_up is None or h_down is None):
            raise ValueError(
                "quantize_mlp_layer requires calibrated h_gate_up and h_down "
                "(pass allow_rtn=True only for uncalibrated synthetic tests)"
            )
        spec = self.scheme_spec if scheme is None else SCHEMES[scheme]
        if rotate:
            g_w, u_w, d_w = self.rotate_mlp_weights(layer_idx, gate, up, down)
            if not hessian_rotated:
                if h_gate_up is not None and self.pre_block:
                    h_gate_up = self._rotate_hessian(h_gate_up, block=self.pre_block)
                if h_down is not None and self.post_block:
                    signs = sign_vector(self.seed, layer_idx, self.intermediate_size)
                    h_down = self._rotate_hessian(
                        h_down, block=self.post_block, signs=signs
                    )
        else:
            g_w, u_w, d_w = gate, up, down
        out: dict[str, Any] = {
            "layer_idx": layer_idx,
            "scheme": spec.name,
            "rotated": rotate,
            "group_size": spec.group_size,
            "tensors": {},
        }
        for proj, w, h in (
            ("gate_proj", g_w, h_gate_up),
            ("up_proj", u_w, h_gate_up),
            ("down_proj", d_w, h_down),
        ):
            bits = spec.bits_for(proj)
            q, scales = gptq_quantize_symmetric(w, bits, spec.group_size, hessian=h)
            packed = pack_uint4b8(q) if bits == 4 else pack_uint5_dense(q)
            out["tensors"][proj] = {
                "bits": bits,
                "packed": packed,
                "scales": scales,
                "shape": tuple(w.shape),
                "bpw_exact": bits_per_weight_exact(bits, spec.group_size),
            }
        if rotate:
            out[DENSE_ROTATION_SCHEMA_KEY] = self.rotation_record(layers=[layer_idx])
        return out
