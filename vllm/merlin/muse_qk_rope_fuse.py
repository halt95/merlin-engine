# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: QK-norm, query scale, rotary embedding and the FP8 KV store of a layer in one kernel.

``MERLIN_MUSE_QK_ROPE_FUSE`` (strict 0/1, default off): norm, scale and rotation. The compiled model spends three
kernels on them. The one that makes the rotated query flattens tokens and heads into one axis and splits them again,
so each element finds its address with 64-bit remainders, which the GPU computes in software. Here one program owns one
head of one token: it reads the head from ``qkvg`` once, as its two rotary halves, and writes it rotated.

``MERLIN_MUSE_QK_ROPE_STORE`` (strict 0/1, default off, needs the first): the same kernel also writes keys and values
into the layer's FP8 KV cache, so ``reshape_and_cache_flash`` and the BF16 keys in between go away.

Results. Everything stays FP32 until one rounding to the activation dtype, as in the compiled model (Inductor keeps
FP32 inside a kernel); only the order of the norm's sum differs. The stored bytes are those of
``reshape_and_cache_flash`` for the same keys and values: rounded to the activation dtype first, divided by the scale,
then to E4M3, ties to even, saturated at 448. Both switches change the compiled graph, so both are compile factors.

No profile turns them on: with both, two RTX 3090 took 1.4 % less time per step, but the KLD against the BF16 model rose
from 0.03025 to 0.03078 (24 texts, 95 % interval of the difference +0.00003 to +0.00103, 2026-12-28).
That was one start per setting, and starts with equal settings differ too, so the cause is open.
"""

from typing import Any

import torch

from vllm.ir.ops.rotary_embedding import _apply_rope
from vllm.logger import init_logger
from vllm.merlin import muse_rope_once
from vllm.merlin.hy4_rope import OnTheFlyRotaryEmbedding
from vllm.merlin.muse_glimmer_kernels import _TRITON_AVAILABLE
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)

if _TRITON_AVAILABLE:
    import triton
    import triton.language as tl
    import triton.language.extra.libdevice as tldevice

    from vllm.merlin.muse_glimmer_kernels import _mg_cast_to_dst, _mg_round_in_fp32

logger = init_logger(__name__)

HEAD_DIMS = (64, 128, 256, 512)  # one warp holds a head; a half has at least one element per lane
# An SM of an RTX 3090 keeps 16 programs, but 48 warps. A pass with more heads than this many
# programs of LONG_ROWS rows can fill (82 SMs) gives each program LONG_ROWS rows, a warp per row.
LONG_ROWS, CARD_PROGRAMS = 4, 82 * 16
FP8_KV = ("fp8", "fp8_e4m3")


def switched_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_MUSE_QK_ROPE_FUSE)


def store_switched_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_MUSE_QK_ROPE_STORE)


def takes(attn: Any) -> bool:
    """Whether this ``MuseGlimmerAttention`` uses the kernel: the switch. A rotary embedding, norm or head
    size the kernel doesn't compute is refused here, when the model is built."""
    if not switched_on():
        if store_switched_on():
            raise ValueError("MERLIN_MUSE_QK_ROPE_STORE=1 needs MERLIN_MUSE_QK_ROPE_FUSE=1")
        return False
    if attn.head_dim not in HEAD_DIMS:
        raise ValueError(f"MERLIN_MUSE_QK_ROPE_FUSE=1 takes head_dim in {HEAD_DIMS}, got {attn.head_dim}")
    norm = attn.qk_norm
    if norm.has_weight or norm.variance_size_override is not None:
        raise ValueError(
            "MERLIN_MUSE_QK_ROPE_FUSE=1 needs a QK-norm without weight over the whole head, got "
            f"has_weight={norm.has_weight}, variance_size_override={norm.variance_size_override}"
        )
    rope = attn.rotary_emb
    if rope is not None:
        rotary_dim = (
            rope.cos_sin_cache.shape[-1]
            if hasattr(rope, "cos_sin_cache")
            else rope.rotary_dim
        )
        if not (rope.is_neox_style and rotary_dim == attn.head_dim):
            raise ValueError(
                "MERLIN_MUSE_QK_ROPE_FUSE=1 rotates whole heads in NEOX order, got "
                f"rotary_dim={rotary_dim} of {attn.head_dim}, is_neox_style={rope.is_neox_style}"
            )
    return True


def stores(attn: Any) -> bool:
    """Whether the kernel also writes this layer's KV: the second switch. An attention backend that needs
    keys and values itself, or a cache that isn't FP8 E4M3, is refused when the model is built."""
    if not store_switched_on():
        return False
    layer = attn.attn
    backend = layer.attn_backend
    problem = None
    if backend.get_name() != "FLASHINFER":
        problem = f"attention backend {backend.get_name()}"
    elif backend.forward_includes_kv_cache_update or not backend.supports_kv_cache_update_bypass:
        problem = "an attention backend that writes the KV cache itself"
    elif layer.kv_cache_dtype not in FP8_KV:
        problem = f"KV cache dtype {layer.kv_cache_dtype}"
    elif layer.kv_sharing_target_layer_name is not None:
        problem = "a layer that shares another layer's KV"
    elif layer.query_quant is not None:
        problem = "FP8 queries"
    elif getattr(layer.impl, "dcp_world_size", 1) > 1:
        problem = "decode context parallelism"
    if problem:
        raise ValueError(f"MERLIN_MUSE_QK_ROPE_STORE=1 needs FlashInfer attention on an FP8 KV cache, got {problem}")
    return True


def report(config: Any, start_layer: int, end_layer: int) -> None:
    """The line that proves the switches in a start's log, for the layers of this pipeline stage."""
    if switched_on():
        rope_thetas = config.layer_rope_theta[start_layer:end_layer]  # 0 = no RoPE
        logger.info_once(
            "MERLIN_MUSE_QK_ROPE_FUSE=1 active: %d Muse decoder layers fuse QK-norm and query scale, "
            "%d of them with RoPE; FP8 KV store in the same kernel: %s",
            len(rope_thetas),
            sum(map(bool, rope_thetas)),
            "on (MERLIN_MUSE_QK_ROPE_STORE=1)" if store_switched_on() else "off",
        )


# ------------------------------------------------------------------ plain PyTorch, for tests and other devices
def _reference(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype, rows = qkvg.dtype, qkvg.shape[0]
    x = qkvg[:, : (num_heads + num_kv_heads) * head_dim].reshape(rows, -1, head_dim).to(torch.float32)
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    q, k = x[:, :num_heads] * q_scale, x[:, num_heads:]
    if rope is not None:
        cos_sin = rope[:rows] if positions is None else rope.index_select(0, positions[:rows])
        cos, sin = cos_sin.to(dtype).chunk(2, dim=-1)
        q, k = (_apply_rope(t, cos, sin, head_dim, True) for t in (q, k))
    return q.reshape(rows, -1).to(dtype), k.reshape(rows, -1).to(dtype)


def _reference_store(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """What ``reshape_and_cache_flash`` writes. ``key``, ``value``: [tokens, heads, head_dim]; ``cache``: bytes,
    [blocks, heads, block_size, 2 * head_dim]; ``slots``: one per token without padding, below 0 = no store."""
    from vllm.merlin.inkling2_fp8kv_sw import encode_e4m3_ref

    row = (slots >= 0).nonzero().flatten()
    block, offset = slots[row] // cache.shape[2], slots[row] % cache.shape[2]
    pair = [encode_e4m3_ref(x[row].to(torch.float32) / s) for x, s in ((key, k_scale), (value, v_scale))]
    cache[block, :, offset] = torch.cat(pair, dim=-1)


if _TRITON_AVAILABLE:

    @triton.jit
    def _e4m3_codes(x):
        """FP32 to E4M3 bytes: ties to even, saturated at 448, NaN to 0x7F. ``inkling2_fp8kv_sw`` with an addition in
        place of ``rint``: 2^14 has steps of 2^-9 (the smallest E4M3 value), so FP32 itself rounds the subnormals."""
        sign = (x.to(tl.int32, bitcast=True) >> 24) & 0x80
        a = tl.minimum(tl.abs(x), 448.0)
        bits = a.to(tl.int32, bitcast=True)
        normal = ((bits - (120 << 23)) + 0x7FFFF + ((bits >> 20) & 1)) >> 20
        small = (a + 16384.0).to(tl.int32, bitcast=True) & 0xF
        code = tl.where(a >= 0.015625, normal, small)
        code = tl.where(x != x, 0x7F, code)
        return (code | sign).to(tl.uint8)

    @triton.jit(do_not_specialize=["tokens", "slot_rows"])
    def _muse_qk_rope_kernel(
        qkvg_ptr,  # [tokens, qkvg_stride]: q heads, k heads, v heads, then what this kernel doesn't read
        rope_ptr,  # cosines and sines, [positions or tokens, 2 * HALF]
        positions_ptr,  # int64 [tokens], read if LOOKUP
        q_ptr,  # [tokens, N_Q * 2 * HALF]
        k_ptr,  # [tokens, N_KV * 2 * HALF], written without STORE
        cache_ptr,  # STORE: bytes; a head's keys and behind them its values, 4 * HALF per slot
        slots_ptr,  # STORE: int64 [slot_rows]
        k_scale_ptr,
        v_scale_ptr,
        tokens,
        slot_rows,
        qkvg_stride,
        block_stride: tl.int64,
        head_stride: tl.int64,
        slot_stride: tl.int64,
        eps,
        q_scale,
        N_Q: tl.constexpr,
        N_KV: tl.constexpr,
        HALF: tl.constexpr,
        ROWS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        LOOKUP: tl.constexpr,
        STORE: tl.constexpr,
        OUT_BF16: tl.constexpr,
        OUT_FP16: tl.constexpr,
        USE_LIBDEVICE: tl.constexpr,
        USE_HW_BF16_CVT: tl.constexpr,
    ):
        # Past the end, the last program takes the last token again and stores the same values again.
        token = tl.minimum(tl.program_id(0) * ROWS + tl.arange(0, ROWS), tokens - 1).to(tl.int64)
        head = tl.program_id(1)
        cols = tl.arange(0, HALF)[None, :]

        # Every load starts before the first result is needed.
        src = qkvg_ptr + (token * qkvg_stride + head * (2 * HALF))[:, None]
        x1 = tl.load(src + cols)
        x2 = tl.load(src + HALF + cols)
        if HAS_ROPE:
            if LOOKUP:
                rope_row = tl.load(positions_ptr + token).to(tl.int64)
            else:
                rope_row = token
            rope = rope_ptr + (rope_row * (2 * HALF))[:, None]
            cos = tl.load(rope + cols).to(tl.float32)
            sin = tl.load(rope + HALF + cols).to(tl.float32)
            # The modules cast the table to the activation dtype (a no-op if it has it already).
            cos = _mg_round_in_fp32(cos, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT)
            sin = _mg_round_in_fp32(sin, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT)
        x1 = x1.to(tl.float32)
        x2 = x2.to(tl.float32)

        # RMSNorm without a weight. 2 * HALF is a power of two, so the division is exact.
        variance = tl.sum(x1 * x1 + x2 * x2, axis=1) * (0.5 / HALF)
        if USE_LIBDEVICE:
            inv_rms = tldevice.rsqrt(variance + eps)[:, None]
        else:
            inv_rms = (1.0 / tl.sqrt((variance + eps).to(tl.float32))).to(tl.float32)[:, None]
        # Keys aren't scaled: times 1 changes nothing.
        scale = tl.where(head < N_Q, q_scale, 1.0)
        x1 = x1 * inv_rms * scale
        x2 = x2 * inv_rms * scale

        if HAS_ROPE:
            y1 = x1 * cos - x2 * sin
            y2 = x2 * cos + x1 * sin
        else:
            y1 = x1
            y2 = x2

        if head < N_Q:
            q_dst = q_ptr + ((token * N_Q + head) * (2 * HALF))[:, None]
            tl.store(q_dst + cols, _mg_cast_to_dst(y1, q_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT))
            tl.store(q_dst + HALF + cols, _mg_cast_to_dst(y2, q_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT))
        elif STORE:
            has_slot = token < slot_rows
            slot = tl.load(slots_ptr + token, mask=has_slot, other=-1)
            keep = has_slot & (slot >= 0)
            slot = tl.where(keep, slot, 0)
            place = (slot // BLOCK_SIZE) * block_stride + (head - N_Q) * head_stride + (slot % BLOCK_SIZE) * slot_stride
            byte = cache_ptr + place[:, None]
            v1 = tl.load(src + N_KV * (2 * HALF) + cols)
            v2 = tl.load(src + N_KV * (2 * HALF) + HALF + cols)
            k_scale = tl.load(k_scale_ptr)
            v_scale = tl.load(v_scale_ptr)
            y1 = _mg_round_in_fp32(y1, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT) / k_scale
            y2 = _mg_round_in_fp32(y2, OUT_BF16, OUT_FP16, USE_HW_BF16_CVT) / k_scale
            tl.store(byte + cols, _e4m3_codes(y1), mask=keep[:, None])
            tl.store(byte + HALF + cols, _e4m3_codes(y2), mask=keep[:, None])
            tl.store(byte + 2 * HALF + cols, _e4m3_codes(v1.to(tl.float32) / v_scale), mask=keep[:, None])
            tl.store(byte + 3 * HALF + cols, _e4m3_codes(v2.to(tl.float32) / v_scale), mask=keep[:, None])
        else:
            k_dst = k_ptr + ((token * N_KV + head - N_Q) * (2 * HALF))[:, None]
            tl.store(k_dst + cols, _mg_cast_to_dst(y1, q_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT))
            tl.store(k_dst + HALF + cols, _mg_cast_to_dst(y2, q_ptr.dtype.element_ty, OUT_BF16, USE_HW_BF16_CVT))


def _can_use_kernel(qkvg: torch.Tensor, rope: torch.Tensor | None, head_dim: int) -> bool:
    from vllm.merlin.moe_rotation_fp32 import _is_triton_interpret

    return (
        (qkvg.is_cuda or _is_triton_interpret())
        and qkvg.dtype in (torch.bfloat16, torch.float16)
        and head_dim in HEAD_DIMS
        and (rope is None or rope.shape[-1] == head_dim)
    )


def _run(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    store: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Queries and keys, or with ``store`` (cache, slots, key scale, value scale) queries and None. The cache is
    [blocks, heads, block_size, 2 * head_dim]: bytes, in any order of the first three axes in memory."""
    rows, heads = qkvg.shape[0], num_heads + num_kv_heads
    if store is not None:
        cache, slots, k_scale, v_scale = store
        if cache.dtype == torch.float8_e4m3fn:
            cache = cache.view(torch.uint8)
        if cache.dtype != torch.uint8 or cache.shape[1::2] != (num_kv_heads, 2 * head_dim) or cache.stride(3) != 1:
            raise ValueError(f"not an FP8 KV cache of this layer: {tuple(cache.shape)}, {cache.dtype}")
        if k_scale.numel() != 1 or v_scale.numel() != 1:
            raise ValueError("MERLIN_MUSE_QK_ROPE_STORE=1 takes one KV scale per layer, this pack has one per head")
    if rows == 0:
        return qkvg.new_empty((0, num_heads * head_dim)), qkvg.new_empty((0, num_kv_heads * head_dim))
    if not (_TRITON_AVAILABLE and _can_use_kernel(qkvg, rope, head_dim)):
        q, k = _reference(qkvg, rope, positions, num_heads, num_kv_heads, head_dim, eps, q_scale)
        if store is None:
            return q, k
        n = min(rows, slots.shape[0])
        v = qkvg[:n, heads * head_dim : (heads + num_kv_heads) * head_dim]
        shape = (n, num_kv_heads, head_dim)
        _reference_store(k[:n].reshape(shape), v.reshape(shape), cache, slots[:n], k_scale, v_scale)
        return q, None
    from vllm.merlin.moe_rotation_fp32 import _is_triton_interpret, _use_hw_bf16_cvt

    q = qkvg.new_empty((rows, num_heads * head_dim))
    k = qkvg.new_empty((rows, num_kv_heads * head_dim)) if store is None else None
    if qkvg.stride(-1) != 1:
        qkvg = qkvg.contiguous()
    if rope is not None:
        rope = rope.contiguous()
    if positions is not None:
        positions = positions.contiguous()
    per_program = LONG_ROWS if rows * heads >= LONG_ROWS * CARD_PROGRAMS else 1
    _muse_qk_rope_kernel[((rows + per_program - 1) // per_program, heads)](
        qkvg,
        rope,
        positions,
        q,
        k,
        cache if store else None,
        slots.contiguous() if store else None,
        k_scale if store else None,
        v_scale if store else None,
        rows,
        slots.shape[0] if store else 0,
        qkvg.stride(0),
        cache.stride(0) if store else 0,
        cache.stride(1) if store else 0,
        cache.stride(2) if store else 0,
        float(eps),
        float(q_scale),
        N_Q=num_heads,
        N_KV=num_kv_heads,
        HALF=head_dim // 2,
        ROWS=per_program,
        BLOCK_SIZE=cache.shape[2] if store else 1,
        HAS_ROPE=rope is not None,
        LOOKUP=positions is not None,
        STORE=store is not None,
        OUT_BF16=qkvg.dtype == torch.bfloat16,
        OUT_FP16=qkvg.dtype == torch.float16,
        USE_LIBDEVICE=qkvg.is_cuda and not _is_triton_interpret(),
        USE_HW_BF16_CVT=_use_hw_bf16_cvt(qkvg),
        num_warps=per_program,
    )
    return q, k


# ------------------------------------------------------------------ the two ops
def _muse_qk_rope_fuse(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Queries [tokens, num_heads * head_dim] and keys [tokens, num_kv_heads * head_dim] from the rows
    of ``qkvg``. ``rope``: None (no rotation), one row per token, or the table ``positions`` points into."""
    return _run(qkvg, rope, positions, num_heads, num_kv_heads, head_dim, eps, q_scale)


def _muse_qk_rope_fuse_fake(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Rows come from qkvg alone, so positions and tokens stay separate symbols in the compiled graph.
    rows = qkvg.shape[0]
    return qkvg.new_empty((rows, num_heads * head_dim)), qkvg.new_empty((rows, num_kv_heads * head_dim))


def _muse_qk_rope_store(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    """Queries [tokens, num_heads, head_dim]; keys and values go into the layer's KV cache, at the slots of this
    pass. Without a cache or slots (memory profiling) nothing is stored, as in ``unified_kv_cache_update``."""
    from vllm.model_executor.layers.attention.attention import get_attention_context

    _, layer, cache, slots = get_attention_context(_resolve_layer_name(layer_name))
    store = None
    if slots is not None and cache.numel() > 0:
        store = (cache, slots, layer._k_scale, layer._v_scale)
    q, _ = _run(qkvg, rope, positions, num_heads, num_kv_heads, head_dim, eps, q_scale, store)
    return q.view(-1, num_heads, head_dim)


def _muse_qk_rope_store_fake(
    qkvg: torch.Tensor,
    rope: torch.Tensor | None,
    positions: torch.Tensor | None,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return qkvg.new_empty((qkvg.shape[0], num_heads, head_dim))


direct_register_custom_op(
    op_name="muse_qk_rope_fuse",
    op_func=_muse_qk_rope_fuse,
    mutates_args=[],
    fake_impl=_muse_qk_rope_fuse_fake,
)
# vllm/config/compilation.py splits piecewise graphs at this op, as at unified_kv_cache_update: the layer's
# name inside a graph would keep Inductor from reusing one graph for all layers.
direct_register_custom_op(
    op_name="muse_qk_rope_store",
    op_func=_muse_qk_rope_store,
    mutates_args=[],
    fake_impl=_muse_qk_rope_store_fake,
)


# ------------------------------------------------------------------ for MuseGlimmerAttention
def _inputs(attn: Any, positions: torch.Tensor, qkvg: torch.Tensor, cos_sin: torch.Tensor | None) -> tuple:
    rope = rows = None
    if attn.rotary_emb is not None:
        if cos_sin is not None:
            rope, rows = cos_sin, None
        elif isinstance(attn.rotary_emb, OnTheFlyRotaryEmbedding):
            pos = (
                positions
                if (
                    not torch.compiler.is_compiling()
                    and positions.ndim == 1
                    and positions.shape[0] == qkvg.shape[0]
                )
                else positions[: qkvg.shape[0]]
            )
            rope, rows = attn.rotary_emb.compute_cos_sin(pos, qkvg.dtype), None
        else:
            rope, rows = attn.rotary_emb.cos_sin_cache, positions
    sizes = attn.num_heads, attn.num_kv_heads, attn.head_dim
    return qkvg, rope, rows, *sizes, attn.qk_norm.variance_epsilon, attn.scale_query_by


def fused_qk(
    attn: Any, positions: torch.Tensor, qkvg: torch.Tensor, cos_sin: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normed, scaled and rotated queries and keys of a ``MuseGlimmerAttention``. ``cos_sin``: the rows
    ``muse_rope_once`` looked up, or None, then the kernel reads the table through ``positions``."""
    return torch.ops.vllm.muse_qk_rope_fuse(*_inputs(attn, positions, qkvg, cos_sin))


def warm(model: Any, dtype: torch.dtype) -> int:
    """Compiles the kernel's variants before the first request: short and long steps, layers with and without
    rotation. The start's own passes are short; the first prompt chunk of about 310 tokens or more compiled two of
    them while serving (2026-12-25). Every slot is below 0, so nothing is stored. Returns the number of launches."""
    seen: set[tuple] = set()
    count = 0
    for attn in model.modules():
        if not getattr(attn, "_fuse_qk_rope", False):
            continue
        layer, rope = attn.attn, attn.rotary_emb
        cache = layer.kv_cache if attn._store_kv else None
        if cache is not None and cache.numel() == 0:
            continue
        device = layer._k_scale.device if cache is None else cache.device
        layout = None if cache is None else (cache.dtype, tuple(cache.shape[1:]), cache.stride())
        key = (rope is None, type(rope), attn.num_heads, attn.num_kv_heads, attn.head_dim, layout)
        if key in seen:
            continue
        seen.add(key)
        long = -(-LONG_ROWS * CARD_PROGRAMS // (attn.num_heads + attn.num_kv_heads))
        for rows in (1, long):
            qkvg = torch.zeros((rows, 2 * (attn.q_size + attn.kv_size)), dtype=dtype, device=device)
            positions = torch.zeros(rows, dtype=torch.int64, device=device)
            cos_sin = None
            if rope is not None and (muse_rope_once.switched_on() or isinstance(rope, OnTheFlyRotaryEmbedding)):
                cos_sin = muse_rope_once.lookup(rope, positions, qkvg)
            store = None if cache is None else (cache, positions - 1, layer._k_scale, layer._v_scale)
            _run(*_inputs(attn, positions, qkvg, cos_sin), store)
            count += 1
    return count


def attend(
    attn: Any, positions: torch.Tensor, qkvg: torch.Tensor, value: torch.Tensor, cos_sin: torch.Tensor | None
) -> torch.Tensor:
    """``Attention.forward`` for a layer whose KV the kernel stores. The attention op reads the cache; its schema wants
    tensors for keys and values, so it gets ``value`` twice, which FlashInfer ignores outside of context parallelism.
    The output is made before the store, so that nothing separates the two ops where piecewise graphs split."""
    layer, rows = attn.attn, qkvg.shape[0]
    name = _encode_layer_name(layer.layer_name)
    value = value.view(-1, attn.num_kv_heads, attn.head_dim)
    output = torch.empty((rows, attn.num_heads, attn.head_dim), dtype=qkvg.dtype, device=qkvg.device)
    query = torch.ops.vllm.muse_qk_rope_store(*_inputs(attn, positions, qkvg, cos_sin), name)
    torch.ops.vllm.unified_attention_with_output(query, value, value, output, name)
    return output.view(-1, attn.q_size)
