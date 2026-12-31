# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: prompt attention over a long FP8 KV cache on ``sm_86``
(``MERLIN_MUSE_LONG_PREFILL_ATTN``, strict 0/1, default off).

At 1M tokens the 13 full-attention layers take most of the prompt time. This
Triton kernel replaces FlashInfer's paged prefill kernel for those layers, for
steps with a KV length of ``MERLIN_MUSE_LONG_PREFILL_MIN_KV`` or more and enough
query rows to fill the card. Every other step runs FlashInfer as before.

- All query heads of a KV head share one page load (GQA).
- KV bytes are read two at a time and widened to FP16 in registers. The value is
  E4M3 * 2^-8, which is exact. The codes 0x7F and 0xFF give +-480, as
  FlashInfer's software path does on ``sm_86`` (``fast_dequant_f8f16x4``).
- FlashInfer's plan is not needed for these steps and is not made.

Accuracy against FlashInfer's ``sm_86`` kernel with BF16 queries:

- QK^T: exact inputs and FP32 accumulation in both.
- Softmax: FP32 in both.
- PV: FlashInfer rounds each weight p to BF16 (relative error up to 2^-8). Here p
  is scaled by a power of two and rounded to FP16 (2^-11), so it is closer.

``MERLIN_MUSE_LONG_PREFILL_FP16_PV=1`` (own switch, default off) accumulates PV of
one KV tile in FP16, which the 3090 does at twice the rate, and adds the tiles in
FP32. Worst case per output, with S = sum of p*|v| and tiles of 64 tokens: one
rounding of p plus four chained FP16 accumulations, 5 * 2^-11 * S, against
2^-8 * S = 8 * 2^-11 * S for FlashInfer's BF16 weights. This assumes that one
``mma`` rounds its result once, which NVIDIA does not document.

QK^T never accumulates in FP16. A score is an exponent: 11 bits leave an error of
4 * 2^-11 * sum(|q*k|) * scale in it, several percent of a weight, where FP32 is
exact to 2^-24.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_LONG_PREFILL_ATTN"
HEAD_DIM = 128
HALF_DIM = HEAD_DIM // 2
BLOCK_M = 64
BLOCK_N = 64
SUPPORTED_GQA_GROUPS = (1, 2, 4, 8, 16)
# Two programs per SM on a GA102. Smaller steps stay on FlashInfer: they would
# leave SMs idle, and splitting KV instead would need one compiled kernel per
# split count while requests are being served.
MIN_PROGRAMS = 2 * 82
TILE_FIELDS = 5

LOG2E = 1.4426950408889634
E4M3_UNSCALE = 256.0  # the widened FP16 value is E4M3 * 2^-8
Q_SCALE = 16.0  # keeps q in FP16's normal range; |q| < 4094
# p <= 1. FP32 accumulation: full precision down to p = 2^-29.
P_SCALE_FP32 = 32768.0
# FP16 accumulation: 64 tokens * 512 * 448/256 = 57344 < 65504.
P_SCALE_FP16 = 512.0


if HAS_TRITON:

    @triton.jit
    def _e4m3_pair_to_fp16(pairs, HIGH: tl.constexpr):
        """Low or high byte of each 16-bit pair as FP16, value E4M3 * 2^-8."""
        if HIGH:
            bits = (pairs & 0x8000) | ((pairs >> 1) & 0x3F80)
        else:
            bits = ((pairs & 0x80) << 8) | ((pairs & 0x7F) << 7)
        return bits.to(tl.uint16).to(tl.float16, bitcast=True)

    @triton.jit
    def _muse_long_prefill_fp8_kernel(
        q_ptr,  # int32 view of BF16 [tokens, qo_heads, HALF_DIM]
        k_ptr,  # int16 view of E4M3 [pages, ..., HALF_DIM]
        v_ptr,
        tiles_ptr,  # int32 [programs, TILE_FIELDS]
        pages_ptr,
        out_ptr,  # BF16 [tokens, qo_heads, HEAD_DIM]
        stride_q_tok,
        stride_q_head,
        stride_k_blk,
        stride_k_tok,
        stride_k_head,
        stride_v_blk,
        stride_v_tok,
        stride_v_head,
        stride_o_tok,
        stride_o_head,
        score_scale_log2,
        output_scale,
        GQA_GROUP: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM_C: tl.constexpr,
        HALF_DIM_C: tl.constexpr,
        TILES_PER_PAGE: tl.constexpr,
        TILE_FIELDS_C: tl.constexpr,
        Q_SCALE_C: tl.constexpr,
        P_SCALE_C: tl.constexpr,
        FP16_PV: tl.constexpr,
    ) -> None:
        row_ptr = tiles_ptr + tl.program_id(0) * TILE_FIELDS_C
        kv_head = tl.program_id(1).to(tl.int64)
        q_base = tl.load(row_ptr)
        q_start = tl.load(row_ptr + 1)
        q_len = tl.load(row_ptr + 2)
        prefix_len = tl.load(row_ptr + 3)
        page_base = tl.load(row_ptr + 4)

        # Row m is query token m // GQA_GROUP, head m % GQA_GROUP of this KV head.
        m_offs = tl.arange(0, BLOCK_M)
        q_local = q_start + m_offs // GQA_GROUP
        q_valid = q_local < q_len
        q_global = (q_base + tl.minimum(q_local, q_len - 1)).to(tl.int64)
        q_head = kv_head * GQA_GROUP + (m_offs % GQA_GROUP).to(tl.int64)
        q_pos = prefix_len + q_local

        half_offs = tl.arange(0, HALF_DIM_C)
        q_pairs = tl.load(
            q_ptr
            + q_global[:, None] * stride_q_tok
            + q_head[:, None] * stride_q_head
            + half_offs[None, :]
        )
        # BF16 is the upper half of FP32.
        q_even = ((q_pairs << 16).to(tl.float32, bitcast=True) * Q_SCALE_C).to(
            tl.float16
        )
        q_odd = (
            ((q_pairs >> 16) << 16).to(tl.float32, bitcast=True) * Q_SCALE_C
        ).to(tl.float16)

        # KV tiles above the last query row of this program are never read.
        last_q = tl.minimum(q_start + BLOCK_Q, q_len)
        num_kv_tiles = tl.cdiv(prefix_len + last_q, BLOCK_N)

        acc_even = tl.zeros((BLOCK_M, HALF_DIM_C), dtype=tl.float32)
        acc_odd = tl.zeros((BLOCK_M, HALF_DIM_C), dtype=tl.float32)
        max_val = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_offs = tl.arange(0, BLOCK_N)

        for tile in range(0, num_kv_tiles):
            page = tl.load(pages_ptr + page_base + tile // TILES_PER_PAGE).to(tl.int64)
            tok = (tile % TILES_PER_PAGE) * BLOCK_N + n_offs
            # No mask on the loads: the whole page exists. What lies behind the
            # end of the prompt decodes to a finite number and gets weight 0.
            k_pairs = tl.load(
                k_ptr
                + page * stride_k_blk
                + kv_head * stride_k_head
                + tok[:, None] * stride_k_tok
                + half_offs[None, :]
            ).to(tl.uint16, bitcast=True)
            k_even = _e4m3_pair_to_fp16(k_pairs, False)
            k_odd = _e4m3_pair_to_fp16(k_pairs, True)

            scores = (
                tl.dot(q_even, tl.trans(k_even), out_dtype=tl.float32)
                + tl.dot(q_odd, tl.trans(k_odd), out_dtype=tl.float32)
            ) * score_scale_log2
            # One mask for every tile. A shortcut for the tiles without a causal
            # edge gives `mask` another shape in one branch, which Triton refuses.
            kv_pos = tile * BLOCK_N + n_offs
            mask = kv_pos[None, :] <= q_pos[:, None]
            scores = tl.where(mask, scores, -1.0e20)

            next_max = tl.maximum(max_val, tl.max(scores, axis=1))
            alpha = tl.math.exp2(max_val - next_max)
            # Position 0 is visible to every row, so next_max is a real score and
            # masked entries end up at exp2(-1e20) = 0.
            p = tl.math.exp2(scores - next_max[:, None])
            normalizer = normalizer * alpha + tl.sum(p, axis=1)
            acc_even = acc_even * alpha[:, None]
            acc_odd = acc_odd * alpha[:, None]

            v_pairs = tl.load(
                v_ptr
                + page * stride_v_blk
                + kv_head * stride_v_head
                + tok[:, None] * stride_v_tok
                + half_offs[None, :]
            ).to(tl.uint16, bitcast=True)
            v_even = _e4m3_pair_to_fp16(v_pairs, False)
            v_odd = _e4m3_pair_to_fp16(v_pairs, True)
            p_f16 = (p * P_SCALE_C).to(tl.float16)

            if FP16_PV:
                acc_even += tl.dot(p_f16, v_even, out_dtype=tl.float16).to(tl.float32)
                acc_odd += tl.dot(p_f16, v_odd, out_dtype=tl.float16).to(tl.float32)
            else:
                acc_even = tl.dot(p_f16, v_even, acc=acc_even)
                acc_odd = tl.dot(p_f16, v_odd, acc=acc_odd)

            max_val = next_max

        out_vals = tl.reshape(tl.join(acc_even, acc_odd), (BLOCK_M, HEAD_DIM_C))
        out_vals = out_vals * (output_scale / normalizer)[:, None]
        tl.store(
            out_ptr
            + q_global[:, None] * stride_o_tok
            + q_head[:, None] * stride_o_head
            + tl.arange(0, HEAD_DIM_C)[None, :],
            out_vals.to(tl.bfloat16),
            mask=q_valid[:, None],
        )


def build_tiles(
    qo_indptr: list[int],
    kv_indptr: list[int],
    kv_lens: list[int],
    gqa_group: int,
) -> np.ndarray:
    """One row per program: first query row of the request, first query token of
    the program, query length, KV length before the chunk, first page index."""
    block_q = BLOCK_M // gqa_group
    parts = []
    for r, kv_len in enumerate(kv_lens):
        q_len = qo_indptr[r + 1] - qo_indptr[r]
        starts = np.arange(0, q_len, block_q, dtype=np.int32)
        rows = np.empty((starts.shape[0], TILE_FIELDS), dtype=np.int32)
        rows[:, 0] = qo_indptr[r]
        rows[:, 1] = starts
        rows[:, 2] = q_len
        rows[:, 3] = kv_len - q_len
        rows[:, 4] = kv_indptr[r]
        parts.append(rows)
    return np.concatenate(parts)


@dataclass(slots=True)
class LongPrefillStep:
    """What the kernel needs for one step, shared by all layers of the group."""

    owner: LongPrefill
    tiles: torch.Tensor
    paged_kv_indices: torch.Tensor

    def run(
        self,
        query: torch.Tensor,  # BF16 [tokens, qo_heads, HEAD_DIM]
        k_cache: torch.Tensor,  # E4M3 [pages, page_size, kv_heads, HEAD_DIM] or HND
        v_cache: torch.Tensor,
        out: torch.Tensor,
        *,
        sm_scale: float,
        k_scale: float,
        v_scale: float,
    ) -> torch.Tensor:
        o = self.owner
        assert query.dtype == torch.bfloat16 and out.dtype == torch.bfloat16
        assert query.shape[1:] == (o.num_qo_heads, HEAD_DIM) and out.dim() == 3
        q = query.view(torch.int32)
        k = k_cache.view(torch.uint8).view(torch.int16)
        v = v_cache.view(torch.uint8).view(torch.int16)
        head, tok = (1, 2) if o.is_hnd else (2, 1)
        p_scale = P_SCALE_FP16 if o.fp16_pv else P_SCALE_FP32
        _muse_long_prefill_fp8_kernel[(self.tiles.shape[0], o.num_kv_heads)](
            q,
            k,
            v,
            self.tiles,
            self.paged_kv_indices,
            out,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(tok),
            k.stride(head),
            v.stride(0),
            v.stride(tok),
            v.stride(head),
            out.stride(0),
            out.stride(1),
            float(sm_scale) * float(k_scale) * (E4M3_UNSCALE / Q_SCALE) * LOG2E,
            float(v_scale) * (E4M3_UNSCALE / p_scale),
            GQA_GROUP=o.gqa_group,
            BLOCK_Q=BLOCK_M // o.gqa_group,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            HEAD_DIM_C=HEAD_DIM,
            HALF_DIM_C=HALF_DIM,
            TILES_PER_PAGE=o.page_size // BLOCK_N,
            TILE_FIELDS_C=TILE_FIELDS,
            Q_SCALE_C=Q_SCALE,
            P_SCALE_C=p_scale,
            FP16_PV=o.fp16_pv,
            num_warps=4,
            num_stages=2,
        )
        return out


@dataclass(slots=True)
class LongPrefill:
    """The long-prompt path of one attention group."""

    num_qo_heads: int
    num_kv_heads: int
    page_size: int
    is_hnd: bool
    min_kv: int
    fp16_pv: bool
    device: torch.device
    min_programs: int = MIN_PROGRAMS

    @property
    def gqa_group(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: np.ndarray,
        kv_lens: np.ndarray,
        paged_kv_indices: torch.Tensor,
    ) -> LongPrefillStep | None:
        """The step, or None when FlashInfer should run it. ``qo_indptr`` starts
        at 0; ``kv_indptr`` points into ``paged_kv_indices``."""
        if int(kv_lens.max()) < self.min_kv:
            return None
        block_q = BLOCK_M // self.gqa_group
        qo = qo_indptr.tolist()
        programs = sum((b - a + block_q - 1) // block_q for a, b in zip(qo, qo[1:]))
        if programs * self.num_kv_heads < self.min_programs:
            return None
        tiles = torch.from_numpy(
            build_tiles(qo, kv_indptr.tolist(), kv_lens.tolist(), self.gqa_group)
        )
        if self.device.type == "cuda":
            # Pinned and non-blocking: a plain copy would wait for the step before.
            tiles = tiles.pin_memory().to(self.device, non_blocking=True)
        return LongPrefillStep(
            owner=self, tiles=tiles, paged_kv_indices=paged_kv_indices
        )

    def compile(self) -> None:
        """Run one tiny step so that nothing compiles once requests come in."""
        q_len = BLOCK_M // self.gqa_group
        query = torch.zeros(
            (q_len, self.num_qo_heads, HEAD_DIM),
            dtype=torch.bfloat16,
            device=self.device,
        )
        shape = (
            (1, self.num_kv_heads, self.page_size, 2 * HEAD_DIM)
            if self.is_hnd
            else (1, self.page_size, self.num_kv_heads, 2 * HEAD_DIM)
        )
        kv = torch.zeros(shape, dtype=torch.uint8, device=self.device)
        k_cache, v_cache = kv.split(HEAD_DIM, dim=-1)
        tiles = build_tiles([0, q_len], [0, 1], [q_len], self.gqa_group)
        LongPrefillStep(
            owner=self,
            tiles=torch.from_numpy(tiles).to(self.device),
            paged_kv_indices=torch.zeros(1, dtype=torch.int32, device=self.device),
        ).run(
            query,
            k_cache,
            v_cache,
            torch.empty_like(query),
            sm_scale=1.0,
            k_scale=1.0,
            v_scale=1.0,
        )


def _refusal(builder: Any, sm86: bool) -> str | None:
    """Why this attention group stays on FlashInfer, or None."""
    model_type = getattr(builder.model_config.hf_text_config, "model_type", "")
    if not str(model_type).startswith("muse_glimmer"):
        return f"model type {model_type!r}"
    if not HAS_TRITON or not sm86:
        return "not an sm_86 card with Triton"
    if builder.window_left >= 0:
        return "sliding-window layers"
    if builder.cache_dtype not in ("fp8", "fp8_e4m3"):
        return f"KV cache dtype {builder.cache_dtype}"
    if (
        builder.q_data_type_prefill != torch.bfloat16
        or builder.model_config.dtype != torch.bfloat16
    ):
        return "queries or outputs are not BF16"
    if builder.use_dcp or builder.has_sinks or builder.logits_soft_cap:
        return "context parallelism, attention sinks or a score cap"
    if builder.disable_split_kv or builder.prefill_fixed_split_size > 0:
        return "batch-invariant mode"
    if builder.head_dim != HEAD_DIM:
        return f"head size {builder.head_dim}"
    if (
        builder.num_qo_heads % builder.num_kv_heads
        or builder.num_qo_heads // builder.num_kv_heads not in SUPPORTED_GQA_GROUPS
    ):
        return f"{builder.num_qo_heads} query heads on {builder.num_kv_heads} KV heads"
    if builder.page_size % BLOCK_N:
        return f"pages of {builder.page_size} tokens (needs a multiple of {BLOCK_N})"
    return None


def create(builder: Any) -> LongPrefill | None:
    """The long-prompt path for a FlashInfer metadata builder. None with the switch
    off or for a group it does not fit; one log line says which."""
    import vllm.envs as envs

    if not envs.MERLIN_MUSE_LONG_PREFILL_ATTN:
        return None
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.utils import get_flashinfer_layout_string

    capability = current_platform.get_device_capability()
    reason = _refusal(builder, capability is not None and capability.to_int() == 86)
    if reason is not None:
        logger.info("%s=1: FlashInfer keeps this attention group (%s)", SWITCH, reason)
        return None
    path = LongPrefill(
        num_qo_heads=builder.num_qo_heads,
        num_kv_heads=builder.num_kv_heads,
        page_size=builder.page_size,
        is_hnd=get_flashinfer_layout_string(builder.kv_cache_layout) == "HND",
        min_kv=envs.MERLIN_MUSE_LONG_PREFILL_MIN_KV,
        fp16_pv=envs.MERLIN_MUSE_LONG_PREFILL_FP16_PV,
        device=torch.device(builder.device),
    )
    path.compile()
    logger.info(
        "%s=1: active for full attention from %d KV tokens and %d query rows per step "
        "(PV accumulates in %s)",
        SWITCH,
        path.min_kv,
        path.min_programs * (BLOCK_M // path.gqa_group) // path.num_kv_heads,
        "FP16 per KV tile" if path.fp16_pv else "FP32",
    )
    return path
