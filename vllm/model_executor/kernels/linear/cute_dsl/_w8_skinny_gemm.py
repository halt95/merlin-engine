# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Direct-register Tensor Core small-M W8 GEMM over Marlin weights (channelwise & g128).

Re-typed adaptation of GitHub #18 by forlayo (``_w8_skinny_gemm.py``) for sm_80,
sm_86 and sm_89, extended to cover ``1 <= M <= 16`` (one 8-row MMA tile for
``max_m <= 8`` and two 8-row MMA tiles reusing each loaded/dequantized weight
tile for ``9 <= max_m <= 16``), configurable column tiles (16/32/64), weight
load cache modes (streaming/global/always), deeper compile-time register
prefetch rings (``prefetch_stages >= 2``), deterministic 2-way split-K
(``split_k=2``) with a fixed-order FP32 reduction kernel, and symmetric g128
group scales (``group_size=128``) alongside channelwise scales
(``group_size=-1``).

Reads Marlin-repacked ``uint8b128`` weights (``[K // 16, N * 4]``, ``int32``)
and Marlin-permuted BF16 scales in place without duplicating weights:

* ``group_size == -1``: ``gS`` is 1D ``[N]`` BF16 permuted by
  ``scale_perm_single``; warps accumulate unscaled FP32 partials over K and the
  epilogue (or split-K reduce kernel) multiplies once by the FP32 channel scale
  before casting once to BF16.
* ``group_size == 128``: ``gS`` is 2D ``[K // 128, N]`` BF16 permuted by
  ``scale_perm`` (an 8x8 transpose within each 64-column block, aligning the two
  output columns of each transposed MMA tile contiguously per ``group_id``).
  Each warp processes contiguous K-tiles within one 128-K group (8 K-tiles) at
  a time, accumulates the group's exact integer dot product in FP32, and
  multiplies once per group by the FP32 group scale (avoiding per-weight BF16
  rounding). When a warp owns a single group (e.g. 16 warps on K=2048, or 8/16
  warps on K=1024), it scales ``acc`` in place with zero extra accumulator
  registers.

No atomics, no ``elect.sync`` and no shared completion counters across launches
(CUDA-graph capture and replay safe).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass import const_expr

from vllm.merlin.lebeche_w8_gemm import (
    GROUP_SIZE_G128,
    VALID_CACHE_MODES,
    VALID_COLS_PER_BLOCK,
    VALID_GROUP_SIZES,
    VALID_SPLIT_K,
    W8SmallMGemmConfig,
)


def _resolve_load_cache_mode(cache_mode: str):
    if cache_mode == "streaming":
        return cute.nvgpu.LoadCacheMode.STREAMING
    if cache_mode == "global":
        return cute.nvgpu.LoadCacheMode.GLOBAL
    if cache_mode == "always":
        return cute.nvgpu.LoadCacheMode.ALWAYS
    raise ValueError(f"Unsupported cache_mode={cache_mode!r}")


def _dequant_u8b128_to_bf16x2_pair(q_i32):
    """Dequantize 4 Marlin-packed uint8b128 bytes into 2 BF16x2 (int32) words.

    Marlin packs bytes ``[b0, b1, b2, b3]`` for ``k = tc_row + {0, 8, 1, 9}``.
    Returns ``(bf16x2(b0 - 128, b2 - 128), bf16x2(b1 - 128, b3 - 128))``,
    matching ``csrc/quantization/marlin/dequant.h`` (``nv_bfloat162, kU8B128``).
    """
    return cute.arch.inline_ptx(
        "{"
        " .reg .b32 t0, t1, t2, t3;"
        " .reg .f32 f0, f1, f2, f3;"
        " prmt.b32 t0, {$r0}, 0x4B000000, 0x7650;"
        " prmt.b32 t1, {$r0}, 0x4B000000, 0x7652;"
        " prmt.b32 t2, {$r0}, 0x4B000000, 0x7651;"
        " prmt.b32 t3, {$r0}, 0x4B000000, 0x7653;"
        " mov.b32 f0, t0;"
        " mov.b32 f1, t1;"
        " mov.b32 f2, t2;"
        " mov.b32 f3, t3;"
        " add.f32 f0, f0, 0fCB000080;"
        " add.f32 f1, f1, 0fCB000080;"
        " add.f32 f2, f2, 0fCB000080;"
        " add.f32 f3, f3, 0fCB000080;"
        " mov.b32 t0, f0;"
        " mov.b32 t1, f1;"
        " mov.b32 t2, f2;"
        " mov.b32 t3, f3;"
        " prmt.b32 {$w0}, t0, t1, 0x7632;"
        " prmt.b32 {$w1}, t2, t3, 0x7632;"
        "}",
        write_only_types=[cutlass.Int32, cutlass.Int32],
        read_only_args=[q_i32],
    )


def _mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """Transposed BF16 Tensor Core MMA with FP32 accumulation (sm_80+)."""
    return cute.arch.inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{ {$w0}, {$w1}, {$w2}, {$w3} }, "
        "{ {$r0}, {$r1}, {$r2}, {$r3} }, "
        "{ {$r4}, {$r5} }, "
        "{ {$r6}, {$r7}, {$r8}, {$r9} };",
        write_only_types=[
            cutlass.Float32,
            cutlass.Float32,
            cutlass.Float32,
            cutlass.Float32,
        ],
        read_only_args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
    )


class CuteW8MarlinGemm:
    """Dynamic-M (1 <= M <= max_m <= 16) W8 GEMM on sm_8x (channelwise & g128)."""

    def __init__(self, cfg: W8SmallMGemmConfig) -> None:
        if not (1 <= cfg.max_m <= 16):
            raise ValueError(f"max_m must be in [1, 16], got {cfg.max_m}")
        if cfg.cols_per_block not in VALID_COLS_PER_BLOCK:
            raise ValueError(
                f"cols_per_block must be in {sorted(VALID_COLS_PER_BLOCK)}, "
                f"got {cfg.cols_per_block}"
            )
        if cfg.block_size % 32 != 0 or cfg.block_size < 64:
            raise ValueError(
                f"block_size must be a multiple of 32 and >= 64, got {cfg.block_size}"
            )
        if cfg.cache_mode not in VALID_CACHE_MODES:
            raise ValueError(
                f"cache_mode must be in {sorted(VALID_CACHE_MODES)}, "
                f"got {cfg.cache_mode!r}"
            )
        if cfg.split_k not in VALID_SPLIT_K:
            raise ValueError(
                f"split_k must be in {sorted(VALID_SPLIT_K)}, got {cfg.split_k}"
            )
        if cfg.group_size not in VALID_GROUP_SIZES:
            raise ValueError(
                f"group_size must be in {sorted(VALID_GROUP_SIZES)}, "
                f"got {cfg.group_size}"
            )
        if cfg.prefetch_stages != 0 and cfg.prefetch_stages < 2:
            raise ValueError(
                f"prefetch_stages must be 0 or >= 2, got {cfg.prefetch_stages}"
            )
        num_warps = cfg.block_size // 32
        if cfg.split_k > 1 and cfg.static_k is None:
            raise ValueError("split_k > 1 requires static_k")
        if cfg.prefetch_stages >= 2 and cfg.static_k is None:
            raise ValueError("prefetch_stages >= 2 requires static_k")

        g128_group_iters = 8
        g128_groups_per_warp = 0
        if cfg.group_size == GROUP_SIZE_G128:
            if cfg.static_k is not None:
                if cfg.static_k <= GROUP_SIZE_G128:
                    raise ValueError(
                        f"g128 requires static_k > 128, got {cfg.static_k}"
                    )
                if cfg.static_k % (GROUP_SIZE_G128 * cfg.split_k) != 0:
                    raise ValueError(
                        f"g128 static_k={cfg.static_k} must be divisible by "
                        f"128 * split_k={GROUP_SIZE_G128 * cfg.split_k}"
                    )
                if cfg.static_k % (16 * cfg.split_k * num_warps) != 0:
                    raise ValueError(
                        f"static_k={cfg.static_k} must be divisible by "
                        f"16 * split_k * num_warps={16 * cfg.split_k * num_warps}"
                    )
                k_iters = cfg.static_k // 16 // cfg.split_k // num_warps
                if k_iters >= 8:
                    if k_iters % 8 != 0:
                        raise ValueError(
                            f"g128 k_iters={k_iters} must be divisible by 8"
                        )
                    g128_group_iters = 8
                    g128_groups_per_warp = k_iters // 8
                else:
                    if 8 % k_iters != 0:
                        raise ValueError(
                            f"g128 sub-group k_iters={k_iters} must divide 8"
                        )
                    g128_group_iters = k_iters
                    g128_groups_per_warp = 1
                if cfg.prefetch_stages >= 2 and (
                    g128_group_iters < cfg.prefetch_stages
                    or g128_group_iters % cfg.prefetch_stages != 0
                ):
                    raise ValueError(
                        f"g128 group_iters={g128_group_iters} must be a positive "
                        f"multiple of prefetch_stages={cfg.prefetch_stages}"
                    )
        else:
            if cfg.static_k is not None:
                if cfg.static_k % (16 * cfg.split_k * num_warps) != 0:
                    raise ValueError(
                        f"static_k={cfg.static_k} must be divisible by "
                        f"16 * split_k * num_warps={16 * cfg.split_k * num_warps}"
                    )
                k_iters = cfg.static_k // 16 // cfg.split_k // num_warps
                if cfg.prefetch_stages >= 2 and (
                    k_iters < cfg.prefetch_stages or k_iters % cfg.prefetch_stages != 0
                ):
                    raise ValueError(
                        f"k_iters={k_iters} must be a positive multiple of "
                        f"prefetch_stages={cfg.prefetch_stages}"
                    )

        w_stride = num_warps | 1  # odd warp stride avoids smem bank conflicts
        smem_bytes = cfg.max_m * cfg.cols_per_block * w_stride * 4
        if smem_bytes > 48 * 1024:
            raise ValueError(
                f"smem {smem_bytes} exceeds 48 KiB default static limit"
            )

        self.cfg = cfg
        self.max_m = cfg.max_m
        self.m_tiles = (cfg.max_m + 7) // 8
        self.cols_per_block = cfg.cols_per_block
        self.n_mmas = cfg.cols_per_block // 16
        self.n_v4 = max(1, cfg.cols_per_block // 32)
        self.vec_words = 2 if cfg.cols_per_block == 16 else 4
        self.copy_bits = 64 if cfg.cols_per_block == 16 else 128
        self.block_size = cfg.block_size
        self.num_warps = num_warps
        self.k_unroll = cfg.k_unroll
        self.static_k = cfg.static_k
        self.pingpong = cfg.pingpong
        self.prefetch_stages = cfg.prefetch_stages
        self.cache_mode = cfg.cache_mode
        self.split_k = cfg.split_k
        self.group_size = cfg.group_size
        self.g128_group_iters = g128_group_iters
        self.g128_groups_per_warp = g128_groups_per_warp
        self.w_stride = w_stride
        self.smem_bytes = smem_bytes

    @cute.jit
    def __call__(
        self,
        gA_u32: cute.Tensor,  # [M, K // 2] int32 (BF16 pairs)
        gB_i32: cute.Tensor,  # [K // 16, N * 4] int32 (Marlin repacked W8)
        gS: cute.Tensor,  # [N] (channel) or [K // 128, N] (g128) BFloat16
        gC: cute.Tensor,  # [M, N] BFloat16
        stream: CUstream,
    ) -> None:
        m_extent = cute.size(gC, mode=[0])
        n_extent = cute.size(gC, mode=[1])
        k_tiles = cute.size(gB_i32, mode=[0])
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Int32,
            num_bits_per_copy=self.copy_bits,
            load_cache_mode=_resolve_load_cache_mode(self.cache_mode),
        )
        self.kernel(gA_u32, gB_i32, gS, gC, m_extent, k_tiles, copy_b).launch(
            grid=[n_extent // self.cols_per_block, 1, 1],
            block=[self.block_size, 1, 1],
            smem=self.smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _load_b(self, copy_b, gB_vec, kt, vec0, regs):
        cute.copy(copy_b, gB_vec[(0, None), (kt, vec0)], regs[0, None])
        if const_expr(self.cols_per_block == 64):
            cute.copy(copy_b, gB_vec[(0, None), (kt, vec0 + 1)], regs[1, None])

    @cute.jit
    def _mma_one(self, q0, q1, mi, xb0_0, xb1_0, xb0_1, xb1_1, acc):
        a0, a2 = _dequant_u8b128_to_bf16x2_pair(q0)
        a1, a3 = _dequant_u8b128_to_bf16x2_pair(q1)
        d0, d1, d2, d3 = _mma_m16n8k16_bf16(
            a0,
            a1,
            a2,
            a3,
            xb0_0,
            xb1_0,
            acc[mi, 0],
            acc[mi, 1],
            acc[mi, 2],
            acc[mi, 3],
        )
        acc[mi, 0] = d0
        acc[mi, 1] = d1
        acc[mi, 2] = d2
        acc[mi, 3] = d3
        if const_expr(self.m_tiles == 2):
            mi1 = self.n_mmas + mi
            e0, e1, e2, e3 = _mma_m16n8k16_bf16(
                a0,
                a1,
                a2,
                a3,
                xb0_1,
                xb1_1,
                acc[mi1, 0],
                acc[mi1, 1],
                acc[mi1, 2],
                acc[mi1, 3],
            )
            acc[mi1, 0] = e0
            acc[mi1, 1] = e1
            acc[mi1, 2] = e2
            acc[mi1, 3] = e3

    @cute.jit
    def _mma_tile(
        self,
        gA_u32,
        regs,
        acc,
        kt,
        group_id,
        tid_in_g,
        valid_a_row0,
        valid_a_row1,
    ):
        k_pair = kt * 8 + tid_in_g
        xb0_0 = cutlass.Int32(0)
        xb1_0 = cutlass.Int32(0)
        if valid_a_row0:
            xb0_0 = gA_u32[group_id, k_pair]
            xb1_0 = gA_u32[group_id, k_pair + 4]

        xb0_1 = cutlass.Int32(0)
        xb1_1 = cutlass.Int32(0)
        if const_expr(self.m_tiles == 2):
            row1 = group_id + 8
            if valid_a_row1:
                xb0_1 = gA_u32[row1, k_pair]
                xb1_1 = gA_u32[row1, k_pair + 4]

        if const_expr(self.cols_per_block == 16):
            self._mma_one(
                regs[0, 0],
                regs[0, 1],
                0,
                xb0_0,
                xb1_0,
                xb0_1,
                xb1_1,
                acc,
            )
        else:
            for vi in cutlass.range_constexpr(self.n_v4):
                for pair_i in cutlass.range_constexpr(2):
                    mi = vi * 2 + pair_i
                    self._mma_one(
                        regs[vi, pair_i * 2 + 0],
                        regs[vi, pair_i * 2 + 1],
                        mi,
                        xb0_0,
                        xb1_0,
                        xb0_1,
                        xb1_1,
                        acc,
                    )

    @cute.jit
    def _run_k_loop(
        self,
        copy_b,
        gA_u32,
        gB_vec,
        acc,
        vec0,
        kt_base,
        n_iters,
        k_tiles,
        warp_id,
        group_id,
        tid_in_g,
        valid_a_row0,
        valid_a_row1,
        kt_stride_const: int = 0,
        static_iters: int | None = None,
    ):
        n_vecs = const_expr(self.n_v4)
        vec_words = const_expr(self.vec_words)
        kt_stride = const_expr(
            kt_stride_const if kt_stride_const > 0 else self.num_warps
        )
        eff_static_iters = const_expr(
            static_iters
            if static_iters is not None
            else (
                self.static_k // 16 // self.split_k // self.num_warps
                if self.static_k is not None
                else None
            )
        )

        if const_expr(self.prefetch_stages >= 2 and eff_static_iters is not None):
            stages = const_expr(self.prefetch_stages)
            n_groups = const_expr(eff_static_iters // self.prefetch_stages)
            b_bufs = [
                cute.make_rmem_tensor(
                    cute.make_layout((n_vecs, vec_words), stride=(vec_words, 1)),
                    cutlass.Int32,
                )
                for _ in range(self.prefetch_stages)
            ]
            for s in cutlass.range_constexpr(stages):
                self._load_b(copy_b, gB_vec, kt_base + s * kt_stride, vec0, b_bufs[s])
            if const_expr(n_groups == 1):
                for s in cutlass.range_constexpr(stages):
                    self._mma_tile(
                        gA_u32,
                        b_bufs[s],
                        acc,
                        kt_base + s * kt_stride,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                    )
            else:
                for g in cutlass.range(n_groups, unroll=self.k_unroll):
                    for s in cutlass.range_constexpr(stages):
                        kt = kt_base + (g * stages + s) * kt_stride
                        self._mma_tile(
                            gA_u32,
                            b_bufs[s],
                            acc,
                            kt,
                            group_id,
                            tid_in_g,
                            valid_a_row0,
                            valid_a_row1,
                        )
                        if g + 1 < n_groups:
                            self._load_b(
                                copy_b,
                                gB_vec,
                                kt + stages * kt_stride,
                                vec0,
                                b_bufs[s],
                            )
        else:
            if const_expr(
                self.pingpong
                and eff_static_iters is not None
                and eff_static_iters % 2 == 0
                and eff_static_iters >= 2
            ):
                b0 = cute.make_rmem_tensor(
                    cute.make_layout((n_vecs, vec_words), stride=(vec_words, 1)),
                    cutlass.Int32,
                )
                b1 = cute.make_rmem_tensor(
                    cute.make_layout((n_vecs, vec_words), stride=(vec_words, 1)),
                    cutlass.Int32,
                )
                n_pairs = const_expr(eff_static_iters // 2)
                self._load_b(copy_b, gB_vec, kt_base, vec0, b0)
                for p in cutlass.range(n_pairs, unroll=self.k_unroll):
                    kt0 = kt_base + (p * 2) * kt_stride
                    kt1 = kt0 + kt_stride
                    self._load_b(copy_b, gB_vec, kt1, vec0, b1)
                    self._mma_tile(
                        gA_u32,
                        b0,
                        acc,
                        kt0,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                    )
                    if p + 1 < n_pairs:
                        self._load_b(copy_b, gB_vec, kt1 + kt_stride, vec0, b0)
                    self._mma_tile(
                        gA_u32,
                        b1,
                        acc,
                        kt1,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                    )
            else:
                b_regs = cute.make_rmem_tensor(
                    cute.make_layout((n_vecs, vec_words), stride=(vec_words, 1)),
                    cutlass.Int32,
                )
                for it in cutlass.range(n_iters, unroll=self.k_unroll):
                    kt = kt_base + it * kt_stride
                    self._load_b(copy_b, gB_vec, kt, vec0, b_regs)
                    self._mma_tile(
                        gA_u32,
                        b_regs,
                        acc,
                        kt,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                    )
                if const_expr(eff_static_iters is None):
                    kt_tail = n_iters * kt_stride + warp_id
                    if kt_tail < k_tiles:
                        self._load_b(copy_b, gB_vec, kt_tail, vec0, b_regs)
                        self._mma_tile(
                            gA_u32,
                            b_regs,
                            acc,
                            kt_tail,
                            group_id,
                            tid_in_g,
                            valid_a_row0,
                            valid_a_row1,
                        )

    @cute.jit
    def _zero_rmem_acc(self, reg_acc):
        slots = const_expr(self.m_tiles * self.n_mmas)
        for slot in cutlass.range_constexpr(slots):
            for r in cutlass.range_constexpr(4):
                reg_acc[slot, r] = cutlass.Float32(0.0)

    @cute.jit
    def _g128_s_col_base(self, bidx, group_id):
        """Column offset into ``gS[g_id, :]`` for Marlin ``scale_perm`` (8x8 transpose)."""
        s_col_base = (bidx >> 2) * 64 + group_id * 8 + (bidx & 3) * 2
        if const_expr(self.cols_per_block == 64):
            s_col_base = bidx * 64 + group_id * 8
        else:
            if const_expr(self.cols_per_block == 32):
                s_col_base = (bidx >> 1) * 64 + group_id * 8 + (bidx & 1) * 4
        return s_col_base

    @cute.jit
    def _scale_acc_g128_inplace(self, acc, gS, g_id, s_col_base):
        m_tiles = const_expr(self.m_tiles)
        n_mmas = const_expr(self.n_mmas)
        for mi in cutlass.range_constexpr(n_mmas):
            s0 = gS[g_id, s_col_base + mi * 2 + 0].to(cutlass.Float32)
            s1 = gS[g_id, s_col_base + mi * 2 + 1].to(cutlass.Float32)
            acc[mi, 0] = cutlass.Float32(acc[mi, 0] * s0)
            acc[mi, 1] = cutlass.Float32(acc[mi, 1] * s0)
            acc[mi, 2] = cutlass.Float32(acc[mi, 2] * s1)
            acc[mi, 3] = cutlass.Float32(acc[mi, 3] * s1)
            if const_expr(m_tiles == 2):
                mi1 = n_mmas + mi
                acc[mi1, 0] = cutlass.Float32(acc[mi1, 0] * s0)
                acc[mi1, 1] = cutlass.Float32(acc[mi1, 1] * s0)
                acc[mi1, 2] = cutlass.Float32(acc[mi1, 2] * s1)
                acc[mi1, 3] = cutlass.Float32(acc[mi1, 3] * s1)

    @cute.jit
    def _accum_scaled_g128(self, acc, group_acc, gS, g_id, s_col_base):
        m_tiles = const_expr(self.m_tiles)
        n_mmas = const_expr(self.n_mmas)
        for mi in cutlass.range_constexpr(n_mmas):
            s0 = gS[g_id, s_col_base + mi * 2 + 0].to(cutlass.Float32)
            s1 = gS[g_id, s_col_base + mi * 2 + 1].to(cutlass.Float32)
            acc[mi, 0] = cutlass.Float32(acc[mi, 0] + group_acc[mi, 0] * s0)
            acc[mi, 1] = cutlass.Float32(acc[mi, 1] + group_acc[mi, 1] * s0)
            acc[mi, 2] = cutlass.Float32(acc[mi, 2] + group_acc[mi, 2] * s1)
            acc[mi, 3] = cutlass.Float32(acc[mi, 3] + group_acc[mi, 3] * s1)
            if const_expr(m_tiles == 2):
                mi1 = n_mmas + mi
                acc[mi1, 0] = cutlass.Float32(acc[mi1, 0] + group_acc[mi1, 0] * s0)
                acc[mi1, 1] = cutlass.Float32(acc[mi1, 1] + group_acc[mi1, 1] * s0)
                acc[mi1, 2] = cutlass.Float32(acc[mi1, 2] + group_acc[mi1, 2] * s1)
                acc[mi1, 3] = cutlass.Float32(acc[mi1, 3] + group_acc[mi1, 3] * s1)

    @cute.jit
    def _run_g128_groups(
        self,
        copy_b,
        gA_u32,
        gB_vec,
        gS,
        acc,
        vec0,
        split_kt_base,
        k_tiles,
        bidx,
        warp_id,
        group_id,
        tid_in_g,
        valid_a_row0,
        valid_a_row1,
    ):
        """Accumulate g128-scaled FP32 partials for all groups owned by this warp."""
        num_warps = const_expr(self.num_warps)
        m_tiles = const_expr(self.m_tiles)
        n_mmas = const_expr(self.n_mmas)
        s_col_base = self._g128_s_col_base(bidx, group_id)

        if const_expr(self.static_k is not None and self.g128_groups_per_warp == 1):
            group_iters = const_expr(self.g128_group_iters)
            warp_kt_base = split_kt_base + warp_id * group_iters
            g_id = warp_kt_base >> 3
            self._run_k_loop(
                copy_b,
                gA_u32,
                gB_vec,
                acc,
                vec0,
                warp_kt_base,
                group_iters,
                k_tiles,
                warp_id,
                group_id,
                tid_in_g,
                valid_a_row0,
                valid_a_row1,
                kt_stride_const=1,
                static_iters=group_iters,
            )
            self._scale_acc_g128_inplace(acc, gS, g_id, s_col_base)
        else:
            if const_expr(self.static_k is not None):
                n_groups_warp = const_expr(self.g128_groups_per_warp)
                split_g_base = split_kt_base >> 3
                group_acc = cute.make_rmem_tensor(
                    cute.make_layout((m_tiles * n_mmas, 4), stride=(4, 1)),
                    cutlass.Float32,
                )
                for gi in cutlass.range(n_groups_warp, unroll=1):
                    g_id = split_g_base + warp_id + gi * num_warps
                    self._zero_rmem_acc(group_acc)
                    self._run_k_loop(
                        copy_b,
                        gA_u32,
                        gB_vec,
                        group_acc,
                        vec0,
                        g_id * 8,
                        8,
                        k_tiles,
                        warp_id,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                        kt_stride_const=1,
                        static_iters=8,
                    )
                    self._accum_scaled_g128(acc, group_acc, gS, g_id, s_col_base)
            else:
                num_groups = k_tiles >> 3
                g_iters = num_groups // num_warps
                group_acc = cute.make_rmem_tensor(
                    cute.make_layout((m_tiles * n_mmas, 4), stride=(4, 1)),
                    cutlass.Float32,
                )
                for gi in cutlass.range(g_iters, unroll=1):
                    g_id = warp_id + gi * num_warps
                    self._zero_rmem_acc(group_acc)
                    self._run_k_loop(
                        copy_b,
                        gA_u32,
                        gB_vec,
                        group_acc,
                        vec0,
                        g_id * 8,
                        8,
                        k_tiles,
                        warp_id,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                        kt_stride_const=1,
                        static_iters=8,
                    )
                    self._accum_scaled_g128(acc, group_acc, gS, g_id, s_col_base)
                g_tail = g_iters * num_warps + warp_id
                if g_tail < num_groups:
                    self._zero_rmem_acc(group_acc)
                    self._run_k_loop(
                        copy_b,
                        gA_u32,
                        gB_vec,
                        group_acc,
                        vec0,
                        g_tail * 8,
                        8,
                        k_tiles,
                        warp_id,
                        group_id,
                        tid_in_g,
                        valid_a_row0,
                        valid_a_row1,
                        kt_stride_const=1,
                        static_iters=8,
                    )
                    self._accum_scaled_g128(acc, group_acc, gS, g_tail, s_col_base)

    @cute.jit
    def _store_partials_smem(
        self,
        partials,
        acc,
        group_id,
        tid_in_g,
        warp_id,
        m_extent,
    ):
        m_tiles = const_expr(self.m_tiles)
        n_mmas = const_expr(self.n_mmas)
        m0 = tid_in_g * 2
        m1 = m0 + 1
        if m0 < m_extent:
            for mi in cutlass.range_constexpr(n_mmas):
                lc0 = mi * 16 + group_id
                partials[m0, lc0, warp_id] = acc[mi, 0]
                partials[m0, lc0 + 8, warp_id] = acc[mi, 2]
        if m1 < m_extent:
            for mi in cutlass.range_constexpr(n_mmas):
                lc0 = mi * 16 + group_id
                partials[m1, lc0, warp_id] = acc[mi, 1]
                partials[m1, lc0 + 8, warp_id] = acc[mi, 3]
        if const_expr(m_tiles == 2):
            m2 = m0 + 8
            m3 = m1 + 8
            if m2 < m_extent:
                for mi in cutlass.range_constexpr(n_mmas):
                    lc0 = mi * 16 + group_id
                    partials[m2, lc0, warp_id] = acc[n_mmas + mi, 0]
                    partials[m2, lc0 + 8, warp_id] = acc[n_mmas + mi, 2]
            if m3 < m_extent:
                for mi in cutlass.range_constexpr(n_mmas):
                    lc0 = mi * 16 + group_id
                    partials[m3, lc0, warp_id] = acc[n_mmas + mi, 1]
                    partials[m3, lc0 + 8, warp_id] = acc[n_mmas + mi, 3]

    @cute.kernel
    def kernel(
        self,
        gA_u32: cute.Tensor,
        gB_i32: cute.Tensor,
        gS: cute.Tensor,
        gC: cute.Tensor,
        m_extent: cutlass.Int32,
        k_tiles: cutlass.Int32,
        copy_b: cute.CopyAtom,
    ) -> None:
        max_m = const_expr(self.max_m)
        m_tiles = const_expr(self.m_tiles)
        cols = const_expr(self.cols_per_block)
        n_mmas = const_expr(self.n_mmas)
        num_warps = const_expr(self.num_warps)
        w_stride = const_expr(self.w_stride)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        group_id = lane >> 2
        tid_in_g = lane & 3

        acc = cute.make_rmem_tensor(
            cute.make_layout((m_tiles * n_mmas, 4), stride=(4, 1)),
            cutlass.Float32,
        )
        acc.fill(0.0)

        if const_expr(cols == 16):
            gB_vec = cute.zipped_divide(gB_i32, (1, 2))
            vec0 = (bidx >> 2) * 128 + lane * 4 + (bidx & 3)
        else:
            gB_vec = cute.zipped_divide(gB_i32, (1, 4))
            if const_expr(cols == 32):
                vec0 = (bidx >> 1) * 64 + lane * 2 + (bidx & 1)
            else:
                vec0 = bidx * 64 + lane * 2

        valid_a_row0 = group_id < m_extent
        valid_a_row1 = (group_id + 8) < m_extent

        if const_expr(self.group_size == GROUP_SIZE_G128):
            self._run_g128_groups(
                copy_b,
                gA_u32,
                gB_vec,
                gS,
                acc,
                vec0,
                cutlass.Int32(0),
                k_tiles,
                bidx,
                warp_id,
                group_id,
                tid_in_g,
                valid_a_row0,
                valid_a_row1,
            )
        else:
            total_k_tiles = (
                const_expr(self.static_k // 16)
                if const_expr(self.static_k is not None)
                else k_tiles
            )
            n_iters = total_k_tiles // num_warps
            self._run_k_loop(
                copy_b,
                gA_u32,
                gB_vec,
                acc,
                vec0,
                warp_id,
                n_iters,
                k_tiles,
                warp_id,
                group_id,
                tid_in_g,
                valid_a_row0,
                valid_a_row1,
            )

        # Cross-warp FP32 reduction in CTA-local padded shared memory.
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_m, cols, num_warps),
                stride=(cols * w_stride, w_stride, 1),
            ),
            byte_alignment=16,
        )
        self._store_partials_smem(
            partials, acc, group_id, tid_in_g, warp_id, m_extent
        )
        cute.arch.sync_threads()

        # Coalesced epilogue: sum warps in deterministic order, scale once (channel), cast once.
        col_base = bidx * cols
        total_outs = m_extent * cols
        n_ep = const_expr((max_m * cols + self.block_size - 1) // self.block_size)
        for ei in cutlass.range_constexpr(n_ep):
            out_id = tidx + ei * self.block_size
            if out_id < total_outs:
                mi = out_id // cols
                lc = out_id % cols
                col = col_base + lc
                total = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(num_warps):
                    total = total + partials[mi, lc, w]
                if const_expr(self.group_size == GROUP_SIZE_G128):
                    gC[mi, col] = cutlass.Float32(total).to(cutlass.BFloat16)
                else:
                    # scale_perm_single is an involution over each 32-column group:
                    # col = blk32*32 + (in32>>3)*8 + (in32&7)
                    blk32 = col >> 5
                    in32 = col & 31
                    s_idx = (
                        blk32 * 32
                        + ((in32 & 7) >> 1) * 8
                        + (in32 >> 3) * 2
                        + (in32 & 1)
                    )
                    s_f32 = gS[s_idx].to(cutlass.Float32)
                    gC[mi, col] = cutlass.Float32(total * s_f32).to(cutlass.BFloat16)


class CuteW8MarlinSplitKGemm(CuteW8MarlinGemm):
    """Deterministic split-K (no atomics, fixed order, graph-safe) W8 GEMM."""

    def __init__(self, cfg: W8SmallMGemmConfig) -> None:
        super().__init__(cfg)
        if cfg.split_k <= 1:
            raise ValueError(
                f"CuteW8MarlinSplitKGemm requires split_k > 1, got {cfg.split_k}"
            )

    @cute.jit
    def __call__(
        self,
        gA_u32: cute.Tensor,  # [M, K // 2] int32 (BF16 pairs)
        gB_i32: cute.Tensor,  # [K // 16, N * 4] int32 (Marlin repacked W8)
        gS: cute.Tensor,  # [N] (channel) or [K // 128, N] (g128) BFloat16
        gC: cute.Tensor,  # [M, N] BFloat16
        gPartials: cute.Tensor,  # [split_k, M, N] Float32
        stream: CUstream,
    ) -> None:
        m_extent = cute.size(gC, mode=[0])
        n_extent = cute.size(gC, mode=[1])
        k_tiles = cute.size(gB_i32, mode=[0])
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Int32,
            num_bits_per_copy=self.copy_bits,
            load_cache_mode=_resolve_load_cache_mode(self.cache_mode),
        )
        if const_expr(self.group_size == GROUP_SIZE_G128):
            self.kernel_splitk_g128(
                gA_u32, gB_i32, gS, gPartials, m_extent, k_tiles, copy_b
            ).launch(
                grid=[n_extent // self.cols_per_block, self.split_k, 1],
                block=[self.block_size, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                min_blocks_per_mp=1,
            )
            self.reduce_kernel_g128(gPartials, gC, m_extent, n_extent).launch(
                grid=[cute.ceil_div(m_extent * n_extent, 256), 1, 1],
                block=[256, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
            )
        else:
            self.kernel_splitk(
                gA_u32, gB_i32, gPartials, m_extent, k_tiles, copy_b
            ).launch(
                grid=[n_extent // self.cols_per_block, self.split_k, 1],
                block=[self.block_size, 1, 1],
                smem=self.smem_bytes,
                stream=stream,
                min_blocks_per_mp=1,
            )
            self.reduce_kernel(gPartials, gS, gC, m_extent, n_extent).launch(
                grid=[cute.ceil_div(m_extent * n_extent, 256), 1, 1],
                block=[256, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.kernel
    def kernel_splitk(
        self,
        gA_u32: cute.Tensor,
        gB_i32: cute.Tensor,
        gPartials: cute.Tensor,
        m_extent: cutlass.Int32,
        k_tiles: cutlass.Int32,
        copy_b: cute.CopyAtom,
    ) -> None:
        max_m = const_expr(self.max_m)
        m_tiles = const_expr(self.m_tiles)
        cols = const_expr(self.cols_per_block)
        n_mmas = const_expr(self.n_mmas)
        num_warps = const_expr(self.num_warps)
        w_stride = const_expr(self.w_stride)
        k_tiles_per_split = const_expr(self.static_k // 16 // self.split_k)
        n_iters = const_expr(k_tiles_per_split // self.num_warps)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, split_id, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        group_id = lane >> 2
        tid_in_g = lane & 3

        acc = cute.make_rmem_tensor(
            cute.make_layout((m_tiles * n_mmas, 4), stride=(4, 1)),
            cutlass.Float32,
        )
        acc.fill(0.0)

        if const_expr(cols == 16):
            gB_vec = cute.zipped_divide(gB_i32, (1, 2))
            vec0 = (bidx >> 2) * 128 + lane * 4 + (bidx & 3)
        else:
            gB_vec = cute.zipped_divide(gB_i32, (1, 4))
            if const_expr(cols == 32):
                vec0 = (bidx >> 1) * 64 + lane * 2 + (bidx & 1)
            else:
                vec0 = bidx * 64 + lane * 2

        kt_base = split_id * k_tiles_per_split + warp_id
        valid_a_row0 = group_id < m_extent
        valid_a_row1 = (group_id + 8) < m_extent

        self._run_k_loop(
            copy_b,
            gA_u32,
            gB_vec,
            acc,
            vec0,
            kt_base,
            n_iters,
            k_tiles,
            warp_id,
            group_id,
            tid_in_g,
            valid_a_row0,
            valid_a_row1,
        )

        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_m, cols, num_warps),
                stride=(cols * w_stride, w_stride, 1),
            ),
            byte_alignment=16,
        )
        self._store_partials_smem(
            partials, acc, group_id, tid_in_g, warp_id, m_extent
        )
        cute.arch.sync_threads()

        # Store unscaled FP32 partial for this split slice (disjoint across CTAs).
        col_base = bidx * cols
        total_outs = m_extent * cols
        n_ep = const_expr((max_m * cols + self.block_size - 1) // self.block_size)
        for ei in cutlass.range_constexpr(n_ep):
            out_id = tidx + ei * self.block_size
            if out_id < total_outs:
                mi = out_id // cols
                lc = out_id % cols
                col = col_base + lc
                total = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(num_warps):
                    total = total + partials[mi, lc, w]
                gPartials[split_id, mi, col] = total

    @cute.kernel
    def reduce_kernel(
        self,
        gPartials: cute.Tensor,
        gS: cute.Tensor,
        gC: cute.Tensor,
        m_extent: cutlass.Int32,
        n_extent: cutlass.Int32,
    ) -> None:
        """Deterministic fixed-order FP32 split reduction, single FP32 scale, single BF16 cast."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        out_id = bidx * 256 + tidx
        if out_id < m_extent * n_extent:
            mi = out_id // n_extent
            col = out_id % n_extent
            total = cutlass.Float32(0.0)
            for sp in cutlass.range_constexpr(self.split_k):
                total = total + gPartials[sp, mi, col]
            blk32 = col >> 5
            in32 = col & 31
            s_idx = (
                blk32 * 32
                + ((in32 & 7) >> 1) * 8
                + (in32 >> 3) * 2
                + (in32 & 1)
            )
            s_f32 = gS[s_idx].to(cutlass.Float32)
            gC[mi, col] = cutlass.Float32(total * s_f32).to(cutlass.BFloat16)

    @cute.kernel
    def kernel_splitk_g128(
        self,
        gA_u32: cute.Tensor,
        gB_i32: cute.Tensor,
        gS: cute.Tensor,
        gPartials: cute.Tensor,
        m_extent: cutlass.Int32,
        k_tiles: cutlass.Int32,
        copy_b: cute.CopyAtom,
    ) -> None:
        max_m = const_expr(self.max_m)
        m_tiles = const_expr(self.m_tiles)
        cols = const_expr(self.cols_per_block)
        n_mmas = const_expr(self.n_mmas)
        num_warps = const_expr(self.num_warps)
        w_stride = const_expr(self.w_stride)
        k_tiles_per_split = const_expr(self.static_k // 16 // self.split_k)

        tidx, _, _ = cute.arch.thread_idx()
        bidx, split_id, _ = cute.arch.block_idx()
        warp_id = tidx >> 5
        lane = tidx & 31
        group_id = lane >> 2
        tid_in_g = lane & 3

        acc = cute.make_rmem_tensor(
            cute.make_layout((m_tiles * n_mmas, 4), stride=(4, 1)),
            cutlass.Float32,
        )
        acc.fill(0.0)

        if const_expr(cols == 16):
            gB_vec = cute.zipped_divide(gB_i32, (1, 2))
            vec0 = (bidx >> 2) * 128 + lane * 4 + (bidx & 3)
        else:
            gB_vec = cute.zipped_divide(gB_i32, (1, 4))
            if const_expr(cols == 32):
                vec0 = (bidx >> 1) * 64 + lane * 2 + (bidx & 1)
            else:
                vec0 = bidx * 64 + lane * 2

        split_kt_base = split_id * k_tiles_per_split
        valid_a_row0 = group_id < m_extent
        valid_a_row1 = (group_id + 8) < m_extent

        self._run_g128_groups(
            copy_b,
            gA_u32,
            gB_vec,
            gS,
            acc,
            vec0,
            split_kt_base,
            k_tiles,
            bidx,
            warp_id,
            group_id,
            tid_in_g,
            valid_a_row0,
            valid_a_row1,
        )

        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(
            cutlass.Float32,
            cute.make_layout(
                (max_m, cols, num_warps),
                stride=(cols * w_stride, w_stride, 1),
            ),
            byte_alignment=16,
        )
        self._store_partials_smem(
            partials, acc, group_id, tid_in_g, warp_id, m_extent
        )
        cute.arch.sync_threads()

        # Store g128-scaled FP32 partial for this split slice (disjoint across CTAs).
        col_base = bidx * cols
        total_outs = m_extent * cols
        n_ep = const_expr((max_m * cols + self.block_size - 1) // self.block_size)
        for ei in cutlass.range_constexpr(n_ep):
            out_id = tidx + ei * self.block_size
            if out_id < total_outs:
                mi = out_id // cols
                lc = out_id % cols
                col = col_base + lc
                total = cutlass.Float32(0.0)
                for w in cutlass.range_constexpr(num_warps):
                    total = total + partials[mi, lc, w]
                gPartials[split_id, mi, col] = total

    @cute.kernel
    def reduce_kernel_g128(
        self,
        gPartials: cute.Tensor,
        gC: cute.Tensor,
        m_extent: cutlass.Int32,
        n_extent: cutlass.Int32,
    ) -> None:
        """Deterministic fixed-order FP32 split reduction for g128, single BF16 cast."""
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        out_id = bidx * 256 + tidx
        if out_id < m_extent * n_extent:
            mi = out_id // n_extent
            col = out_id % n_extent
            total = cutlass.Float32(0.0)
            for sp in cutlass.range_constexpr(self.split_k):
                total = total + gPartials[sp, mi, col]
            gC[mi, col] = cutlass.Float32(total).to(cutlass.BFloat16)


def compile_w8_small_m(cfg: W8SmallMGemmConfig, stream: CUstream | None = None):
    """Compile a ``CuteW8MarlinGemm`` (or ``CuteW8MarlinSplitKGemm``) with TVM FFI."""
    from quack.compile_utils import make_fake_tensor

    m_sym = cute.sym_int(divisibility=1)
    n_sym = cute.sym_int(divisibility=64)
    k_tiles = (
        cfg.static_k // 16
        if cfg.static_k is not None
        else cute.sym_int(divisibility=1)
    )
    k_half = (
        cfg.static_k // 2
        if cfg.static_k is not None
        else cute.sym_int(divisibility=8)
    )
    n4 = cute.sym_int(divisibility=256)
    if cfg.group_size == GROUP_SIZE_G128:
        num_groups = (
            cfg.static_k // GROUP_SIZE_G128
            if cfg.static_k is not None
            else cute.sym_int(divisibility=1)
        )
        s_fake = make_fake_tensor(
            cutlass.BFloat16, (num_groups, n_sym), divisibility=1
        )
    else:
        s_fake = make_fake_tensor(cutlass.BFloat16, (n_sym,), divisibility=1)

    opts = (
        f"--enable-tvm-ffi --ptxas-options -maxrregcount={cfg.maxrregcount}"
        if cfg.maxrregcount
        else "--enable-tvm-ffi"
    )
    cu_stream = stream if stream is not None else CUstream(0)
    if cfg.split_k > 1:
        args = (
            make_fake_tensor(cutlass.Int32, (m_sym, k_half), divisibility=4),
            make_fake_tensor(cutlass.Int32, (k_tiles, n4), divisibility=4),
            s_fake,
            make_fake_tensor(cutlass.BFloat16, (m_sym, n_sym), divisibility=1),
            make_fake_tensor(
                cutlass.Float32, (cfg.split_k, m_sym, n_sym), divisibility=1
            ),
            cu_stream,
        )
        return cute.compile(CuteW8MarlinSplitKGemm(cfg), *args, options=opts)

    args = (
        make_fake_tensor(cutlass.Int32, (m_sym, k_half), divisibility=4),
        make_fake_tensor(cutlass.Int32, (k_tiles, n4), divisibility=4),
        s_fake,
        make_fake_tensor(cutlass.BFloat16, (m_sym, n_sym), divisibility=1),
        cu_stream,
    )
    return cute.compile(CuteW8MarlinGemm(cfg), *args, options=opts)


__all__ = ["CuteW8MarlinGemm", "CuteW8MarlinSplitKGemm", "compile_w8_small_m"]
