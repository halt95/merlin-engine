# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""bench_prefill_ladder3.py: one free RTX 3090, no full engine.

Bit-identity, FP64 accuracy and timing of the Hy4.1 Flash prefill kernels:
  (a) _unpack_span_kv_kernel & _unpack_indexed_kv_kernel bit-identity + timing
      (NUM_K = 512, 1024, 2048, 8192)
  (b) _paged_mqa_tiled_kernel accuracy vs FP64 reference (stock vs _decode_e4m3_short
      vs PREFILL_U16=1) + timing at 10K / 130K / 262K group widths (W = 2560, 32768,
      65536; T = 1024, 2048)
  (c) MERLIN_HY4_PREFILL_ATTN (swa_prefill_gemm, dsa_dense_prefix_gemm,
      dsa_prefill_union) + MERLIN_HY4_INDEXER_RADIX_SELECT (local + merge) timing
      at 10K / 130K / 262K

Usage:
    CUDA_VISIBLE_DEVICES=<free card> <venv python> tools/merlin/bench_prefill_ladder3.py
"""

from __future__ import annotations

import os
import time

import torch

from vllm.merlin import hy4_indexer_a2 as A2
from vllm.merlin import hy4_kernels as K
from vllm.merlin import hy4_prefill_attn as P
from vllm.triton_utils import tl, triton

D = "cuda:0"
print("card:", torch.cuda.get_device_name(0), "| torch:", torch.__version__, flush=True)
g = torch.Generator(device=D).manual_seed(3034)
bad = 0


def rep(name: str, n: int, d: int) -> None:
    global bad
    bad += d > 0
    print(f"{'OK  ' if d == 0 else 'DIFF'} {name}: {d} of {n} differ", flush=True)


def bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def finite_e4m3(shape) -> torch.Tensor:
    raw = torch.randint(0, 254, shape, generator=g, device=D, dtype=torch.int64)
    return torch.where(raw >= 127, raw + 1, raw).to(torch.uint8)


def e4m3_lut_f64() -> torch.Tensor:
    vals = torch.zeros(256, dtype=torch.float64, device=D)
    for code in range(256):
        sign = -1.0 if (code & 128) else 1.0
        exp = (code >> 3) & 15
        man = code & 7
        if (code & 127) == 127:
            vals[code] = float("nan")
        elif exp == 0:
            vals[code] = sign * (man / 512.0)
        else:
            vals[code] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    return vals


def make_packed_kv(num_rows: int) -> torch.Tensor:
    rows = torch.zeros((num_rows, P.PACKED_ROW_BYTES), dtype=torch.uint8, device=D)
    codes = finite_e4m3((num_rows, 512))
    all_fin = torch.tensor(
        [c for c in range(256) if (c & 127) != 127], dtype=torch.uint8, device=D
    )
    codes.view(-1)[: all_fin.numel()] = all_fin
    rows[:, :512] = codes
    scales = torch.exp2(torch.randint(-23, 20, (num_rows, 4), generator=g, device=D).float())
    rows[:, 512:528] = scales.contiguous().view(torch.uint8).view(num_rows, 16)
    rope = torch.randn((num_rows, 64), generator=g, device=D).to(torch.bfloat16)
    rows[:, 528:656] = rope.view(torch.uint8).view(num_rows, 128)
    return rows


# ---------------------------------------------------------------------------
# (a) _unpack_span_kv_kernel & _unpack_indexed_kv_kernel bit-identity + timing
# ---------------------------------------------------------------------------
print("\n=== (a) _unpack_span_kv / _unpack_indexed_kv ===", flush=True)
block_size = 64
for num_k in (512, 1024, 2048, 8192):
    num_blocks = (num_k + block_size - 1) // block_size + 2
    rows = make_packed_kv(num_blocks * block_size)
    bt = torch.randperm(num_blocks, generator=g, device=D, dtype=torch.int64).to(torch.int32)
    lpos = torch.randint(0, num_k, (num_k,), generator=g, device=D, dtype=torch.int64).to(torch.int32)
    for dt in (torch.bfloat16, torch.float16):
        r0 = P._unpack_span_kv(rows, bt, 0, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=dt, prefill_u16=False)
        r1 = P._unpack_span_kv(rows, bt, 0, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=dt, prefill_u16=True)
        d = int((r0.view(torch.int16) != r1.view(torch.int16)).sum())
        rep(f"unpack_span NUM_K={num_k} {dt}", r0.numel(), d)

        i0 = P._unpack_indexed_kv(rows, bt, lpos, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=dt, prefill_u16=False)
        i1 = P._unpack_indexed_kv(rows, bt, lpos, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=dt, prefill_u16=True)
        di = int((i0.view(torch.int16) != i1.view(torch.int16)).sum())
        rep(f"unpack_idx  NUM_K={num_k} {dt}", i0.numel(), di)

    iters = 100 if num_k <= 2048 else 40
    t_s0 = bench_us(lambda: P._unpack_span_kv(rows, bt, 0, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=torch.bfloat16, prefill_u16=False), iters=iters)
    t_s1 = bench_us(lambda: P._unpack_span_kv(rows, bt, 0, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=torch.bfloat16, prefill_u16=True), iters=iters)
    t_i0 = bench_us(lambda: P._unpack_indexed_kv(rows, bt, lpos, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=torch.bfloat16, prefill_u16=False), iters=iters)
    t_i1 = bench_us(lambda: P._unpack_indexed_kv(rows, bt, lpos, num_k, block_size=block_size, block_stride_rows=block_size, packed=True, dtype=torch.bfloat16, prefill_u16=True), iters=iters)
    print(f"     NUM_K={num_k:4d} span: stock {t_s0:6.1f} us, u16 {t_s1:6.1f} us ({t_s0/t_s1:.2f}x) | idx: stock {t_i0:6.1f} us, u16 {t_i1:6.1f} us ({t_i0/t_i1:.2f}x)", flush=True)


# ---------------------------------------------------------------------------
# (b) _paged_mqa_tiled_kernel accuracy vs FP64 + timing at 10K/130K/262K
# ---------------------------------------------------------------------------
print("\n=== (b) _paged_mqa_tiled_kernel ===", flush=True)


@triton.jit
def _both_a2_decode(x_ptr, s_ptr, u_ptr):
    i = tl.arange(0, 256)
    r = tl.load(x_ptr + i)
    tl.store(s_ptr + i, A2._decode_e4m3_a2_stock(r))
    tl.store(u_ptr + i, K._decode_e4m3_short(r))


xc = torch.arange(256, dtype=torch.uint8, device=D)
ds, du = torch.empty(256, device=D), torch.empty(256, device=D)
_both_a2_decode[(1,)](xc, ds, du, num_warps=4)
fin = (xc & 127) != 127
rep("_decode_e4m3_a2_stock vs _decode_e4m3_short (254 finite)", int(fin.sum()), int((ds[fin].view(torch.int32) != du[fin].view(torch.int32)).sum()))

lut = e4m3_lut_f64()
# Accuracy check on T=64, W=512, H=16 vs FP64 reference.
t_acc, h_idx, page_sz, w_acc = 64, 16, 64, 512
cols_acc = w_acc // page_sz
q_a = finite_e4m3((t_acc, h_idx, 128))
c_a = torch.zeros((cols_acc, page_sz * 132), dtype=torch.uint8, device=D)
c_a[:, : page_sz * 128] = finite_e4m3((cols_acc, page_sz * 128))
sc_a = torch.exp2(torch.randint(-8, 4, (cols_acc, page_sz), generator=g, device=D).float())
c_a[:, page_sz * 128 :] = sc_a.contiguous().view(torch.uint8).view(cols_acc, page_sz * 4)
wt_a = (torch.randn((t_acc, h_idx), generator=g, device=D) * 0.25).float()
ow_a = torch.zeros((t_acc,), dtype=torch.int64, device=D)
up_a = torch.full((t_acc,), w_acc, dtype=torch.int32, device=D)
tb_a = torch.arange(cols_acc, dtype=torch.int32, device=D).view(1, cols_acc)
c_a_3d = c_a.view(cols_acc, page_sz, 132)

saved_dec = A2._decode_e4m3_a2


def _clear_tiled_cache() -> None:
    for attr in ("cache", "device_caches"):
        obj = getattr(A2._paged_mqa_tiled_kernel, attr, None)
        if isinstance(obj, dict):
            obj.clear()


A2._decode_e4m3_a2 = A2._decode_e4m3_a2_stock
_clear_tiled_cache()
o_stock = A2.paged_mqa_logits_tiled(q_a, c_a_3d, wt_a, ow_a, up_a, tb_a, w_acc, prefill_u16=False)
A2._decode_e4m3_a2 = K._decode_e4m3_short
_clear_tiled_cache()
o_short = A2.paged_mqa_logits_tiled(q_a, c_a_3d, wt_a, ow_a, up_a, tb_a, w_acc, prefill_u16=False)
o_u16 = A2.paged_mqa_logits_tiled(q_a, c_a_3d, wt_a, ow_a, up_a, tb_a, w_acc, prefill_u16=True)
A2._decode_e4m3_a2 = saved_dec
_clear_tiled_cache()

rep("tiled_scorer stock vs short (bitwise)", o_stock.numel(), int((o_stock.view(torch.int32) != o_short.view(torch.int32)).sum()))
# FP64 reference.
k_all = lut[c_a[:, : page_sz * 128].reshape(w_acc, 128).long()]  # [W, 128]
sc_all = sc_a.view(w_acc).double()
q_all = lut[q_a.long()]  # [T, H, 128]
ref64 = torch.einsum("thd,wd->thw", q_all, k_all).clamp_min(0.0)
ref64 = torch.einsum("thw,th->tw", ref64, wt_a.double()) * sc_all[None, :]
denom = ref64.abs().clamp_min(1.0)
for label, ten in (("stock", o_stock), ("short", o_short), ("u16  ", o_u16)):
    diff = (ten.double() - ref64).abs()
    print(f"     FP64 err {label}: max_abs={diff.max().item():.3e} max_rel={(diff/denom).max().item():.3e} mean_rel={(diff/denom).mean().item():.3e}", flush=True)

for label, w in (("10K ", 2560), ("130K", 32768), ("262K", 65536)):
    cols = w // page_sz
    c_b = torch.zeros((cols, page_sz * 132), dtype=torch.uint8, device=D)
    c_b[:, : page_sz * 128] = finite_e4m3((cols, page_sz * 128))
    sc_b = torch.exp2(torch.randint(-8, 4, (cols, page_sz), generator=g, device=D).float())
    c_b[:, page_sz * 128 :] = sc_b.contiguous().view(torch.uint8).view(cols, page_sz * 4)
    c_b_3d = c_b.view(cols, page_sz, 132)
    tb_b = torch.arange(cols, dtype=torch.int32, device=D).view(1, cols)
    for t_sz in (1024, 2048):
        q_b = finite_e4m3((t_sz, h_idx, 128))
        wt_b = (torch.randn((t_sz, h_idx), generator=g, device=D) * 0.25).float()
        ow_b = torch.zeros((t_sz,), dtype=torch.int64, device=D)
        up_b = torch.full((t_sz,), w, dtype=torch.int32, device=D)
        out_buf = torch.empty((t_sz, w), dtype=torch.float32, device=D)
        iters = 20 if w <= 32768 else 10
        A2._decode_e4m3_a2 = A2._decode_e4m3_a2_stock
        _clear_tiled_cache()
        t0 = bench_us(lambda: A2.paged_mqa_logits_tiled(q_b, c_b_3d, wt_b, ow_b, up_b, tb_b, w, out=out_buf, prefill_u16=False), warmup=5, iters=iters)
        A2._decode_e4m3_a2 = K._decode_e4m3_short
        _clear_tiled_cache()
        t1 = bench_us(lambda: A2.paged_mqa_logits_tiled(q_b, c_b_3d, wt_b, ow_b, up_b, tb_b, w, out=out_buf, prefill_u16=False), warmup=5, iters=iters)
        t2 = bench_us(lambda: A2.paged_mqa_logits_tiled(q_b, c_b_3d, wt_b, ow_b, up_b, tb_b, w, out=out_buf, prefill_u16=True), warmup=5, iters=iters)
        A2._decode_e4m3_a2 = saved_dec
        _clear_tiled_cache()
        print(f"     {label} W={w:5d} T={t_sz:4d}: stock {t0:7.1f} us | short {t1:7.1f} us ({t0/t1:.2f}x) | u16 {t2:7.1f} us ({t0/t2:.2f}x)", flush=True)
        del q_b, wt_b, ow_b, up_b, out_buf
    del c_b, sc_b, c_b_3d, tb_b
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# (c) PREFILL_ATTN (SWA, DSA dense, DSA union) + RADIX_SELECT timing
# ---------------------------------------------------------------------------
print("\n=== (c) PREFILL_ATTN + RADIX_SELECT timing ===", flush=True)
h_attn = 16
for label, seq_len, w in (("10K ", 10240, 2560), ("130K", 131072, 32768), ("262K", 262144, 65536)):
    local_len = seq_len // 2  # DCP=2
    n_blk = (local_len + block_size - 1) // block_size
    kv_rows = make_packed_kv(n_blk * block_size)
    bt_1d = torch.arange(n_blk, dtype=torch.int32, device=D)
    sinks = torch.zeros((h_attn,), dtype=torch.float32, device=D)
    scale = 576**-0.5
    for m_tok in (1024, 2048):
        q_m = torch.randn((m_tok, h_attn, 576), generator=g, device=D).to(torch.bfloat16)
        # SWA GEMM (window=512).
        t_swa = bench_us(
            lambda: P.swa_prefill_gemm(q_m, kv_rows, bt_1d, prefix=max(0, local_len - m_tok), window=512, scale=scale, block_size=block_size, block_stride_rows=block_size, sinks=sinks),
            warmup=3, iters=10,
        )
        # DSA dense prefix (prefix=0, m=m_tok).
        t_dense = bench_us(
            lambda: P.dsa_dense_prefix_gemm(q_m, kv_rows, bt_1d, prefix=0, scale=scale, block_size=block_size, block_stride_rows=block_size, dcp_size=2, dcp_rank=0, interleave=4, sinks=sinks),
            warmup=3, iters=10,
        )
        # DSA union (realistic sparse topk_tokens=2052 indices).
        topk_m = torch.randint(0, seq_len, (m_tok, 2052), generator=g, device=D, dtype=torch.int64).to(torch.int32)
        t_union = bench_us(
            lambda: P.dsa_prefill_union(q_m, kv_rows, bt_1d, topk_m, seq_len=seq_len, scale=scale, block_size=block_size, block_stride_rows=block_size, dcp_size=2, dcp_rank=0, interleave=4, sinks=sinks),
            warmup=2, iters=5,
        )
        # Radix local_candidates + merge (DCP=2, budget=512).
        logits_r = torch.randn((m_tok, w // 2), generator=g, device=D)
        upper_r = torch.full((m_tok,), w // 2, dtype=torch.int32, device=D)
        t_rad = bench_us(
            lambda: A2.local_candidates_radix(logits_r, upper_r, True, 1, 2, 0, 512),
            warmup=3, iters=10,
        )
        pk = A2.local_candidates_radix(logits_r, upper_r, True, 1, 2, 0, 512)
        gath = torch.stack([pk, pk], dim=0)
        t_mrg = bench_us(lambda: A2.merge_candidates_radix(gath, 512), warmup=3, iters=10)
        print(f"     {label} M={m_tok:4d}: swa {t_swa:7.1f} us | dsa_dense {t_dense:7.1f} us | dsa_union {t_union:7.1f} us | radix_local {t_rad:7.1f} us | radix_merge {t_mrg:6.1f} us", flush=True)
        del q_m, topk_m, logits_r, upper_r, pk, gath
    del kv_rows, bt_1d, sinks
    torch.cuda.empty_cache()

print("RESULT", "PASS" if not bad else f"FAIL ({bad} checks)", flush=True)
