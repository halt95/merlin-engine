#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One-card box check of the exact NemoChonk GDP prefill.

Exactness, then a stage-by-stage and end-to-end microbench, of
`gdp_prefill_sm86` vs the current expanded FLA path (`gated_delta_net_prefill`)
on one RTX 3090 (BF16 q/k/v, FP32 g/beta/recurrent state, H=Hg=12 TP2 per rank,
K=128, V=64, NH=3):

1. Exactness (strict 0 differing bits on both BF16 outputs and FP32 final state):
   - ragged multi-sequence batch crossing all 3 64-step chunk phases
     (`[1, 21, 22, 42, 43, 64, 65, 128, 129, 513]`);
   - streaming chunked prefill at 8K (`2 x 4096`), 128K (`32 x 4096`) and 1M
     (`256 x 4096`, checking outputs on sampled chunks and bit-identical final
     FP32 state after all 1,048,576 tokens);
   - both `bv=64` (default, 4 warps) and `bv=32` (2 warps).
2. Microbench (CUDA events, median of `--reps` after warm-up) at serving chunk
   shapes (`1024`, `2048`, `4096`, `8192`, plus a ragged 4-seq `4096` batch),
   reporting end-to-end ms, per-stage breakdown, speedup vs FLA, delta %, and
   transient peak MiB.

Prints one RESULT line per check and per timing, and a final
`GDPPREFILL END exact=<PASS|FAIL> ...` line. Exit 0 when every exactness row
passes.

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=<tree> python \\
        tools/merlin/nemochonk_gdp_prefill_box.py [--reps 20] [--sizes 8k,128k,1m]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import torch

H_TP2 = 12
K_DIM = 128
V_DIM = 64
NH = 3
CHUNK_TOKENS = 4096
STREAM_CHUNKS = {"8k": 2, "128k": 32, "1m": 256}
BENCH_SHAPES = [
    ("c1024", [1024]),
    ("c2048", [2048]),
    ("c4096", [4096]),
    ("c8192", [8192]),
    ("ragged4096", [1023, 22, 2048, 1003]),
]


def _make_batch(
    seq_lens: list[int],
    heads: int,
    seed: int,
    dev: torch.device,
    *,
    with_init: bool = True,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t_tok = sum(seq_lens)
    q_w = heads * K_DIM
    k_w = heads * NH * K_DIM
    v_w = heads * NH * V_DIM
    packed = (torch.randn(t_tok, q_w + k_w + v_w, generator=g) * 0.5).to(
        dtype=torch.bfloat16, device=dev
    )
    qf, kf, vf = packed.split([q_w, k_w, v_w], dim=-1)
    q = qf.view(t_tok, heads, K_DIM)
    k = kf.view(t_tok, heads, NH, K_DIM)
    v = vf.view(t_tok, heads, NH, V_DIM)
    gg = (-torch.rand(t_tok, heads, generator=g) * 0.4).to(
        dtype=torch.float32, device=dev
    )
    beta = (torch.rand(t_tok, heads, NH, generator=g) * 0.8 + 0.05).to(
        dtype=torch.float32, device=dev
    )
    num_seqs = len(seq_lens)
    if with_init:
        init_s = (
            torch.randn(num_seqs, heads, V_DIM, K_DIM, generator=g) * 0.1
        ).to(dtype=torch.float32, device=dev)
    else:
        init_s = torch.zeros(
            num_seqs, heads, V_DIM, K_DIM, dtype=torch.float32, device=dev
        )
    cu = (
        torch.tensor([0] + seq_lens, dtype=torch.int32)
        .cumsum(0)
        .to(dtype=torch.int32, device=dev)
    )
    return q, k, v, gg, beta, init_s, cu


def _diff_counts(
    got_o: torch.Tensor,
    ref_o: torch.Tensor,
    got_s: torch.Tensor,
    ref_s: torch.Tensor,
) -> tuple[int, int]:
    obad = int(
        (
            got_o.contiguous().view(torch.int16)
            != ref_o.contiguous().view(torch.int16)
        )
        .sum()
        .item()
    )
    sbad = int(
        (
            got_s.contiguous().view(torch.int32)
            != ref_s.contiguous().view(torch.int32)
        )
        .sum()
        .item()
    )
    return obad, sbad


def _time_fn(fn, reps: int) -> tuple[float, float, float]:
    fn()  # warm-up / compile
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated()
    ts: list[float] = []
    for _ in range(max(1, reps)):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
        del out
    peak_mib = (torch.cuda.max_memory_allocated() - base_alloc) / (1024.0 * 1024.0)
    return statistics.median(ts), min(ts), peak_mib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--heads", type=int, default=H_TP2)
    ap.add_argument("--sizes", default="8k,128k,1m")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    from vllm.merlin.nemochonk.gdp_prefill_sm86 import gdp_prefill_sm86
    from vllm.models.mistral.mistral_large5.nvidia.gdp import (
        gated_delta_net_prefill,
    )

    dev = torch.device("cuda")
    import triton

    print(
        f"GDPPREFILL START gpu={torch.cuda.get_device_name(dev)} "
        f"torch={torch.__version__} triton={triton.__version__} "
        f"heads={args.heads} K={K_DIM} V={V_DIM} NH={NH}",
        flush=True,
    )

    all_ok = True

    # 1a. Ragged multi-sequence phase-boundary exactness
    ragged = [1, 21, 22, 42, 43, 64, 65, 128, 129, 513]
    batch = _make_batch(ragged, args.heads, seed=11, dev=dev, with_init=True)
    ref_o, ref_s = gated_delta_net_prefill(*batch)
    for o_bv in (64, 32):
        got_o, got_s = gdp_prefill_sm86(*batch, o_bv=o_bv)
        obad, sbad = _diff_counts(got_o, ref_o, got_s, ref_s)
        ok = obad == 0 and sbad == 0
        all_ok &= ok
        print(
            f"RESULT exact case=ragged tokens={sum(ragged)} bv={o_bv} "
            f"out_bits_differ={obad} state_bits_differ={sbad} "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        del got_o, got_s
    del ref_o, ref_s, batch
    torch.cuda.empty_cache()

    # 1b. Streaming chunked exactness at 8K / 128K / 1M (4096-token chunks)
    sizes = [s.strip().lower() for s in args.sizes.split(",") if s.strip()]
    for name in sizes:
        n_chunks = STREAM_CHUNKS[name]
        # Reuse a small pool of distinct 4096-token chunks so 1M does not hold
        # 256 copies in host RAM while still varying inputs every step.
        pool = [
            _make_batch([CHUNK_TOKENS], args.heads, seed=100 + i, dev=dev, with_init=False)
            for i in range(min(n_chunks, 4))
        ]
        s_ref = torch.zeros(1, args.heads, V_DIM, K_DIM, dtype=torch.float32, device=dev)
        s_new = s_ref.clone()
        tot_obad = 0
        check_steps = {0, 1, n_chunks // 2, n_chunks - 1}
        for step in range(n_chunks):
            q, k, v, gg, beta, _, cu = pool[step % len(pool)]
            o_ref, s_ref = gated_delta_net_prefill(q, k, v, gg, beta, s_ref, cu)
            o_new, s_new = gdp_prefill_sm86(q, k, v, gg, beta, s_new, cu)
            if step in check_steps:
                obad, _ = _diff_counts(o_new, o_ref, s_new, s_ref)
                tot_obad += obad
            del o_ref, o_new
        sbad = int(
            (s_new.contiguous().view(torch.int32) != s_ref.contiguous().view(torch.int32))
            .sum()
            .item()
        )
        ok = tot_obad == 0 and sbad == 0
        all_ok &= ok
        print(
            f"RESULT exact case={name} tokens={n_chunks * CHUNK_TOKENS} "
            f"chunks={n_chunks} bv=64 out_bits_differ={tot_obad} "
            f"state_bits_differ={sbad} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        del pool, s_ref, s_new
        torch.cuda.empty_cache()

    # 2. End-to-end microbench on serving chunk shapes
    if not args.no_bench:
        for name, seq_lens in BENCH_SHAPES:
            batch = _make_batch(seq_lens, args.heads, seed=500, dev=dev, with_init=True)
            t_tok = sum(seq_lens)
            fla_ms, fla_min, fla_mib = _time_fn(
                lambda: gated_delta_net_prefill(*batch), args.reps
            )
            print(
                f"RESULT bench shape={name} tokens={t_tok} mode=fla_expanded "
                f"ms={fla_ms:.3f} min_ms={fla_min:.3f} "
                f"tok_s_per_layer={t_tok / fla_ms * 1e3:.0f} "
                f"peak_mib={fla_mib:.1f} speedup_vs_fla=1.00 delta_pct=0.0",
                flush=True,
            )
            for label, o_bv in (("sm86_bv64", 64), ("sm86_bv32", 32)):
                ms, min_ms, mib = _time_fn(
                    lambda bv=o_bv: gdp_prefill_sm86(*batch, o_bv=bv), args.reps
                )
                delta_pct = (ms - fla_ms) / fla_ms * 100.0
                print(
                    f"RESULT bench shape={name} tokens={t_tok} mode={label} "
                    f"ms={ms:.3f} min_ms={min_ms:.3f} "
                    f"tok_s_per_layer={t_tok / ms * 1e3:.0f} "
                    f"peak_mib={mib:.1f} speedup_vs_fla={fla_ms / ms:.2f} "
                    f"delta_pct={delta_pct:+.1f}",
                    flush=True,
                )
            del batch
            torch.cuda.empty_cache()

    print(
        f"GDPPREFILL END exact={'PASS' if all_ok else 'FAIL'} "
        f"at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
