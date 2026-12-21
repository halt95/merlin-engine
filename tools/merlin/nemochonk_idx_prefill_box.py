#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One-card box check of the tiled NemoChonk indexer prefill.

Exactness, then a microbench, of `fp8_mqa_logits_sm86` on one RTX 3090:

1. Exactness: every tiled mode (`stack`, the serving default, at BLOCK_M
   16/32/default; `tiled` at 16/32/autotune; and the head-sum order A/B
   `stack-adj`, `stack-seq` at 16/32) against the BLOCK_M=1
   kernel (`rows1`): fp32 logits bit for bit and top-k indices (k 2048,
   `indexer_topk`, the serving op) equal. Cases: the three bench shapes
   (general E4M3 codes), a ragged block (three requests, a zero-length row,
   rows shorter than a tile) and a ties case (repeated keys and queries,
   exact-dot codes).
2. Microbench (CUDA events, median of --reps after warm-up) per mode at the
   serving slice shapes: rows = min(4096-token chunk, 512 MB of fp32 logits
   / keys), one request, the chunk's last rows (causal ends):
   8K keys x 4096 rows, 128K x 1024, 1M x 128.

Prints one RESULT line per check and per timing, and a final
`IDXPREFILL END exact=<PASS|FAIL> ...` line. Exit 0 when every `stack` and
`tiled` row is exact (a `stack-adj` / `stack-seq` mismatch is reported, not
fatal: the line lists which head-sum orders are exact on this GPU).

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=<tree> python \\
        tools/merlin/nemochonk_idx_prefill_box.py [--reps 20] [--sizes 8k,128k,1m]
"""

import argparse
import statistics
import sys
import time

import torch

SHAPES = {"8k": (4096, 8192), "128k": (1024, 131072), "1m": (128, 1048576)}
H = 4
TOPK = 2048


def _codes(g, *shape, exact=False):
    if exact:  # +-0.5, 1, 2 and 0: every dot product is exact in fp32
        pick = torch.tensor([0x00, 0x30, 0x38, 0x40, 0xB0, 0xB8, 0xC0], dtype=torch.uint8)
        return pick[torch.randint(0, len(pick), shape, generator=g)]
    mag = torch.randint(0, 0x7F, shape, generator=g, dtype=torch.int32)  # no NaN code
    sign = torch.randint(0, 2, shape, generator=g, dtype=torch.int32) << 7
    return (mag | sign).to(torch.uint8)


def _case(rows, keys, seed, exact=False):
    """One request: `keys` keys, the last `rows` causal query rows."""
    g = torch.Generator().manual_seed(seed)
    k8 = _codes(g, keys, 128, exact=exact)
    ksc = torch.pow(2.0, torch.randint(-8, 3, (keys,), generator=g).float())
    q8 = _codes(g, rows, H, 128, exact=exact)
    wq = torch.randn(rows, H, generator=g)
    ks = torch.zeros(rows, dtype=torch.int32)
    ke = torch.arange(keys - rows + 1, keys + 1, dtype=torch.int32)
    return q8, wq, k8, ksc, ks, ke


def _ragged_case(seed, ties):
    g = torch.Generator().manual_seed(seed)
    n = 5000
    starts, ends = [], []
    for s0, length, rows in ((0, 2100, 45), (2100, 3, 2), (2103, 2897, 70)):
        for j in range(rows):
            starts.append(s0)
            ends.append(s0 + length - (rows - 1 - j) * length // rows)
    starts.append(2103)
    ends.append(2103)  # zero-length row
    m = len(starts)
    k8 = _codes(g, n, 128, exact=ties)
    ksc = torch.pow(2.0, torch.randint(-8, 3, (n,), generator=g).float())
    q8 = _codes(g, m, H, 128, exact=ties)
    wq = torch.randn(m, H, generator=g)
    if ties:
        k8[2200:3200] = k8[2103:2104]
        ksc[2200:3200] = ksc[2103]
        q8[60:70] = q8[59:60]
        wq[60:70] = wq[59:60]
    return q8, wq, k8, ksc, torch.tensor(starts, dtype=torch.int32), torch.tensor(ends, dtype=torch.int32)


def _modes():
    out = [("stack", 0), ("tiled", 16), ("tiled", 32), ("tiled", 0)]
    for mode in ("stack", "stack-adj", "stack-seq"):
        out += [(mode, 16), (mode, 32)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--sizes", default="8k,128k,1m")
    ap.add_argument("--no-bench", action="store_true")
    args = ap.parse_args()

    from vllm.merlin.nemochonk.indexer_op_sm86 import TOPK_WORKSPACE_BYTES, _persistent_topk_op, indexer_topk
    import vllm.merlin.nemochonk.indexer_sm86 as idx

    hsums = {"stack": idx._HSUM_PAIR, "stack-adj": idx._HSUM_ADJ, "stack-seq": idx._HSUM_SEQ}

    def fp8_mqa_logits_sm86(*a, mode, block_m):
        """The public op, or the stacked kernel with another head-sum order
        (stack-adj / stack-seq: order A/B only, not serving modes)."""
        if mode in ("stack-adj", "stack-seq"):
            return idx._mqa_logits(*a, "stack", block_m, hsum=hsums[mode])
        return idx.fp8_mqa_logits_sm86(*a, mode=mode, block_m=block_m)

    dev = torch.device("cuda")
    print(f"IDXPREFILL START gpu={torch.cuda.get_device_name(dev)} torch={torch.__version__}", flush=True)
    import triton

    print(f"IDXPREFILL triton={triton.__version__}", flush=True)
    ws = torch.zeros(TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    probe = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    print(f"IDXPREFILL topk_op={'merlin_persistent_topk' if _persistent_topk_op(probe) else 'torch-ref'}", flush=True)
    sizes = [s.strip().lower() for s in args.sizes.split(",") if s.strip()]

    cases = [("ragged", _ragged_case(5, False)), ("ragged-ties", _ragged_case(6, True))]
    cases += [(f"{s}", _case(*SHAPES[s], seed=7 + i)) for i, s in enumerate(sizes)]
    tiled_ok = True
    stack_ok = {}
    for name, (q8, wq, k8, ksc, ks, ke) in cases:
        q8, wq, k8, ksc, ks, ke = (t.to(dev) for t in (q8, wq, k8, ksc, ks, ke))
        max_len = int((ke - ks).max())
        a = (q8, (k8, ksc), wq, ks, ke, max_len)
        lens = (ke - ks).to(torch.int32)
        ref = fp8_mqa_logits_sm86(*a, mode="rows1", block_m=0)
        ref_idx = torch.empty((ref.shape[0], TOPK), dtype=torch.int32, device=dev)
        indexer_topk(ref, lens, ref_idx, TOPK, max_len, workspace=ws)
        for mode, bm in _modes():
            out = fp8_mqa_logits_sm86(*a, mode=mode, block_m=bm)
            nbad = int((out.view(torch.int32) != ref.view(torch.int32)).sum())
            idx = torch.empty_like(ref_idx)
            indexer_topk(out, lens, idx, TOPK, max_len, workspace=ws)
            ibad = int((idx != ref_idx).any(dim=1).sum())
            ok = nbad == 0 and ibad == 0
            print(
                f"RESULT exact case={name} rows={ref.shape[0]} keys={max_len} mode={mode} block_m={bm} "
                f"logit_bits_differ={nbad} topk_rows_differ={ibad} {'PASS' if ok else 'FAIL'}",
                flush=True,
            )
            if mode in ("tiled", "stack"):
                tiled_ok &= ok
            if mode != "tiled":
                stack_ok[mode] = stack_ok.get(mode, True) and ok
            del out, idx
        del ref, ref_idx
        torch.cuda.empty_cache()

    if not args.no_bench:
        for s in sizes:
            rows, keys = SHAPES[s]
            q8, wq, k8, ksc, ks, ke = (t.to(dev) for t in _case(rows, keys, seed=100))
            a = (q8, (k8, ksc), wq, ks, ke, keys)
            base = None
            for mode, bm in [("rows1", 0)] + _modes():
                fp8_mqa_logits_sm86(*a, mode=mode, block_m=bm)  # compile / autotune
                torch.cuda.synchronize()
                ts = []
                for _ in range(max(1, args.reps)):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    out = fp8_mqa_logits_sm86(*a, mode=mode, block_m=bm)
                    e1.record()
                    torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1))
                    del out
                ms = statistics.median(ts)
                base = ms if base is None else base
                print(
                    f"RESULT bench size={s} rows={rows} keys={keys} mode={mode} block_m={bm} "
                    f"ms={ms:.3f} min_ms={min(ts):.3f} tok_s_per_layer={rows / ms * 1e3:.0f} "
                    f"speedup_vs_rows1={base / ms:.2f}",
                    flush=True,
                )
            del q8, wq, k8, ksc, ks, ke
            torch.cuda.empty_cache()

    exact_stack = ",".join(m for m, ok in stack_ok.items() if ok) or "none"
    print(
        f"IDXPREFILL END exact={'PASS' if tiled_ok else 'FAIL'} stack_exact_orders={exact_stack} "
        f"at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        flush=True,
    )
    return 0 if tiled_ok else 1


if __name__ == "__main__":
    sys.exit(main())
