#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""One-card box check of the NemoChonk prefill row width.

One DCP=2 rank's share of a 128K, 262K, 512K and 1M context. Two arms on the
same scores, at the rows per slice each gets from the 256 MiB logits cap:
``now`` (logits rows as wide as the whole context) and ``local`` (as wide as
this rank's share, MERLIN_NEMOCHONK_IDX_LOCAL_WIDTH=1).

1. Exactness: ``local``'s live logit bits and ids equal ``now``'s, on the
   scorer's own logits and on tied, all-equal, mostly-zero, clustered and
   out-of-FP16-range scores, with ragged lengths.
2. Microbench (CUDA events, median of --reps after warm-up, arms interleaved
   twice): microseconds per query row of the scorer and of the top-k.

Prints RESULT lines and one final ``IDXWIDTH END exact=<PASS|FAIL>`` line; exit
0 on PASS. An error, a signal or --max-seconds ends the run with ``IDXWIDTH END
exact=FAIL reason=...`` (exit 2; 3 on the time limit). Needs only the installed
engine and torch.

    CUDA_VISIBLE_DEVICES=<card> PYTHONPATH=<tree> python \
        tools/merlin/nemochonk_idx_local_width_box.py [--reps 20]
"""

import argparse
import os
import signal
import statistics
import sys
import threading
import time
import traceback

import torch

CAP = 256 * 2**20
WORLD, INTERLEAVE, TOPK, H = 2, 1792, 2048, 4
CONTEXTS = (131072, 262144, 524288, 1048576)
KINDS = ("scorer", "ties", "equal", "zeros", "clustered", "huge")


_END_LOCK = threading.Lock()


def _end(exact: str, reason: str = "") -> None:
    """The final line, once per process (the lock is never released)."""
    if _END_LOCK.acquire(blocking=False):
        print(
            f"IDXWIDTH END exact={exact}{' reason=' + reason if reason else ''} "
            f"at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
            flush=True,
        )


def _abort(reason: str, code: int) -> None:
    _end("FAIL", reason)
    os._exit(code)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--max-seconds", type=float, default=300)
    args = ap.parse_args()
    timer = threading.Timer(args.max_seconds, _abort, ("time-limit", 3))
    timer.daemon = True
    timer.start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda n, _frame: _abort(f"signal-{n}", 2))

    import vllm._custom_ops  # noqa: F401  (loads vllm._C)
    from vllm.merlin.nemochonk import dcp_topk_sm86 as D
    from vllm.merlin.nemochonk import indexer_op_sm86 as op

    dev = torch.device("cuda")
    op._require_persistent_topk(dev, TOPK)
    ws = torch.zeros(op.TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device=dev)
    print(f"IDXWIDTH START gpu={torch.cuda.get_device_name(dev)} torch={torch.__version__}", flush=True)
    exact = True

    def codes(g, *shape):
        mag = torch.randint(0, 0x7F, shape, generator=g, device=dev, dtype=torch.int32)
        return (mag | (torch.randint(0, 2, shape, generator=g, device=dev, dtype=torch.int32) << 7)).to(torch.uint8)

    def timed(fn):
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(max(1, args.reps)):
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        return statistics.median(ts)

    for ctx in CONTEXTS:
        local = D.local_logits_width(ctx, WORLD, INTERLEAVE)
        rows = CAP // 4 // local
        g = torch.Generator(device=dev).manual_seed(ctx)
        k8 = codes(g, local, 128)
        ksc = torch.pow(2.0, torch.randint(-8, 3, (local,), generator=g, device=dev).float())
        q8, wq = codes(g, rows, H, 128), torch.randn(rows, H, generator=g, device=dev)
        ks = torch.zeros(rows, dtype=torch.int32, device=dev)
        ke = torch.arange(local - rows + 1, local + 1, dtype=torch.int32, device=dev)

        def score(n, width):
            return op.fp8_mqa_logits_sm86(q8[:n], (k8, ksc), wq[:n], ks[:n], ke[:n], width)

        def topk(logits, lens, width):
            out = torch.empty((logits.shape[0], TOPK), dtype=torch.int32, device=dev)
            op.indexer_topk(logits, lens, out, TOPK, width, workspace=ws)
            return out

        n_now = CAP // 4 // ctx
        n = n_now  # one row set for the exactness check
        for kind in KINDS:
            wide = score(n, ctx)
            if kind != "scorer":
                x = torch.randn(wide.shape, generator=g, device=dev)
                if kind == "ties":
                    x = (x * 64).round() / 64
                elif kind == "equal":
                    x.zero_()
                elif kind == "zeros":
                    x = torch.where(x > 2.8, x, torch.where(x > 0, 0.0, -0.0))
                elif kind == "clustered":
                    x[:, 9000:12000] += 50
                else:  # every score past FP16: one coarse bin, the exact restart
                    x = x * 1e3 + 1e6
                wide = x
                del x
            lens = ke[:n].clone()
            lens[:8] = torch.tensor([0, 1, 2047, 2048, 2049, 8193, 32769, local // 2], dtype=torch.int32, device=dev)
            ref = topk(wide, lens, ctx)
            narrow = wide[:, :local].contiguous()
            if kind == "scorer":
                same = score(n, local)
                live = torch.arange(local, device=dev)[None] < ke[:n, None]
                bad = int(((same.view(torch.int32) != narrow.view(torch.int32)) & live).sum())
                exact &= bad == 0
                print(f"RESULT exact ctx={ctx} kind=logits differ={bad} {'PASS' if bad == 0 else 'FAIL'}", flush=True)
                del same, live
            del wide
            got = topk(narrow, lens, local)
            bad = int((got != ref).any(dim=1).sum())
            exact &= bad == 0
            print(f"RESULT exact ctx={ctx} kind={kind} rows={n} rows_differ={bad} {'PASS' if bad == 0 else 'FAIL'}", flush=True)
            del narrow, ref, got, lens
        torch.cuda.empty_cache()

        for turn, (arm, width) in enumerate((("now", ctx), ("local", local), ("local", local), ("now", ctx))):
            m = CAP // 4 // width
            t_score = timed(lambda: score(m, width))
            logits = score(m, width)
            t_topk = timed(lambda: topk(logits, ke[:m], width))
            del logits
            print(
                f"RESULT bench ctx={ctx} turn={turn} arm={arm} rows={m} width={width} "
                f"score_us_row={t_score / m * 1e3:.2f} topk_us_row={t_topk / m * 1e3:.2f}",
                flush=True,
            )
        del k8, ksc, q8, wq, ks, ke
        torch.cuda.empty_cache()

    timer.cancel()
    _end("PASS" if exact else "FAIL")
    return 0 if exact else 1


if __name__ == "__main__":
    try:
        code = main()
    except SystemExit as exc:  # argparse
        if exc.code:
            _end("FAIL", "usage")
        raise
    except Exception as exc:
        traceback.print_exc()
        _end("FAIL", f"error-{type(exc).__name__}")
        code = 2
    sys.exit(code)
