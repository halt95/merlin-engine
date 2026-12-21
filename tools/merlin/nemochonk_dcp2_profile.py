# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DCP2 one-pair cost split (profile first, then decide).

Run on ONE pair of GPUs (a whole-machine gap or a free pair; not during timed benchmark rows):

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node 2 tools/merlin/nemochonk_dcp2_profile.py \
        [--backends dcp1,a2a,a2a2,ipc]   (fused re-selection arms: a2af, a2a2f, ipcf) [--cases c1,c8] [--out /path/prof.json] [--trace-dir /path/traces]

What it measures, per decode shape (``c1``: one 4,100-token request x 4 MTP rows; ``c8``: eight requests x 4 rows)
and per arm, on ONE sparse-MQA call through the production paths of ``nemochonk_dcp2_pair_check.py`` (the sm_86
indexer op's ``_decode`` with the DCP merge, then ``SparseMQAImpl._forward_dcp``); ``dcp1`` is the same call at
DCP=1 (the indexer op on the full cache, then the decode attention kernel):

* ``graph_us``: the call captured in a CUDA graph (as the runner does) and replayed 200 times, CUDA-event timed,
  after a barrier: the per-call cost the decode step pays. A step pays it 11 times at c1 with MTP K=3 (8 target
  layers + 3 draft passes), so ``11 * (arm - dcp1)`` is the step's DCP2 delta.
* ``ranges``: an eager pass under ``torch.profiler`` with every component wrapped in a ``record_function`` range:
  ``local_logits`` (paged logits), ``local_topk`` (``merlin_persistent_topk``), ``merge_pack`` / ``merge_gather`` / ``merge_select``
  (the three parts of the exact top-k merge), ``qfuse_store``, ``query_gather``, ``filter_convert``,
  ``attn_kernel``, ``combine``. For each: device (GPU) microseconds and kernel count, summed over the range's
  kernels. NCCL kernels and the IPC exchange kernel are also totalled on their own (``nccl_us``, ``ipc_us``).
  Eager timings carry launch gaps the graph does not; the device sums do not.

Output: one ``DCP2PROF <case> <arm> ...`` line per cell and ``DCP2PROF END``; ``--out`` writes the JSON;
``--trace-dir`` also writes one Chrome trace per cell and rank. Read with DCP2-IPC-DESIGN.md §1 (the split the
estimate predicts and which line confirms or refutes it).
"""

import argparse
import json
import os
import sys
from contextlib import contextmanager

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nemochonk_dcp2_pair_check as PC  # noqa: E402

from vllm.merlin.nemochonk import dcp_ipc_sm86 as IPC  # noqa: E402
from vllm.merlin.nemochonk import dcp_topk_sm86 as D  # noqa: E402

CASES = {"c1": (4100,), "c8": (4100, 4103, 4099, 4111, 4097, 4100, 4105, 4101)}
STEP_CALLS = 11  # 8 target + 3 draft sparse-MQA calls per c1 MTP K=3 step


@contextmanager
def ranges(impl):
    """Wrap the call's components in record_function ranges (restored after)."""
    from torch.profiler import record_function

    from vllm.models.mistral.mistral_large5.nvidia import sparse_mqa
    from vllm.merlin.nemochonk import dcp_qfuse_sm86 as QF
    from vllm.merlin.nemochonk import indexer_op_sm86 as OP

    saved = []

    def wrap(obj, name, label):
        fn = getattr(obj, name)

        def wrapped(*a, **k):
            with record_function(label):
                return fn(*a, **k)

        saved.append((obj, name, fn))
        setattr(obj, name, wrapped)

    wrap(D, "pack_keys", "merge_pack")
    wrap(D, "select_keys", "merge_select")
    wrap(D, "_union", "merge_select")
    wrap(D, "select_gathered", "merge_select")  # the fused arms' one-kernel re-selection
    wrap(OP, "fp8_paged_mqa_logits_sm86", "local_logits")
    wrap(OP, "indexer_topk", "local_topk")
    wrap(QF.QueryExchange, "store", "qfuse_store")
    wrap(sparse_mqa, "triton_filter_and_convert_dcp_index", "filter_convert")
    wrap(impl, "kernel", "attn_kernel")
    m = impl.dcp_manager
    if m is not None:
        wrap(m, "combine", "combine")
        wrap(m, "query_gather", "query_gather")
    try:
        yield
    finally:
        for obj, name, fn in reversed(saved):
            setattr(obj, name, fn)


def gather_ranged(gather):
    from torch.profiler import record_function

    def g(x):
        with record_function("merge_gather"):
            return gather(x)

    return g


def device_us(evt):
    for attr in ("device_time_total", "cuda_time_total"):
        v = getattr(evt, attr, None)
        if v is not None:
            return float(v)
    return 0.0


RANGES = ("local_logits", "local_topk", "merge_pack", "merge_gather", "merge_select", "qfuse_store", "query_gather",
          "filter_convert", "attn_kernel", "combine")


def _kernel_count(evt):
    return len(getattr(evt, "kernels", [])) + sum(_kernel_count(c) for c in getattr(evt, "cpu_children", []))


def kernels_under(prof):
    """(range name -> [device us, kernel count]), plus NCCL / IPC kernel totals, from the profiler's events.
    A kernel sits in the ``kernels`` list of the op that launched it only, so the totals count each once."""
    out = {}
    nccl = ipc = 0.0
    for evt in prof.events():
        for k in getattr(evt, "kernels", []):
            if "nccl" in k.name.lower():
                nccl += k.duration
            elif "_nck_ipc_exchange_kernel" in k.name:
                ipc += k.duration
        if evt.name in RANGES:
            cell = out.setdefault(evt.name, [0.0, 0])
            cell[0] += device_us(evt)
            cell[1] += _kernel_count(evt)
    return out, nccl, ipc


def run_cell(cfg, case, arm, rank, world, dev, op, logits, trace_dir):
    lens = CASES[case]
    backend = "a2a" if arm == "dcp1" else arm
    impl = PC.make_impl(cfg, backend, PC.Step.HEADS_ATTN, dev)
    sc = PC.Scenario(lens, rank, world, dev, seed=6886)
    step = PC.Step(sc, impl, op, logits, rank, world, dev, seed=1, max_seq_len=PC.Step.MAX_MODEL_LEN)
    call = step.dcp1 if arm == "dcp1" else step.dcp2
    # warm-up (compiles, buffers), then capture as the runner does
    call()
    torch.cuda.synchronize()
    from vllm.distributed.parallel_state import graph_capture

    graph = torch.cuda.CUDAGraph()
    with graph_capture(dev) as ctx, torch.cuda.graph(graph, stream=ctx.stream):
        call()
    torch.cuda.synchronize()
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(200):
        graph.replay()
    t1.record()
    torch.cuda.synchronize()
    graph_us = t0.elapsed_time(t1) * 1000 / 200
    del graph

    real = D.dcp_all_gather
    D.dcp_all_gather = lambda ipc=None: gather_ranged(real(ipc=ipc))
    try:
        from torch.profiler import ProfilerActivity, profile

        with ranges(impl), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                call()
            torch.cuda.synchronize()
    finally:
        D.dcp_all_gather = real
    rng, nccl, ipc = kernels_under(prof)
    rng = {k: [round(v[0] / 10, 1), v[1] // 10] for k, v in rng.items()}
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
        prof.export_chrome_trace(os.path.join(trace_dir, f"{case}-{arm}-r{rank}.json"))
    return {
        "case": case, "arm": arm, "rows": step.rows, "graph_us": round(graph_us, 1),
        "ranges": rng, "nccl_us": round(nccl / 10, 1), "ipc_us": round(ipc / 10, 1),
        "combine": IPC.combine_mode(impl.dcp_manager) if arm != "dcp1" else None,
    }  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backends", default="dcp1,a2a,a2a2,ipc")
    ap.add_argument("--cases", default="c1,c8")
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace-dir", default=None)
    args = ap.parse_args()
    arms = [b for b in args.backends.split(",") if b]
    PC.require_cuda_topk()
    cfg, ctx = PC.init_pair("a2a")
    from vllm.merlin.nemochonk import indexer_op_sm86 as op
    from vllm.v1.worker.workspace import current_workspace_manager

    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2, "run on one pair: torchrun --nproc-per-node 2"
    dev = torch.device("cuda", torch.cuda.current_device())
    current_workspace_manager().get_simultaneous(((op.TOPK_WORKSPACE_BYTES,), torch.uint8))
    logits = PC.PoisonedLogits(op, 40 * PC.Step.MAX_MODEL_LEN, dev)
    cells = []
    for case in [c for c in args.cases.split(",") if c]:
        base = None
        for arm in arms:
            cell = run_cell(cfg, case, arm, rank, world, dev, op, logits, args.trace_dir)
            if arm == "dcp1":
                base = cell["graph_us"]
            if base is not None and arm != "dcp1":
                cell["step_delta_ms"] = round(STEP_CALLS * (cell["graph_us"] - base) / 1000, 3)
            cells.append(cell)
            if rank == 0:
                print(f"DCP2PROF {case} {arm} {json.dumps(cell, sort_keys=True)}", flush=True)
    if rank == 0:
        print("DCP2PROF END", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump({"cells": cells}, f, indent=1)
    from vllm.distributed import cleanup_dist_env_and_memory

    cleanup_dist_env_and_memory()
    ctx.__exit__(None, None, None)


if __name__ == "__main__":
    main()
