#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Sweep Marlin W4A16 MoE (block_size_m, thread_k, thread_n, blocks_per_sm) for Hy4-Flash EP4.

Target geometry:
  global_num_experts = 512, E = 128 local experts, topk = 16, K = 1536, N = 1536,
  w13_shards = 2 (SiluAndMul), symmetric 4-bit (uint4b8, group_size = 128), BF16 inputs.

Sweeps all compiled tuples from ``vllm.merlin.marlin_moe_cfg`` under CUDA graphs
(decode M = 4..32) and CUDA events (prefill M = 512..4096), for both uniform and
Zipf-skewed expert routing, checks bitwise / numerical parity against native Marlin,
and emits candidate ``MERLIN_MARLIN_MOE_CFG`` rules.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch

import vllm._custom_ops as ops
from vllm.merlin import marlin_moe_cfg
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.marlin_moe import _fused_marlin_moe
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    get_marlin_workspace,
    marlin_moe_permute_scales,
)
from vllm.scalar_type import scalar_types


GLOBAL_E = 512
LOCAL_E = 128
TOPK = 16
K = 1536
N = 1536
GROUP_SIZE = 128
QUANT_TYPE = scalar_types.uint4b8


def baseline_bm(m_tokens: int) -> int:
    m_est = math.ceil(m_tokens * LOCAL_E / GLOBAL_E)
    for bm in (8, 16, 32, 48, 64):
        if m_est * TOPK / LOCAL_E / bm < 0.9:
            return bm
    return 64


def m_est_for(m_tokens: int) -> int:
    return math.ceil(m_tokens * LOCAL_E / GLOBAL_E)


def make_routing(
    m_tokens: int,
    dist: str,
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=device)
    g.manual_seed(seed + m_tokens)
    if dist == "uniform":
        probs = torch.ones((m_tokens, GLOBAL_E), device=device, dtype=torch.float32)
        probs = probs + 0.05 * torch.rand((m_tokens, GLOBAL_E), generator=g, device=device)
    elif dist == "zipf":
        ranks = torch.arange(1, GLOBAL_E + 1, device=device, dtype=torch.float32)
        weights = ranks.pow(-0.85)
        perm = torch.randperm(GLOBAL_E, generator=g, device=device)
        probs = weights[perm].unsqueeze(0).expand(m_tokens, -1).contiguous()
        probs = probs * (0.7 + 0.6 * torch.rand((m_tokens, GLOBAL_E), generator=g, device=device))
    else:
        raise ValueError(f"unknown dist={dist!r}")

    topk_w, topk_ids = torch.topk(probs, TOPK, dim=-1)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)).to(torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    x = (torch.randn((m_tokens, K), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    return x, topk_w, topk_ids


def build_ep4_weights(device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(1234)
    pack_factor = 8  # 32 // 4 bits
    # Signed random int32 carries arbitrary 4-bit nibbles for uint4b8
    w13_q = torch.randint(
        -(1 << 31), (1 << 31) - 1, (LOCAL_E, K // pack_factor, 2 * N), dtype=torch.int32, device=device
    )
    w2_q = torch.randint(
        -(1 << 31), (1 << 31) - 1, (LOCAL_E, N // pack_factor, K), dtype=torch.int32, device=device
    )
    w1 = ops.gptq_marlin_moe_repack(w13_q, K, 2 * N, 4, is_a_8bit=False).contiguous()
    w2 = ops.gptq_marlin_moe_repack(w2_q, N, K, 4, is_a_8bit=False).contiguous()

    # Keep scales modest so SiluAndMul does not overflow BF16
    s13 = (torch.rand((LOCAL_E, K // GROUP_SIZE, 2 * N), device=device, dtype=torch.bfloat16) * 0.015 + 0.005)
    s2 = (torch.rand((LOCAL_E, N // GROUP_SIZE, K), device=device, dtype=torch.bfloat16) * 0.015 + 0.005)
    w1_scale = marlin_moe_permute_scales(s13, size_k=K, size_n=2 * N, group_size=GROUP_SIZE, is_a_8bit=False)
    w2_scale = marlin_moe_permute_scales(s2, size_k=N, size_n=K, group_size=GROUP_SIZE, is_a_8bit=False)

    expert_map = torch.full((GLOBAL_E,), -1, dtype=torch.int32, device=device)
    # Strided 128-of-512 experts active locally (exercises expert_map lookup + Zipf overlap)
    local_indices = torch.arange(0, GLOBAL_E, 4, dtype=torch.int32, device=device)
    expert_map[local_indices] = torch.arange(LOCAL_E, dtype=torch.int32, device=device)
    return {
        "w1": w1,
        "w2": w2,
        "w1_scale": w1_scale,
        "w2_scale": w2_scale,
        "expert_map": expert_map,
    }


def make_run_fn(
    weights: dict[str, torch.Tensor],
    x: torch.Tensor,
    topk_w: torch.Tensor,
    topk_ids: torch.Tensor,
    workspace: torch.Tensor,
    ic13: torch.Tensor,
    ic2: torch.Tensor,
    out: torch.Tensor,
    bm: int,
    g1: marlin_moe_cfg.GemmCfg | None,
    g2: marlin_moe_cfg.GemmCfg | None,
):
    expert_map = weights["expert_map"]
    w1 = weights["w1"]
    w2 = weights["w2"]
    w1_scale = weights["w1_scale"]
    w2_scale = weights["w2_scale"]

    def fn() -> torch.Tensor:
        sorted_ids, exp_ids, num_post = moe_align_block_size(
            topk_ids, bm, GLOBAL_E, expert_map, ignore_invalid_experts=True
        )
        moe_out = _fused_marlin_moe(
            hidden_states=x,
            w1=w1,
            w2=w2,
            bias1=None,
            bias2=None,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            topk_weights=topk_w,
            num_topk=TOPK,
            quant_type=QUANT_TYPE,
            apply_router_weight_on_input=False,
            expert_map=expert_map,
            block_size_m=bm,
            sorted_token_ids=sorted_ids,
            expert_ids=exp_ids,
            num_tokens_post_padded=num_post,
            activation=MoEActivation.SILU,
            topk_ids=topk_ids,
            workspace=workspace,
            intermediate_cache13=ic13,
            intermediate_cache2=ic2,
            output=None,
            gemm1_cfg=g1,
            gemm2_cfg=g2,
            mul_topk_weights_in_gemm2=True,
        ).view(-1, TOPK, K)
        ops.moe_sum(moe_out, out, topk_ids, expert_map)
        return out

    return fn


def compile_runner(fn, *, use_graph: bool, warmup: int):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if not use_graph:
        return fn
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g.replay


def time_pair(run_base, run_cand, *, iters: int, repeats: int) -> tuple[float, float]:
    """Interleaved A-B-A-B timing so GPU boost clock settles identically for both."""
    base_samples: list[float] = []
    cand_samples: list[float] = []
    for _ in range(repeats):
        for rfn, arr in ((run_base, base_samples), (run_cand, cand_samples)):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                rfn()
            e.record()
            torch.cuda.synchronize()
            arr.append((s.elapsed_time(e) * 1000.0) / iters)
    return float(statistics.median(base_samples)), float(statistics.median(cand_samples))


def candidate_grid(m_tokens: int) -> list[tuple[int, int, int, int]]:
    if m_tokens <= 64:
        bms = (8, 16, 32)
    else:
        bms = (16, 32, 48, 64)
    grid: list[tuple[int, int, int, int]] = []
    for bm in bms:
        for tk, tn in marlin_moe_cfg.compiled_thread_configs(bm):
            for bps in marlin_moe_cfg.BLOCKS_PER_SM:
                grid.append((bm, tk, tn, bps))
    return grid


def warm_clocks(weights: dict[str, torch.Tensor], workspace: torch.Tensor, ic13: torch.Tensor, ic2: torch.Tensor, device: torch.device) -> None:
    x0, kw0, ki0 = make_routing(1024, "uniform", device)
    out0 = torch.empty((1024, K), device=device, dtype=torch.bfloat16)
    f0 = make_run_fn(weights, x0, kw0, ki0, workspace, ic13[: 1024 * TOPK * 2 * N], ic2[: 1024 * TOPK * N], out0, 48, None, None)
    for _ in range(40):
        f0()
    torch.cuda.synchronize()


def run_sweep(device: torch.device) -> dict[str, Any]:
    weights = build_ep4_weights(device)
    workspace = get_marlin_workspace(device)

    decode_ms = [4, 8, 12, 16, 24, 32]
    prefill_ms = [512, 1024, 2048, 4096]
    all_ms = decode_ms + prefill_ms

    max_m = max(all_ms)
    ic13_pool = torch.empty((max_m * TOPK * (2 * N),), device=device, dtype=torch.bfloat16)
    ic2_pool = torch.empty((max_m * TOPK * N,), device=device, dtype=torch.bfloat16)

    warm_clocks(weights, workspace, ic13_pool, ic2_pool, device)
    results: dict[str, Any] = {"shapes": []}

    for dist in ("uniform", "zipf"):
        for m in all_ms:
            is_decode = m <= 64
            x, topk_w, topk_ids = make_routing(m, dist, device)
            ic13 = ic13_pool[: m * TOPK * max(2 * N, K)]
            ic2 = ic2_pool[: m * TOPK * N]
            out = torch.empty((m, K), device=device, dtype=torch.bfloat16)

            base_bm = baseline_bm(m)
            base_fn = make_run_fn(
                weights, x, topk_w, topk_ids, workspace, ic13, ic2, out, base_bm, None, None
            )
            warmup = 10 if is_decode else 4
            iters = 40 if is_decode else 10
            repeats = 6 if is_decode else 4
            base_ref = base_fn().clone()
            torch.cuda.synchronize()
            base_runner = compile_runner(base_fn, use_graph=is_decode, warmup=warmup)

            rows = []
            for bm, tk, tn, bps in candidate_grid(m):
                cfg = marlin_moe_cfg.GemmCfg(tk, tn, bps)
                fn = make_run_fn(
                    weights, x, topk_w, topk_ids, workspace, ic13, ic2, out, bm, cfg, cfg
                )
                try:
                    test_out = fn().clone()
                    torch.cuda.synchronize()
                    cand_runner = compile_runner(fn, use_graph=is_decode, warmup=warmup)
                except Exception:
                    continue
                if not torch.isfinite(test_out).all():
                    continue
                exact = bool(torch.equal(test_out, base_ref))
                max_diff = float((test_out - base_ref).abs().max().item())
                rel_diff = float(max_diff / max(float(base_ref.abs().max().item()), 1e-6))
                base_us, cand_us = time_pair(base_runner, cand_runner, iters=iters, repeats=repeats)
                rows.append({
                    "bm": bm,
                    "g": f"{tk}x{tn}x{bps}",
                    "base_us": round(base_us, 2),
                    "us": round(cand_us, 2),
                    "speedup_pct": round(100.0 * (base_us - cand_us) / base_us, 2),
                    "bitwise": exact,
                    "max_abs_diff": round(max_diff, 5),
                    "rel_diff": round(rel_diff, 5),
                })

            rows.sort(key=lambda r: -r["speedup_pct"])
            best = rows[0] if rows else None
            if rows:
                best_bm = rows[0]["bm"]
                same_bm = [r for r in rows if r["bm"] == best_bm][:3]
                split_best = None
                for r1 in same_bm:
                    tk1, tn1, b1 = map(int, r1["g"].split("x"))
                    g1 = marlin_moe_cfg.GemmCfg(tk1, tn1, b1)
                    for r2 in same_bm:
                        if r1["g"] == r2["g"]:
                            continue
                        tk2, tn2, b2 = map(int, r2["g"].split("x"))
                        g2 = marlin_moe_cfg.GemmCfg(tk2, tn2, b2)
                        fn = make_run_fn(
                            weights, x, topk_w, topk_ids, workspace, ic13, ic2, out, best_bm, g1, g2
                        )
                        try:
                            test_out = fn().clone()
                            torch.cuda.synchronize()
                            cand_runner = compile_runner(fn, use_graph=is_decode, warmup=warmup)
                            base_us, cand_us = time_pair(
                                base_runner, cand_runner, iters=iters, repeats=repeats
                            )
                            exact = bool(torch.equal(test_out, base_ref))
                            max_diff = float((test_out - base_ref).abs().max().item())
                            rel_diff = float(max_diff / max(float(base_ref.abs().max().item()), 1e-6))
                            sp = round(100.0 * (base_us - cand_us) / base_us, 2)
                            if split_best is None or sp > split_best["speedup_pct"]:
                                split_best = {
                                    "bm": best_bm,
                                    "g1": r1["g"],
                                    "g2": r2["g"],
                                    "base_us": round(base_us, 2),
                                    "us": round(cand_us, 2),
                                    "speedup_pct": sp,
                                    "bitwise": exact,
                                    "max_abs_diff": round(max_diff, 5),
                                    "rel_diff": round(rel_diff, 5),
                                }
                        except Exception:
                            continue
                if split_best is not None and split_best["speedup_pct"] > best["speedup_pct"]:
                    best = split_best

            rec_base_us = best["base_us"] if best else 0.0
            rec = {
                "dist": dist,
                "M_tokens": m,
                "M_est": m_est_for(m),
                "mode": "cg_decode" if is_decode else "eager_prefill",
                "base_bm": base_bm,
                "base_us": rec_base_us,
                "best": best,
                "top3": rows[:3],
            }
            results["shapes"].append(rec)
            b_desc = (
                f"bm={best['bm']} g={best.get('g') or (best['g1'] + '/' + best['g2'])} "
                f"{best['us']:.2f}us vs {rec_base_us:.2f}us ({best['speedup_pct']:+.2f}% bit={best['bitwise']} diff={best['max_abs_diff']})"
                if best
                else "NONE"
            )
            print(
                f"[{dist:7s}] M={m:4d} (m_est={m_est_for(m):4d}, base_bm={base_bm:2d}) -> best: {b_desc}",
                flush=True,
            )

    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark EP4 Marlin W4A16 configs for Hy4-Flash")
    p.add_argument("--output", default="", help="Optional JSON output file")
    args = p.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"GPU: {props.name} sm_{props.major}{props.minor} ({props.multi_processor_count} SMs)", flush=True)
    res = run_sweep(device)
    res["device"] = f"{props.name} sm_{props.major}{props.minor} ({props.multi_processor_count} SMs)"
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2))
        print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
