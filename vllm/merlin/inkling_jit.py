# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling SM86 routing warmup using the production dispatch functions."""

from functools import partial

from vllm.merlin.prefill_jit import PrefillKernel


def routing_cases(limit):
    if limit < 1:
        raise ValueError("token limit must be positive")
    # Each k_group_partials/select_experts dispatch interval, including
    # scalar alignment classes on both sides of 16/128/256/4096.
    return tuple(sorted({
        min(n, limit) for n in
        (1, 2, 16, 17, 32, 128, 129, 144, 256, 257, 272, 4095, 4096, 4097, 4112)
    }))


def seq_metadata_cases(max_reqs, max_tokens):
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        triton_scalar_specialization_rep as rep,
    )

    if min(max_reqs, max_tokens) < 1:
        raise ValueError("positive metadata limits required")
    # Graph padding makes actual and padded token classes independent.
    # Keep n_iters coupled to num_reqs, including one request / zero iterations.
    tokens = [n for n in (1, 2, 16, 17) if n <= max_tokens]
    cases = {}
    for reqs in range(1, max_reqs + 1):
        for actual in tokens:
            for padded in tokens:
                if actual <= padded:
                    case = (reqs, actual, padded, (reqs - 1).bit_length())
                    cases.setdefault(tuple(map(rep, case)), case)
    return tuple(cases.values())


def _warm_seq_metadata(case):
    import torch

    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )
    from vllm.models.inkling.nvidia.ops.sconv import _seq_metadata_kernel

    i32 = TritonWarmupTensor(torch.int32)
    # Compile only: no full-size metadata outputs or request state.
    _seq_metadata_kernel.warmup(i32, i32, i32, *case, BLOCK=256, grid=(1,))


def _warm(layer, tokens):
    import torch

    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )
    from vllm.models.inkling2.nvidia.ops import moe
    from vllm.models.inkling2.nvidia.ops.experts_sm86 import _bf16_gemm
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import (
        _swiglu_kernel,
        select_experts,
    )

    gate, experts = layer.gate, layer.experts
    device = gate.weight.device
    hidden = experts.hidden_size
    with torch.inference_mode():
        x = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
        for padding in (None, torch.zeros(tokens, dtype=torch.bool, device=device)):
            select_experts(
                x, gate.weight, gate.bias, gate.topk, gate.route_scale,
                experts.expert_bounds, padding,
            )
        # Compile-only: no full prefill-sized expert intermediate allocations.
        bf16 = TritonWarmupTensor(torch.bfloat16)
        fp32 = TritonWarmupTensor(torch.float32)
        i32 = TritonWarmupTensor(torch.int32)
        inter = experts.shapes[1][1]
        _swiglu_kernel.warmup(
            bf16, fp32, i32, bf16, N=inter,
            BLOCK=256 if inter % 256 == 0 else 128,
            GATE_CAP=experts.gate_cap, UP_CAP=experts.up_cap,
            num_warps=2, grid=(1, 1),
        )
        moe._combine_kernel.warmup(
            bf16, i32, bf16, None, tokens, 1, hidden, gate.topk,
            512 if hidden % 512 == 0 else 256,
            tokens <= moe.LAUNCH_DEPENDENTS_MAX_TOKENS, False, moe.HALO_ROWS,
            num_warps=2, launch_pdl=False, grid=(1, 1),
        )
        if experts.reference:
            for (n, k), topk in zip(experts.shapes, (gate.topk, 1)):
                _bf16_gemm.warmup(
                    bf16, bf16, bf16, i32, i32, i32,
                    ROWS=tokens * gate.topk, N=n, K=k, TOPK=topk,
                    BM=16, BN=64, BK=32, num_warps=4, num_stages=2,
                    grid=(1, 1),
                )
        torch.cuda.synchronize(device)


def register_inkling_warmups(worker):
    from vllm.merlin.inkling2_marlin_experts import Inkling2MarlinExperts
    from vllm.models.inkling2.nvidia.moe import Inkling2MoE

    config = worker.vllm_config
    spec = config.speculative_config
    query_len = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    limit = max(
        config.scheduler_config.max_num_batched_tokens,
        config.scheduler_config.max_num_seqs * query_len,
        config.compilation_config.max_cudagraph_capture_size or 0,
    )
    PrefillKernel(
        _warm_seq_metadata,
        seq_metadata_cases(config.scheduler_config.max_num_seqs, limit),
    ).register_warmup()
    for layer in worker.get_model().modules():
        if isinstance(layer, Inkling2MoE) and isinstance(
            layer.experts, Inkling2MarlinExperts
        ):
            PrefillKernel(
                partial(_warm, layer),
                routing_cases(limit),
            ).register_warmup()


# (num_tokens, num_actual_tokens) representatives of every Triton class pair
# (==1, %16, other) a padded launch can reach: num_actual_tokens <= num_tokens.
COMBINE_CLASS_PAIRS = (
    (1, 1), (16, 1), (16, 16), (32, 17), (17, 1), (17, 16), (17, 17),
)


def combine_split_configs(rules, max_num_seqs, plan, shape, verify_block):
    """The ``warm_combine_classes`` configurations 1 to ``max_num_seqs`` decoding requests can launch.

    A rule is ``(o_dtype, lse_dtype, gate_dtype, sink_dtype, out_dtype, stride_gate, stride_sink, heads, head_dim,
    kv_heads, window, block)``: ``window`` 0 is a full layer, ``block`` the draft block's length, 0 in the target model.
    A target step holds from one token per request to a whole padded prompt step; a draft step ``block`` per request.
    """
    configs = set()
    for *launch, heads, head_dim, kv_heads, window, block in rules:
        for reqs in range(1, max_num_seqs + 1):
            for query in (block,) if block else range(1, verify_block // (heads // kv_heads) + 1):
                splits = plan(window > 0, reqs, query, heads, kv_heads, window)
                if splits < 2:
                    continue  # one split has no combine launch
                sizes = (reqs * block,) if block else (reqs, reqs + 512)
                configs.update(
                    (*launch, heads, head_dim, splits, block_d, not block, warps)
                    for block_d, warps in (shape(tokens, heads, head_dim, splits) for tokens in sizes))
    return configs


def attention_variants(rules, reqs, query, plan, block_m):
    """What Triton compiles ``_rel_attention_kernel`` for in a step of ``reqs`` requests with up to ``query`` tokens each,
    one entry per kind of layer (``rules``: see ``combine_split_configs``): the tile by the longest query, the number of
    splits as 1, a multiple of 16 or another, and whether the step has a single token."""
    variants = set()
    for rule in rules:
        heads, _, kv_heads, window, block = rule[-5:]
        length = block or query
        splits = plan(window > 0, reqs, length, heads, kv_heads, window)
        if splits:  # 0: the path for long prompts, whose tile is always the largest
            kind = 1 if splits == 1 else 16 if splits % 16 == 0 else 0
            variants.add((rule, block_m(length, heads // kv_heads), kind, reqs * length == 1))
    return variants


def short_attention_steps(rules, max_num_seqs, max_num_tokens, plan, block_m, verify_block):
    """Steps, as (requests, tokens of each), that together reach every one of those variants a served step can have: few
    and small. A step of short pieces only, or the decoding part of a mixed one, has up to ``verify_block`` rows per
    request; anything longer takes the other path."""
    longest = max((verify_block // (rule[-5] // rule[-3]) for rule in rules), default=0)
    block = max((rule[-1] for rule in rules), default=0)
    steps = {
        (reqs, query): attention_variants(rules, reqs, query, plan, block_m)
        for reqs in range(1, max_num_seqs + 1) for query in range(1, longest + 1)
        if reqs * (query + block) <= max_num_tokens
    }
    missing, chosen = set().union(*steps.values()), []
    while missing:
        best = max(steps, key=lambda step: (len(steps[step] & missing), -step[0] * step[1], -step[0]))
        chosen.append(best)
        missing -= steps[best]
    return sorted(chosen)


def warm_combine_classes(kernel, seen, *, launch_pdl):
    """Compile ``_rel_decode_combine_kernel`` for each recorded boot launch
    configuration with every padding class pair; returns the compile requests.

    A configuration is ``(o_dtype, lse_dtype, gate_dtype, sink_dtype, out_dtype,
    stride_gate, stride_sink, heads, head_dim, num_splits, block_d, gated,
    num_warps)``, as recorded at the launch in inkling2/nvidia/ops/attention.py.
    """
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )
    count = 0
    for (o_dt, lse_dt, gate_dt, sink_dt, out_dt, stride_gate, stride_sink,
         heads, head_dim, splits, block_d, gated, warps) in sorted(seen, key=str):
        for num_tokens, num_actual in COMBINE_CLASS_PAIRS:
            kernel.warmup(
                TritonWarmupTensor(o_dt), TritonWarmupTensor(lse_dt),
                TritonWarmupTensor(gate_dt), TritonWarmupTensor(sink_dt),
                TritonWarmupTensor(out_dt), num_tokens, num_actual,
                stride_gate, stride_sink,
                H=heads, D=head_dim, NUM_SPLITS=splits,
                BLOCK_S=1 << (splits - 1).bit_length(), BLOCK_D=block_d,  # next_power_of_2
                GATED=gated, num_warps=warps, launch_pdl=launch_pdl,
                grid=(1, heads, head_dim // block_d),
            )
            count += 1
    return count
