# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CPU contracts and lazy dispatch for Inkling select/align fusion.

Speed1 retains its exact M=1 alignment. Verify uses stable source-row order
within each expert's M=16 block for 1..8 tokens. Stock multi-token scatter
order is unspecified; full-K Marlin writes each result to its original row,
so this permutation does not change per-row arithmetic or combine order.
"""

from functools import lru_cache


def can_fuse(tokens, experts, topk, local_experts):
    return tokens == 1 and experts == 128 and topk == 8 and local_experts >= 8


def can_verify(tokens, experts, topk, local_experts):
    return 1 <= tokens <= 8 and experts == local_experts == 128 and topk == 8


@lru_cache(maxsize=8)
def _sm86(device):
    import torch
    return torch.cuda.get_device_capability(device) == (8, 6)


def use_verify(x, experts, topk, local_experts, *, enabled):
    return (enabled and x.is_cuda
            and can_verify(x.shape[0], experts, topk, local_experts)
            and _sm86(x.device))


def select_routing(x, weight, bias, topk, route_scale, bounds, padding,
                   local_experts, *, verify=False):
    import vllm.envs as envs
    from vllm.models.inkling2.nvidia.ops.moe_sm90 import select_experts

    # Verify takes precedence for eligible M=1 too; the fused route stays independent.
    if use_verify(x, weight.shape[0], topk, local_experts, enabled=verify):
        from vllm.merlin.inkling2_route_kernels import select_align_verify
        return select_align_verify(x, weight, bias, route_scale, bounds, padding)
    if (envs.MERLIN_INKLING2_FUSED_ROUTE and x.is_cuda
            and can_fuse(x.shape[0], weight.shape[0], topk, local_experts)):
        from vllm.merlin.inkling2_route_kernels import select_align
        return select_align(x, weight, bias, route_scale, bounds, padding)
    return (*select_experts(x, weight, bias, topk, route_scale, bounds, padding), None)


def reference(partials, bias, bounds=(0, 128), padding=False, route_scale=8.0):
    """CPU oracle for one token, E=128, top-8, block=16.

    Transcendentals are a CPU mathematical contract, not a CUDA bitwise oracle.
    GPU tests compare against the existing CUDA selection and alignment.
    """
    import torch

    if partials.device.type != "cpu" or partials.shape[1:] != (1, 128):
        raise ValueError("Expected CPU [groups, 1, 128] partials")
    logits = partials[0].float().clone()
    for group in partials[1:]:
        logits = logits + group.float()
    selection = 1.0 / (1.0 + torch.exp(-logits)) + bias.float()
    bits = selection.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = bits ^ torch.where(bits & 0x80000000 != 0, 0xFFFFFFFF, 0x80000000)
    keys = (ordered << 16) | (128 - torch.arange(128))
    ids = torch.argsort(keys, dim=1, descending=True)[:, :8]
    selected = logits.gather(1, ids)
    logp = torch.minimum(selected, torch.zeros_like(selected)) - torch.log1p(
        torch.exp(-selected.abs())
    )
    maximum = logp.max(1, keepdim=True).values
    shifted = torch.exp(logp - maximum)[0]
    total = ((shifted[0] + shifted[2]) + (shifted[1] + shifted[3])) + (
        (shifted[4] + shifted[6]) + (shifted[5] + shifted[7])
    )
    weights = (torch.exp(logp - (maximum + torch.log(total))) * route_scale).flatten()
    lo, hi = bounds
    local = torch.where((ids >= lo) & (ids < hi) & (not padding), ids - lo, -1).int()
    rows = torch.arange(8, dtype=torch.int32)
    mapping = torch.where(local.flatten() >= 0, rows, -1)
    sorted_ids = torch.full((128,), 8, dtype=torch.int32)
    experts = torch.full((8,), -1, dtype=torch.int32)
    active = sorted((int(e), i) for i, e in enumerate(local[0]) if e >= 0)
    for block, (expert, row) in enumerate(active):
        sorted_ids[block * 16] = row
        experts[block] = expert
    count = torch.tensor([16 * len(active)], dtype=torch.int32)
    return local, weights, mapping, (sorted_ids, experts, count)


def reference_alignment(ids):
    """CPU oracle; stable source-row order inside each expert, block M=16."""
    import torch

    if (ids.device.type != "cpu" or ids.ndim != 2
            or ids.dtype != torch.int32):
        raise ValueError("Expected CPU int32 [tokens, topk] ids")
    if not can_verify(ids.shape[0], 128, ids.shape[1], 128):
        raise ValueError("Expected 1..8 tokens and top-8")
    for row in ids.tolist():
        valid = [e for e in row if e >= 0]
        if len(set(valid)) != len(valid) or any(e >= 128 for e in valid):
            raise ValueError("Router must select distinct experts per token")
    flat = ids.flatten().tolist()
    rows = len(flat)
    ordered = torch.full((rows * 16,), rows, dtype=torch.int32)
    experts = torch.full((rows,), -1, dtype=torch.int32)
    block = 0
    for expert in sorted(set(flat) - {-1}):
        selected = [r for r, e in enumerate(flat) if e == expert]
        if expert < 0:
            raise ValueError("Only -1 is an invalid expert id")
        ordered[block * 16:block * 16 + len(selected)] = torch.tensor(
            selected, dtype=torch.int32,
        )
        experts[block] = expert
        block += 1
    return ordered, experts, torch.tensor([block * 16], dtype=torch.int32)
