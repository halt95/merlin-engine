# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 chain-fusion candidates. Flags are frozen before compilation/capture.

Selection, router arithmetic and expert arithmetic remain stock. Runtime shape
decisions live in opaque ops, so a decode trace cannot freeze them into prefill.
"""
import torch

from vllm.merlin.envs import read_registered
from vllm.utils.torch_utils import direct_register_custom_op

FLAGS = ("MERLIN_HY4_CHAIN_INDEXER", "MERLIN_HY4_CHAIN_IHC", "MERLIN_HY4_CHAIN_MOE")
INDEXER, IHC, MOE = (read_registered(name) for name in FLAGS)


def cuda_contiguous(*xs):
    xs = [x for x in xs if x is not None]
    return bool(xs) and torch.version.hip is None and all(
        x.is_cuda and x.is_contiguous() and x.device == xs[0].device for x in xs
    )


def pool_commit(cache, table, owners, groups, live, quant, scales, layout, rows):
    torch.ops.vllm.hy4_chain_pool_commit(
        cache, table, owners, groups, live, quant, scales,
        layout.group_interleave, layout.dcp_size, layout.dcp_rank, rows,
    )


def _pool_commit(cache: torch.Tensor, table: torch.Tensor, owners: torch.Tensor,
                 groups: torch.Tensor, live: torch.Tensor, quant: torch.Tensor,
                 scales: torch.Tensor, unit: int, size: int, rank: int,
                 rows: int) -> None:
    n = groups.numel()
    if (1 <= rows <= 8 and 1 <= n <= 8 and cuda_contiguous(
            cache, table, owners, groups, live, quant, scales)
            and cache.dtype == quant.dtype == torch.uint8
            and quant.shape == (n, 128) and scales.dtype == torch.float32
            and table.shape[1] > 0):
        from vllm.merlin.hy4_chain_fuse_kernels import commit
        commit(cache, table, owners, groups, live, quant, scales, unit, size, rank)
        return
    from vllm.merlin.hy4_kvshard import (
        Hy4ShardLayout, local_group_slots, shard_pool_writes,
    )
    from vllm.models.hy_v4_flash.nvidia.indexpool_ops import write_index_pool
    layout = Hy4ShardLayout(
        dcp_size=size, dcp_rank=rank, interleave=unit * 4, ratio=4,
    )
    local, active = shard_pool_writes(groups, live, layout)
    slots = local_group_slots(table, owners, local, active, page=cache.shape[1])
    write_index_pool(cache, slots, quant, scales)


def _pool_fake(cache, table, owners, groups, live, quant, scales, unit, size, rank, rows):
    return None


def select_expand(logits, upper, layout, budget, gather, positions, active,
                  ratio, out):
    # Keep the same local top-k inputs, shape, sorted=True and rank order.
    from vllm.merlin.hy4_kvshard import (
        _SELECT_FUSED, dcp_all_gather, local_group_candidates,
    )
    if _SELECT_FUSED:
        from vllm.merlin.hy4_group_select import local_candidates
        packed = local_candidates(logits, upper, layout, budget)
    else:
        packed = local_group_candidates(logits, upper, layout, budget)
    gathered = (gather if gather is not None else dcp_all_gather())(packed)
    torch.ops.vllm.hy4_chain_merge_expand(
        gathered, positions, active, out, budget, ratio,
    )


def _merge_expand(gathered: torch.Tensor, positions: torch.Tensor,
                  active: torch.Tensor, out: torch.Tensor,
                  budget: int, ratio: int) -> None:
    n, t, k, _ = gathered.shape
    if (1 <= t <= 8 and 0 < budget <= 1024 and n * k > 0
            and (budget + 1) * ratio <= 8192
            and cuda_contiguous(gathered, positions, active, out)):
        from vllm.merlin import hy4_group_select_kernels as old
        from vllm.merlin.hy4_chain_fuse_kernels import finish_expand
        scores = torch.empty((t, n * k), device=out.device, dtype=torch.float32)
        ids = torch.empty((t, n * k), device=out.device, dtype=torch.int64)
        old.merge(gathered, scores, ids)
        # Do not replace, reorder, or change sorted=True on this top-k.
        count = min(budget, n * k)
        values, pick = scores.topk(count, dim=-1)
        finish_expand(values, pick, ids, positions, active, out, budget, ratio)
        return
    from vllm.merlin.hy4_kvshard import merge_packed_candidates
    from vllm.merlin.hy4_reference import expand_groups
    ids = merge_packed_candidates(gathered, budget)
    out.copy_(expand_groups(ids, positions, ratio, active))


def _merge_fake(gathered, positions, active, out, budget, ratio):
    return None


def _post_fake(x, weight, residual, post, next_weight, eps):
    t, hc, h = residual.shape
    splits = hc * h // 1024 if next_weight is not None else 0
    return (torch.empty_like(residual),
            x.new_empty((t, splits, 1 + 2 * hc), dtype=torch.float32))


def _norm_post(x: torch.Tensor, weight: torch.Tensor | None,
               residual: torch.Tensor, post: torch.Tensor,
               next_weight: torch.Tensor | None,
               eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    t, hc, h = residual.shape
    if (1 <= t <= 8 and (hc, h) == (4, 3072)
            and x.dtype == residual.dtype == torch.bfloat16
            and post.dtype == torch.float32
            and (weight is None or weight.dtype == x.dtype)
            and (next_weight is None or next_weight.dtype == torch.float32)
            and cuda_contiguous(x, weight, residual, post, next_weight)):
        from vllm.merlin.hy4_chain_fuse_kernels import norm_post
        return norm_post(x, weight, residual, post, next_weight, eps)
    from vllm import _custom_ops as ops
    from vllm.merlin.hy4_ihc_fuse import stage1
    from vllm.models.hy_v4.nvidia.triton_ihc import triton_ihc_post
    if weight is not None:
        y = torch.empty_like(x)
        ops.rms_norm(y, x, weight, eps)
        x = y
    out = triton_ihc_post(x, residual, post)
    partial = (stage1(out, next_weight) if next_weight is not None
               else x.new_empty((t, 0, 1 + 2 * hc), dtype=torch.float32))
    return out, partial


def norm_post(x, norm, residual, post, next_weight=None):
    return torch.ops.vllm.hy4_chain_norm_post(
        x.contiguous(), norm.weight if norm is not None else None,
        residual, post, next_weight,
        norm.variance_epsilon if norm is not None else 0.0,
    )


def stage2(x, partial, pre):
    from vllm.models.hy_v4.nvidia.triton_ihc import _ihc_pre_stage2
    t, hc, h = x.shape
    out = x.new_empty((t, h))
    gates = x.new_empty((t, hc), dtype=torch.float32)
    if t:
        _ihc_pre_stage2[(t, h // 1024)](
            x, partial, pre.hc_scale, pre.hc_base, out, gates,
            HIDDEN_SIZE=h, K_TOTAL=hc * h, HC_MULT=hc, HC_POW2=hc,
            NUM_SPLITS=partial.shape[1], PARTIAL_STRIDE=partial.shape[2],
            BLOCK_D=1024, MAGNITUDE=pre.magnitude,
            NORM_EPS=pre.layernorm_epsilon, HC_EPS=pre.hc_eps,
            num_warps=4, enable_fp_fusion=False,
        )
    return out, gates


def forward_layer(layer, positions, x):
    from vllm.merlin.hy4_ihc_fuse import attn_out_norm, mlp_out_norm
    a, m = layer.hc_attn_layer, layer.hc_mlp_layer
    x = a.prepare_input(x).contiguous()
    y, ga, _ = a.pre(x)
    y = layer.input_layernorm(y)
    attn = layer.self_attn(positions=positions, hidden_states=y, skip_post_norm=True)
    res, partial = norm_post(
        attn, attn_out_norm(layer), x, ga, m.hc_pre.hc_fn.weight,
    )
    y, gm = stage2(res, partial, m.hc_pre)
    y = layer.post_attention_layernorm(y)
    y = layer.mlp(y, skip_norm=True)
    out, _ = norm_post(y, mlp_out_norm(layer), res, gm)
    return out, None


def _align_fake(ids, map0, map1, counts, block):
    # This op is called only for num_experts=512. Match the stock allocation.
    n = ids.numel()
    cap = n + 512 * (block - 1)
    if n < 512:
        cap = min(n * block, cap)
    def one():
        return (ids.new_empty((cap,), dtype=torch.int32),
                ids.new_empty(((cap + block - 1) // block,), dtype=torch.int32),
                ids.new_empty((1,), dtype=torch.int32))
    return (*one(), *one())


def _count_stock(ids, counts):
    ids = ids.reshape(-1).long()
    valid = (ids >= 0) & (ids < counts.numel())
    mark = torch.zeros_like(counts)
    mark.index_put_((torch.where(valid, ids, 0),), valid.float(), accumulate=True)
    counts.add_(mark.clamp_(max=1.0))


def _align(ids: torch.Tensor, map0: torch.Tensor | None,
           map1: torch.Tensor | None, counts: torch.Tensor | None,
           block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                torch.Tensor, torch.Tensor, torch.Tensor]:
    if (1 <= ids.shape[0] <= 8 and 1 <= ids.shape[1] <= 32
            and ids.dtype in (torch.int32, torch.int64)
            and block in (8, 16, 32, 48, 64)
            and all(m is None or (m.shape == (512,) and m.dtype == torch.int32)
                    for m in (map0, map1))
            and (counts is None or (counts.shape == (512,)
                                    and counts.dtype == torch.float32))
            and cuda_contiguous(ids, map0, map1, counts)):
        from vllm.merlin.hy4_chain_fuse_kernels import align
        return align(ids, map0, map1, counts, block)
    from vllm import _custom_ops as ops
    result = _align_fake(ids, map0, map1, counts, block)
    if counts is not None:
        _count_stock(ids, counts)
    pairs = [(map0, result[:3])]
    if map1 is not None:
        pairs.append((map1, result[3:]))
    for mapping, triple in pairs:
        ops.moe_align_block_size(ids, 512, block, *triple, mapping, None)
    return result


def align(ids, mapping, block):
    return torch.ops.vllm.hy4_chain_align(ids, mapping, None, None, block)[:3]


def split_align(split, ids, block):
    from vllm.merlin.cold_experts import adaptive_settings, _Split
    st = adaptive_settings()
    counts = (split.counts if st is not None and ids.shape[0] <= st.mmax else None)
    got = torch.ops.vllm.hy4_chain_align(
        ids, split.hot_map, split.cold_map, counts, block,
    )
    hot = got[:3] if split.hot_w1 is not None else None
    return _Split(hot, got[3:]), None, None


for name, fn, fake, mutations in (
    ("hy4_chain_pool_commit", _pool_commit, _pool_fake, ["cache"]),
    ("hy4_chain_merge_expand", _merge_expand, _merge_fake, ["out"]),
    ("hy4_chain_norm_post", _norm_post, _post_fake, []),
    ("hy4_chain_align", _align, _align_fake, ["counts"]),
):
    direct_register_custom_op(
        op_name=name, op_func=fn, fake_impl=fake, mutates_args=mutations,
        dispatch_key="CompositeExplicitAutograd",
        tags=(torch.Tag.needs_fixed_stride_order,),
    )
