# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Coarse IndexPool mathematics, independent of cache allocation.

Merlin (sm_86 lane): ``fwht_quantize`` is the software-FP8 one from
``vllm.merlin.hy4_reference`` (bitwise the native E4M3 cast, returned as raw
bytes; every caller views the codes as uint8 first), ``gated_pool`` /
``expand_groups`` / ``rotate_indexer`` take the opt-in fused Triton glue
(hy4-indexer-glue), and the pooled-cache write and scoring have Hy4 kernel
versions on physical group slots (``write_index_pool``, ``paged_mqa_logits``)
with CPU twins for the CPU gate. Upstream's ``write_pool`` stays for the
DeepGEMM (Hopper/Blackwell) path.
"""

import torch
import torch.nn.functional as F

# Re-exported references (CPU gate, sm_86 lane)
from vllm.merlin.hy4_reference import (  # noqa: F401
    e4m3_decode,
    fwht_quantize,
    window_indices,
)
from vllm.triton_utils import tl, triton

INDEX_DIM = 128
FP8_MAX = 448.0
POOL_ROW_BYTES = INDEX_DIM + 4


def _apply_interleaved_rope(planes, section):
    # Imported on use, so importing this module never loads the rotary kernels.
    from vllm.model_executor.layers.rotary_embedding.mrope import (
        apply_interleaved_rope,
    )

    return apply_interleaved_rope(planes, section)


def gated_pool(values, gates, ape, norm_weight, eps, *, experimental=False):
    # Fused path: experimental route only, CUDA, four pooled planes
    if experimental and values.is_cuda and values.shape[1] == 4:
        from vllm.merlin.hy4_indexer_glue import gated_pool_fused

        return gated_pool_fused(values, gates, ape, norm_weight, eps)
    probabilities = (gates.float() + ape.float()).softmax(1)
    pooled = (values.float() * probabilities).sum(1)
    return F.rms_norm(pooled, (INDEX_DIM,), norm_weight.float(), eps)


def rotate_indexer(x, positions, rope_dim, parameters, *, fast=False, inverse=None):
    if fast and x.is_cuda:
        from vllm.merlin.hy4_indexer_glue import rotate_indexer_fused

        return rotate_indexer_fused(
            x, positions, rope_dim, parameters, inverse=inverse
        )
    if rope_dim == 0:
        return x
    if parameters.get("rope_type", "default") != "default":
        raise ValueError("Flash IndexPool currently requires default RoPE")
    theta = parameters.get("rope_theta", 10000.0)
    inverse = theta ** (
        -torch.arange(0, rope_dim, 2, device=x.device, dtype=torch.float32) / rope_dim
    )
    if positions.ndim == 1:
        frequency = positions.float()[:, None] * inverse
    else:
        section = parameters.get("mrope_section")
        if positions.shape[0] != 3 or section is None or sum(section) * 2 != rope_dim:
            raise ValueError("IndexPool requires valid three-axis MRoPE sections")
        planes = positions.float()[:, :, None] * inverse
        if parameters.get("mrope_interleaved", True):
            frequency = _apply_interleaved_rope(planes, section)
        else:
            parts, offset = [], 0
            for axis, width in enumerate(section):
                parts.append(planes[axis, :, offset : offset + width])
                offset += width
            frequency = torch.cat(parts, -1)
    nope, pe = x.split((x.shape[-1] - rope_dim, rope_dim), dim=-1)
    pe = (
        pe.reshape(*pe.shape[:-1], rope_dim // 2, 2).transpose(-2, -1).reshape(pe.shape)
    )
    frequency = torch.cat((frequency, frequency), -1)
    if pe.ndim == 3:
        frequency = frequency[:, None]
    left, right = pe.float().chunk(2, dim=-1)
    rotated = (
        pe.float() * frequency.cos() + torch.cat((-right, left), -1) * frequency.sin()
    )
    return torch.cat((nope, rotated.to(x.dtype)), dim=-1)


def expand_groups(group_ids, positions, ratio, active=None, *, fast=False, out=None):
    if ratio < 1:
        raise ValueError("ratio must be positive")
    # MERLIN_HY4_INDEXER_FAST: the stable fused
    # expansion (bitwise with this torch path), writing into ``out``.
    if fast and group_ids.is_cuda and (group_ids.shape[1] + 1) * ratio <= 8192:
        from vllm.merlin.hy4_indexer_glue import expand_groups_fused

        return expand_groups_fused(group_ids, positions, ratio, active, out=out)
    offsets = torch.arange(ratio, device=group_ids.device)
    upper = positions // ratio
    live = positions >= 0
    if active is not None:
        live = live & active
    history = group_ids[..., None] * ratio + offsets
    valid = (group_ids >= 0) & (group_ids < upper[:, None]) & live[:, None]
    history = torch.where(valid[..., None], history, -1)
    tail = upper[:, None] * ratio + offsets
    tail = torch.where(live[:, None] & (tail <= positions[:, None]), tail, -1)
    candidates = torch.cat((history.flatten(1), tail), -1).int()
    valid = candidates >= 0
    destinations = torch.where(
        valid,
        valid.long().cumsum(-1) - 1,
        valid.sum(-1, keepdim=True) + (~valid).long().cumsum(-1) - 1,
    )
    result = torch.empty_like(candidates).scatter(-1, destinations, candidates)
    if out is not None:
        out.copy_(result)
        return out
    return result


def select_groups(logits, upper, budget):
    columns = torch.arange(logits.shape[1], device=logits.device)
    scores = logits.masked_fill(columns[None] >= upper[:, None], -torch.inf)
    count = min(budget, logits.shape[1])
    values, indices = scores.topk(count, dim=-1)
    sentinel = torch.iinfo(torch.int32).max
    indices = torch.where(values != -torch.inf, indices, sentinel).int()
    indices = indices.sort(dim=-1).values
    indices.masked_fill_(indices == sentinel, -1)
    return F.pad(indices, (0, budget - count), value=-1)


@triton.jit
def _scatter_rows(
    Dst,
    Src,
    Offsets,
    SRC_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offset = tl.load(Offsets + row)
    if offset >= 0:
        columns = tl.arange(0, BLOCK)
        value = tl.load(Src + row * SRC_STRIDE + columns, columns < WIDTH, 0)
        tl.store(Dst + offset + columns, value, columns < WIDTH)


def write_pool(cache, table, owners, groups, active, quant, scales):
    page_size = cache.shape[1]
    columns = (groups // page_size).clamp(0, table.shape[1] - 1)
    base = table[owners, columns].long() * cache.stride(0)
    row = groups % page_size
    if groups.numel() == 0:
        return
    _scatter_rows[(groups.numel(),)](
        cache,
        quant.view(torch.uint8),
        torch.where(active, base + row * INDEX_DIM, -1),
        quant.stride(0),
        INDEX_DIM,
        INDEX_DIM,
    )
    _scatter_rows[(groups.numel(),)](
        cache,
        scales.contiguous().view(torch.uint8),
        torch.where(active, base + page_size * INDEX_DIM + row * 4, -1),
        4,
        4,
        4,
    )


# The sm_86 lane's pooled-cache write and scoring:
# Hy4 Triton kernels on CUDA, torch twins on CPU (the CPU gate).
def _page_bytes(cache):
    # [pages, P, 132] with page-planar content: P*128 key bytes, then P*4 scales.
    pages, page_size, width = cache.shape
    if cache.dtype != torch.uint8 or width != POOL_ROW_BYTES:
        raise ValueError("IndexPool cache must be uint8 [pages,P,132]")
    return cache.reshape(pages, page_size * width), page_size


def write_index_pool_torch(cache, slots, quant, scales):
    """CPU twin of ``hy4_kernels.write_index_pool``: physical group slots, -1 skips."""
    if not quant.shape[0]:
        return
    flat, page_size = _page_bytes(cache)
    capacity = cache.shape[0] * page_size
    live = (slots >= 0) & (slots < capacity)
    rows = live.nonzero().flatten()
    if not rows.numel():
        return
    slot = slots[rows].long()
    page, offset = slot // page_size, slot % page_size
    lanes = torch.arange(INDEX_DIM, device=cache.device)
    key_cols = offset[:, None] * INDEX_DIM + lanes
    flat[page[:, None], key_cols] = quant[rows]
    scale_cols = (
        page_size * INDEX_DIM
        + offset[:, None] * 4
        + torch.arange(4, device=cache.device)
    )
    flat[page[:, None], scale_cols] = (
        scales[rows].float().contiguous().view(torch.uint8).reshape(-1, 4)
    )
    if flat.data_ptr() != cache.data_ptr():  # reshape copied a padded cache
        cache.copy_(flat.view(cache.shape))


def paged_mqa_logits_torch(q, cache, weights, owners, upper, table, max_groups):
    """CPU twin of ``hy4_kernels.paged_mqa_logits`` (same masking, FP32 result)."""
    t, h, _ = q.shape
    if not t or not max_groups:
        return torch.empty((t, max_groups), dtype=torch.float32, device=q.device)
    flat, page_size = _page_bytes(cache)
    groups = torch.arange(max_groups, device=q.device)
    column, offset = groups // page_size, groups % page_size
    owner = owners.long()
    valid = (
        (groups[None] < upper.long()[:, None])
        & (column[None] < table.shape[1])
        & ((owner >= 0) & (owner < table.shape[0]))[:, None]
    )
    page = table[owner.clamp(0, table.shape[0] - 1)][
        :, column.clamp(max=table.shape[1] - 1)
    ].long()
    valid &= (page >= 0) & (page < cache.shape[0])
    page = page.clamp(0, cache.shape[0] - 1)
    lanes = torch.arange(INDEX_DIM, device=q.device)
    keys = flat[page[..., None], (offset[None, :, None] * INDEX_DIM + lanes)]
    scale_cols = (
        page_size * INDEX_DIM
        + offset[None, :, None] * 4
        + torch.arange(4, device=q.device)
    )
    key_scale = flat[page[..., None], scale_cols].contiguous().view(torch.float32)
    dot = torch.einsum("thd,tgd->thg", e4m3_decode(q), e4m3_decode(keys))
    score = (dot.clamp_min(0) * weights.float()[..., None]).sum(1)
    score = score * key_scale.squeeze(-1)
    return torch.where(valid, score, -torch.inf)


def write_index_pool(cache, slots, quant, scales):
    if cache.is_cuda:
        from vllm.merlin.hy4_kernels import write_index_pool as kernel

        return kernel(cache, slots, quant, scales)
    return write_index_pool_torch(cache, slots, quant, scales)


def paged_mqa_logits(
    q,
    cache,
    weights,
    owners,
    upper,
    table,
    max_groups,
    early_exit=False,
    *,
    out=None,
    tiled=False,
    skip_oob=False,  # (GitHub PR #40)
):
    if q.is_cuda:
        from vllm.merlin.hy4_kernels import paged_mqa_logits as kernel

        # early_exit: same scores, skipped tiles
        # Tiled: opt-in BM=16 BN=64 prefill scorer
        # skip_oob: persistent skip-OOB scorer
        return kernel(
            q, cache, weights, owners, upper, table, max_groups,
            early_exit=early_exit, out=out, tiled=tiled, skip_oob=skip_oob,
        )
    result = paged_mqa_logits_torch(q, cache, weights, owners, upper, table, max_groups)
    return result if out is None else out.copy_(result)
