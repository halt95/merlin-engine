# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Mamba group split sized per pipeline stage (NemoChonk).

The packed (block-outermost) planner groups the whole model's layers
(``kv_cache_planning._get_packed_kv_cache_groups``): a Mamba bucket is split
into G groups of at most ``anchor // state_page`` states, the anchor being the
widest non-state group of the WHOLE model, and layer ``i`` of the bucket goes
to group ``i % G``. Each PP stage then holds a projection of every group, and
its block stride is the widest projected group. With an uneven stage split the
projection is uneven too: NemoChonk at 21,19 puts 17 GDP layers on stage 0,
so one of the G = 4 groups holds 5 states there and widens stage 0's block
from 4 to 5 states (2.31 -> 2.89 MiB), past stage 1's 2.82 MiB attention row.

``split_mamba_groups_per_stage`` re-sizes such a Mamba family with every
stage's own layers. It runs on the global groups, after the builder, when the
workers' layers are known:

* a family is the Mamba groups that share one spec and scheduling policy
  (they came from one bucket), with unpadded state pages: the packed hybrid
  models that size the block row themselves (``get_packed_hybrid_block_size``:
  NemoChonk, Kimi K3). Padded pages (sized to the attention page, e.g. the
  Qwen GDN lanes) and TP-replicated groups (the side-cache fold) are left as
  they are;
* for G = G0 + 1 .. (largest per-stage count), the family's layers are dealt
  round-robin within each stage (stage-local layer ``j`` -> group ``j % G``),
  so every stage holds at most ``ceil(n_stage / G)`` states per group;
* the smallest G that brings the widest stage stride down to its minimum is
  taken, and only if that minimum is below today's widest stride. Otherwise
  the groups come back unchanged (same objects, same order), which is the
  case for every non-PP engine, every non-block-outermost layout, the
  uniform-page grouping (one page size: Mamba pages padded to the attention
  page and no other page size), and every split where the Mamba groups do
  not set the widest stage's block (an even NemoChonk split: stage 1's
  attention row with the MTP layer is the widest).

The widest stride, not each stage's own, is the target: the extra groups each
hold blocks for every request (one state block, more under prefix caching and
speculative decoding), so a split that narrows a stage that is not the widest
would cost blocks per request for no pool gain under the per-stage pins.
Stage block strides never grow; the scheduler sees G groups of one policy, as
it sees G0 today.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import (
        KVCacheGroup,
        KVCacheLayerConfig,
        KVCacheLayout,
    )

logger = init_logger(__name__)


def _family_key(group: KVCacheGroup) -> tuple | None:
    """The key shared by the Mamba groups of one bucket, or None if the group
    is not a splittable Mamba group."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import MambaSpec

    if not group.kv_cache_specs or not issubclass(group.manager_cls, MambaManager):
        return None
    specs = set(group.kv_cache_specs.values())
    if len(specs) != 1:
        return None
    (spec,) = specs
    # Padded state pages were sized to share the attention page (the uniform
    # page design, e.g. Qwen GDN); only the packed hybrid's own state pages
    # (models that size the block row themselves) are re-split.
    if (
        not isinstance(spec, MambaSpec)
        or spec.tp_replicated
        or spec.page_size_padded is not None
    ):
        return None
    return (group.manager_config, group.block_size, group.dcp_sharded, spec)


def _stage_strides(
    groups: list[KVCacheGroup],
    stages: Sequence[dict[str, KVCacheLayerConfig]],
    layout: KVCacheLayout,
) -> list[int]:
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        _project_kv_cache_groups_to_worker,
    )

    strides = []
    for stage in stages:
        projected = [
            g
            for g in _project_kv_cache_groups_to_worker(groups, stage)
            if not g.host_resident
        ]
        if not any(g.layer_names for g in projected):
            strides.append(0)
            continue
        strides.append(_get_kv_cache_bytes_per_block(projected, layout))
    return strides


def _dealt(
    groups: list[KVCacheGroup],
    indices: list[int],
    stages: Sequence[dict[str, KVCacheLayerConfig]],
    num_groups: int,
) -> list[KVCacheGroup]:
    """The groups with family ``indices`` replaced by ``num_groups`` groups,
    each stage's family layers dealt round-robin in stage order."""
    first = groups[indices[0]]
    spec = next(iter(first.kv_cache_specs.values()))
    members = {name for i in indices for name in groups[i].layer_names}
    dealt: list[dict] = [{} for _ in range(num_groups)]
    for stage in stages:
        names = [name for name in stage if name in members]
        for j, name in enumerate(names):
            dealt[j % num_groups][name] = spec
    family = [replace(first, kv_cache_specs=specs) for specs in dealt if specs]
    head = indices[0]
    out: list[KVCacheGroup] = []
    for i, group in enumerate(groups):
        if i == head:
            out.extend(family)
        elif i not in indices:
            out.append(group)
    return out


def split_mamba_groups_per_stage(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> list[KVCacheGroup]:
    """Re-split Mamba families so no PP stage's block is widened past the
    widest stage by an uneven projection (see the module docstring).

    ``layer_configs`` are the workers' layers ordered by PP rank (then PCP/TP
    rank), as ``get_global_kv_cache_groups`` receives them. Returns ``groups``
    itself when nothing changes.
    """
    parallel = getattr(vllm_config, "parallel_config", None)
    pp = int(getattr(parallel, "pipeline_parallel_size", 1) or 1)
    if pp <= 1 or not groups or not layer_configs or len(layer_configs) % pp:
        return groups
    attention_config = getattr(vllm_config, "attention_config", None)
    if getattr(attention_config, "hisparse_config", None) is not None:
        return groups
    try:
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    except ValueError:
        return groups
    page_sizes = {
        spec.page_size_bytes for g in groups for spec in g.kv_cache_specs.values()
    }
    # The packed planner's own condition: one page size means the uniform-page
    # grouping (Mamba pages padded to the attention page), which is left as is.
    if not layout.is_block_outermost or len(page_sizes) <= 1:
        return groups

    per_stage = len(layer_configs) // pp
    stages = [layer_configs[s * per_stage] for s in range(pp)]
    keys: list[tuple] = []
    for group in groups:
        key = _family_key(group)
        if key is not None and key not in keys:
            keys.append(key)

    result = groups
    for key in keys:
        indices = [i for i, g in enumerate(result) if _family_key(g) == key]
        members = {name for i in indices for name in result[i].layer_names}
        counts = [sum(name in members for name in stage) for stage in stages]
        base = _stage_strides(result, stages, layout)
        widest = max(base)
        best: tuple[int, list[KVCacheGroup], list[int]] | None = None
        for num_groups in range(len(indices) + 1, max(counts) + 1):
            trial = _dealt(result, indices, stages, num_groups)
            strides = _stage_strides(trial, stages, layout)
            if any(new > old for new, old in zip(strides, base)):
                continue
            if best is None or max(strides) < max(best[2]):
                best = (num_groups, trial, strides)
        if best is None or max(best[2]) >= widest:
            continue
        num_groups, trial, strides = best
        logger.info(
            "KV stage grouping: Mamba family of %d layers (per stage %s) split "
            "into %d groups (was %d); stage block bytes %s -> %s",
            len(members),
            counts,
            num_groups,
            len(indices),
            base,
            strides,
        )
        result = trial
    return result

