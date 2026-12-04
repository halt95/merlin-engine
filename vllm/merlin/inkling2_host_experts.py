# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Whole-layer Inkling NVFP4 placement through Merlin's pinned UVA helper.

Additional config participates in the engine hash. Placement happens after
repacking, before profiling/capture. Scales stay resident; no hot/cold split,
new GEMM, changed expert IDs, or additional reduction is introduced.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def parse_layers(raw, count):
    if (not isinstance(raw, list)
            or any(type(i) is not int or not 0 <= i < count for i in raw)
            or len(set(raw)) != len(raw)):
        raise ValueError("inkling2_host_expert_layers must be unique physical layer indices")
    return tuple(sorted(raw))


@torch.no_grad()
def attach(model, raw, *, pin_and_view=None):
    """Return placed layer count. Injectable copier permits CPU byte tests."""
    from vllm.merlin.cold_experts import _layer_index, _pin_and_view
    from vllm.merlin.inkling2_marlin_experts import Inkling2MarlinExperts

    layers = parse_layers(raw, model.text_config.num_hidden_layers)
    if not layers:
        return 0
    found = {}
    for name, mod in model.named_modules():
        if isinstance(mod, Inkling2MarlinExperts):
            index = _layer_index(name)
            if index in layers:
                if index in found:
                    raise ValueError("Ambiguous physical Inkling expert layer")
                found[index] = mod
    if set(found) != set(layers):
        raise ValueError("Requested Inkling host expert layer was not constructed")
    selected = [found[i] for i in layers]
    # Validate the entire request before changing any placement.
    for mod in selected:
        if not mod._ready or mod.reference or not mod.nvfp4 or mod.ep_size != 1:
            raise ValueError("Inkling host experts require repacked NVFP4 at TP1")
        if getattr(mod, "_inkling2_host_placed", False):
            continue
        for name in ("packed13", "packed2"):
            tensor = getattr(mod, name)
            if (not tensor.is_contiguous()
                    or (pin_and_view is None and not tensor.is_cuda)):
                raise ValueError("Inkling host experts require contiguous CUDA packed weights")
    if any(not getattr(mod, "_inkling2_host_placed", False) for mod in selected):
        del tensor
    copier = _pin_and_view if pin_and_view is None else pin_and_view
    placed = freed = 0
    for mod in selected:
        if getattr(mod, "_inkling2_host_placed", False):
            continue
        # Create both mappings before rebinding either buffer. The UVA view
        # retains its pinned CPU owner, as in cold_experts.split_layer.
        views = [copier(getattr(mod, name)) for name in ("packed13", "packed2")]
        for name, view in zip(("packed13", "packed2"), views):
            old = getattr(mod, name)
            if (view.shape != old.shape or view.dtype != old.dtype
                    or view.stride() != old.stride()):
                raise ValueError("UVA placement changed packed weight metadata")
        for name, view in zip(("packed13", "packed2"), views):
            old = getattr(mod, name)
            freed += old.numel() * old.element_size()
            setattr(mod, name, view)
        mod._inkling2_host_placed = True
        placed += 1
    # Drop the final source reference before reclaiming its allocator segment.
    if placed:
        del old
        if pin_and_view is None:
            torch.cuda.empty_cache()
            from vllm.merlin import pinned_uva

            pinned_uva.trim_host_heap()
        logger.info(
            "Inkling host experts: layers=%s placed=%d GPU_bytes_freed=%d",
            list(layers), placed, freed,
        )
    return placed
