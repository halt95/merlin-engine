# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Humming's kernel tables in the compile cache key.

For every layer Humming splits the row counts into ranges, one kernel each, and
hands them to the graph as a table of 4 numbers per range. torch.compile writes the
table's size into the compiled artifact; the numbers themselves are read on every
start. Where the ranges begin and end follows from the card, its rated clock
included, so two RTX 3090 of different makers can have tables of different sizes. An
artifact compiled on the one then stopped the engine's start on the other ("expected
size 36==32", op humming.prepare_kernels).

So the sizes are part of the key: a card with other tables compiles its own artifact.
The key is formed in each worker for its own card, so ranks on unlike cards don't
share one either. Without a Humming layer the key stays as it was.
"""

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.utils.humming import LayerConfig

# What the tables of Humming's input kernels follow from; clocks play no part there.
_CARD = (
    "sm_version",
    "sm_count",
    "l2_cache_size",
    "max_smem_size",
    "max_threads_per_block",
    "max_threads_per_sm",
    "max_registers_per_sm",
)

# (layer config, compute config) of this process's Humming layers.
_used: set[tuple[str, str]] = set()
_EXPERTS = ("", "")


def note_layer(layer_config: "LayerConfig", compute_config: str) -> None:
    """Called for every Humming linear layer once its weights are ready."""
    _used.add((layer_config.to_str(), compute_config))


def note_experts() -> None:
    """Humming's experts pass their ranges into the graph, so that table always fits;
    the ones of their input kernels depend on the card."""
    _used.add(_EXPERTS)


def table_size(layer_config: str, compute_config: str, device: int) -> int:
    """Numbers in the table, as Humming's own op tells torch.compile."""
    from humming.kernel.humming import HummingKernel

    ranges = HummingKernel._resolve_configs(
        layer_config, compute_config, None, device
    )[2]
    return 4 * (len(ranges) if isinstance(ranges, list) else 1)


def compile_factor() -> dict[str, Any] | None:
    """This card's part of the compile cache key; None without a Humming layer."""
    if not _used:
        return None
    from importlib.metadata import version

    from humming.device import DeviceInfo

    device = torch.cuda.current_device()
    info = DeviceInfo(device)
    return {
        "humming": version("humming-kernels"),
        "card": {name: getattr(info, name) for name in _CARD},
        "table_sizes": [
            [layer, compute, table_size(layer, compute, device)]
            for layer, compute in sorted(_used - {_EXPERTS})
        ],
    }
