# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2 Mini PCIe IPC all-reduce gate and BAR1 capacity pre-check.

Keeps ``MERLIN_INKLING2_PCIE_IPC_AR`` isolated from non-Inkling models and
provides a Linux sysfs BAR1 aperture pre-check so PCIe IPC falls back cleanly
to NCCL when a GPU's BAR1 window cannot map every peer's workspace.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vllm.merlin.envs import read_registered

ENV = "MERLIN_INKLING2_PCIE_IPC_AR"
INKLING2_MODEL_TYPES: frozenset[str] = frozenset({"inkling2", "inkling2_loop"})
INKLING2_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForConditionalGeneration",
    }
)
# Conservative floor for peer-mapped IPC workspace + signaling buffers per rank.
_MIN_IPC_BAR1_BYTES = 16 * 1024 * 1024
# Linux /sys/bus/pci/devices/<bdf>/resource line index for NVIDIA BAR1.
_BAR1_RESOURCE_INDEX = 1


def inkling2_pcie_ipc_requested() -> bool:
    """True when ``MERLIN_INKLING2_PCIE_IPC_AR`` is set to ``"1"``."""
    return bool(read_registered(ENV))


def is_inkling2_config(model_config: Any) -> bool:
    """Whether ``model_config`` describes an Inkling 2 model."""
    if model_config is None:
        return False
    for cfg in (
        getattr(model_config, "hf_config", None),
        getattr(model_config, "hf_text_config", None),
    ):
        if cfg is None:
            continue
        model_type = getattr(cfg, "model_type", None)
        if isinstance(model_type, str) and model_type in INKLING2_MODEL_TYPES:
            return True
        archs = getattr(cfg, "architectures", None)
        if archs and any(arch in INKLING2_ARCHITECTURES for arch in archs):
            return True
    archs = getattr(model_config, "architectures", None)
    return bool(archs and any(arch in INKLING2_ARCHITECTURES for arch in archs))


def pcie_ipc_ar_enabled(vllm_config: Any = None) -> bool:
    """Whether FlashInfer PCIe IPC all-reduce is enabled for this worker.

    Enabled when the stock ``VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`` switch is
    on, OR when ``MERLIN_INKLING2_PCIE_IPC_AR=1`` and the active model config
    is Inkling 2. With no bound config the Inkling switch alone enables
    nothing: workers build their communicators under the bound config, so an
    unbound caller is never an Inkling worker.
    """
    import vllm.envs as envs

    if envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:
        return True
    if not inkling2_pcie_ipc_requested() or vllm_config is None:
        return False
    return is_inkling2_config(getattr(vllm_config, "model_config", None))


def estimate_ipc_bar1_bytes(
    max_numel: int, element_size: int, world_size: int
) -> int:
    """Conservative BAR1 bytes needed per rank for PCIe IPC peer mappings."""
    workspace_bytes = int(max_numel) * int(element_size) * int(world_size) * 4
    return max(_MIN_IPC_BAR1_BYTES, workspace_bytes)


def _cuda_pci_bus_id(device_index: int) -> str | None:
    """Format the CUDA device's PCI domain:bus:device.0 BDF string if known."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(device_index)
        domain = getattr(props, "pci_domain_id", None)
        bus = getattr(props, "pci_bus_id", None)
        dev = getattr(props, "pci_device_id", None)
        if domain is None or bus is None or dev is None:
            return None
        return f"{int(domain):04x}:{int(bus):02x}:{int(dev):02x}.0"
    except Exception:  # noqa: BLE001 -- unavailable on CPU/non-CUDA hosts
        return None


def read_bar1_bytes(
    device_index: int,
    pci_bus_id: str | None = None,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> int | None:
    """Read Linux sysfs BAR1 aperture size in bytes, or None if unavailable."""
    bdf = pci_bus_id if pci_bus_id is not None else _cuda_pci_bus_id(device_index)
    if not bdf:
        return None
    resource_path = sysfs_root / bdf.lower() / "resource"
    try:
        lines = resource_path.read_text(encoding="utf-8").splitlines()
        if len(lines) <= _BAR1_RESOURCE_INDEX:
            return None
        parts = lines[_BAR1_RESOURCE_INDEX].split()
        if len(parts) < 2:
            return None
        start = int(parts[0], 16)
        end = int(parts[1], 16)
    except (OSError, ValueError):
        return None
    if end <= start:
        return None
    return end - start + 1


def bar1_sufficient(
    device_index: int,
    required_bytes: int,
    pci_bus_id: str | None = None,
    sysfs_root: Path = Path("/sys/bus/pci/devices"),
) -> bool:
    """True when BAR1 is unknown (non-Linux/virtualized) or >= required_bytes."""
    bar1 = read_bar1_bytes(
        device_index, pci_bus_id=pci_bus_id, sysfs_root=sysfs_root
    )
    if bar1 is None:
        return True
    return bar1 >= int(required_bytes)
