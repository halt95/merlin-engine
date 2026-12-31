# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""PCIe IPC all-reduce setup over the CPU group.

FlashInfer's ``PcieIpcAllReduceWorkspace`` runs every collective on the group it
is given: object gathers and barriers to set up, and a few small all-reduces
(tuning, and one agreement per new shape). On the TP ``device_group`` the first
of them creates a torch NCCL communicator that nothing else uses (76 MiB per
card measured on four RTX 3090). The all-reduce itself goes over IPC buffers
and needs no communicator, so with ``MERLIN_PCIE_IPC_CPU_SETUP=1`` the
workspace is given the gloo CPU group instead.

The all-reduces FlashInfer issues there are on device tensors. They are staged
through host memory here, so no gloo device path is used.
"""

from __future__ import annotations

import torch.distributed as dist

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered

logger = init_logger(__name__)

ENV = "MERLIN_PCIE_IPC_CPU_SETUP"


class HostStagedDist:
    """``torch.distributed``, with device-tensor all-reduces on a gloo group
    run on a host copy. Everything else passes through unchanged."""

    def __init__(self, inner):
        self._inner = inner

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def all_reduce(self, tensor, op=None, group=None, async_op=False):
        kwargs = {"group": group, "async_op": async_op}
        if op is not None:
            kwargs["op"] = op
        if (
            tensor.device.type == "cpu"
            or group is None
            or str(self._inner.get_backend(group)) != "gloo"
        ):
            return self._inner.all_reduce(tensor, **kwargs)
        kwargs["async_op"] = False
        host = tensor.cpu()
        self._inner.all_reduce(host, **kwargs)
        tensor.copy_(host)
        return None


def _stage_flashinfer_all_reduces() -> None:
    """Route the two FlashInfer modules that all-reduce on the workspace group."""
    from flashinfer.comm import pcie_ipc_ar, pcie_ipc_tuning

    for module in (pcie_ipc_ar, pcie_ipc_tuning):
        if not isinstance(module.dist, HostStagedDist):
            module.dist = HostStagedDist(module.dist)


def use_cpu_group(group, cpu_group) -> bool:
    """Whether the workspace of ``group`` can live on ``cpu_group``. Off unless
    the switch is on; the two must hold the same ranks in the same order."""
    if not read_registered(ENV):
        return False
    try:
        if str(dist.get_backend(cpu_group)) != "gloo" or list(
            dist.get_process_group_ranks(cpu_group)
        ) != list(dist.get_process_group_ranks(group)):
            raise ValueError("the CPU group is not a gloo group of the same ranks")
        _stage_flashinfer_all_reduces()
    except Exception as error:  # noqa: BLE001 -- keep the device group
        logger.warning_once(
            "%s=1 has no effect: %s. PCIe IPC setup stays on the device group.",
            ENV,
            error,
        )
        return False
    logger.info_once(
        "%s=1: PCIe IPC all-reduce setup runs on the CPU group; "
        "no torch NCCL communicator is created for it.",
        ENV,
    )
    return True
