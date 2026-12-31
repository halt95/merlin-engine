# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""FlashInfer PCIe CUDA-IPC all-reduce integration.

This backend targets small tensor-parallel all-reduces on a single PCIe-only
node.  Its workspace has a stricter lifetime and stream contract than the
existing FlashInfer MNNVL/TRT-LLM all-reduce implementation, so it intentionally
lives behind a separate wrapper and an opt-in environment variable.
"""

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

# vllm#65192
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.merlin import kernel_pins
from vllm.merlin import pcie_ipc_tune_cache
from vllm.merlin.pcie_ipc_cpu_setup import (
    use_cpu_group,
)
from vllm.merlin.envs import read_registered
from vllm.merlin.inkling2_pcie_ipc import (
    bar1_sufficient,
    estimate_ipc_bar1_bytes,
    inkling2_pcie_ipc_requested,
)
from vllm.merlin.latent_ipc import Latent
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

try:
    import flashinfer.comm as flashinfer_comm

    _pcie_ipc_available = hasattr(flashinfer_comm, "PcieIpcAllReduceWorkspace")
except ImportError:
    flashinfer_comm = None  # type: ignore[assignment]
    _pcie_ipc_available = False


# vllm#65192
def _reaches_every_peer(group: ProcessGroup, device: torch.device) -> bool:
    """Whether this rank's GPU has CUDA peer access to every other rank's GPU.

    The IPC workspace maps every peer's buffer, so every ordered pair counts.
    Each rank checks its own outgoing edges against the devices the group
    actually runs on (gathered over ``group``, a CPU group); the caller's MIN
    over the group then covers all pairs. Unlike ``_can_p2p``, this never
    stops at the first peer and never assumes group rank == device index.
    """
    mine = device.index if device.index is not None else torch.cuda.current_device()
    devices: list[Any] = [None] * dist.get_world_size(group)
    dist.all_gather_object(devices, int(mine), group=group)
    try:
        return all(
            torch.cuda.can_device_access_peer(mine, peer)
            for peer in devices
            if peer != mine
        )
    except Exception as error:  # noqa: BLE001 -- a failed probe is "no access"
        logger.warning("CUDA peer-access probe failed: %s", error)
        return False


class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce."""

    cpu_setup = False

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.hidden_dim = 0
        self.dtype: torch.dtype | None = None

        if not _pcie_ipc_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce was requested but this "
                "FlashInfer build does not provide PcieIpcAllReduceWorkspace; "
                "falling back to another all-reduce backend."
            )
            return
        if not current_platform.is_cuda():
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires the CUDA platform."
            )
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        if not all(in_the_same_node_as(tune_group, source_rank=0)):
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires every rank in the TP "
                "group to be on one node."
            )
            return
        # vllm#65192: the IPC
        # workspace maps every peer's buffer, so one rank without CUDA peer
        # access breaks it. Every rank takes the same branch: the verdict is
        # a MIN over the CPU (tune) group, so a partial-P2P layout falls back
        # to the existing all-reduce backends on all ranks together.
        peer_ok = _reaches_every_peer(tune_group, self.device)
        if not _all_ranks_true(tune_group, peer_ok):
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires CUDA peer access "
                "between every pair of TP ranks, but at least one rank "
                "lacks it; falling back to another all-reduce backend."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False
        # Off by default
        self.cpu_setup = use_cpu_group(group, tune_group)

    @property
    def workspace_group(self) -> ProcessGroup:
        """The group FlashInfer's workspace runs its collectives on."""
        return self.tune_group if self.cpu_setup else self.group

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
        extra_widths: Sequence[int] = (),
        tune_fields: dict[str, Any] | None = None,
        max_tokens: int = 0,
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes."""
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
            )
            self.disabled = True
            return

        batches = tuple(sorted({int(size) for size in capture_sizes if size > 0}))
        if not batches:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce has no CUDA Graph capture sizes "
                "to prepare; falling back to another all-reduce backend."
            )
            self.disabled = True
            return

        self.hidden_dim = int(hidden_dim)
        # hidden_dim, then the opt-in extra widths
        self.widths = Latent.widths(self.hidden_dim, extra_widths)
        self.dtype = dtype
        # The workspace holds the largest decode step
        # (max_num_seqs x (K + 1) rows) even when no graph covers it, so an eager step
        # keeps the IPC all-reduce; tuning and graph preparation stay on the capture sizes
        max_numel = max(batches[-1], int(max_tokens)) * self.hidden_dim
        # Inkling opt-in only (the lane's
        # MERLIN_INKLING2_PCIE_IPC_AR): a BAR1 pre-check and a group-wide fallback
        # when the workspace cannot be built. Every other lane keeps the stock
        # path, where a failure raises.
        inkling_fallback = inkling2_pcie_ipc_requested()
        if inkling_fallback:
            # Heuristic floor, read from sysfs; unknown BAR1 passes.
            required_bar1 = estimate_ipc_bar1_bytes(
                max_numel=max_numel,
                element_size=torch.empty((), dtype=dtype).element_size(),
                world_size=self.world_size,
            )
            bar1_ok = bar1_sufficient(self._device_index(), required_bar1)
            if not all(self._gather_tune_group(bar1_ok)):
                logger.warning_once(
                    "FlashInfer PCIe IPC all-reduce requires at least %d bytes of "
                    "BAR1 aperture per rank, but at least one rank has insufficient "
                    "BAR1; falling back to another all-reduce backend.",
                    required_bar1,
                )
                self.disabled = True
                return

        # One load decision per TP
        # group, and a hardware-named cache a mixed-model group can reload.
        tune_cache, _, mixed_group = pcie_ipc_tune_cache.prepare(
            Path(tune_cache),
            self.rank,
            pcie_ipc_tune_cache.device_identity(self._device_index()),
            self._gather_tune_group,
            self._barrier_tune_group,
            # The pinned tactic table
            pin=None
            if tune_fields is None
            else pcie_ipc_tune_cache.PinRequest(
                fields=tune_fields,
                mode=read_registered(pcie_ipc_tune_cache.PINNED_ENV),
                topology=self._topology_profile,
                pack=kernel_pins.active(),
            ),
        )
        # Fallback only on the Inkling opt-in.
        workspace = None
        init_error: Exception | None = None
        try:
            workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
                group=self.workspace_group,
                max_numel=max_numel,
                dtype=dtype,
                tune_batches=batches,
                tune_cache=str(tune_cache),
            )
        except Exception as err:  # noqa: BLE001 - see below
            if not inkling_fallback:
                raise
            # FlashInfer builds the workspace as a staged transaction: a failure
            # in validation, topology or binding raises the same ValueError on
            # every rank (_joint_check), so all ranks reach this gather. A
            # failure inside create_shared_buffer's own collectives is not
            # joint and cannot be repaired here.
            init_error = err

        if inkling_fallback and not all(self._gather_tune_group(init_error is None)):
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce workspace allocation failed "
                "(%s); falling back to another all-reduce backend.",
                init_error or "peer rank failed",
            )
            if workspace is not None:
                try:
                    workspace.destroy()
                except Exception:  # noqa: BLE001
                    pass
            self.workspace = None
            self.disabled = True
            return

        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        # A failure here raises: tune and prepare
        # run their own collectives; a rank catching one would desync its peers.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            list(self.widths),
            dtype=dtype,
            tune_group=self.tune_group,
        )
        pcie_ipc_tune_cache.finish(
            Path(tune_cache), self.rank, mixed_group, self._barrier_tune_group
        )
        # Every capture size at every width
        workspace.prepare(Latent.shapes(batches, self.widths), dtype=dtype)
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, hidden_dim=%d, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            self.hidden_dim,
            dtype,
            max(batches[-1], int(max_tokens)),
        )
        Latent.log(self, batches)

    # CPU-group collectives
    def _device_index(self) -> int:
        index = self.device.index
        return torch.cuda.current_device() if index is None else index

    def _gather_tune_group(self, obj: Any) -> list[Any]:
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj, group=self.tune_group)
        return out

    def _barrier_tune_group(self) -> None:
        dist.barrier(group=self.tune_group)

    # The profile the workspace will
    # resolve (same call, same group), known before the tune file is loaded.
    def _topology_profile(self) -> str:
        from flashinfer.comm.pcie_ipc_topology import resolve_pcie_ipc_profile

        # The workspace's own group
        return resolve_pcie_ipc_profile(self.workspace_group).profile

    def should_use(self, inp: torch.Tensor) -> bool:
        workspace = self.workspace
        return bool(
            not self.disabled
            and workspace is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and Latent.fits(self, inp.shape[1])
            and inp.dtype == self.dtype
            and workspace.supports(inp)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)

    @contextmanager
    def capture(self):
        """Move the single-stream workspace to and from the capture stream."""
        workspace = self.workspace
        if workspace is None:
            yield
            return

        # The caller orders graph capture against normal execution. A device
        # sync makes that assertion explicit before relaxing FlashInfer's
        # single-stream guard. Captured launches themselves are exempt from the
        # guard, while capture warmups execute and bind to the capture stream.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        try:
            yield
        finally:
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()

    def destroy(self) -> None:
        workspace = self.workspace
        if workspace is not None:
            workspace.destroy()
            self.workspace = None


def eager_decode_tokens(vllm_config: Any) -> int:
    """The most tokens one decode step carries: max_num_seqs x (K + 1) draft-verify rows."""
    spec = getattr(vllm_config, "speculative_config", None)
    k = int(getattr(spec, "num_speculative_tokens", 0) or 0) if spec else 0
    return int(vllm_config.scheduler_config.max_num_seqs) * (k + 1)


def pcie_ipc_max_tokens(vllm_config: Any) -> int:
    """Workspace token floor: max of eager_decode_tokens and opt-in
    MERLIN_PCIE_IPC_MAX_TOKENS (0 = off, leaves eager_decode_tokens unchanged)."""
    override = int(read_registered("MERLIN_PCIE_IPC_MAX_TOKENS"))
    return max(eager_decode_tokens(vllm_config), override)


def warmup_flashinfer_pcie_ipc_allreduce(worker: "Worker") -> None:
    """Initialize the TP PCIe IPC backend immediately before graph capture."""
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_root,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    pcie_comm = communicator.fi_pcie_ipc_ar_comm
    if pcie_comm is None or pcie_comm.disabled:
        return
    if worker.vllm_config.parallel_config.use_ubatching:
        logger.warning_once(
            "FlashInfer PCIe IPC all-reduce does not yet support DBO or "
            "multi-ubatch execution; falling back to another backend."
        )
        pcie_comm.disabled = True
        return

    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        return

    # Keyed on the IPC fields only,
    # and tuned with a longer timed window per tactic.
    hidden_dim = worker.model_config.get_hidden_size()
    model_dtype = worker.model_config.dtype
    extra_widths, capture_sizes = Latent.extra_sizes(worker.model_config, capture_sizes)
    key_fields = dict(
        world_size=tp_group.world_size,
        ranks=tp_group.ranks,
        hidden_dim=hidden_dim,
        extra_widths=extra_widths,
        dtype=model_dtype,
        capture_sizes=tuple(capture_sizes),
    )
    tune_cache = pcie_ipc_tune_cache.tune_cache_path(
        flashinfer_autotune_root(), **key_fields
    )
    # setup() tunes in the window.
    with pcie_ipc_tune_cache.robust_tune_context():
        pcie_comm.setup(
            hidden_dim=hidden_dim,
            dtype=model_dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_cache,

            extra_widths=extra_widths,

            tune_fields=pcie_ipc_tune_cache.tune_key_fields(**key_fields),

            max_tokens=pcie_ipc_max_tokens(worker.vllm_config),
        )
