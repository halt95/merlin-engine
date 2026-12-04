# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
'''Pair-aware NVLink all-reduce backend beside FlashInfer PCIe IPC.

Design:
- Default arm for detected NVLink pairs: NCCL with NCCL_P2P_LEVEL=NVL
  (stock numerics; this communicator stays disabled and falls through to PyNccl).
- Opt-in arm behind MERLIN_NVLINK_PAIR_AR=1 (default 0):
  - TP2: reuses our existing guarded FlashInferPcieIpcAllReduce within the pair
    (lazily imported to avoid CUDA init at module import time).
  - TP4 (two disjoint NVLink pairs (0,1) and (2,3)): eagerly builds and warms
    TP-scoped 2-rank PyNcclCommunicator subgroups at __init__ (supporting
    WORLD > TP such as PP/DP without WORLD-scoped dist.new_group), preallocates
    bounded FP32 workspaces before capture, zero unbounded spins, 3-stage
    collective:
      1) FP32 intra-pair reduce within (0,1) and (2,3),
      2) FP32 leader exchange between pair leaders (0,2), single round to dtype,
      3) intra-pair broadcast within (0,1) and (2,3).
- Visible CUDA ordinals are always mapped to physical NVML probes by normalized
  PCI bus ID (never by numeric index) so reordered and subset
  CUDA_VISIBLE_DEVICES layouts resolve accurately.
- All ranks agree on the backend before capture via CPU-group collectives, with
  a synchronized group-wide fallback on any topology, BAR1, alignment, or init
  failure. All state and ran-proof counters are strictly per-group instance,
  and TP4 subgroups are cleanly destroyed in destroy() and on fallback.
'''

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.merlin.inkling2_pcie_ipc import (
    _cuda_pci_bus_id,
    bar1_sufficient,
    estimate_ipc_bar1_bytes,
)
from vllm.merlin.nvlink_topology import (
    BAR1_MIN_MIB,
    NVLINK_PAIR_AR_ENV,
    TRANSPORT_NCCL_NVL,
    TRANSPORT_NCCL_SHM,
    TRANSPORT_PAIR_IPC_AR,
    DeviceProbe,
    build_peer_graph,
    normalize_bus_id,
    nvlink_pair_ar_requested,
    plan_nvlink_topology,
    probe_devices_live,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Hard per-rank cap for preallocated TP4 workspaces (3x FP32 + 1x output dtype).
MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
_NCCL_UID_BYTES = 128


@dataclass(frozen=True)
class BackendDecision:
    '''Synchronized per-group NVLink transport decision made before capture.'''

    world_size: int
    backend: str
    use_pair_ar: bool
    aligned_pairs: tuple[tuple[int, int], ...]
    recommended_device_order: tuple[int, ...]
    reasons: tuple[str, ...]


@dataclass
class RanProof:
    '''Per-group ran-proof counters and tags for GPU box verification.'''

    backend_selected: str = TRANSPORT_NCCL_SHM
    init_agreements: int = 0
    setup_calls: int = 0
    all_reduce_calls: int = 0
    tp2_ipc_calls: int = 0
    tp4_warmup_collectives: int = 0
    tp4_pair_reduce_calls: int = 0
    tp4_leader_exchange_calls: int = 0
    tp4_broadcast_calls: int = 0
    fallback_count: int = 0
    capture_enters: int = 0
    destroy_calls: int = 0
    tags: list[str] = field(default_factory=list)

    def note_tag(self, tag: str) -> None:
        if tag not in self.tags:
            self.tags.append(tag)

    def snapshot(self) -> dict[str, Any]:
        return {
            "backend_selected": self.backend_selected,
            "init_agreements": self.init_agreements,
            "setup_calls": self.setup_calls,
            "all_reduce_calls": self.all_reduce_calls,
            "tp2_ipc_calls": self.tp2_ipc_calls,
            "tp4_warmup_collectives": self.tp4_warmup_collectives,
            "tp4_pair_reduce_calls": self.tp4_pair_reduce_calls,
            "tp4_leader_exchange_calls": self.tp4_leader_exchange_calls,
            "tp4_broadcast_calls": self.tp4_broadcast_calls,
            "fallback_count": self.fallback_count,
            "capture_enters": self.capture_enters,
            "destroy_calls": self.destroy_calls,
            "tags": list(self.tags),
        }


def decide_group_transport(
    rank_probes: Sequence[DeviceProbe],
    *,
    pair_ar_requested_per_rank: Sequence[bool],
    bar1_ok_per_rank: Sequence[bool],
    world_size: int,
    bar1_min_mib: int = BAR1_MIN_MIB,
) -> BackendDecision:
    '''Pure, deterministic group backend decision from all ranks' gathered probes.

    Every rank feeds the exact same gathered inputs into this function, so all
    ranks reach the exact same verdict before CUDA graph capture.
    '''
    reasons: list[str] = []
    if world_size not in _SUPPORTED_WORLD_SIZES:
        return BackendDecision(
            world_size=world_size,
            backend=TRANSPORT_NCCL_SHM,
            use_pair_ar=False,
            aligned_pairs=(),
            recommended_device_order=tuple(p.device_index for p in rank_probes),
            reasons=(f"unsupported world_size={world_size}; supported={_SUPPORTED_WORLD_SIZES}",),
        )
    if len(rank_probes) != world_size:
        return BackendDecision(
            world_size=world_size,
            backend=TRANSPORT_NCCL_SHM,
            use_pair_ar=False,
            aligned_pairs=(),
            recommended_device_order=tuple(p.device_index for p in rank_probes),
            reasons=(f"expected {world_size} rank probes, got {len(rank_probes)}",),
        )

    try:
        graph = build_peer_graph(rank_probes, bar1_min_mib=bar1_min_mib)
    except ValueError as err:
        return BackendDecision(
            world_size=world_size,
            backend=TRANSPORT_NCCL_SHM,
            use_pair_ar=False,
            aligned_pairs=(),
            recommended_device_order=tuple(p.device_index for p in rank_probes),
            reasons=(f"invalid peer graph: {err}",),
        )

    # Verify consecutive rank pairs (0,1) [and (2,3) for TP4] are usable NVLink bridges.
    expected_pairs = tuple((i, i + 1) for i in range(0, world_size, 2))
    aligned = True
    for r0, r1 in expected_pairs:
        b0 = normalize_bus_id(rank_probes[r0].bus_id)
        b1 = normalize_bus_id(rank_probes[r1].bus_id)
        key = (b0, b1) if b0 < b1 else (b1, b0)
        edge = graph.edges.get(key)
        if edge is None or not edge.usable_nvlink_bridge:
            aligned = False
            why = edge.reason if edge is not None else "missing edge"
            reasons.append(f"rank pair ({r0},{r1}) is not a usable NVLink bridge: {why}")

    if not all(bar1_ok_per_rank):
        aligned = False
        reasons.append("at least one rank failed BAR1 sufficiency check")

    if not aligned:
        # Check whether reordering the same devices would form usable pairs.
        replan = plan_nvlink_topology(
            rank_probes,
            tp_size=world_size,
            pp_size=1,
            pair_ar_requested=False,
            bar1_min_mib=bar1_min_mib,
        )
        if replan.usable:
            reasons.append(
                f"NVLink pairs exist but are not aligned to consecutive ranks; "
                f"reorder CUDA_VISIBLE_DEVICES to {','.join(map(str, replan.rank_to_device))}"
            )
            return BackendDecision(
                world_size=world_size,
                backend=TRANSPORT_NCCL_SHM,
                use_pair_ar=False,
                aligned_pairs=(),
                recommended_device_order=replan.rank_to_device,
                reasons=tuple(reasons),
            )
        return BackendDecision(
            world_size=world_size,
            backend=TRANSPORT_NCCL_SHM,
            use_pair_ar=False,
            aligned_pairs=(),
            recommended_device_order=tuple(p.device_index for p in rank_probes),
            reasons=tuple(reasons),
        )

    req_list = [bool(x) for x in pair_ar_requested_per_rank]
    if all(req_list):
        reasons.append(
            f"all {world_size} ranks agreed on {TRANSPORT_PAIR_IPC_AR} ({NVLINK_PAIR_AR_ENV}=1)"
        )
        return BackendDecision(
            world_size=world_size,
            backend=TRANSPORT_PAIR_IPC_AR,
            use_pair_ar=True,
            aligned_pairs=expected_pairs,
            recommended_device_order=tuple(p.device_index for p in rank_probes),
            reasons=tuple(reasons),
        )
    if any(req_list):
        reasons.append(
            f"ranks disagreed on {NVLINK_PAIR_AR_ENV}; falling back to {TRANSPORT_NCCL_NVL} (stock numerics)"
        )
    else:
        reasons.append(
            f"{NVLINK_PAIR_AR_ENV}=0 (default): using {TRANSPORT_NCCL_NVL} inside bridged pairs (stock numerics)"
        )
    return BackendDecision(
        world_size=world_size,
        backend=TRANSPORT_NCCL_NVL,
        use_pair_ar=False,
        aligned_pairs=expected_pairs,
        recommended_device_order=tuple(p.device_index for p in rank_probes),
        reasons=tuple(reasons),
    )


def estimate_tp4_workspace_bytes(max_numel: int, element_size: int) -> int:
    '''Exact byte footprint of the preallocated TP4 buffers per rank.

    Three FP32 staging buffers (local, pair partial, cross-pair sum) plus one
    output-dtype buffer for intra-pair broadcast.
    '''
    return int(max_numel) * (4 * 3 + int(element_size))


class NvlinkPairAllReduce:
    '''Per-group NVLink pair-aware all-reduce communicator.

    Lifecycle mirrors FlashInferPcieIpcAllReduce:
      1. ``__init__`` maps the local visible device by PCI bus ID, agrees
         across all ranks on backend, and for TP4 eagerly creates and warms
         TP-scoped 2-rank PyNcclCommunicator subgroups (supporting WORLD > TP).
      2. ``setup`` preallocates bounded workspaces (or initializes intra-pair
         FlashInfer IPC for TP2) and runs pre-capture dtype warm-up collectives,
         with synchronized fallback on any rank error.
      3. ``should_use`` / ``all_reduce`` / ``capture`` / ``destroy`` operate on
         instance-local state only, with no process-global mutable buffers,
         no unbounded device spins, and explicit subgroup destruction.
    '''

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
        *,
        world_size: int | None = None,
        rank: int | None = None,
        environ: Mapping[str, str] | None = None,
        probe_fn: Callable[[], Sequence[DeviceProbe]] | None = None,
        local_bus_id_fn: Callable[[int], str | None] | None = None,
        gather_fn: Callable[[Any], list[Any]] | None = None,
        all_true_fn: Callable[[bool], bool] | None = None,
        barrier_fn: Callable[[], None] | None = None,
        same_node_fn: Callable[[], bool] | None = None,
        bar1_check_fn: Callable[[int, int], bool] | None = None,
        ipc_comm_factory: Callable[..., Any] | None = None,
        tp4_comm_factory: Callable[[bytes, int, int, torch.device], Any] | None = None,
        unique_id_factory: Callable[[], bytes] | None = None,
        pair_reduce_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        leader_exchange_fn: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        pair_broadcast_fn: Callable[[torch.Tensor], None] | None = None,
        max_workspace_bytes: int = MAX_WORKSPACE_BYTES,
        allow_cpu_for_test: bool = False,
    ) -> None:
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = (
            int(world_size) if world_size is not None else dist.get_world_size(group)
        )
        self.rank = int(rank) if rank is not None else dist.get_rank(group)
        self.pair_id = self.rank // 2
        self.pair_rank = self.rank % 2
        self.is_pair_leader = self.pair_rank == 0
        self.pair_leader_rank = self.pair_id * 2

        self._max_workspace_bytes = int(max_workspace_bytes)
        self._allow_cpu_for_test = bool(allow_cpu_for_test)
        self._probe_fn = probe_fn
        self._local_bus_id_fn = local_bus_id_fn
        self._gather_fn = gather_fn
        self._all_true_fn = all_true_fn
        self._barrier_fn = barrier_fn
        self._same_node_fn = same_node_fn
        self._bar1_check_fn = bar1_check_fn
        self._ipc_comm_factory = ipc_comm_factory
        self._tp4_comm_factory = tp4_comm_factory
        self._unique_id_factory = unique_id_factory
        self._pair_reduce_fn = pair_reduce_fn
        self._leader_exchange_fn = leader_exchange_fn
        self._pair_broadcast_fn = pair_broadcast_fn

        self.ran_proof = RanProof()
        self.decision: BackendDecision | None = None
        self.backend_selected: str = TRANSPORT_NCCL_SHM

        # Per-group owned runtime state (never process-global).
        self._local_bus_id: str | None = None
        self.pair_ipc_comm: Any | None = None
        self.pair_comm: Any | None = None
        self.leader_comm: Any | None = None
        self.hidden_dim: int = 0
        self.dtype: torch.dtype | None = None
        self.max_numel: int = 0
        self._initialized: bool = False
        self._fp32_local: torch.Tensor | None = None
        self._fp32_pair_partial: torch.Tensor | None = None
        self._fp32_cross_partial: torch.Tensor | None = None
        self._out_buf: torch.Tensor | None = None

        if not self._allow_cpu_for_test and not current_platform.is_cuda():
            self._record_fallback(TRANSPORT_NCCL_SHM, "non_cuda_platform")
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            self._record_fallback(TRANSPORT_NCCL_SHM, "unsupported_world_size")
            return
        if not self._check_same_node():
            self._record_fallback(TRANSPORT_NCCL_SHM, "multi_node_group")
            return

        # Strict parse of MERLIN_NVLINK_PAIR_AR (raises ValueError on invalid input).
        local_req = nvlink_pair_ar_requested(environ)
        local_probe = self._local_device_probe()
        if local_probe is not None:
            self._local_bus_id = normalize_bus_id(local_probe.bus_id)
        local_bar1_ok = (
            local_probe is not None
            and (local_probe.bar1_mib is None or local_probe.bar1_mib >= BAR1_MIN_MIB)
        )
        gathered = self._gather_tune_group(
            {
                "rank": self.rank,
                "probe": local_probe,
                "pair_ar_requested": local_req,
                "bar1_ok": local_bar1_ok,
            }
        )
        gathered.sort(key=lambda item: int(item["rank"]))
        if any(item["probe"] is None for item in gathered):
            self._record_fallback(TRANSPORT_NCCL_SHM, "missing_local_probe")
            return

        probes = [item["probe"] for item in gathered]
        reqs = [bool(item["pair_ar_requested"]) for item in gathered]
        bar1s = [bool(item["bar1_ok"]) for item in gathered]

        decision = decide_group_transport(
            probes,
            pair_ar_requested_per_rank=reqs,
            bar1_ok_per_rank=bar1s,
            world_size=self.world_size,
        )
        self.decision = decision
        self.backend_selected = decision.backend
        self.ran_proof.backend_selected = decision.backend
        self.ran_proof.init_agreements += 1
        self.ran_proof.note_tag(f"init_backend:{decision.backend}")

        agreed_enable = self._all_ranks_agree(decision.use_pair_ar)
        if not agreed_enable:
            self.disabled = True
            if decision.backend != TRANSPORT_NCCL_NVL:
                self.ran_proof.fallback_count += 1
            if self.rank == 0:
                logger.info(
                    "NVLink-pair all-reduce group (TP%d): backend=%s (%s).",
                    self.world_size,
                    self.backend_selected,
                    "; ".join(decision.reasons),
                )
            return

        if self.world_size == 4 and self._needs_tp4_subgroups():
            if not self._init_tp4_comms():
                return

        self.disabled = False
        if self.rank == 0:
            logger.info(
                "NVLink-pair all-reduce group (TP%d): armed backend=%s pairs=%s.",
                self.world_size,
                self.backend_selected,
                decision.aligned_pairs,
            )

    @property
    def initialized(self) -> bool:
        return not self.disabled and self._initialized

    def ran_proof_snapshot(self) -> dict[str, Any]:
        return self.ran_proof.snapshot()

    def _needs_tp4_subgroups(self) -> bool:
        return (
            self._pair_reduce_fn is None
            or self._leader_exchange_fn is None
            or self._pair_broadcast_fn is None
        )

    def _record_fallback(self, backend: str, tag: str) -> None:
        self._release_tp4_buffers()
        self.disabled = True
        self._initialized = False
        self.backend_selected = backend
        self.ran_proof.backend_selected = backend
        self.ran_proof.fallback_count += 1
        self.ran_proof.note_tag(f"fallback:{tag}")

    def _device_index(self) -> int:
        idx = self.device.index
        if idx is not None:
            return int(idx)
        if self._allow_cpu_for_test:
            return self.rank
        return int(torch.cuda.current_device())

    def _check_same_node(self) -> bool:
        if self._same_node_fn is not None:
            return bool(self._same_node_fn())
        return all(in_the_same_node_as(self.tune_group, source_rank=0))

    def _gather_tune_group(self, obj: Any) -> list[Any]:
        if self._gather_fn is not None:
            return list(self._gather_fn(obj))
        out: list[Any] = [None] * self.world_size
        dist.all_gather_object(out, obj, group=self.tune_group)
        return out

    def _all_ranks_agree(self, local_ok: bool) -> bool:
        if self._all_true_fn is not None:
            return bool(self._all_true_fn(bool(local_ok)))
        return _all_ranks_true(self.tune_group, bool(local_ok))

    def _barrier_tune_group(self) -> None:
        if self._barrier_fn is not None:
            self._barrier_fn()
            return
        dist.barrier(group=self.tune_group)

    def _local_device_probe(self) -> DeviceProbe | None:
        '''Map the local visible CUDA ordinal to its physical probe by PCI BDF.'''
        probes = list(
            probe_devices_live() if self._probe_fn is None else self._probe_fn()
        )
        if not probes:
            return None
        dev_idx = self._device_index()
        if self._local_bus_id_fn is None and self._allow_cpu_for_test:
            # CPU-only tests without a PCI bus-ID mapper bind by device_index.
            for p in probes:
                if p.device_index == dev_idx:
                    return p
            return None
        bus_fn = (
            _cuda_pci_bus_id if self._local_bus_id_fn is None else self._local_bus_id_fn
        )
        local_bdf = bus_fn(dev_idx)
        if local_bdf is None:
            return None
        try:
            norm_bdf = normalize_bus_id(local_bdf)
        except ValueError:
            return None
        for p in probes:
            try:
                if normalize_bus_id(p.bus_id) == norm_bdf:
                    return p
            except ValueError:
                continue
        return None

    def _check_bar1_bytes(self, required_bytes: int) -> bool:
        if self._bar1_check_fn is not None:
            return bool(self._bar1_check_fn(self._device_index(), required_bytes))
        return bar1_sufficient(
            self._device_index(), required_bytes, pci_bus_id=self._local_bus_id
        )

    def _mint_unique_id(self) -> bytes:
        if self._unique_id_factory is not None:
            uid = bytes(self._unique_id_factory())
            if len(uid) != _NCCL_UID_BYTES:
                raise ValueError(
                    f"expected {_NCCL_UID_BYTES}-byte NCCL unique id, got {len(uid)}"
                )
            return uid
        if self._tp4_comm_factory is not None and self._allow_cpu_for_test:
            return os.urandom(_NCCL_UID_BYTES)
        from vllm.distributed.device_communicators.pynccl_wrapper import (
            NCCL_UNIQUE_ID_BYTES,
            NCCLLibrary,
        )

        uid = bytes(NCCLLibrary().ncclGetUniqueId().internal)
        if len(uid) != NCCL_UNIQUE_ID_BYTES:
            raise RuntimeError(
                f"ncclGetUniqueId returned {len(uid)} bytes, expected {NCCL_UNIQUE_ID_BYTES}"
            )
        return uid

    def _create_tp4_comm(
        self, unique_id_bytes: bytes, *, rank: int, world_size: int
    ) -> Any:
        if self._tp4_comm_factory is not None:
            return self._tp4_comm_factory(
                unique_id_bytes, rank, world_size, self.device
            )
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        return PyNcclCommunicator.from_unique_id_bytes(
            unique_id_bytes,
            rank=rank,
            world_size=world_size,
            device=self.device,
        )

    def _init_tp4_comms(self) -> bool:
        '''Eagerly build and warm TP-scoped 2-rank NCCL communicators at init.

        Unique IDs are exchanged strictly over ``self.tune_group`` (the TP
        group's CPU process group), so WORLD > TP (PP/DP) works without any
        WORLD-scoped ``dist.new_group`` call. Every subgroup runs an eager
        warm-up collective before capture.
        '''
        pair_uid: bytes | None = None
        leader_uid: bytes | None = None
        mint_ok = True
        init_err: Exception | None = None
        try:
            if self.rank == 0:
                pair_uid = self._mint_unique_id()
                leader_uid = self._mint_unique_id()
            elif self.rank == 2:
                pair_uid = self._mint_unique_id()
        except Exception as err:  # noqa: BLE001 -- synchronized fallback across TP group
            init_err = err
            mint_ok = False

        gathered = self._gather_tune_group(
            {
                "rank": self.rank,
                "pair_uid": pair_uid,
                "leader_uid": leader_uid,
                "mint_ok": mint_ok,
            }
        )
        gathered.sort(key=lambda item: int(item["rank"]))
        uids_ok = (
            len(gathered) == 4
            and all(bool(item.get("mint_ok")) for item in gathered)
            and isinstance(gathered[0].get("pair_uid"), (bytes, bytearray))
            and isinstance(gathered[0].get("leader_uid"), (bytes, bytearray))
            and isinstance(gathered[2].get("pair_uid"), (bytes, bytearray))
        )
        if not self._all_ranks_agree(uids_ok):
            logger.warning_once(
                "NVLink-pair TP4 subgroup UID rendezvous failed (%s); falling back to %s.",
                init_err or "peer failed to mint NCCL unique ID",
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp4_comm_init_failed")
            return False

        my_pair_uid = bytes(
            gathered[0]["pair_uid"] if self.pair_id == 0 else gathered[2]["pair_uid"]
        )
        my_leader_uid = (
            bytes(gathered[0]["leader_uid"]) if self.is_pair_leader else None
        )

        # Stage A: build and eagerly warm the two 2-rank intra-pair communicators.
        local_pair_ok = False
        try:
            comm = self._create_tp4_comm(
                my_pair_uid, rank=self.pair_rank, world_size=2
            )
            if comm is not None and not getattr(comm, "disabled", False):
                self.pair_comm = comm
                warm_in = torch.zeros((1,), dtype=torch.float32, device=self.device)
                warm_out = torch.empty((1,), dtype=torch.float32, device=self.device)
                self.pair_comm.all_reduce(warm_in, out_tensor=warm_out)
                self.ran_proof.tp4_warmup_collectives += 1
                self.pair_comm.broadcast(warm_out, src=0)
                self.ran_proof.tp4_warmup_collectives += 1
                if not self._allow_cpu_for_test:
                    torch.accelerator.synchronize(self.device)
                local_pair_ok = True
        except Exception as err:  # noqa: BLE001 -- synchronized fallback
            init_err = err
            local_pair_ok = False

        if not self._all_ranks_agree(local_pair_ok):
            logger.warning_once(
                "NVLink-pair TP4 pair communicator init failed (%s); falling back to %s.",
                init_err or "peer rank pair comm failed",
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp4_comm_init_failed")
            return False

        # Stage B: build and eagerly warm the 2-rank leader communicator on ranks (0, 2).
        local_leader_ok = True
        if self.is_pair_leader:
            local_leader_ok = False
            try:
                assert my_leader_uid is not None
                lcomm = self._create_tp4_comm(
                    my_leader_uid, rank=self.pair_id, world_size=2
                )
                if lcomm is not None and not getattr(lcomm, "disabled", False):
                    self.leader_comm = lcomm
                    warm_in = torch.zeros((1,), dtype=torch.float32, device=self.device)
                    warm_out = torch.empty((1,), dtype=torch.float32, device=self.device)
                    self.leader_comm.all_reduce(warm_in, out_tensor=warm_out)
                    self.ran_proof.tp4_warmup_collectives += 1
                    if not self._allow_cpu_for_test:
                        torch.accelerator.synchronize(self.device)
                    local_leader_ok = True
            except Exception as err:  # noqa: BLE001 -- synchronized fallback
                init_err = err
                local_leader_ok = False

        if not self._all_ranks_agree(local_leader_ok):
            logger.warning_once(
                "NVLink-pair TP4 leader communicator init failed (%s); falling back to %s.",
                init_err or "leader comm failed",
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp4_comm_init_failed")
            return False

        self.ran_proof.note_tag("init_ok:tp4_subgroups_warmed")
        return True

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path | None = None,
        extra_widths: Sequence[int] = (),
        tune_fields: dict[str, Any] | None = None,
    ) -> None:
        '''Preallocate bounded workspaces and agree on fallback before capture.'''
        if self.disabled or self._initialized:
            return
        self.ran_proof.setup_calls += 1

        batches = tuple(sorted({int(s) for s in capture_sizes if int(s) > 0}))
        local_shape_ok = (
            dtype in _SUPPORTED_DTYPES
            and int(hidden_dim) > 0
            and bool(batches)
        )
        if not self._all_ranks_agree(local_shape_ok):
            self._record_fallback(TRANSPORT_NCCL_NVL, "unsupported_setup_shape")
            return

        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        max_width = max((self.hidden_dim, *(int(w) for w in extra_widths)))
        self.max_numel = batches[-1] * max_width
        elem_size = torch.empty((), dtype=dtype).element_size()

        # Check BAR1 aperture across every rank before allocating IPC/pair state.
        req_bar1 = estimate_ipc_bar1_bytes(
            max_numel=self.max_numel,
            element_size=elem_size,
            world_size=2,
        )
        if not self._all_ranks_agree(self._check_bar1_bytes(req_bar1)):
            logger.warning_once(
                "NVLink-pair all-reduce: insufficient BAR1 on at least one rank "
                "(need %d bytes); falling back to %s.",
                req_bar1,
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "bar1_insufficient")
            return

        if self.world_size == 2:
            self._setup_tp2(
                batches=batches,
                tune_cache=tune_cache,
                extra_widths=extra_widths,
                tune_fields=tune_fields,
            )
        else:
            self._setup_tp4(elem_size=elem_size)

    def _setup_tp2(
        self,
        *,
        batches: tuple[int, ...],
        tune_cache: Path | None,
        extra_widths: Sequence[int],
        tune_fields: dict[str, Any] | None,
    ) -> None:
        ipc_comm: Any | None = None
        local_ok = False
        init_err: Exception | None = None
        try:
            if self._ipc_comm_factory is not None:
                ipc_comm = self._ipc_comm_factory(
                    group=self.group,
                    tune_group=self.tune_group,
                    device=self.device,
                )
            else:
                from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
                    FlashInferPcieIpcAllReduce,
                )

                ipc_comm = FlashInferPcieIpcAllReduce(
                    group=self.group,
                    tune_group=self.tune_group,
                    device=self.device,
                )
            if not getattr(ipc_comm, "disabled", True):
                ipc_comm.setup(
                    hidden_dim=self.hidden_dim,
                    dtype=self.dtype,
                    capture_sizes=batches,
                    tune_cache=tune_cache or Path("nvlink_pair_tp2.json"),
                    extra_widths=extra_widths,
                    tune_fields=tune_fields,
                )
                local_ok = bool(getattr(ipc_comm, "initialized", False))
        except Exception as err:  # noqa: BLE001 -- synchronized fallback across group
            init_err = err
            local_ok = False

        if not self._all_ranks_agree(local_ok):
            if ipc_comm is not None:
                try:
                    ipc_comm.destroy()
                except Exception:  # noqa: BLE001
                    pass
            logger.warning_once(
                "NVLink-pair TP2 IPC setup failed (%s); falling back to %s.",
                init_err or "peer rank failed",
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp2_ipc_setup_failed")
            return

        self.pair_ipc_comm = ipc_comm
        self._initialized = True
        self.ran_proof.note_tag("setup_ok:tp2_pair_ipc")

    def _setup_tp4(self, *, elem_size: int) -> None:
        ws_bytes = estimate_tp4_workspace_bytes(self.max_numel, elem_size)
        if not self._all_ranks_agree(ws_bytes <= self._max_workspace_bytes):
            logger.warning_once(
                "NVLink-pair TP4 workspace (%d bytes) exceeds bounded cap (%d bytes); "
                "falling back to %s.",
                ws_bytes,
                self._max_workspace_bytes,
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp4_workspace_cap")
            return

        local_ok = True
        init_err: Exception | None = None
        try:
            if self._needs_tp4_subgroups():
                if self.pair_comm is None or (
                    self.is_pair_leader and self.leader_comm is None
                ):
                    local_ok = False

            if local_ok:
                # Preallocate bounded per-group workspaces once before graph capture.
                alloc_dev = self.device
                self._fp32_local = torch.empty(
                    (self.max_numel,), dtype=torch.float32, device=alloc_dev
                )
                self._fp32_pair_partial = torch.empty(
                    (self.max_numel,), dtype=torch.float32, device=alloc_dev
                )
                self._fp32_cross_partial = torch.empty(
                    (self.max_numel,), dtype=torch.float32, device=alloc_dev
                )
                self._out_buf = torch.empty(
                    (self.max_numel,), dtype=self.dtype, device=alloc_dev
                )

                # Run one eager 1-element warm-up collective on each active
                # subgroup using the real preallocated buffers and target dtype
                # before capture_model() enters cudaStreamBeginCapture.
                if self._needs_tp4_subgroups():
                    self._fp32_local[:1].zero_()
                    self._out_buf[:1].zero_()
                    if self._pair_reduce_fn is None:
                        assert self.pair_comm is not None
                        self.pair_comm.all_reduce(
                            self._fp32_local[:1],
                            out_tensor=self._fp32_pair_partial[:1],
                        )
                        self.ran_proof.tp4_warmup_collectives += 1
                    if self.is_pair_leader and self._leader_exchange_fn is None:
                        assert self.leader_comm is not None
                        self.leader_comm.all_reduce(
                            self._fp32_pair_partial[:1],
                            out_tensor=self._fp32_cross_partial[:1],
                        )
                        self.ran_proof.tp4_warmup_collectives += 1
                    if self._pair_broadcast_fn is None:
                        assert self.pair_comm is not None
                        self.pair_comm.broadcast(self._out_buf[:1], src=0)
                        self.ran_proof.tp4_warmup_collectives += 1
                    if not self._allow_cpu_for_test:
                        torch.accelerator.synchronize(self.device)
        except Exception as err:  # noqa: BLE001 -- synchronized fallback
            init_err = err
            local_ok = False

        if not self._all_ranks_agree(local_ok):
            logger.warning_once(
                "NVLink-pair TP4 setup failed (%s); falling back to %s.",
                init_err or "subgroup or workspace unavailable",
                TRANSPORT_NCCL_NVL,
            )
            self._record_fallback(TRANSPORT_NCCL_NVL, "tp4_setup_failed")
            return

        self._initialized = True
        self.ran_proof.note_tag("setup_ok:tp4_fp32_pair_leader_bcast")

    def _release_tp4_buffers(self) -> None:
        destroyed_any = False
        if self.leader_comm is not None:
            try:
                self.leader_comm.destroy()
            except Exception:  # noqa: BLE001
                pass
            finally:
                self.leader_comm = None
                destroyed_any = True
        if self.pair_comm is not None:
            try:
                self.pair_comm.destroy()
            except Exception:  # noqa: BLE001
                pass
            finally:
                self.pair_comm = None
                destroyed_any = True
        if destroyed_any:
            self.ran_proof.note_tag("tp4_subgroups_destroyed")
        self._fp32_local = None
        self._fp32_pair_partial = None
        self._fp32_cross_partial = None
        self._out_buf = None

    def should_use(self, inp: torch.Tensor) -> bool:
        if self.disabled or not self._initialized:
            return False
        if not (self._allow_cpu_for_test or inp.is_cuda):
            return False
        if not inp.is_contiguous() or inp.dim() != 2 or inp.dtype != self.dtype:
            return False
        if inp.numel() == 0 or inp.numel() > self.max_numel:
            return False
        if self.world_size == 2:
            return bool(
                self.pair_ipc_comm is not None and self.pair_ipc_comm.should_use(inp)
            )
        if self._needs_tp4_subgroups():
            if self.pair_comm is None or (
                self.is_pair_leader and self.leader_comm is None
            ):
                return False
        return (
            self._fp32_local is not None
            and self._fp32_pair_partial is not None
            and self._fp32_cross_partial is not None
            and self._out_buf is not None
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        '''Execute the pair-aware NVLink all-reduce using bounded workspaces.'''
        assert self.initialized, "NvlinkPairAllReduce.all_reduce called before setup"
        self.ran_proof.all_reduce_calls += 1
        if self.world_size == 2:
            assert self.pair_ipc_comm is not None
            self.ran_proof.tp2_ipc_calls += 1
            self.ran_proof.note_tag("exec:tp2_pair_ipc")
            return self.pair_ipc_comm.all_reduce(inp)
        return self._all_reduce_tp4(inp)

    def _all_reduce_tp4(self, inp: torch.Tensor) -> torch.Tensor:
        assert self._fp32_local is not None
        assert self._fp32_pair_partial is not None
        assert self._fp32_cross_partial is not None
        assert self._out_buf is not None

        n = inp.numel()
        local_f32 = self._fp32_local[:n]
        pair_f32 = self._fp32_pair_partial[:n]
        cross_f32 = self._fp32_cross_partial[:n]
        out_slice = self._out_buf[:n]

        # Stage 1: exact upcast to FP32 and intra-pair NVLink reduction.
        local_f32.copy_(inp.reshape(-1))
        if self._pair_reduce_fn is not None:
            self._pair_reduce_fn(local_f32, pair_f32)
        else:
            assert self.pair_comm is not None
            self.pair_comm.all_reduce(local_f32, out_tensor=pair_f32)
        self.ran_proof.tp4_pair_reduce_calls += 1
        self.ran_proof.note_tag("exec:tp4_fp32_pair_reduce")

        # Stage 2: FP32 leader exchange across the two pairs, single round to dtype.
        if self.is_pair_leader:
            if self._leader_exchange_fn is not None:
                self._leader_exchange_fn(pair_f32, cross_f32)
            else:
                assert self.leader_comm is not None
                self.leader_comm.all_reduce(pair_f32, out_tensor=cross_f32)
            out_slice.copy_(cross_f32)
            self.ran_proof.tp4_leader_exchange_calls += 1
            self.ran_proof.note_tag("exec:tp4_leader_exchange")

        # Stage 3: intra-pair NVLink broadcast of the rounded result.
        if self._pair_broadcast_fn is not None:
            self._pair_broadcast_fn(out_slice)
        else:
            assert self.pair_comm is not None
            self.pair_comm.broadcast(out_slice, src=0)
        self.ran_proof.tp4_broadcast_calls += 1
        self.ran_proof.note_tag("exec:tp4_pair_broadcast")

        return out_slice.view_as(inp).clone()

    @contextmanager
    def capture(self):
        '''Graph-capture lifecycle guard mirroring FlashInferPcieIpcAllReduce.'''
        self.ran_proof.capture_enters += 1
        self.ran_proof.note_tag("capture_entered")
        if self.disabled or not self._initialized:
            yield
            return
        if self.world_size == 2 and self.pair_ipc_comm is not None:
            with self.pair_ipc_comm.capture():
                yield
            return
        if not self._allow_cpu_for_test:
            torch.accelerator.synchronize(self.device)
        try:
            yield
        finally:
            if not self._allow_cpu_for_test:
                torch.accelerator.synchronize(self.device)

    def destroy(self) -> None:
        self.ran_proof.destroy_calls += 1
        if self.pair_ipc_comm is not None:
            try:
                self.pair_ipc_comm.destroy()
            finally:
                self.pair_ipc_comm = None
        self._release_tp4_buffers()
        self._initialized = False


def warmup_nvlink_pair_allreduce(worker: "Worker") -> None:
    '''Initialize the TP NVLink pair-aware backend immediately before graph capture.'''
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.merlin import pcie_ipc_tune_cache
    from vllm.merlin.latent_ipc import Latent
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        flashinfer_autotune_root,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    nvlink_comm = getattr(communicator, "nvlink_pair_ar_comm", None)
    if nvlink_comm is None or nvlink_comm.disabled:
        return
    if worker.vllm_config.parallel_config.use_ubatching:
        logger.warning_once(
            "NVLink-pair all-reduce does not support DBO/ubatching; falling back."
        )
        nvlink_comm.destroy()
        nvlink_comm.disabled = True
        return
    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        return

    hidden_dim = worker.model_config.get_hidden_size()
    model_dtype = worker.model_config.dtype
    extra_widths = Latent.extra(worker.model_config.hf_text_config)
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
    with pcie_ipc_tune_cache.robust_tune_context():
        nvlink_comm.setup(
            hidden_dim=hidden_dim,
            dtype=model_dtype,
            capture_sizes=capture_sizes,
            tune_cache=tune_cache,
            extra_widths=extra_widths,
            tune_fields=pcie_ipc_tune_cache.tune_key_fields(**key_fields),
        )
