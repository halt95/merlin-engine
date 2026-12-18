# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""CUDA P2P IPC AllGather for small-row ``vocab_parallel_argmax``."""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

NUM_SLOTS = 4
MAX_WORLD = 4
MAX_ROWS = 128
# Layout in one cudaMalloc region:
# - DATA: [slot=4, src_rank=4, row=128, col=2] int32 = 16384 bytes
# - FLAGS: [slot=4, src_rank=4] int64 = 128 bytes
DATA_BYTES = NUM_SLOTS * MAX_WORLD * MAX_ROWS * 2 * 4
FLAG_OFF = DATA_BYTES
FLAG_BYTES = NUM_SLOTS * MAX_WORLD * 8
TOTAL_BYTES = 32768
BLOCK_N = MAX_ROWS * 2  # 256 int32s per rank in one CTA
MAX_SPINS = 200_000_000


class _DeviceBytes:
    """Zero-copy ``__cuda_array_interface__`` view onto a ``cudaMalloc`` block."""

    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (int(ptr), False),
            "version": 3,
        }


class _PeerPtr:
    """Peer-mapped address wrapper accepted by Triton pointer specialization."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, ptr: int, dtype: torch.dtype) -> None:
        self._ptr = int(ptr)
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


@triton.jit
def _ld_acquire_sys(addr):
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b64 $0, [$1];",
        "=l,l",
        [addr],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _st_release_sys(addr, value):
    return tl.inline_asm_elementwise(
        "st.release.sys.global.b64 [$1], $2;\n\tmov.u64 $0, 0;",
        "=l,l,l",
        [addr, value],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap(addr):
    return tl.inline_asm_elementwise(
        "trap;\n\tmov.u64 $0, 0;",
        "=l,l",
        [addr],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_peer(flag_addr, target, MAX_SPINS_C: tl.constexpr):
    seen = _ld_acquire_sys(flag_addr)
    spins = 0
    while (seen < target) & (spins < MAX_SPINS_C):
        seen = _ld_acquire_sys(flag_addr)
        spins += 1
    if seen < target:
        _trap(flag_addr)


@triton.jit
def _argmax_ipc_all_gather_kernel(
    pair_ptr,
    out_ptr,
    local_data_ptr,
    epoch_ptr,
    local_flag_addr,
    p0_data_ptr,
    p1_data_ptr,
    p2_data_ptr,
    p3_data_ptr,
    p0_flag_addr,
    p1_flag_addr,
    p2_flag_addr,
    p3_flag_addr,
    rows,
    RANK_C: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_ROWS_C: tl.constexpr,
    BLOCK_N_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
):
    old = tl.load(epoch_ptr)
    e = old + 1
    slot = e & 3

    idx = tl.arange(0, BLOCK_N_C)
    mask = idx < (rows * 2)
    val = tl.load(pair_ptr + idx, mask=mask, other=0)

    r = idx // 2
    c = idx & 1
    out_stride = WORLD_C * 2
    tl.store(out_ptr + r * out_stride + (RANK_C * 2 + c), val, mask=mask)

    src_slot_off = (slot * WORLD_C + RANK_C) * (MAX_ROWS_C * 2)
    if 0 < WORLD_C and 0 != RANK_C:
        tl.store(p0_data_ptr + src_slot_off + idx, val, mask=mask)
    if 1 < WORLD_C and 1 != RANK_C:
        tl.store(p1_data_ptr + src_slot_off + idx, val, mask=mask)
    if 2 < WORLD_C and 2 != RANK_C:
        tl.store(p2_data_ptr + src_slot_off + idx, val, mask=mask)
    if 3 < WORLD_C and 3 != RANK_C:
        tl.store(p3_data_ptr + src_slot_off + idx, val, mask=mask)

    # All threads' P2P stores must retire before releasing the ring slot flag.
    tl.debug_barrier()
    rel_slot_off = (slot * WORLD_C + RANK_C) * 8
    if 0 < WORLD_C and 0 != RANK_C:
        _st_release_sys(p0_flag_addr + rel_slot_off, e)
    if 1 < WORLD_C and 1 != RANK_C:
        _st_release_sys(p1_flag_addr + rel_slot_off, e)
    if 2 < WORLD_C and 2 != RANK_C:
        _st_release_sys(p2_flag_addr + rel_slot_off, e)
    if 3 < WORLD_C and 3 != RANK_C:
        _st_release_sys(p3_flag_addr + rel_slot_off, e)

    for p in tl.static_range(WORLD_C):
        if p != RANK_C:
            _wait_peer(local_flag_addr + (slot * WORLD_C + p) * 8, e, MAX_SPINS_C)

    # Ensure every thread observes peer acquire completion before L1-bypassed loads.
    tl.debug_barrier()
    for p in tl.static_range(WORLD_C):
        if p != RANK_C:
            peer_slot_off = (slot * WORLD_C + p) * (MAX_ROWS_C * 2)
            # Bypass L1 on reused ring slots so peer PCIe writes are never stale.
            p_val = tl.load(
                local_data_ptr + peer_slot_off + idx,
                mask=mask,
                other=0,
                cache_modifier=".cg",
            )
            tl.store(out_ptr + r * out_stride + (p * 2 + c), p_val, mask=mask)

    tl.store(epoch_ptr, e)


class ArgmaxIpcWorkspace:
    """Persistent CUDA P2P IPC ring buffer for one TP group (world_size in {2, 4})."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )
        from vllm.distributed.device_communicators.custom_all_reduce import (
            _all_ranks_true,
        )

        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self._lib = CudaRTLibrary()
        self._local: ctypes.c_void_p | None = None
        self._peer_ptrs: dict[int, ctypes.c_void_p] = {}
        self.raw: torch.Tensor | None = None
        self.epoch: torch.Tensor | None = None

        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        local_handle: bytes | None = None
        peer_addrs: list[int] = [0] * MAX_WORLD
        failed = False

        try:
            dev_indices: list[int | None] = [None] * self.world_size
            dist.all_gather_object(dev_indices, int(dev_idx), group=cpu_group)
            for p, p_dev in enumerate(dev_indices):
                if p == self.rank:
                    continue
                if p_dev is None or not torch.cuda.can_device_access_peer(dev_idx, p_dev):
                    raise RuntimeError(
                        f"no P2P access between cuda:{dev_idx} and cuda:{p_dev}"
                    )

            with torch.cuda.device(self.device):
                self._local = self._lib.cudaMalloc(TOTAL_BYTES)
                self._lib.cudaMemset(self._local, 0, TOTAL_BYTES)
                self._lib.cudaDeviceSynchronize()
                local_handle = bytes(self._lib.cudaIpcGetMemHandle(self._local))
        except Exception as e:
            logger.warning("HY4 argmax IPC setup failed on rank %d: %s", self.rank, e)
            failed = True

        if not _all_ranks_true(cpu_group, not failed):
            self.close()
            raise RuntimeError("ArgmaxIpcWorkspace agreement failed during alloc")

        assert self._local is not None and local_handle is not None
        handles: list[bytes | None] = [None] * self.world_size
        dist.all_gather_object(handles, local_handle, group=cpu_group)

        open_failed = False
        try:
            with torch.cuda.device(self.device):
                for p, h in enumerate(handles):
                    if p == self.rank:
                        peer_addrs[p] = int(self._local.value)
                        continue
                    assert h is not None
                    ptr = self._lib.cudaIpcOpenMemHandle(
                        cudaIpcMemHandle_t.from_buffer_copy(h)
                    )
                    self._peer_ptrs[p] = ptr
                    peer_addrs[p] = int(ptr.value)
        except Exception as e:
            logger.warning("HY4 argmax IPC open handle failed on rank %d: %s", self.rank, e)
            open_failed = True

        if not _all_ranks_true(cpu_group, not open_failed):
            self.close()
            raise RuntimeError("ArgmaxIpcWorkspace agreement failed during open")

        self.local_addr = int(self._local.value)
        self.raw = torch.as_tensor(
            _DeviceBytes(self.local_addr, TOTAL_BYTES), device=self.device
        )
        self.local_data = self.raw[:DATA_BYTES].view(torch.int32)
        self.epoch = torch.zeros((1,), dtype=torch.int64, device=self.device)
        self._local_flag_addr = self.local_addr + FLAG_OFF
        self._peer_data = [
            _PeerPtr(peer_addrs[p] if peer_addrs[p] else self.local_addr, torch.int32)
            for p in range(MAX_WORLD)
        ]
        self._peer_flag_addrs = [
            (peer_addrs[p] + FLAG_OFF) if peer_addrs[p] else self._local_flag_addr
            for p in range(MAX_WORLD)
        ]

    def all_gather(self, pair: torch.Tensor) -> torch.Tensor:
        rows = pair.shape[0]
        src = pair.contiguous()
        out = torch.empty((rows, self.world_size * 2), dtype=torch.int32, device=src.device)
        _argmax_ipc_all_gather_kernel[(1,)](
            src,
            out,
            self.local_data,
            self.epoch,
            self._local_flag_addr,
            self._peer_data[0],
            self._peer_data[1],
            self._peer_data[2],
            self._peer_data[3],
            self._peer_flag_addrs[0],
            self._peer_flag_addrs[1],
            self._peer_flag_addrs[2],
            self._peer_flag_addrs[3],
            rows,
            RANK_C=self.rank,
            WORLD_C=self.world_size,
            MAX_ROWS_C=MAX_ROWS,
            BLOCK_N_C=BLOCK_N,
            MAX_SPINS_C=MAX_SPINS,
            num_warps=4,
        )
        return out

    def close(self) -> None:
        self.raw = None
        self.epoch = None
        close_fn = self._lib.funcs.get("cudaIpcCloseMemHandle")
        with torch.cuda.device(self.device):
            for ptr in self._peer_ptrs.values():
                if ptr is not None and close_fn is not None:
                    close_fn(ptr)
            self._peer_ptrs.clear()
            if self._local is not None:
                self._lib.cudaFree(self._local)
                self._local = None


_WORKSPACES: dict[int, ArgmaxIpcWorkspace | None] = {}
_LOGGED_GROUPS: set[int] = set()


def get_workspace(tp_group: Any, device: torch.device) -> ArgmaxIpcWorkspace | None:
    key = id(tp_group)
    if key in _WORKSPACES:
        return _WORKSPACES[key]
    world_size = getattr(tp_group, "world_size", 1)
    rank = getattr(tp_group, "rank_in_group", 0)
    cpu_group = getattr(tp_group, "cpu_group", None)
    if world_size not in (2, 4) or cpu_group is None:
        _WORKSPACES[key] = None
        return None
    try:
        ws = ArgmaxIpcWorkspace(cpu_group, rank, world_size, device)
    except Exception as e:
        if key not in _LOGGED_GROUPS:
            _LOGGED_GROUPS.add(key)
            logger.warning("HY4 argmax IPC INERT (falling back to NCCL): %s", e)
        _WORKSPACES[key] = None
        return None
    _WORKSPACES[key] = ws
    if key not in _LOGGED_GROUPS:
        _LOGGED_GROUPS.add(key)
        logger.info(
            "HY4 argmax IPC ACTIVE (MERLIN_HY4_ARGMAX_IPC=1): TP=%d rank=%d",
            world_size,
            rank,
        )
    return ws


def argmax_ipc_enabled() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered("MERLIN_HY4_ARGMAX_IPC"))


def warm_argmax_ipc(device: torch.device | None = None) -> None:
    """Initialize IPC workspace and JIT-compile the single Triton kernel at boot."""
    if not argmax_ipc_enabled():
        return
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    dev = device or getattr(tp, "device", None) or torch.device("cuda", torch.cuda.current_device())
    ws = get_workspace(tp, dev)
    if ws is None:
        return
    dummy = torch.zeros((1, 2), dtype=torch.int32, device=dev)
    ws.all_gather(dummy)
    torch.cuda.synchronize(dev)


def _hy4_argmax_ipc_all_gather(pair: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather

    tp = get_tp_group()
    if (
        pair.is_cuda
        and pair.dtype == torch.int32
        and pair.ndim == 2
        and pair.shape[1] == 2
        and pair.shape[0] <= MAX_ROWS
    ):
        ws = get_workspace(tp, pair.device)
        if ws is not None:
            return ws.all_gather(pair)
    return tensor_model_parallel_all_gather(pair, dim=-1)


def _hy4_argmax_ipc_all_gather_fake(pair: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_world_size

    return pair.new_empty((pair.shape[0], get_tensor_model_parallel_world_size() * 2))


direct_register_custom_op(
    op_name="hy4_argmax_ipc_all_gather",
    op_func=_hy4_argmax_ipc_all_gather,
    fake_impl=_hy4_argmax_ipc_all_gather_fake,
)


def maybe_all_gather(pair: torch.Tensor) -> torch.Tensor | None:
    if not argmax_ipc_enabled():
        return None
    from vllm.distributed import get_tensor_model_parallel_world_size

    if (
        get_tensor_model_parallel_world_size() not in (2, 4)
        or not pair.is_cuda
        or pair.dtype != torch.int32
        or pair.ndim != 2
        or pair.shape[1] != 2
    ):
        return None
    return torch.ops.vllm.hy4_argmax_ipc_all_gather(pair)
