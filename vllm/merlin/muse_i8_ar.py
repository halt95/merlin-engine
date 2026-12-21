# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 Merlin project
"""Symmetric TP=2 PCIe P2P posted-write per-128 INT8 All-Reduce.

Targets PCIe-bandwidth-bound TP=2 all-reduces (e.g. PCIe Gen4 x8 PHB pairs
on sm_86) when ``MERLIN_MUSE_I8_AR=1`` (strict 0/1, default off).

Numerics & TP-rank symmetry
---------------------------
Each rank quantizes its local BF16 partial sum in groups of 128 elements to
symmetric ``int8`` with an ``fp16`` scale (``scale = max(|x|) / 127``), posts
the 1-byte/elem payload directly to the peer's CUDA IPC ring buffer, waits for
the peer's posted payload via acquire/release system-scope flags, and sums
**``Q(local) + Q(peer)``** in fp32 before casting back to BF16.

Quantizing-dequantizing ``local`` in registers inside the receive kernel costs
no extra PCIe traffic and guarantees **bit-identical** outputs across both TP
ranks (since fp32 addition is strictly commutative), preventing rank drift.

Safety & CUDA graphs
--------------------
* Fixed persistent grid ``FIXED_CTAS = 82`` (1 wave per RTX 3090 SM) across
  every shape ``M >= 64`` using contiguous block slabs per CTA so per-CTA
  ``epoch[pid]`` counters advance in exact lockstep on both ranks for
  arbitrary dynamic/captured shapes.
* ``NUM_SLOTS = 4`` ring buffer (``55.4 MiB/GPU`` for ``2048 * 6656`` elems);
  ranks cannot drift past 1 epoch because each receive waits on the peer's send,
  so ``slot(e)`` is strictly idle before ``e + 4`` reuses it.
* L1-bypassed ``.cg`` loads on reused ring slots + ``MAX_SPINS`` trap guard.
* ``torch.library.custom_op`` registration keeps ``torch.compile`` and CUDA
  graph capture completely clean.
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.merlin.envs import read_registered
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV = "MERLIN_MUSE_I8_AR"
GROUP_SIZE = 128
GROUPS_PER_BLK = 32
FIXED_CTAS = 82
NUM_WARPS = 8
NUM_SLOTS = 4
MAX_ELEMS = 2048 * 6656
MAX_GROUPS = MAX_ELEMS // GROUP_SIZE
MIN_ELEMS = 64 * 6656  # Keep c=1 (M<=16) on exact BF16 CustomAR / FI PCIe IPC.
MAX_SPINS = 200_000_000

DATA_BYTES = NUM_SLOTS * MAX_ELEMS
SCALE_OFF = DATA_BYTES
SCALE_BYTES = NUM_SLOTS * MAX_GROUPS * 2
FLAG_OFF = SCALE_OFF + SCALE_BYTES
FLAG_BYTES = NUM_SLOTS * FIXED_CTAS * 4
TOTAL_BYTES = FLAG_OFF + FLAG_BYTES


class _PeerPtr:
    """Peer-mapped address wrapper accepted by Triton pointer specialization."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, ptr: int, dtype: torch.dtype) -> None:
        self._ptr = int(ptr)
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


@triton.jit
def _st_release_sys_i32(addr, val):
    return tl.inline_asm_elementwise(
        "st.release.sys.global.b32 [$1], $2;\n\tmov.u32 $0, 0;",
        "=r,l,r",
        [addr, val],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _ld_acquire_sys_i32(addr):
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b32 $0, [$1];",
        "=r,l",
        [addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap_i32(addr):
    return tl.inline_asm_elementwise(
        "trap;\n\tmov.u32 $0, 0;",
        "=r,l",
        [addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _i8_ar_send_kernel(
    inp_ptr,
    peer_data_ptr,
    peer_scale_ptr,
    peer_flag_ptr,
    epoch_ptr,
    n_groups,
    GROUP_SIZE_C: tl.constexpr,
    GROUPS_PER_BLK_C: tl.constexpr,
    FIXED_CTAS_C: tl.constexpr,
    MAX_GROUPS_C: tl.constexpr,
    NUM_SLOTS_C: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.load(epoch_ptr + pid) + 1
    slot = e & (NUM_SLOTS_C - 1)
    data_base = peer_data_ptr + slot * MAX_GROUPS_C * GROUP_SIZE_C
    scale_base = peer_scale_ptr + slot * MAX_GROUPS_C

    g_offs_1d = tl.arange(0, GROUPS_PER_BLK_C)
    e_offs = tl.arange(0, GROUP_SIZE_C)[None, :]
    n_blks = (n_groups + GROUPS_PER_BLK_C - 1) // GROUPS_PER_BLK_C
    blks_per_cta = (n_blks + FIXED_CTAS_C - 1) // FIXED_CTAS_C
    b_start = pid * blks_per_cta
    b_end = tl.minimum(b_start + blks_per_cta, n_blks)

    b = b_start
    while b < b_end:
        g_idx_1d = b * GROUPS_PER_BLK_C + g_offs_1d
        g_mask_1d = g_idx_1d < n_groups
        g_idx = g_idx_1d[:, None]
        g_mask = g_mask_1d[:, None]
        x = tl.load(
            inp_ptr + g_idx * GROUP_SIZE_C + e_offs, mask=g_mask, other=0.0
        ).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax * (1.0 / 127.0), 1e-12).to(tl.float16)
        inv = 1.0 / scale.to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(x * inv[:, None])
        q = tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int8)
        tl.store(data_base + g_idx * GROUP_SIZE_C + e_offs, q, mask=g_mask)
        tl.store(scale_base + g_idx_1d, scale, mask=g_mask_1d)
        b += 1

    tl.debug_barrier()
    flag_addr = (peer_flag_ptr + slot * FIXED_CTAS_C + pid).to(tl.int64)
    _st_release_sys_i32(flag_addr, e)


@triton.jit
def _i8_ar_recv_sym_kernel(
    inp_ptr,
    out_ptr,
    local_data_ptr,
    local_scale_ptr,
    local_flag_ptr,
    epoch_ptr,
    n_groups,
    GROUP_SIZE_C: tl.constexpr,
    GROUPS_PER_BLK_C: tl.constexpr,
    FIXED_CTAS_C: tl.constexpr,
    MAX_GROUPS_C: tl.constexpr,
    NUM_SLOTS_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
):
    pid = tl.program_id(0)
    e = tl.load(epoch_ptr + pid) + 1
    slot = e & (NUM_SLOTS_C - 1)
    flag_addr = (local_flag_ptr + slot * FIXED_CTAS_C + pid).to(tl.int64)
    seen = _ld_acquire_sys_i32(flag_addr)
    spins = 0
    while (seen < e) & (spins < MAX_SPINS_C):
        seen = _ld_acquire_sys_i32(flag_addr)
        spins += 1
    if seen < e:
        _trap_i32(flag_addr)

    data_base = local_data_ptr + slot * MAX_GROUPS_C * GROUP_SIZE_C
    scale_base = local_scale_ptr + slot * MAX_GROUPS_C
    g_offs_1d = tl.arange(0, GROUPS_PER_BLK_C)
    e_offs = tl.arange(0, GROUP_SIZE_C)[None, :]
    n_blks = (n_groups + GROUPS_PER_BLK_C - 1) // GROUPS_PER_BLK_C
    blks_per_cta = (n_blks + FIXED_CTAS_C - 1) // FIXED_CTAS_C
    b_start = pid * blks_per_cta
    b_end = tl.minimum(b_start + blks_per_cta, n_blks)

    b = b_start
    while b < b_end:
        g_idx_1d = b * GROUPS_PER_BLK_C + g_offs_1d
        g_mask_1d = g_idx_1d < n_groups
        g_idx = g_idx_1d[:, None]
        g_mask = g_mask_1d[:, None]
        # Bypass L1 on reused ring slots so peer PCIe writes are never stale.
        pq = tl.load(
            data_base + g_idx * GROUP_SIZE_C + e_offs,
            mask=g_mask,
            other=0,
            cache_modifier=".cg",
        ).to(tl.float32)
        ps = tl.load(
            scale_base + g_idx_1d,
            mask=g_mask_1d,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        # Symmetric quantize-dequantize of local partial sum guarantees exact
        # bit-identical results on both TP ranks (IEEE-754 fp32 add commutes).
        lx = tl.load(
            inp_ptr + g_idx * GROUP_SIZE_C + e_offs, mask=g_mask, other=0.0
        ).to(tl.float32)
        lamax = tl.max(tl.abs(lx), axis=1)
        lscale = tl.maximum(lamax * (1.0 / 127.0), 1e-12).to(tl.float16).to(tl.float32)
        linv = 1.0 / lscale
        lq = tl.extra.cuda.libdevice.rint(lx * linv[:, None])
        lq = tl.maximum(tl.minimum(lq, 127.0), -127.0)
        y = lq * lscale[:, None] + pq * ps[:, None]
        tl.store(
            out_ptr + g_idx * GROUP_SIZE_C + e_offs,
            y.to(out_ptr.dtype.element_ty),
            mask=g_mask,
        )
        b += 1

    tl.store(epoch_ptr + pid, e)


def muse_i8_ar_requested() -> bool:
    return bool(read_registered(ENV))


def should_use_muse_i8_ar(
    input_: torch.Tensor,
    *,
    world_size: int,
    disabled: bool,
    min_elems: int = MIN_ELEMS,
) -> bool:
    if disabled or world_size != 2:
        return False
    if not input_.is_cuda or input_.dtype != torch.bfloat16:
        return False
    if not input_.is_contiguous():
        return False
    n = input_.numel()
    return n >= min_elems and (n % GROUP_SIZE) == 0


class MuseI8AllReduce:
    """Persistent TP=2 CUDA IPC posted-write symmetric INT8 all-reduce."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
    ) -> None:
        self.disabled = True
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self._lib: Any = None
        self._local: ctypes.c_void_p | None = None
        self._peer_cptr: ctypes.c_void_p | None = None
        self.epoch: torch.Tensor | None = None

        if self.world_size != 2 or device.type != "cuda":
            return

        from vllm.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
            cudaIpcMemHandle_t,
        )
        from vllm.distributed.device_communicators.custom_all_reduce import (
            _all_ranks_true,
        )

        self._lib = CudaRTLibrary()
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        failed = False
        local_handle: bytes | None = None
        try:
            dev_indices: list[int | None] = [None] * 2
            dist.all_gather_object(dev_indices, int(dev_idx), group=cpu_group)
            peer_dev = dev_indices[1 - self.rank]
            if peer_dev is None or not torch.cuda.can_device_access_peer(
                int(dev_idx), int(peer_dev)
            ):
                logger.warning(
                    "%s: GPU %s cannot access peer GPU %s via P2P; disabled",
                    ENV,
                    dev_idx,
                    peer_dev,
                )
                failed = True
            else:
                with torch.cuda.device(self.device):
                    self._local = self._lib.cudaMalloc(TOTAL_BYTES)
                    self._lib.cudaMemset(self._local, 0, TOTAL_BYTES)
                    torch.cuda.synchronize(self.device)
                    local_handle = bytes(self._lib.cudaIpcGetMemHandle(self._local))
        except Exception as e:  # noqa: BLE001
            logger.warning("%s setup failed on rank %d: %s", ENV, self.rank, e)
            failed = True

        if not _all_ranks_true(cpu_group, not failed):
            self.close()
            return

        assert self._local is not None and local_handle is not None
        handles: list[bytes | None] = [None, None]
        dist.all_gather_object(handles, local_handle, group=cpu_group)

        open_failed = False
        try:
            peer_h = handles[1 - self.rank]
            assert peer_h is not None
            with torch.cuda.device(self.device):
                self._peer_cptr = self._lib.cudaIpcOpenMemHandle(
                    cudaIpcMemHandle_t.from_buffer_copy(peer_h)
                )
        except Exception as e:  # noqa: BLE001
            logger.warning("%s open IPC handle failed on rank %d: %s", ENV, self.rank, e)
            open_failed = True

        if not _all_ranks_true(cpu_group, not open_failed):
            self.close()
            return

        assert self._peer_cptr is not None
        local_addr = int(self._local.value)
        peer_addr = int(self._peer_cptr.value)
        self._local_data = _PeerPtr(local_addr, torch.int8)
        self._local_scale = _PeerPtr(local_addr + SCALE_OFF, torch.float16)
        self._local_flag = _PeerPtr(local_addr + FLAG_OFF, torch.int32)
        self._peer_data = _PeerPtr(peer_addr, torch.int8)
        self._peer_scale = _PeerPtr(peer_addr + SCALE_OFF, torch.float16)
        self._peer_flag = _PeerPtr(peer_addr + FLAG_OFF, torch.int32)
        self.epoch = torch.zeros(
            (FIXED_CTAS,), dtype=torch.int32, device=self.device
        )
        self.disabled = False
        logger.info(
            "%s active on rank %d/%d (%.1f MiB/GPU IPC ring, group=%d, fixed_ctas=%d)",
            ENV,
            self.rank,
            self.world_size,
            TOTAL_BYTES / (1024 * 1024),
            GROUP_SIZE,
            FIXED_CTAS,
        )

    def should_use(self, input_: torch.Tensor) -> bool:
        return should_use_muse_i8_ar(
            input_,
            world_size=self.world_size,
            disabled=self.disabled,
        )

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        assert not self.disabled and self.epoch is not None
        out = torch.empty_like(input_)
        flat_in = input_.view(-1)
        flat_out = out.view(-1)
        total = flat_in.numel()
        for off in range(0, total, MAX_ELEMS):
            end = min(off + MAX_ELEMS, total)
            n_groups = (end - off) // GROUP_SIZE
            src = flat_in[off:end]
            dst = flat_out[off:end]
            _i8_ar_send_kernel[(FIXED_CTAS,)](
                src,
                self._peer_data,
                self._peer_scale,
                self._peer_flag,
                self.epoch,
                n_groups,
                GROUP_SIZE_C=GROUP_SIZE,
                GROUPS_PER_BLK_C=GROUPS_PER_BLK,
                FIXED_CTAS_C=FIXED_CTAS,
                MAX_GROUPS_C=MAX_GROUPS,
                NUM_SLOTS_C=NUM_SLOTS,
                num_warps=NUM_WARPS,
            )
            _i8_ar_recv_sym_kernel[(FIXED_CTAS,)](
                src,
                dst,
                self._local_data,
                self._local_scale,
                self._local_flag,
                self.epoch,
                n_groups,
                GROUP_SIZE_C=GROUP_SIZE,
                GROUPS_PER_BLK_C=GROUPS_PER_BLK,
                FIXED_CTAS_C=FIXED_CTAS,
                MAX_GROUPS_C=MAX_GROUPS,
                NUM_SLOTS_C=NUM_SLOTS,
                MAX_SPINS_C=MAX_SPINS,
                num_warps=NUM_WARPS,
            )
        return out

    def close(self) -> None:
        self.disabled = True
        self.epoch = None
        if self._lib is not None:
            if self._peer_cptr is not None:
                try:
                    self._lib.cudaIpcCloseMemHandle(self._peer_cptr)
                except Exception:  # noqa: BLE001
                    pass
                self._peer_cptr = None
            if self._local is not None:
                try:
                    self._lib.cudaFree(self._local)
                except Exception:  # noqa: BLE001
                    pass
                self._local = None
