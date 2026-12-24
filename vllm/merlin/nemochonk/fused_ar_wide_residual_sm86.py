# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Fused SM86 TP2 PCIe IPC all-reduce + wide-residual write/read/RMSNorm (Lever #6b).

Gated by ``MERLIN_NEMOCHONK_FUSED_AR_WIDE=1`` (default off).

Upstream's ``all_reduce_wide_residual.py`` fuses TP all-reduce into the wide
residual write+read+RMSNorm only on Blackwell (SM100) MNNVL via CuTe DSL. On
sm_86 (4x RTX 3090, PCIe P2P, no NVLink), every mixer and dense/MoE FFN boundary
currently runs ``FlashInferPcieIpcAllReduce`` (writing ``[T, 3072]`` BF16 to HBM)
followed by ``_fused_wide_read_rms_norm_kernel`` (re-reading ``[T, 3072]`` BF16
from HBM).

This module reuses Merlin's proven SM86 CUDA IPC peer-buffer protocol
(``vllm/merlin/hy4_dcp_ipc.py``: ``IpcBuffer``, ``st.release.sys`` /
``ld.acquire.sys``, device-resident epochs, double-buffered receive slots
``e & 1``, fixed ``NUM_CTAS = 16``) to fuse the TP2 BF16 all-reduce directly
into the wide-residual write + 1-or-2 RMSNorm reads in a single Triton kernel:

1. Each CTA ``pid in [0, NUM_CTAS)`` pushes its owned partial rows
   ``range(pid, num_tokens, NUM_CTAS)`` into the peer's receive slot
   ``e & 1`` (BF16).
2. ``tl.debug_barrier()`` + ``st.release.sys`` publishes epoch ``e`` to peer;
   ``ld.acquire.sys`` spins until peer publishes epoch ``e``. Because all
   ``NUM_CTAS`` CTAs advance ``e`` in lockstep on every call regardless of
   ``num_tokens``, double-buffering ``e & 1`` is provably WAR-safe across
   varying batch sizes ``1..MAX_TOKENS`` and under CUDA graph capture/replay.
3. Each CTA reads the peer's rows with ``.cg`` bypass, computes the exact
   correctly-rounded TP2 BF16 sum ``_add_rn_f32(own, peer).to(bf16)``
   (matching FlashInfer PCIe IPC rounding at TP2), adds optional
   ``extra_update``, updates all ``NUM_STREAMS`` wide-residual streams in
   registers, and computes 1 or 2 RMSNorm reads with ``enable_fp_fusion=False``
   (bitwise identical to TP2 FlashInfer IPC + ``_fused_wide_read_rms_norm_kernel``).

A non-IPC entrypoint ``fused_ar_wide_reference_kernel_run`` runs the exact same
Triton arithmetic on an explicit ``peer_partial`` tensor so CPU tests can
verify kernel parity under ``TRITON_INTERPRET=1``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_dcp_ipc import (
    ALIGN,
    MAX_EPOCH,
    MAX_SPINS,
    WORLD,
    IpcBuffer,
    SetupFailed,
    _add_rn_f32,
    _next_epoch,
    _PeerPtr,
    _release,
    _round_up,
    _wait,
    flag_slot,
)
from vllm.triton_utils import tl, tldevice, triton

logger = init_logger(__name__)

ENV_NAME = "MERLIN_NEMOCHONK_FUSED_AR_WIDE"
NUM_CTAS = 16
SLOTS = 2
MAX_TOKENS_DEFAULT = 64
NUM_KINDS = 1
KIND_AR = 0


def sm86_fused_ar_wide_enabled() -> bool:
    """Whether SM86 fused TP2 PCIe IPC all-reduce + wide-residual is enabled
    (``MERLIN_NEMOCHONK_FUSED_AR_WIDE=1``, default off)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_FUSED_AR_WIDE)


@dataclass(frozen=True)
class Sm86ArWideLayout:
    """Byte layout of one rank's TP2 fused AR + wide-residual IPC buffer."""

    max_tokens: int
    hidden_size: int
    world: int = WORLD

    def __post_init__(self) -> None:
        if self.world != WORLD:
            raise ValueError(f"SM86 fused AR+wide supports world size {WORLD} only")
        if self.max_tokens < 1 or self.hidden_size < 1:
            raise ValueError(f"Invalid layout dimensions: {self}")

    @property
    def flags_off(self) -> int:
        return 0

    @property
    def flags_bytes(self) -> int:
        return _round_up(NUM_KINDS * NUM_CTAS * self.world * 8, ALIGN)

    @property
    def recv_off(self) -> int:
        return self.flags_off + self.flags_bytes

    @property
    def slot_elems(self) -> int:
        return _round_up(self.max_tokens * self.hidden_size, ALIGN // 2)

    @property
    def slot_bytes(self) -> int:
        return self.slot_elems * 2

    @property
    def recv_bytes(self) -> int:
        return SLOTS * self.slot_bytes

    @property
    def total_bytes(self) -> int:
        return self.recv_off + self.recv_bytes


@triton.jit
def _div_rn(a, b, USE_LIBDEVICE: tl.constexpr):
    if USE_LIBDEVICE:
        return tldevice.div_rn(a, b)
    return a / b


@triton.jit
def _exp(x, USE_LIBDEVICE: tl.constexpr):
    if USE_LIBDEVICE:
        return tldevice.exp(x)
    return tl.exp(x)


@triton.jit
def _rsqrt(x, USE_LIBDEVICE: tl.constexpr):
    if USE_LIBDEVICE:
        return tldevice.rsqrt(x)
    return 1.0 / tl.sqrt(x)


@triton.jit
def _sum_bf16_tp2(own_f32, peer_f32, USE_INLINE_ASM: tl.constexpr):
    if USE_INLINE_ASM:
        s = _add_rn_f32(own_f32, peer_f32)
    else:
        s = own_f32 + peer_f32
    return s.to(tl.bfloat16)


@triton.jit
def _wide_rms_norm_store(
    mix,
    weight_ptr,
    out_ptr,
    row,
    cols,
    mask,
    out_row_stride,
    eps,
    HIDDEN_SIZE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
):
    w = tl.load(weight_ptr + cols, mask=mask, other=0.0)
    x = mix.to(w.dtype).to(tl.float32)
    variance = _div_rn(
        tl.sum(x * x, axis=0), tl.full([], HIDDEN_SIZE, tl.float32), USE_LIBDEVICE
    )
    out = (x * _rsqrt(variance + eps, USE_LIBDEVICE) * w.to(tl.float32)).to(w.dtype)
    if STORE_NORMED:
        tl.store(out_ptr + row * out_row_stride + cols, out, mask=mask)


@triton.jit
def _wide_write_read_body(
    streams_ptr,
    new_streams_ptr,
    update_f32,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit_ptr,
    weight_ptr,
    out_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    row,
    cols,
    mask,
    streams_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out2_row_stride,
    eps,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
):
    upd = update_f32
    if EXTRA_UPDATE:
        upd = upd + tl.load(
            extra_update_ptr + row * extra_update_row_stride + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)

    row_ptr = streams_ptr + row * streams_row_stride
    mix = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x = tl.load(row_ptr + s * HIDDEN_SIZE + cols, mask=mask, other=0.0)
        write = tl.sigmoid(tl.load(write_logit_ptr + s)) * 2.0
        retention = tl.fma(
            tl.sigmoid(-tl.load(retention_logit_ptr + s)), -max_forget, 1.0
        )
        x = tl.fma(upd, write, x.to(tl.float32) * retention).to(x.dtype)
        tl.store(
            new_streams_ptr
            + row * HIDDEN_SIZE * NUM_STREAMS
            + s * HIDDEN_SIZE
            + cols,
            x,
            mask=mask,
        )
        logit = tl.load(read_logit_ptr + s).to(tl.float32)
        factor = _div_rn(
            tl.full([], 1.0, tl.float32),
            1.0 + _exp(-logit, USE_LIBDEVICE),
            USE_LIBDEVICE,
        )
        mix = tl.fma(factor.to(x.dtype).to(tl.float32), x.to(tl.float32), mix)
        if READ2:
            logit2 = tl.load(read_logit2_ptr + s).to(tl.float32)
            factor2 = _div_rn(
                tl.full([], 1.0, tl.float32),
                1.0 + _exp(-logit2, USE_LIBDEVICE),
                USE_LIBDEVICE,
            )
            mix2 = tl.fma(
                factor2.to(x.dtype).to(tl.float32), x.to(tl.float32), mix2
            )

    _wide_rms_norm_store(
        mix,
        weight_ptr,
        out_ptr,
        row,
        cols,
        mask,
        out_row_stride,
        eps,
        HIDDEN_SIZE,
        STORE_NORMED,
        USE_LIBDEVICE,
    )
    if READ2:
        _wide_rms_norm_store(
            mix2,
            weight2_ptr,
            out2_ptr,
            row,
            cols,
            mask,
            out2_row_stride,
            eps2,
            HIDDEN_SIZE,
            STORE_NORMED2,
            USE_LIBDEVICE,
        )


@triton.jit(do_not_specialize=["num_tokens", "my_slot", "peer_slot"])
def _sm86_fused_ar_wide_ipc_kernel(
    partial_ptr,
    recv_ptr,
    peer_recv_ptr,
    epoch_ptr,
    local_flag_addr,
    peer_flag_addr,
    streams_ptr,
    new_streams_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit_ptr,
    weight_ptr,
    out_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    num_tokens,
    partial_row_stride,
    streams_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out2_row_stride,
    slot_elems,
    my_slot,
    peer_slot,
    eps,
    eps2,
    max_forget,
    NUM_CTAS_C: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
    MAX_EPOCH_C: tl.constexpr,
):
    """Single-kernel TP2 PCIe P2P all-reduce + wide-residual write/read/RMSNorm."""
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    slot_off = (e & 1) * slot_elems
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE

    # Phase 1: push this rank's BF16 partial rows directly into peer's slot.
    for row_idx in range(pid, num_tokens, NUM_CTAS_C):
        row = tl.full((), 0, tl.int64) + row_idx
        vals = tl.load(partial_ptr + row * partial_row_stride + cols, mask=mask)
        tl.store(
            peer_recv_ptr + slot_off + row * HIDDEN_SIZE + cols, vals, mask=mask
        )

    _release(peer_flag_addr, my_slot, pid, e, WORLD_C)
    _wait(local_flag_addr, peer_slot, pid, e, WORLD_C, MAX_SPINS_C)

    # Phase 2: exact TP2 BF16 sum + wide-residual write + 1/2 RMSNorm reads.
    for row_idx in range(pid, num_tokens, NUM_CTAS_C):
        row = tl.full((), 0, tl.int64) + row_idx
        own = tl.load(
            partial_ptr + row * partial_row_stride + cols, mask=mask, other=0.0
        ).to(tl.float32)
        peer = tl.load(
            recv_ptr + slot_off + row * HIDDEN_SIZE + cols,
            mask=mask,
            other=0.0,
            cache_modifier=".cg",
        ).to(tl.float32)
        reduced_bf16 = _sum_bf16_tp2(own, peer, USE_INLINE_ASM=True)
        _wide_write_read_body(
            streams_ptr,
            new_streams_ptr,
            reduced_bf16.to(tl.float32),
            extra_update_ptr,
            write_logit_ptr,
            retention_logit_ptr,
            read_logit_ptr,
            weight_ptr,
            out_ptr,
            read_logit2_ptr,
            weight2_ptr,
            out2_ptr,
            row,
            cols,
            mask,
            streams_row_stride,
            extra_update_row_stride,
            out_row_stride,
            out2_row_stride,
            eps,
            eps2,
            max_forget,
            NUM_STREAMS=NUM_STREAMS,
            HIDDEN_SIZE=HIDDEN_SIZE,
            BLOCK_SIZE=BLOCK_SIZE,
            EXTRA_UPDATE=EXTRA_UPDATE,
            STORE_NORMED=STORE_NORMED,
            READ2=READ2,
            STORE_NORMED2=STORE_NORMED2,
            USE_LIBDEVICE=True,
        )

    tl.store(epoch_ptr + pid, e)


@triton.jit(do_not_specialize=["num_tokens"])
def _sm86_fused_ar_wide_local_kernel(
    partial_ptr,
    peer_partial_ptr,
    streams_ptr,
    new_streams_ptr,
    extra_update_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit_ptr,
    weight_ptr,
    out_ptr,
    read_logit2_ptr,
    weight2_ptr,
    out2_ptr,
    num_tokens,
    partial_row_stride,
    peer_row_stride,
    streams_row_stride,
    extra_update_row_stride,
    out_row_stride,
    out2_row_stride,
    eps,
    eps2,
    max_forget,
    NUM_STREAMS: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EXTRA_UPDATE: tl.constexpr,
    STORE_NORMED: tl.constexpr,
    READ2: tl.constexpr,
    STORE_NORMED2: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
):
    """Non-IPC single-device/CPU-interpreter counterpart executing the exact
    same TP2 BF16 sum + wide-residual write/read/RMSNorm math."""
    row = tl.program_id(0).to(tl.int64)
    if row >= num_tokens:
        return
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < HIDDEN_SIZE
    own = tl.load(
        partial_ptr + row * partial_row_stride + cols, mask=mask, other=0.0
    ).to(tl.float32)
    peer = tl.load(
        peer_partial_ptr + row * peer_row_stride + cols, mask=mask, other=0.0
    ).to(tl.float32)
    reduced_bf16 = _sum_bf16_tp2(own, peer, USE_INLINE_ASM=USE_LIBDEVICE)
    _wide_write_read_body(
        streams_ptr,
        new_streams_ptr,
        reduced_bf16.to(tl.float32),
        extra_update_ptr,
        write_logit_ptr,
        retention_logit_ptr,
        read_logit_ptr,
        weight_ptr,
        out_ptr,
        read_logit2_ptr,
        weight2_ptr,
        out2_ptr,
        row,
        cols,
        mask,
        streams_row_stride,
        extra_update_row_stride,
        out_row_stride,
        out2_row_stride,
        eps,
        eps2,
        max_forget,
        NUM_STREAMS=NUM_STREAMS,
        HIDDEN_SIZE=HIDDEN_SIZE,
        BLOCK_SIZE=BLOCK_SIZE,
        EXTRA_UPDATE=EXTRA_UPDATE,
        STORE_NORMED=STORE_NORMED,
        READ2=READ2,
        STORE_NORMED2=STORE_NORMED2,
        USE_LIBDEVICE=USE_LIBDEVICE,
    )


def fused_ar_wide_local(
    partial: torch.Tensor,
    peer_partial: torch.Tensor,
    streams: torch.Tensor,
    extra_update: torch.Tensor | None,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    read_logit: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    store_normed: bool,
    read_logit2: torch.Tensor | None = None,
    weight2: torch.Tensor | None = None,
    eps2: float = 0.0,
    store_normed2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused AR + wide-residual Triton math locally (works on CUDA and
    on CPU with ``TRITON_INTERPRET=1``)."""
    num_tokens, width = streams.shape
    hidden_size = int(weight.shape[0])
    num_streams = width // hidden_size
    read2 = read_logit2 is not None
    if not read2:
        read_logit2, weight2, eps2, store_normed2 = read_logit, weight, eps, False
    assert read_logit2 is not None and weight2 is not None

    new_streams = torch.empty_like(streams, memory_format=torch.contiguous_format)
    out1 = streams.new_empty(
        (num_tokens, hidden_size) if store_normed else (0,), dtype=weight.dtype
    )
    out2 = streams.new_empty(
        (num_tokens, hidden_size) if (read2 and store_normed2) else (0,),
        dtype=weight2.dtype,
    )
    if num_tokens == 0:
        return new_streams, out1, out2

    use_libdevice = (
        partial.is_cuda and os.environ.get("TRITON_INTERPRET") != "1"
    )
    block_size = triton.next_power_of_2(hidden_size)
    _sm86_fused_ar_wide_local_kernel[(num_tokens,)](
        partial,
        peer_partial,
        streams,
        new_streams,
        partial if extra_update is None else extra_update,
        write_logit,
        retention_logit,
        read_logit,
        weight,
        out1 if store_normed else streams,
        read_logit2,
        weight2,
        out2 if (read2 and store_normed2) else streams,
        num_tokens,
        partial.stride(0),
        peer_partial.stride(0),
        streams.stride(0),
        0 if extra_update is None else extra_update.stride(0),
        out1.stride(0) if store_normed else 0,
        out2.stride(0) if (read2 and store_normed2) else 0,
        float(eps),
        float(eps2),
        float(max_forget),
        NUM_STREAMS=num_streams,
        HIDDEN_SIZE=hidden_size,
        BLOCK_SIZE=block_size,
        EXTRA_UPDATE=extra_update is not None,
        STORE_NORMED=store_normed,
        READ2=read2,
        STORE_NORMED2=read2 and store_normed2,
        USE_LIBDEVICE=use_libdevice,
        num_warps=min(max(block_size // 256, 4), 16),
        enable_fp_fusion=False,
    )
    return new_streams, out1, out2


class Sm86FusedArWideWorkspace:
    """Fixed TP2 PCIe P2P peer buffer and device epochs for fused AR+wide."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        layout: Sm86ArWideLayout,
        *,
        fault: str | None = None,
        agree: Callable[[bool], bool] | None = None,
    ) -> None:
        self.layout = layout
        self.buf = IpcBuffer(
            cpu_group,
            rank,
            world_size,
            device,
            layout.total_bytes,
            NUM_KINDS,
            fault=fault,
            agree=agree,
        )
        self.rank = self.buf.rank
        self.peer = self.buf.peer
        self.device = self.buf.device
        self.capacity = layout.max_tokens
        self.hidden_size = layout.hidden_size
        self.recv = self.buf.view(layout.recv_off, layout.recv_bytes, torch.bfloat16)
        self.epochs = self.buf.epochs
        self._peer_recv = _PeerPtr(
            self.buf.peer_addr + layout.recv_off, torch.bfloat16
        )
        self._local_flags = self.buf.local_addr + layout.flags_off
        self._peer_flags = self.buf.peer_addr + layout.flags_off

    def run_into(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        store_normed1: bool,
        read_logit2: torch.Tensor | None,
        gamma2: torch.Tensor | None,
        eps2: float,
        store_normed2: bool,
        new_streams: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor,
    ) -> None:
        num_tokens = int(streams.shape[0])
        hidden_size = int(gamma1.shape[0])
        num_streams = int(streams.shape[1]) // hidden_size
        read2 = read_logit2 is not None
        if not read2:
            read_logit2, gamma2, eps2, store_normed2 = read_logit1, gamma1, eps1, False
        assert read_logit2 is not None and gamma2 is not None
        assert self.epochs is not None
        block_size = triton.next_power_of_2(hidden_size)
        _sm86_fused_ar_wide_ipc_kernel[(NUM_CTAS,)](
            partial,
            self.recv,
            self._peer_recv,
            self.epochs[KIND_AR],
            self._local_flags,
            self._peer_flags,
            streams,
            new_streams,
            partial if extra_update is None else extra_update,
            write_logit,
            retention_logit,
            read_logit1,
            gamma1,
            out1 if store_normed1 else streams,
            read_logit2,
            gamma2,
            out2 if (read2 and store_normed2) else streams,
            num_tokens,
            partial.stride(0),
            streams.stride(0),
            0 if extra_update is None else extra_update.stride(0),
            out1.stride(0) if store_normed1 else 0,
            out2.stride(0) if (read2 and store_normed2) else 0,
            self.layout.slot_elems,
            flag_slot(KIND_AR, 0, self.rank, world=WORLD, num_kinds=NUM_KINDS),
            flag_slot(KIND_AR, 0, self.peer, world=WORLD, num_kinds=NUM_KINDS),
            float(eps1),
            float(eps2),
            float(max_forget),
            NUM_CTAS_C=NUM_CTAS,
            NUM_STREAMS=num_streams,
            HIDDEN_SIZE=hidden_size,
            BLOCK_SIZE=block_size,
            EXTRA_UPDATE=extra_update is not None,
            STORE_NORMED=store_normed1,
            READ2=read2,
            STORE_NORMED2=read2 and store_normed2,
            WORLD_C=WORLD,
            MAX_SPINS_C=MAX_SPINS,
            MAX_EPOCH_C=MAX_EPOCH,
            num_warps=min(max(block_size // 256, 4), 16),
            enable_fp_fusion=False,
        )

    def close(self) -> None:
        self.buf.close()


_SM86_WORKSPACES: dict[tuple[int, int], Sm86FusedArWideWorkspace | None] = {}


def get_or_create_sm86_workspace(
    hidden_size: int, max_tokens: int = MAX_TOKENS_DEFAULT
) -> Sm86FusedArWideWorkspace | None:
    """Build or fetch the TP2 SM86 PCIe IPC fused AR+wide workspace."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.parallel_state import model_parallel_is_initialized

    if not sm86_fused_ar_wide_enabled():
        return None
    if not model_parallel_is_initialized():
        return None
    tp_group = get_tp_group()
    if tp_group.world_size != WORLD:
        return None
    key = (id(tp_group.cpu_group), int(hidden_size))
    if key in _SM86_WORKSPACES:
        return _SM86_WORKSPACES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    layout = Sm86ArWideLayout(max_tokens=max_tokens, hidden_size=int(hidden_size))
    try:
        ws = Sm86FusedArWideWorkspace(
            tp_group.cpu_group,
            tp_group.rank_in_group,
            tp_group.world_size,
            dev,
            layout,
        )
    except SetupFailed:
        logger.warning(
            "SM86 fused AR+wide IPC setup failed on TP2; falling back to "
            "unfused all-reduce + Triton wide-residual.",
            exc_info=True,
        )
        _SM86_WORKSPACES[key] = None
        return None
    _SM86_WORKSPACES[key] = ws
    logger.info(
        "SM86 fused TP2 PCIe IPC all-reduce + wide-residual workspace ready "
        "(rank=%d/%d, hidden=%d, max_tokens=%d, %.2f MiB)",
        ws.rank,
        WORLD,
        ws.hidden_size,
        ws.capacity,
        layout.total_bytes / 2**20,
    )
    return ws


def clear_sm86_workspaces() -> None:
    for ws in _SM86_WORKSPACES.values():
        if ws is not None:
            ws.close()
    _SM86_WORKSPACES.clear()


@dataclass
class DispatchStats:
    """Per-capture or per-eager-step fused all-reduce dispatch counts."""

    fused: int = 0
    fallbacks: dict[str, int] = field(default_factory=dict)
    capturing: bool = False
    num_tokens: int | None = None

    def copy(self) -> DispatchStats:
        return DispatchStats(
            fused=self.fused,
            fallbacks=dict(self.fallbacks),
            capturing=self.capturing,
            num_tokens=self.num_tokens,
        )

    @property
    def fallback_total(self) -> int:
        return sum(self.fallbacks.values())


_CURRENT_DISPATCH = DispatchStats()
_LAST_DISPATCH: DispatchStats | None = None
# One entry per captured graph: a later small graph must not hide an earlier one.
_FINISHED: list[DispatchStats] = []
_SUMMARY_LOGGED = False


def reset_dispatch_counts() -> None:
    """Clear current/last dispatch counts and allow the summary to log again."""
    global _CURRENT_DISPATCH, _LAST_DISPATCH, _SUMMARY_LOGGED
    _CURRENT_DISPATCH = DispatchStats()
    _LAST_DISPATCH = None
    _FINISHED.clear()
    _SUMMARY_LOGGED = False


def begin_dispatch_step(
    *, capturing: bool = False, num_tokens: int | None = None
) -> None:
    """Start counting a new capture or eager step, keeping the previous stats."""
    global _CURRENT_DISPATCH, _LAST_DISPATCH
    if _CURRENT_DISPATCH.fused or _CURRENT_DISPATCH.fallbacks:
        _LAST_DISPATCH = _CURRENT_DISPATCH.copy()
    _CURRENT_DISPATCH = DispatchStats(capturing=capturing, num_tokens=num_tokens)


def record_dispatch(fused: bool, reason: str | None = None) -> None:
    """Record one wide-residual AR site decision during capture or eager run."""
    if fused:
        _CURRENT_DISPATCH.fused += 1
        return
    key = reason or "unknown"
    _CURRENT_DISPATCH.fallbacks[key] = _CURRENT_DISPATCH.fallbacks.get(key, 0) + 1


def end_dispatch_step() -> DispatchStats:
    """Snapshot the active dispatch step as the most recently completed step."""
    global _LAST_DISPATCH
    _LAST_DISPATCH = _CURRENT_DISPATCH.copy()
    if _LAST_DISPATCH.capturing and (_LAST_DISPATCH.fused or _LAST_DISPATCH.fallbacks):
        _FINISHED.append(_LAST_DISPATCH.copy())
    return _LAST_DISPATCH.copy()


def get_dispatch_counts() -> DispatchStats:
    """Return the active step counts if non-empty, else the last completed step."""
    if _CURRENT_DISPATCH.fused or _CURRENT_DISPATCH.fallbacks:
        return _CURRENT_DISPATCH.copy()
    if _LAST_DISPATCH is not None:
        return _LAST_DISPATCH.copy()
    return DispatchStats()


def format_dispatch_summary(stats: DispatchStats | None = None) -> str:
    """Format a single-line fused all-reduce dispatch summary."""
    s = get_dispatch_counts() if stats is None else stats
    total_fb = s.fallback_total
    if total_fb == 0:
        return f"fused all-reduce: {s.fused} sites fused, 0 fell back"
    reasons = ", ".join(f"{k}={v}" for k, v in sorted(s.fallbacks.items()))
    return (
        f"fused all-reduce: {s.fused} sites fused, "
        f"{total_fb} fell back ({reasons})"
    )


def format_capture_summary() -> str | None:
    """One line over every captured graph, or None without captures."""
    if not _FINISHED:
        return None
    groups: dict[tuple[int | None, int, tuple[tuple[str, int], ...]], int] = {}
    for s in _FINISHED:
        key = (s.num_tokens, s.fused, tuple(sorted(s.fallbacks.items())))
        groups[key] = groups.get(key, 0) + 1
    parts = []
    for (tokens, fused, fallbacks), n in sorted(
        groups.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1], kv[0][2])
    ):
        why = f" ({', '.join(f'{k}={v}' for k, v in fallbacks)})" if fallbacks else ""
        parts.append(
            f"{n}x M={tokens}: {fused} fused, {sum(v for _, v in fallbacks)} fell back{why}"
        )
    return "fused all-reduce per captured graph: " + "; ".join(parts)


def log_dispatch_summary_once(*, rank: int | None = None) -> str | None:
    """Log the dispatch summary once per rank when the switch is enabled."""
    global _SUMMARY_LOGGED
    if not sm86_fused_ar_wide_enabled() or _SUMMARY_LOGGED:
        return None
    # The captured graphs come first: on the last PP stage the MTP draft graphs
    # are captured after the target's and hold no wide-residual site, so the
    # last completed step is empty there.
    msg = format_capture_summary()
    if msg is None:
        stats = get_dispatch_counts()
        if stats.fused == 0 and not stats.fallbacks:
            return None
        msg = format_dispatch_summary(stats)
    _SUMMARY_LOGGED = True
    if rank is None:
        from vllm.distributed.parallel_state import (
            get_world_group,
            model_parallel_is_initialized,
        )

        if model_parallel_is_initialized():
            rank = get_world_group().rank
    if rank is not None:
        logger.info("rank %d: %s", rank, msg)
    else:
        logger.info("%s", msg)
    return msg
