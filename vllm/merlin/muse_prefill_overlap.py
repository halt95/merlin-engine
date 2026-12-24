# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: TP2 prefill all-reduce overlapped on copy engines with
row-halves between undivided attentions (``MERLIN_MUSE_PREFILL_OVERLAP``,
strict 0/1, default off).

Design:

* Attention runs ONCE over the entire undivided chunk ``[0:T]``, using the
  chunk's exact KV slot mappings, block tables, positions, prefix hits, and
  sliding windows. No request can ever read KV that another half has not
  written yet.
* Everything between two attentions is strictly row-wise independent and runs
  in two halves ``A = [0:mid]`` and ``B = [mid:T]`` (``mid = T // 2``):

    compute: o_A  o_B  | [wait 1A] MLP_A | [wait 1B] MLP_B | [wait 2A] qkvg_A | [wait 2B] qkvg_B | attn [0:T]
    copy:         1A     1B                2A                2B

* Each half's all-reduce uses a double-buffered CUDA copy-engine peer write
  (``cudaMemcpyAsync`` + stream memory ops, zero SMs consumed on the copy
  stream), with a dedicated ``ack_stream`` for ``empty`` flags so the
  wait/signal dependency graph is strictly acyclic (deadlock-free).
* Decode and verify steps (``T < MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS``,
  default 1024), CUDA graph captures, and PP > 1 never take this path:
  ``MuseGlimmerModel`` keeps its exact compiled graph, AOT cache key, and
  decode CUDA graphs unchanged.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Protocol

import torch

from vllm.logger import init_logger
from vllm.merlin import muse_rope_once
from vllm.merlin.muse_glimmer_kernels import fused_gemma_block_end

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_PREFILL_OVERLAP"
MIN_TOKENS_ENV = "MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS"

_NUM_SLOTS = 2
_FULL_OFFSETS = (0, 8)
_EMPTY_OFFSETS = (16, 24)
_STAGE_FULL_OFFSETS = (32, 40)
_STAGE_EMPTY_OFFSETS = (48, 56)
_DATA_OFFSET = 256


class CopyEngineUnavailable(RuntimeError):
    """Copy-engine TP2 all-reduce cannot run in this configuration."""


@dataclass(slots=True)
class _ExchangeHandle:
    slot: int
    seq: int
    local: torch.Tensor
    nbytes: int
    shape: tuple[int, ...]
    dtype: torch.dtype


class HalfExchangeTransport(Protocol):
    """Async half-chunk TP2 all-reduce interface (copy-engine GPU or CPU mock)."""

    def begin_exchange(self, partial: torch.Tensor, slot: int) -> _ExchangeHandle: ...

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor: ...

    def close(self) -> None: ...


def _cuda_check(result: Any) -> Any:
    err, *rest = result if isinstance(result, tuple) else (result,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed with status {err}")
    return rest[0] if len(rest) == 1 else rest


def _device_bytes(ptr: int, nbytes: int) -> torch.Tensor:
    cai = dict(shape=(nbytes,), typestr="|u1", data=(ptr, False), version=3)
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


def _wait_flag(stream: torch.cuda.Stream, addr: int, at_least: int) -> None:
    from cuda.bindings import driver as cu

    _cuda_check(
        cu.cuStreamWaitValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(at_least),
            int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ),
        )
    )


def _write_local_flag(stream: torch.cuda.Stream, addr: int, value: int) -> None:
    from cuda.bindings import driver as cu

    _cuda_check(
        cu.cuStreamWriteValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(value),
            0,
        )
    )


def _memcpy_async(
    dst: int, src: int, nbytes: int, stream: torch.cuda.Stream
) -> None:
    from cuda.bindings import runtime as cudart

    _cuda_check(
        cudart.cudaMemcpyAsync(
            dst,
            src,
            nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDefault,
            stream.cuda_stream,
        )
    )


def _write_remote_flag(
    stream: torch.cuda.Stream, peer_addr: int, value: int, local_staging: int
) -> None:
    """Write ``value`` into ``peer_addr`` over the same DMA copy engine stream
    as the payload copy so PCIe posted-write ordering holds without NVLink."""
    _write_local_flag(stream, local_staging, value)
    _memcpy_async(peer_addr, local_staging, 8, stream)


class CopyEngineTP2AllReduce:
    """Double-buffered zero-SM copy-engine all-reduce between two P2P GPUs.

    Layout of each rank's IPC-shared buffer (256-byte aligned data regions):
      * ``[0..15]``   ``full[0], full[1]`` (uint64, written by peer after copy)
      * ``[16..31]``  ``empty[0], empty[1]`` (uint64, written by peer after read)
      * ``[32..63]``  local 8-byte staging words for remote flag DMA writes
      * ``[256..]``   two contiguous ``slot_bytes`` receive buffers
    """

    def __init__(
        self,
        max_half_rows: int,
        hidden_size: int,
        element_size: int = 2,
        timeout_s: float = 30.0,
    ) -> None:
        from cuda.bindings import driver as cu
        from vllm import _custom_ops as ops
        from vllm.distributed import get_tp_group
        from vllm.distributed.device_communicators.all_reduce_utils import (
            gpu_p2p_access_check,
        )

        if not torch.cuda.is_available():
            raise CopyEngineUnavailable(f"{SWITCH}=1 requires CUDA GPUs")
        tp_group = get_tp_group()
        if tp_group.world_size != 2:
            raise CopyEngineUnavailable(
                f"{SWITCH}=1 supports TP2 only (got tp_size={tp_group.world_size})"
            )
        if max_half_rows < 1 or hidden_size < 1 or element_size < 1:
            raise ValueError(
                f"invalid buffer sizing: max_half_rows={max_half_rows}, "
                f"hidden_size={hidden_size}, element_size={element_size}"
            )

        self.rank = int(tp_group.rank_in_group)
        self.peer = 1 - self.rank
        self.timeout_s = float(timeout_s)
        self.max_half_rows = int(max_half_rows)
        self.slot_bytes = (
            (max_half_rows * hidden_size * element_size + 255) // 256
        ) * 256
        self.total_bytes = _DATA_OFFSET + _NUM_SLOTS * self.slot_bytes
        self._closed = False
        self._local_ptr: int = 0
        self._peer_ptr: int = 0

        local_dev = int(torch.cuda.current_device())
        memops_ok = True
        memops_err = ""
        try:
            dev = _cuda_check(cu.cuDeviceGet(local_dev))
            attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
            if not _cuda_check(cu.cuDeviceGetAttribute(attr, dev)):
                memops_ok = False
                memops_err = f"GPU {local_dev} lacks 64-bit stream memory ops"
        except Exception as exc:
            memops_ok = False
            memops_err = str(exc)

        cap_info: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            cap_info, (local_dev, memops_ok, memops_err), group=tp_group.cpu_group
        )
        for r_idx, (_, ok, err) in enumerate(cap_info):
            if not ok:
                raise CopyEngineUnavailable(
                    f"{SWITCH}=1: rank {r_idx} unavailable: {err}"
                )

        peer_dev = int(cap_info[self.peer][0])
        local_p2p = bool(
            gpu_p2p_access_check(local_dev, peer_dev)
            and gpu_p2p_access_check(peer_dev, local_dev)
        )
        p2p_info: list[Any] = [None, None]
        torch.distributed.all_gather_object(
            p2p_info, local_p2p, group=tp_group.cpu_group
        )
        if not all(p2p_info):
            raise CopyEngineUnavailable(
                f"{SWITCH}=1 requires bidirectional CUDA P2P between GPUs "
                f"{local_dev} and {peer_dev}"
            )

        self._local_ptr, local_handle = ops.allocate_shared_buffer_and_handle(
            self.total_bytes
        )
        handles: list[Any] = [None, None]
        try:
            torch.distributed.all_gather_object(
                handles, local_handle, group=tp_group.cpu_group
            )
            self._peer_ptr = int(ops.open_mem_handle(handles[self.peer]))
            torch.distributed.barrier(group=tp_group.cpu_group)
        except Exception:
            self.close()
            raise

        self._recv_bytes = (
            _device_bytes(self._local_ptr + _DATA_OFFSET, self.slot_bytes),
            _device_bytes(
                self._local_ptr + _DATA_OFFSET + self.slot_bytes, self.slot_bytes
            ),
        )
        self.copy_stream = torch.cuda.Stream()
        self.ack_stream = torch.cuda.Stream()
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event())
        self._read_done_events = (torch.cuda.Event(), torch.cuda.Event())
        self._seq = [0, 0]
        atexit.register(self.close)

    def _slot_offset(self, slot: int) -> int:
        return _DATA_OFFSET + slot * self.slot_bytes

    def begin_exchange(self, partial: torch.Tensor, slot: int) -> _ExchangeHandle:
        if self._closed:
            raise RuntimeError("CopyEngineTP2AllReduce is closed")
        if slot not in (0, 1):
            raise ValueError(f"slot must be 0 or 1, got {slot}")
        src = partial.contiguous()
        nbytes = src.nbytes
        if nbytes > self.slot_bytes:
            raise ValueError(
                f"half tensor ({nbytes} B) exceeds copy-engine slot ({self.slot_bytes} B)"
            )
        seq = self._seq[slot] + 1
        self._seq[slot] = seq
        compute_stream = torch.cuda.current_stream()
        ready = self._ready_events[slot]
        ready.record(compute_stream)
        src.record_stream(self.copy_stream)

        self.copy_stream.wait_event(ready)
        if seq > 1:
            _wait_flag(self.copy_stream, self._local_ptr + _EMPTY_OFFSETS[slot], seq - 1)
        if nbytes > 0:
            _memcpy_async(
                self._peer_ptr + self._slot_offset(slot),
                int(src.data_ptr()),
                nbytes,
                self.copy_stream,
            )
        _write_remote_flag(
            self.copy_stream,
            self._peer_ptr + _FULL_OFFSETS[slot],
            seq,
            self._local_ptr + _STAGE_FULL_OFFSETS[slot],
        )
        return _ExchangeHandle(
            slot=slot,
            seq=seq,
            local=src,
            nbytes=nbytes,
            shape=tuple(src.shape),
            dtype=src.dtype,
        )

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("CopyEngineTP2AllReduce is closed")
        slot, seq = handle.slot, handle.seq
        compute_stream = torch.cuda.current_stream()
        _wait_flag(compute_stream, self._local_ptr + _FULL_OFFSETS[slot], seq)
        if handle.nbytes == 0:
            reduced = handle.local.clone()
        else:
            peer_view = (
                self._recv_bytes[slot][: handle.nbytes]
                .view(handle.dtype)
                .view(handle.shape)
            )
            reduced = handle.local + peer_view
        read_done = self._read_done_events[slot]
        read_done.record(compute_stream)
        self.ack_stream.wait_event(read_done)
        _write_remote_flag(
            self.ack_stream,
            self._peer_ptr + _EMPTY_OFFSETS[slot],
            seq,
            self._local_ptr + _STAGE_EMPTY_OFFSETS[slot],
        )
        return reduced

    def wait_step_complete(self, timeout_s: float | None = None) -> None:
        """Bounded host wait for all queued copy-engine work on this rank."""
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        deadline = time.monotonic() + limit
        while not ev.query():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{SWITCH}: TP2 copy-engine exchange timed out after {limit:.2f}s"
                )
            time.sleep(0.0005)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._peer_ptr:
            try:
                from vllm.distributed.device_communicators.cuda_wrapper import (
                    CudaRTLibrary,
                )

                CudaRTLibrary().cudaIpcCloseMemHandle(ctypes.c_void_p(self._peer_ptr))
            except Exception:
                pass
            self._peer_ptr = 0
        if self._local_ptr:
            try:
                from vllm import _custom_ops as ops

                ops.free_shared_buffer(self._local_ptr)
            except Exception:
                pass
            self._local_ptr = 0


class InProcessPairTransport:
    """Two-rank in-process transport exercising the exact 2-slot ``full``/``empty``
    protocol with real timeouts for CPU unit tests."""

    class _Shared:
        def __init__(self, timeout_s: float) -> None:
            self.timeout_s = timeout_s
            self.lock = threading.Lock()
            self.cond = threading.Condition(self.lock)
            self.full = [[0, 0], [0, 0]]
            self.empty = [[0, 0], [0, 0]]
            self.recv: list[list[torch.Tensor | None]] = [[None, None], [None, None]]

    def __init__(self, shared: _Shared, rank: int, copy_delay_s: float = 0.0) -> None:
        self._shared = shared
        self.rank = rank
        self.peer = 1 - rank
        self.copy_delay_s = float(copy_delay_s)
        self._seq = [0, 0]

    @classmethod
    def create_pair(
        cls,
        timeout_s: float = 5.0,
        copy_delay_s: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[InProcessPairTransport, InProcessPairTransport]:
        shared = cls._Shared(timeout_s=timeout_s)
        return (
            cls(shared, 0, copy_delay_s[0]),
            cls(shared, 1, copy_delay_s[1]),
        )

    def _wait_until(self, predicate, what: str) -> None:
        deadline = time.monotonic() + self._shared.timeout_s
        with self._shared.cond:
            while not predicate():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"InProcessPairTransport rank {self.rank} timed out waiting for {what}"
                    )
                self._shared.cond.wait(timeout=remaining)

    def begin_exchange(self, partial: torch.Tensor, slot: int) -> _ExchangeHandle:
        if slot not in (0, 1):
            raise ValueError(f"slot must be 0 or 1, got {slot}")
        src = partial.contiguous().clone()
        seq = self._seq[slot] + 1
        self._seq[slot] = seq
        if seq > 1:
            self._wait_until(
                lambda: self._shared.empty[self.rank][slot] >= seq - 1,
                f"empty[slot={slot}] >= {seq - 1}",
            )
        if self.copy_delay_s > 0:
            time.sleep(self.copy_delay_s)
        with self._shared.cond:
            self._shared.recv[self.peer][slot] = src.clone()
            self._shared.full[self.peer][slot] = seq
            self._shared.cond.notify_all()
        return _ExchangeHandle(
            slot=slot,
            seq=seq,
            local=src,
            nbytes=src.nbytes,
            shape=tuple(src.shape),
            dtype=src.dtype,
        )

    def finish_exchange(self, handle: _ExchangeHandle) -> torch.Tensor:
        slot, seq = handle.slot, handle.seq
        self._wait_until(
            lambda: self._shared.full[self.rank][slot] >= seq,
            f"full[slot={slot}] >= {seq}",
        )
        with self._shared.cond:
            peer_tensor = self._shared.recv[self.rank][slot]
            assert peer_tensor is not None
            peer_copy = peer_tensor.clone()
            self._shared.empty[self.peer][slot] = seq
            self._shared.cond.notify_all()
        return handle.local + peer_copy

    def close(self) -> None:
        pass


@contextlib.contextmanager
def _local_reduce_view(layers: Sequence[Any]) -> Iterator[None]:
    """Temporarily disable internal TP all-reduce on ``o_proj`` and ``down_proj``
    so each row-half runs its own overlapped copy-engine exchange. Restores every
    flag unconditionally on exit (including aborted requests / exceptions)."""
    saved: list[tuple[Any, bool]] = []
    try:
        for layer in layers:
            for proj in (layer.self_attn.o_proj, layer.mlp.down_proj):
                if hasattr(proj, "reduce_results"):
                    saved.append((proj, bool(proj.reduce_results)))
                    proj.reduce_results = False
        yield
    finally:
        for proj, prev in saved:
            proj.reduce_results = prev


def _attn_block_end(
    layer: Any, attn_out: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if getattr(layer, "_fuse_block_end", False):
        return fused_gemma_block_end(
            attn_out,
            residual,
            layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.variance_epsilon,
            layer.pre_feedforward_layernorm.weight,
            layer.pre_feedforward_layernorm.variance_epsilon,
        )
    new_residual = residual + layer.post_attention_layernorm(attn_out)
    mlp_in = layer.pre_feedforward_layernorm(new_residual)
    return mlp_in, new_residual


def _mlp_block_end_next(
    layer: Any,
    mlp_out: torch.Tensor,
    residual: torch.Tensor,
    next_input_ln: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    if getattr(layer, "_fuse_block_end", False):
        return fused_gemma_block_end(
            mlp_out,
            residual,
            layer.post_feedforward_layernorm.weight,
            layer.post_feedforward_layernorm.variance_epsilon,
            next_input_ln.weight,
            next_input_ln.variance_epsilon,
        )
    new_hidden = residual + layer.post_feedforward_layernorm(mlp_out)
    next_attn_in = next_input_ln(new_hidden)
    return next_attn_in, new_hidden


class MusePrefillOverlap:
    """TP2 row-halves prefill overlap controller for ``MuseGlimmerForCausalLM``."""

    def __init__(
        self,
        transport: HalfExchangeTransport,
        min_tokens: int,
        max_half_rows: int,
    ) -> None:
        if min_tokens < 2:
            raise ValueError(f"{MIN_TOKENS_ENV} must be >= 2, got {min_tokens}")
        self.transport = transport
        self.min_tokens = int(min_tokens)
        self.max_half_rows = int(max_half_rows)

    def should_overlap(
        self,
        input_ids: torch.Tensor | None,
        inputs_embeds: torch.Tensor | None,
        intermediate_tensors: Any,
    ) -> bool:
        if intermediate_tensors is not None:
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        ref = inputs_embeds if inputs_embeds is not None else input_ids
        if ref is None or ref.ndim < 1:
            return False
        num_tokens = int(ref.shape[0])
        if num_tokens < self.min_tokens:
            return False
        return ((num_tokens + 1) // 2) <= self.max_half_rows

    def forward(
        self,
        model: Any,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        assert intermediate_tensors is None
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = model.embed_input_ids(input_ids)

        cos_sin = None
        if getattr(model, "rope_layer", None) is not None:
            rope = model.layers[model.rope_layer].self_attn.rotary_emb
            cos_sin = muse_rope_once.lookup(rope, positions, hidden_states)

        aux_hidden_states = model._maybe_add_hidden_state(
            [], model.start_layer, hidden_states, None
        )
        tap_layers = frozenset(getattr(model, "aux_hidden_state_layers", ()))

        layers = [model.layers[i] for i in range(model.start_layer, model.end_layer)]
        if not layers:
            hidden_states = model.norm(hidden_states)
            if len(aux_hidden_states) > 0:
                return hidden_states, aux_hidden_states
            return hidden_states

        num_tokens = int(hidden_states.shape[0])
        mid = num_tokens // 2
        h_a = hidden_states[:mid]
        h_b = hidden_states[mid:]

        # Layer 0 input norm + QKVg (no preceding AR to overlap).
        layer0 = layers[0]
        qkvg_a = layer0.self_attn.project_qkvg(layer0.input_layernorm(h_a))
        qkvg_b = layer0.self_attn.project_qkvg(layer0.input_layernorm(h_b))

        with _local_reduce_view(layers):
            for idx, layer in enumerate(layers):
                layer_idx = model.start_layer + idx

                # 1. Undivided attention over the entire [0:T] chunk:
                #    KV writes, prefix hits, multi-request boundaries, images,
                #    and window masks run in one call, identical to stock.
                qkvg = torch.cat([qkvg_a, qkvg_b], dim=0)
                attn_gated = layer.self_attn.attend_from_qkvg(positions, qkvg, cos_sin)

                # 2. o_proj halves + overlapped copy-engine AR1.
                o_a_part, _ = layer.self_attn.o_proj(attn_gated[:mid])
                ex1_a = self.transport.begin_exchange(o_a_part, slot=0)
                o_b_part, _ = layer.self_attn.o_proj(attn_gated[mid:])
                ex1_b = self.transport.begin_exchange(o_b_part, slot=1)

                # 3. Attn block end + MLP halves + overlapped copy-engine AR2.
                o_a = self.transport.finish_exchange(ex1_a)
                mlp_in_a, res_mid_a = _attn_block_end(layer, o_a, h_a)
                mlp_a_part = layer.mlp(mlp_in_a)
                ex2_a = self.transport.begin_exchange(mlp_a_part, slot=0)

                o_b = self.transport.finish_exchange(ex1_b)
                mlp_in_b, res_mid_b = _attn_block_end(layer, o_b, h_b)
                mlp_b_part = layer.mlp(mlp_in_b)
                ex2_b = self.transport.begin_exchange(mlp_b_part, slot=1)

                # 4. MLP block end + next layer's QKVg halves (overlaps AR2B).
                mlp_a = self.transport.finish_exchange(ex2_a)
                if idx + 1 < len(layers):
                    next_layer = layers[idx + 1]
                    next_attn_in_a, h_a = _mlp_block_end_next(
                        layer, mlp_a, res_mid_a, next_layer.input_layernorm
                    )
                    qkvg_a = next_layer.self_attn.project_qkvg(next_attn_in_a)

                    mlp_b = self.transport.finish_exchange(ex2_b)
                    next_attn_in_b, h_b = _mlp_block_end_next(
                        layer, mlp_b, res_mid_b, next_layer.input_layernorm
                    )
                    qkvg_b = next_layer.self_attn.project_qkvg(next_attn_in_b)
                else:
                    h_a = res_mid_a + layer.post_feedforward_layernorm(mlp_a)
                    mlp_b = self.transport.finish_exchange(ex2_b)
                    h_b = res_mid_b + layer.post_feedforward_layernorm(mlp_b)

                if (layer_idx + 1) in tap_layers:
                    tap = torch.cat([h_a, h_b], dim=0)
                    model._maybe_add_hidden_state(
                        aux_hidden_states, layer_idx + 1, tap, None
                    )

        hidden_states = torch.cat([h_a, h_b], dim=0)
        hidden_states = model.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


def maybe_create_prefill_overlap(
    vllm_config: Any,
    model: Any,
) -> MusePrefillOverlap | None:
    """Create ``MusePrefillOverlap`` when ``MERLIN_MUSE_PREFILL_OVERLAP=1``,
    failing closed at startup if the topology cannot run copy-engine overlap."""
    import vllm.envs as envs

    if not envs.MERLIN_MUSE_PREFILL_OVERLAP:
        return None

    from vllm.distributed import (
        get_pp_group,
        get_tensor_model_parallel_world_size,
    )

    tp_size = get_tensor_model_parallel_world_size()
    pp_size = get_pp_group().world_size
    if tp_size != 2:
        raise ValueError(
            f"{SWITCH}=1 supports TP2 only (got tp_size={tp_size})"
        )
    if pp_size != 1:
        raise ValueError(
            f"{SWITCH}=1 supports PP1 only (got pp_size={pp_size})"
        )

    min_tokens = int(envs.MERLIN_MUSE_PREFILL_OVERLAP_MIN_TOKENS)
    if min_tokens < 2:
        raise ValueError(f"{MIN_TOKENS_ENV} must be >= 2, got {min_tokens}")

    sched = getattr(vllm_config, "scheduler_config", None)
    max_batched = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
    if max_batched > 0 and max_batched < min_tokens:
        raise ValueError(
            f"{SWITCH}=1: max_num_batched_tokens ({max_batched}) < "
            f"{MIN_TOKENS_ENV} ({min_tokens}); overlap could never run"
        )
    max_half_rows = (max(max_batched, min_tokens) + 1) // 2
    hidden_size = int(model.config.hidden_size)
    dtype = getattr(vllm_config.model_config, "dtype", torch.bfloat16)
    elem_bytes = torch.empty((), dtype=dtype).element_size()

    transport = CopyEngineTP2AllReduce(
        max_half_rows=max_half_rows,
        hidden_size=hidden_size,
        element_size=elem_bytes,
    )
    logger.info_once(
        "%s=1 active: TP2 copy-engine row-halves overlap from %d tokens "
        "(max_half_rows=%d, %.1f MiB IPC buffer/card, undivided attention)",
        SWITCH,
        min_tokens,
        max_half_rows,
        transport.total_bytes / (1024 * 1024),
    )
    return MusePrefillOverlap(
        transport=transport,
        min_tokens=min_tokens,
        max_half_rows=max_half_rows,
    )
