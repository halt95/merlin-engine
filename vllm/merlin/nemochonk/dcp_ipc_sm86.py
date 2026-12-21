# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk DCP2 exchanges on peer buffers (lane ``DCP_COMM=ipc``,
``MERLIN_NEMOCHONK_DCP_IPC=1``).

With phase A (``dcp_qfuse_sm86``) a DCP sparse-MQA call makes two exchanges, both
NCCL in the ``a2a2`` arm:

* the indexer's candidate all-gather (``dcp_topk_sm86.dcp_all_gather``), carrying
  the int64 top-k keys and, on the first merge block, the attention query heads;
* the packed output + LSE all-to-all of the a2a combine
  (``vllm/v1/attention/ops/dcp.py::dcp_a2a_lse_reduce``).

With the switch on both run as direct pushes into the peer's memory over CUDA
IPC (PCIe P2P; RTX 3090 cards have no NVLink), with the flag/epoch protocol of the Hy4
staged candidate gather (``hy4_dcp_ipc._hy4_ipc_gather_staged_kernel``). NCCL
stays the fallback per call.

Bitwise equal to the NCCL arms by construction (numerics unchanged):

* the gather is a byte copy: ``[N, *x.shape]`` rank-major, the bytes of
  ``GroupCoordinator.all_gather(x.unsqueeze(0), dim=0)`` (and, for the stock
  query gather, of ``all_gather(q, dim=1)``);
* the combine runs upstream's own a2a kernels around the transport:
  ``_dcp_a2a_pack_send`` into a ``[N, B, H/N, D + 2]`` send buffer, then the
  exchange moves ``send[peer]`` to the peer and keeps ``send[me]``, giving the
  receive buffer ``all_to_all_single`` gives (``recv[r] = send_r[me]``), then
  ``_dcp_a2a_unpack_combine`` (FP32 LSE-weighted sum in rank order, one BF16
  rounding). Same bytes moved, same combine and rounding point.

Protocol (one IPC buffer per rank: flags | gather staging | a2a staging): each
exchange is a fixed grid of ``CTAS`` CTAs; CTA c of call e (its own epoch,
device memory) waits for the peer's ACK of e - 1 (the peer has copied my
previous push out of its staging), stores its keep block to the local output
and its push block into the peer's staging, releases DATA e
(``st.release.sys``), acquires the peer's DATA e (``ld.acquire.sys``), copies
its staging block (``.cg``) into the output, then releases ACK e. Each channel
(gather, a2a) has its own staging, flags and epochs, so the channels interleave
freely; every call needs no chain around it (the Hy4 S3b lifetime, model-checked
in ``tests/merlin_cpu/test_hy4_dcp_ipc_indexer.py`` and here). Epochs and flags
live in device memory and only kernels advance them: graph replays and eager
calls share them, no host value is baked into a graph, no host sync.

Upstream's direct a2a: when the DCP ranks share a node,
``MLADCPManager`` already builds upstream's direct symmetric-memory a2a combine
(``DirectDCPA2AWorkspace``, ``torch.ops._C.direct_dcp_a2a_lse_reduce``: a peer
buffer exchange with no NCCL, PCIe P2P included) and, likewise, the direct query
gather. That is the a2a / a2a2 arms' combine on a single node, so ``install`` keeps both
as built (the output stays the a2a / a2a2 bytes because it is the same call) and
puts only the NCCL candidate all-gather on peer buffers. The packed a2a below
serves the stock NCCL combine only (``VLLM_USE_DIRECT_DCP_A2A=0`` or no shared
node). ``install`` used to require the stock combine and refused the direct one.

Upstream's direct a2a: when the DCP ranks share a node,
``MLADCPManager`` already builds upstream's direct symmetric-memory a2a combine
(``DirectDCPA2AWorkspace``, ``torch.ops._C.direct_dcp_a2a_lse_reduce``: a peer
buffer exchange with no NCCL, PCIe P2P included) and, likewise, the direct query
gather. That is the a2a / a2a2 arms' combine on a single node, so ``install`` keeps both
as built (the output stays the a2a / a2a2 bytes because it is the same call) and
puts only the NCCL candidate all-gather on peer buffers. The packed a2a below
serves the stock NCCL combine only (``VLLM_USE_DIRECT_DCP_A2A=0`` or no shared
node). ``install`` used to require the stock combine and refused the direct one.

Rank symmetry (P0-a): IPC or NCCL is chosen per call from shapes, dtypes and the
fixed capacity only, which are the same on both DCP ranks of a call (the merge
sends padding for a rank with no local keys; the a2a combine sends LSE -inf for
empty-owner rows), so both ranks always take the same transport. Setup is agreed
over the CPU group (``hy4_dcp_ipc.agreed_workspace``); a failure on any rank
leaves every rank on NCCL.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin import hy4_dcp_ipc as H
from vllm.merlin.hy4_dcp_ipc import _next_epoch, _release, _wait
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

IPC_ENV = "MERLIN_NEMOCHONK_DCP_IPC"
WORLD = 2
GATHER_DATA, GATHER_ACK, A2A_DATA, A2A_ACK = 0, 1, 2, 3
NUM_KINDS = 4
CTAS = 16
BLOCK = 1024  # int64 words per CTA iteration
assert CTAS <= H.MAX_CTAS


def ipc_enabled() -> bool:
    """1 = NemoChonk DCP exchanges on peer buffers (set only by the lane's
    ``DCP_COMM=ipc``); unset or 0 = NCCL."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_DCP_IPC)  # IPC_ENV, strict 0/1


@dataclass(frozen=True)
class NckIpcLayout:
    """Byte layout of one rank's IPC buffer (the same on every rank).

    ``gather_words`` / ``a2a_words``: the largest single push (int64 words) the
    gather / a2a channel carries over IPC; larger calls take NCCL."""

    gather_words: int
    a2a_words: int
    world: int = WORLD
    max_tokens: int = 0
    """Decode rows the capacity was sized for (``hy4_dcp_ipc.agreed_workspace``
    logs ``layout.max_tokens`` on install, box FAIL 19:12)."""

    def __post_init__(self) -> None:
        if self.world != WORLD:
            raise ValueError(f"NemoChonk DCP IPC supports world size {WORLD} only")
        if min(self.gather_words, self.a2a_words) < 1:
            raise ValueError(f"NemoChonk DCP IPC layout needs positive sizes: {self}")

    @property
    def flags_off(self) -> int:
        return 0

    @property
    def flags_bytes(self) -> int:
        return H._round_up(NUM_KINDS * H.MAX_CTAS * self.world * 8)

    @property
    def gather_off(self) -> int:
        return self.flags_off + self.flags_bytes

    @property
    def gather_bytes(self) -> int:
        return H._round_up(self.gather_words * 8)

    @property
    def a2a_off(self) -> int:
        return self.gather_off + self.gather_bytes

    @property
    def a2a_bytes(self) -> int:
        return H._round_up(self.a2a_words * 8)

    @property
    def total_bytes(self) -> int:
        return self.a2a_off + self.a2a_bytes


def layout_for(
    max_tokens: int, topk: int, heads: int, head_dim: int, *, combine: bool = True
) -> NckIpcLayout:
    """Capacity for a decode step of up to ``max_tokens`` query rows: the
    candidate keys plus this rank's query heads (phase A) per row, and the
    packed ``[B, H_local, D + 2]`` BF16 output + LSE half for the peer.
    ``combine=False`` (the manager keeps upstream's direct a2a combine): a
    one-word a2a channel that nothing uses."""
    q_words = -(-heads * head_dim * 2 // 8)
    a2a_words = max_tokens * (-(-heads * (head_dim + 2) * 2 // 8)) if combine else 1
    return NckIpcLayout(
        gather_words=max_tokens * (topk + q_words), a2a_words=a2a_words, max_tokens=max_tokens
    )


def slot(kind: int, rank: int) -> int:
    return H.flag_slot(kind, 0, rank, num_kinds=NUM_KINDS)


# ---------------------------------------------------------------- per-call choice
def word_count(x: torch.Tensor) -> int | None:
    """int64 words of a contiguous tensor, None when it does not split into
    whole words (then NCCL). Depends on the shape and dtype only."""
    if not x.is_contiguous():
        return None
    nbytes = x.numel() * x.element_size()
    if nbytes == 0 or nbytes % 8:
        return None
    return nbytes // 8


def gather_reason(x: torch.Tensor, layout: NckIpcLayout) -> str | None:
    """None when this all-gather can take the IPC path."""
    n = word_count(x)
    if n is None:
        return f"{x.dtype} {tuple(x.shape)} is not whole contiguous words"
    if n > layout.gather_words:
        return f"{n} words (cap {layout.gather_words})"
    return None


def combine_reason(
    out: torch.Tensor, lse: torch.Tensor, layout: NckIpcLayout
) -> str | None:
    """None when this out/LSE combine can take the IPC path."""
    if out.ndim != 3 or out.shape[1] % WORLD or out.shape[0] < 1:
        return f"output shape {tuple(out.shape)}"
    if out.dtype != torch.bfloat16:
        return f"output dtype {out.dtype}"
    if lse.ndim != 2 or tuple(lse.shape) != tuple(out.shape[:2]):
        return f"lse shape {tuple(lse.shape)}"
    b, h, d = out.shape
    nbytes = b * (h // WORLD) * (d + 2) * 2
    if nbytes % 8:
        return "packed rows are not whole words"
    if nbytes // 8 > layout.a2a_words:
        return f"{b} tokens (cap {layout.a2a_words} words)"
    return None


def as_words(x: torch.Tensor) -> torch.Tensor:
    """A contiguous tensor's bytes as int64 words (a view when aligned)."""
    b = x.reshape(-1).view(torch.uint8)
    if b.data_ptr() % 8:
        b = b.clone()
    return b.view(torch.int64)


def from_words(words: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``[N, n]`` int64 -> ``[N, *like.shape]`` of ``like.dtype`` (a view)."""
    n = words.shape[0]
    return words.view(torch.uint8).view(like.dtype).view((n,) + tuple(like.shape))


# ---------------------------------------------------------------- device code
@triton.jit
def _nck_ipc_exchange_kernel(
    keep_ptr,
    push_ptr,
    out_ptr,
    stage_ptr,
    peer_stage_ptr,
    epoch_ptr,
    local_flag_addr,
    peer_flag_addr,
    n_elems,
    own_off,
    peer_off,
    data_my_slot,
    data_peer_slot,
    ack_my_slot,
    ack_peer_slot,
    NUM_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
    MAX_EPOCH_C: tl.constexpr,
):
    """Two-rank exchange with its own lifetime (the Hy4 S3b staged protocol):

    1. wait for the peer's ACK of e - 1 (my previous push was copied out);
    2. ``keep`` -> ``out[own_off:]``, ``push`` -> peer staging; release DATA e;
    3. acquire the peer's DATA e; my staging -> ``out[peer_off:]``;
    4. release ACK e (bar.sync first: every thread's staging reads are done).

    An all-gather passes ``keep = push`` (own block); the a2a passes
    ``keep = send[me]``, ``push = send[peer]``. ``out`` is a fresh local
    tensor per call: the peer never writes it."""
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    lanes = tl.arange(0, BLOCK)
    _wait(local_flag_addr, ack_peer_slot, pid, e - 1, WORLD_C, MAX_SPINS_C)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        tl.store(out_ptr + own_off + idx, tl.load(keep_ptr + idx, mask=mask), mask=mask)
        tl.store(peer_stage_ptr + idx, tl.load(push_ptr + idx, mask=mask), mask=mask)
    _release(peer_flag_addr, data_my_slot, pid, e, WORLD_C)
    _wait(local_flag_addr, data_peer_slot, pid, e, WORLD_C, MAX_SPINS_C)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        vals = tl.load(stage_ptr + idx, mask=mask, cache_modifier=".cg")
        tl.store(out_ptr + peer_off + idx, vals, mask=mask)
    _release(peer_flag_addr, ack_my_slot, pid, e, WORLD_C)
    tl.store(epoch_ptr + pid, e)


# ---------------------------------------------------------------- host side
class NckDcpIpcWorkspace:
    """Peer staging, flags and epochs for one DCP group (both channels)."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        layout: NckIpcLayout,
        *,
        fault: str | None = None,
        agree: Callable[[bool], bool] | None = None,
    ) -> None:
        self.layout = layout
        self.buf = H.IpcBuffer(
            cpu_group, rank, world_size, device, layout.total_bytes, NUM_KINDS,
            fault=fault, agree=agree,
        )  # fmt: skip
        self.rank, self.peer, self.device = self.buf.rank, self.buf.peer, self.buf.device
        L, b = layout, self.buf
        self.epochs = b.epochs
        self.stage = {
            GATHER_DATA: b.view(L.gather_off, L.gather_bytes, torch.int64),
            A2A_DATA: b.view(L.a2a_off, L.a2a_bytes, torch.int64),
        }
        self.peer_stage = {
            GATHER_DATA: H._PeerPtr(b.peer_addr + L.gather_off, torch.int64),
            A2A_DATA: H._PeerPtr(b.peer_addr + L.a2a_off, torch.int64),
        }
        self._local_flags = b.local_addr + L.flags_off
        self._peer_flags = b.peer_addr + L.flags_off

    def _exchange(
        self, data: int, keep: torch.Tensor, push: torch.Tensor, n: int
    ) -> torch.Tensor:
        """``[N, n]`` int64, rank-major: ``out[me] = keep``, ``out[peer]`` = the
        peer's push. ``data`` is the channel (GATHER_DATA or A2A_DATA)."""
        ack = data + 1
        out = keep.new_empty((WORLD, n))
        _nck_ipc_exchange_kernel[(CTAS,)](
            keep,
            push,
            out,
            self.stage[data],
            self.peer_stage[data],
            self.epochs[data],
            self._local_flags,
            self._peer_flags,
            n,
            self.rank * n,
            self.peer * n,
            slot(data, self.rank),
            slot(data, self.peer),
            slot(ack, self.rank),
            slot(ack, self.peer),
            NUM_CTAS=CTAS,
            BLOCK=BLOCK,
            WORLD_C=WORLD,
            MAX_SPINS_C=H.MAX_SPINS,
            MAX_EPOCH_C=H.MAX_EPOCH,
            num_warps=H.NUM_WARPS,
        )
        return out

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` -> ``[N, *x.shape]`` rank-major (the bytes of
        ``GroupCoordinator.all_gather(x.unsqueeze(0), dim=0)``)."""
        w = as_words(x)
        return from_words(self._exchange(GATHER_DATA, w, w, w.numel()), x)

    def gather_heads(self, q: torch.Tensor) -> torch.Tensor:
        """``[B, Hl, D]`` -> ``[B, N*Hl, D]`` (``all_gather(q, dim=1)``: the
        same movedim + reshape copy the communicator makes)."""
        g = self.gather(q)
        b, hl, d = q.shape
        return g.movedim(0, 1).reshape(b, WORLD * hl, d)

    def a2a_combine(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``dcp_a2a_lse_reduce`` with the all-to-all on peer buffers: the same
        pack and unpack kernels on the same bytes."""
        from vllm.v1.attention.ops.dcp import (
            _dcp_a2a_lse_pack_dim,
            _dcp_a2a_pack_send,
            _dcp_a2a_unpack_combine,
            _validate_dcp_empty_shard_args,
        )

        b, h, d = partial_output.shape
        hl = h // WORLD
        pack = _dcp_a2a_lse_pack_dim(partial_output.dtype)
        send = torch.empty(
            (WORLD, b, hl, d + pack),
            device=partial_output.device,
            dtype=partial_output.dtype,
        )
        has_mask = _validate_dcp_empty_shard_args(seq_lens, query_start_loc)
        _dcp_a2a_pack_send(
            partial_output,
            partial_lse,
            send,
            seq_lens,
            query_start_loc,
            has_mask=has_mask,
            world_size=WORLD,
            h_per_rank=hl,
            head_dim=d,
            lse_pack_dim=pack,
        )
        words = send.view(WORLD, -1).view(torch.int64)
        n = words.shape[1]
        recv = self._exchange(A2A_DATA, words[self.rank], words[self.peer], n)
        recv = recv.view(partial_output.dtype).view(WORLD, b, hl, d + pack)
        out = torch.empty((b, hl, d), device=recv.device, dtype=recv.dtype)
        out_lse = torch.empty((1, 1), device=recv.device, dtype=recv.dtype)
        _dcp_a2a_unpack_combine(
            recv,
            out,
            out_lse,
            head_dim=d,
            lse_pack_dim=pack,
            return_lse=False,
            is_lse_base_on_e=is_lse_base_on_e,
        )
        return out

    def close(self) -> None:
        self.buf.close()


# ---------------------------------------------------------------- install
_ACTIVE: dict[str, NckDcpIpcWorkspace] = {}
"""The installed workspace per device (one DCP group per worker process)."""


def _describe(fn: Any) -> str:
    """A combine / gather callable's name for the install log."""
    if isinstance(fn, functools.partial):
        return f"partial({_describe(fn.func)})"
    return getattr(fn, "__qualname__", None) or type(fn).__name__


def combine_mode(manager: Any) -> str | None:
    """How ``manager.combine`` exchanges: ``"stock"`` = ``partial(dcp_a2a_lse_reduce)``
    (NCCL all-to-all; the IPC path wraps it), ``"direct"`` = upstream's direct
    symmetric-memory a2a (``MLADCPManager._direct_workspace_combine``: already a
    peer-buffer exchange with no NCCL, built whenever the DCP ranks share a node,
    PCIe P2P included; the IPC path keeps it as it is), None = anything else."""
    from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

    fn = manager.combine
    if not isinstance(fn, functools.partial):
        return None
    if fn.func is dcp_a2a_lse_reduce:
        return "stock"
    direct = getattr(manager, "_direct_workspace_combine", None)
    if getattr(manager, "direct_a2a", None) is not None and direct is not None and fn.func == direct:
        return "direct"
    return None


def query_gather_mode(manager: Any) -> str | None:
    """``"stock"`` = ``_gather_query`` (NCCL all-gather; wrapped), ``"direct"`` =
    upstream's direct symmetric-memory query gather (kept), None = other."""
    qg = manager.query_gather
    if qg == manager._gather_query:
        return "stock"
    direct = getattr(manager, "_direct_workspace_query_gather", None)
    if isinstance(qg, functools.partial) and direct is not None and qg.func == direct:
        return "direct"
    return None


def static_reason(
    manager: Any, *, query_dtype: torch.dtype, output_dtype: torch.dtype
) -> str | None:
    """None when the IPC path can be installed on this ``MLADCPManager``
    (config only: the same answer on every rank)."""
    if manager.group.world_size != WORLD:
        return f"DCP world size {manager.group.world_size} (needs {WORLD})"
    if manager.num_ubatches != 1:
        return "micro-batching (DBO) needs one buffer set per ubatch"
    if not manager.use_a2a:
        return "needs --dcp-comm-backend a2a (the IPC combine is the a2a combine)"
    if combine_mode(manager) is None:
        return (
            f"combine is {_describe(manager.combine)}, neither the stock "
            "dcp_a2a_lse_reduce nor the direct symmetric-memory a2a"
        )
    if query_gather_mode(manager) is None:
        return (
            f"query gather is {_describe(manager.query_gather)}, neither the stock "
            "_gather_query nor the direct symmetric-memory gather"
        )
    if manager.padded_num_heads is not None:
        return "head-padded query storage"
    if query_dtype != torch.bfloat16 or output_dtype != torch.bfloat16:
        return f"dtypes {query_dtype}/{output_dtype} (needs bfloat16)"
    if manager.max_num_tokens < 1:
        return "no decode token budget"
    return None


def install(
    manager: Any,
    *,
    num_heads: int,
    head_dim: int,
    topk: int,
    query_dtype: torch.dtype = torch.bfloat16,
    output_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Make the workspace the candidate gather's and wrap the manager's NCCL
    exchanges (``manager.combine`` / ``manager.query_gather`` when they are the
    stock NCCL ones; upstream's direct symmetric-memory ones already run on peer
    buffers and stay as built); True when installed. Collective over the DCP
    group's CPU group on the first call for a layout (every rank builds the same
    layers in the same order); later layers reuse the cached workspace.

    ``manager.nck_dcp_ipc_reason`` records why it did not install (None when it
    did), for the logs and the pair check."""
    manager.nck_dcp_ipc_reason = "MERLIN_NEMOCHONK_DCP_IPC is not 1"
    if not ipc_enabled():
        return False
    reason = static_reason(manager, query_dtype=query_dtype, output_dtype=output_dtype)
    if reason is not None:
        manager.nck_dcp_ipc_reason = reason
        logger.warning_once("MERLIN_NEMOCHONK_DCP_IPC: NCCL DCP exchanges (%s)", reason)
        return False
    cmode, qmode = combine_mode(manager), query_gather_mode(manager)
    layout = layout_for(
        manager.max_num_tokens, topk, num_heads, head_dim, combine=cmode == "stock"
    )
    ws = H.agreed_workspace(manager.group, manager.device, layout, NckDcpIpcWorkspace)
    if ws is None:
        manager.nck_dcp_ipc_reason = (
            "workspace setup failed on some rank (see the MERLIN_HY4_DCP_IPC warning)"
        )
        logger.warning_once("MERLIN_NEMOCHONK_DCP_IPC: NCCL DCP exchanges (%s)",
                            manager.nck_dcp_ipc_reason)  # fmt: skip
        return False
    if cmode == "stock":
        stock_combine = manager.combine
        manager.combine = make_combine(
            ws, stock_combine, stock_combine.keywords["is_lse_base_on_e"]
        )
    if qmode == "stock":
        manager.query_gather = make_query_gather(ws, manager.query_gather)
    manager.nck_dcp_ipc = ws
    manager.nck_dcp_ipc_reason = None
    _ACTIVE[str(manager.device)] = ws
    logger.info_once(
        "MERLIN_NEMOCHONK_DCP_IPC: candidate gather on peer buffers; combine %s, "
        "query gather %s (%d decode rows, %d bytes per rank)",
        "on peer buffers" if cmode == "stock" else "kept (direct symmetric-memory a2a)",
        "on peer buffers" if qmode == "stock" else "kept (direct symmetric-memory)",
        manager.max_num_tokens,
        layout.total_bytes,
    )
    return True


def active(device: Any) -> NckDcpIpcWorkspace | None:
    return _ACTIVE.get(str(torch.device(device)))


def make_gather(
    ws: NckDcpIpcWorkspace, stock: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The candidate (+ query payload) all-gather: IPC when it fits, else
    ``stock``."""

    def gather(x: torch.Tensor) -> torch.Tensor:
        if gather_reason(x, ws.layout) is None:
            return ws.gather(x)
        return stock(x)

    return gather


def make_query_gather(
    ws: NckDcpIpcWorkspace, stock: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The attention's own query gather (calls phase A did not cover)."""

    def query_gather(query: torch.Tensor) -> torch.Tensor:
        if query.ndim == 3 and gather_reason(query, ws.layout) is None:
            return ws.gather_heads(query)
        return stock(query)

    return query_gather


def make_combine(ws: NckDcpIpcWorkspace, stock: Callable, is_lse_base_on_e: bool):
    def combine(
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if not kwargs and combine_reason(partial_output, partial_lse, ws.layout) is None:
            return ws.a2a_combine(
                partial_output, partial_lse, is_lse_base_on_e, seq_lens, query_start_loc
            )
        return stock(
            partial_output,
            partial_lse,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    return combine
