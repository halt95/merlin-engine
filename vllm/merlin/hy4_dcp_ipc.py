# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 Flash DCP decode collectives on peer buffers (``MERLIN_HY4_DCP_IPC=1``).

Stock, one sparse-MLA layer under DCP2 runs three NCCL collectives on the decode
path (``vllm/v1/attention/ops/dcp.py``):

* ``MLADCPManager._gather_query``: ``group.all_gather(q, dim=1)`` of the local
  query heads (plus the movedim/reshape copy of ``CudaCommunicator.all_gather``);
* ``cp_lse_ag_out_rs`` -> ``_cp_lse_common``: ``group.all_gather(lse, dim=0)``,
  then ``correct_attn_out`` (the Triton ``CorrectAttnCPOutKernel``), then
  ``group.reduce_scatter(out, dim=1)`` (a movedim copy, NCCL ReduceScatter and a
  second movedim copy).

With the switch on, the two all-gathers and the reduce-scatter become pushes
into fixed peer buffers (CUDA IPC, PCIe P2P), the pattern of FlashInfer's
``pcie_ipc`` ``ipc_tp2_remote_push_kernel``: each rank writes its share straight
into its peer's memory, publishes a per-CTA epoch flag, and waits for the
peer's flag. Everything else is the stock code, called as is:
``mask_dcp_empty_shards_`` and ``correct_attn_out`` (same kernel, same inputs).

Bit-identical to stock by construction, for DCP world size 2 only:

* the two gathers are byte copies into the same layout the NCCL gather
  produces (query ``[B, 2*Hl, Dq]`` with rank r's heads at ``r*Hl``; LSE
  ``[2, B, H]`` rank-major);
* the correction is the stock kernel on the stock layout;
* the reduce-scatter of two ranks is one addition per element. NCCL's BF16 sum
  is ``__hadd`` (``fma.rn.bf16 a, 1, b`` on sm_80+): the correctly rounded
  ``a + b``. Here each output is ``cvt.rn.bf16(add.rn.f32(a, b))``: an FP32
  sum of two BF16 values rounded once more to BF16 is the correctly rounded BF16
  sum (FP32 has more than 2p+2 bits for BF16's p = 8, so the double rounding
  is innocuous, subnormals included: both formats share the exponent range and
  ``add.rn.f32`` is written out so nothing flushes). Addition is commutative, so
  which rank's half comes first does not matter. World size 4 would make the
  summation order NCCL's ring order: not handled, stock.

Publication contract:

1. One IPC buffer per rank per layout (flags | LSE gather | output receive |
   query gather), zeroed before the handles are exchanged.
2. A kernel of kind k runs a fixed grid of CTAs. CTA c reads
   ``e = epoch[k, c] + 1`` (local device memory; a trap below ``MAX_EPOCH``
   guards the signed range), writes its fixed chunk of the payload to the peer
   with ordinary stores, ``bar.sync``, then ``st.release.sys`` e into the
   peer's flag ``(k, c, my_rank)``; it then spins with ``ld.acquire.sys`` until
   its own flag ``(k, c, peer)`` is >= e, reads (OUT only) the peer's chunk c,
   and stores ``epoch[k, c] = e``. The release/acquire pair orders the payload:
   no claim rests on single-copy atomicity of a data word. The chunk of CTA c is
   the same element set on both ranks (same shapes), so a CTA only ever reads
   what the matching peer CTA wrote. (Flag-in-data was tried
   for the LSE and dropped: Triton's ``tl.store`` is a weak ``st.global``, so
   the payload-plus-tag word has no single-copy atomicity guarantee against the
   polling reader.)
3. Epochs live in device memory and only the kernels advance them: a CUDA graph
   replay and an eager call advance the same counter, no host value is baked
   into a graph, and no host sync is needed.
4. Buffer reuse: the next write into a peer slot of kind k happens only after
   the peer finished reading it, because every Q push is followed by the same
   layer's LSE and OUT exchanges, each of which waits for a flag the peer sets
   after its stream finished the reads (attention reads Q before LSE is
   pushed; the correction reads LSE before OUT is pushed; OUT is read inside its
   own kernel before the next layer's LSE push). The stock NCCL fallback keeps
   the same ordering (an NCCL collective also needs the peer's stream past the
   read). ``tests/merlin_cpu/test_hy4_dcp_ipc.py`` model-checks this. A gather
   with no such chain around it (the S3b indexer candidates) carries its own
   consumption acknowledgement instead (``_hy4_ipc_gather_staged_kernel``).
5. Both ranks take the same branch on every call: the choice depends only on
   shapes, dtypes and config, which are identical on the DCP ranks of a step.
   Setup is agreed over the CPU group (MIN) after every fallible phase (peer
   access, allocate + zero + export, map, local views + epochs); on an agreed
   failure every rank frees what it built and stays stock, and nothing is
   installed until the last phase agreed.

A spin that exceeds ``MAX_SPINS`` polls executes ``trap`` (a loud CUDA error,
not a silent wrong answer). Prefill and every unsupported shape keep the stock
callables: the token cap is the decode workspace size
(``get_dcp_workspace_max_num_tokens``, 48 at max_num_seqs 8 x (1 + K=5)).
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV = "MERLIN_HY4_DCP_IPC"
INDEXER_ENV = "MERLIN_HY4_DCP_IPC_INDEXER"
WORLD = 2
KIND_Q, KIND_LSE, KIND_OUT = 0, 1, 2
NUM_KINDS = 3
MAX_CTAS = 16
CTAS = {KIND_Q: 16, KIND_LSE: 1, KIND_OUT: 16}
BLOCKS = {KIND_Q: 1024, KIND_LSE: 512, KIND_OUT: 1024}
NUM_WARPS = 4
ALIGN = 256
MAX_SPINS = 1 << 30
MAX_EPOCH = 1 << 62  # far below int64 max: e + 1 can never wrap signed
ARCH_PREFIX = "HYV4"
SETUP_PHASES = ("allocate", "map", "views")
# S3b candidate workspace: its own buffer, flags and epochs (two kinds).
CAND_DATA, CAND_ACK = 0, 1
CAND_KINDS = 2
CAND_CTAS = 16
CAND_BLOCK = 1024


def dcp_ipc_requested() -> bool:
    """1 = Hy4 DCP decode collectives on peer buffers; unset or 0 = stock."""
    from vllm.merlin.envs import read_registered

    return bool(read_registered(ENV))


# ---------------------------------------------------------------- CPU logic
def _round_up(x: int, a: int = ALIGN) -> int:
    return -(-x // a) * a


@dataclass(frozen=True)
class Hy4IpcLayout:
    """Byte layout of one rank's IPC buffer (the same on every rank).

    ``q_heads``: local query heads (Hl); ``q_dim``: MQA query width (576);
    ``out_dim``: latent output width (512). Gathered heads are ``WORLD * q_heads``.
    """

    max_tokens: int
    q_heads: int
    q_dim: int
    out_dim: int
    world: int = WORLD

    def __post_init__(self) -> None:
        if self.world != WORLD:
            raise ValueError(f"Hy4 DCP IPC supports world size {WORLD} only")
        if min(self.max_tokens, self.q_heads, self.q_dim, self.out_dim) < 1:
            raise ValueError(f"Hy4 DCP IPC layout needs positive dims: {self}")

    @property
    def heads(self) -> int:
        """Heads of the partial output and LSE (all heads of the DCP group)."""
        return self.world * self.q_heads

    @property
    def flags_off(self) -> int:
        return 0

    @property
    def flags_bytes(self) -> int:
        return _round_up(NUM_KINDS * MAX_CTAS * self.world * 8)

    @property
    def lse_off(self) -> int:
        return self.flags_off + self.flags_bytes

    @property
    def lse_bytes(self) -> int:
        return _round_up(self.world * self.max_tokens * self.heads * 4)

    @property
    def out_off(self) -> int:
        return self.lse_off + self.lse_bytes

    @property
    def out_bytes(self) -> int:
        return _round_up(self.max_tokens * self.q_heads * self.out_dim * 2)

    @property
    def q_off(self) -> int:
        return self.out_off + self.out_bytes

    @property
    def q_bytes(self) -> int:
        return _round_up(self.max_tokens * self.heads * self.q_dim * 2)

    @property
    def total_bytes(self) -> int:
        return self.q_off + self.q_bytes


def flag_slot(kind: int, cta: int, src_rank: int, world: int = WORLD,
              num_kinds: int = NUM_KINDS) -> int:
    """int64 index of the flag ``src_rank`` publishes for (kind, cta)."""
    if not (0 <= kind < num_kinds and 0 <= cta < MAX_CTAS and 0 <= src_rank < world):
        raise ValueError(f"bad flag slot {(kind, cta, src_rank)}")
    return (kind * MAX_CTAS + cta) * world + src_rank


def cta_starts(n_elems: int, num_ctas: int, block: int, cta: int) -> list[int]:
    """Block starts CTA ``cta`` owns: the kernels' ``range(cta * BLOCK, n,
    NUM_CTAS * BLOCK)`` loop. The set depends only on the shape, so it is the
    same on both ranks."""
    return list(range(cta * block, n_elems, num_ctas * block))


def row_aligned(width: int, block: int) -> bool:
    """Every block of a ``[rows, width]`` payload lies inside one row."""
    return width % block == 0


def static_reason(
    *,
    world_size: int,
    num_ubatches: int,
    use_pcp: bool,
    use_a2a: bool,
    padded_num_heads: int | None,
    architectures: tuple[str, ...] | list[str] | None,
    query_dtype: torch.dtype,
    output_dtype: torch.dtype,
    max_tokens: int,
) -> str | None:
    """None when the IPC path can be installed, else why stock stays."""
    if world_size != WORLD:
        return f"DCP world size {world_size} (needs {WORLD})"
    if num_ubatches != 1:
        return "micro-batching (DBO) needs one buffer set per ubatch"
    if use_pcp:
        return "PCP+DCP uses the all-reduce combine"
    if use_a2a:
        return "dcp_comm_backend a2a has its own combine"
    if padded_num_heads is not None:
        return "head-padded query storage"
    if not any(str(a).startswith(ARCH_PREFIX) for a in (architectures or ())):
        return "not a Hy4 architecture"
    if query_dtype != torch.bfloat16 or output_dtype != torch.bfloat16:
        return f"dtypes {query_dtype}/{output_dtype} (needs bfloat16)"
    if max_tokens < 1:
        return "no decode token budget"
    return None


def query_reason(q: torch.Tensor, layout: Hy4IpcLayout) -> str | None:
    """Per call: None when this query gather can take the IPC path."""
    if q.ndim != 3 or q.shape[1] != layout.q_heads or q.shape[2] != layout.q_dim:
        return f"query shape {tuple(q.shape)}"
    if q.dtype != torch.bfloat16 or not q.is_contiguous():
        return "query dtype/layout"
    if not 1 <= q.shape[0] <= layout.max_tokens:
        return f"{q.shape[0]} tokens (cap {layout.max_tokens})"
    return None


def combine_reason(
    out: torch.Tensor, lse: torch.Tensor, layout: Hy4IpcLayout
) -> str | None:
    """Per call: None when this out/LSE combine can take the IPC path."""
    if out.ndim != 3 or out.shape[1] != layout.heads or out.shape[2] != layout.out_dim:
        return f"output shape {tuple(out.shape)}"
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        return "output dtype/layout"
    if lse.ndim != 2 or tuple(lse.shape) != (out.shape[0], layout.heads):
        return f"lse shape {tuple(lse.shape)}"
    if lse.dtype != torch.float32:
        return "lse dtype"
    if not 1 <= out.shape[0] <= layout.max_tokens:
        return f"{out.shape[0]} tokens (cap {layout.max_tokens})"
    return None


@dataclass(frozen=True)
class Hy4CandIpcLayout:
    """S3b: byte layout of the compressed-indexer candidate exchange. Rank r's
    ``[T, budget, 2]`` FP32 (score, group id) block goes to the peer's staging
    region; each rank assembles the rank-major ``[2, T, budget, 2]`` result in a
    fresh local tensor, so remote writes never touch what the merge reads."""

    max_tokens: int
    budget: int
    world: int = WORLD

    def __post_init__(self) -> None:
        if self.world != WORLD:
            raise ValueError(f"Hy4 DCP IPC supports world size {WORLD} only")
        if min(self.max_tokens, self.budget) < 1:
            raise ValueError(f"Hy4 candidate layout needs positive dims: {self}")

    @property
    def flags_off(self) -> int:
        return 0

    @property
    def flags_bytes(self) -> int:
        return _round_up(CAND_KINDS * MAX_CTAS * self.world * 8)

    @property
    def stage_off(self) -> int:
        return self.flags_off + self.flags_bytes

    @property
    def stage_bytes(self) -> int:
        return _round_up(self.max_tokens * self.budget * 2 * 4)

    @property
    def total_bytes(self) -> int:
        return self.stage_off + self.stage_bytes


def indexer_ipc_requested() -> bool:
    """S3b switch. 1 requires MERLIN_HY4_DCP_IPC=1 (a boot error otherwise)."""
    from vllm.merlin.envs import read_registered

    on = bool(read_registered(INDEXER_ENV))
    if on and not read_registered(ENV):
        raise ValueError(f"{INDEXER_ENV}=1 requires {ENV}=1")
    return on


def candidate_reason(packed: torch.Tensor, layout: Hy4CandIpcLayout) -> str | None:
    """Per call: None when this candidate gather can take the IPC path."""
    if packed.ndim != 3 or tuple(packed.shape[1:]) != (layout.budget, 2):
        return f"candidate shape {tuple(packed.shape)}"
    if packed.dtype != torch.float32 or not packed.is_contiguous():
        return "candidate dtype/layout"
    if not 1 <= packed.shape[0] <= layout.max_tokens:
        return f"{packed.shape[0]} tokens (cap {layout.max_tokens})"
    return None


class SetupFailed(RuntimeError):
    """An agreed setup failure: every rank of the group raises it together."""


def run_agreed_phases(
    phases: Sequence[tuple[str, Callable[[], None]]],
    agree: Callable[[bool], bool],
    cleanup: Callable[[], None],
    fault: str | None = None,
) -> None:
    """Run setup phases with one agreement (MIN over the group) after each.

    Every rank calls ``agree`` exactly once per phase it reaches, and all ranks
    reach the same phases: a local failure is reported through ``agree`` rather
    than raised, so no rank leaves a collective its peer has entered. On an
    agreed failure every rank runs ``cleanup`` (which must tolerate a partial
    build) and raises ``SetupFailed``. ``fault`` names a phase to fail on THIS
    rank only, raised after that phase's body (fault injection for the tests).
    A phase body must not fail before a collective it contains: ``_map``'s
    handle exchange is its first statement."""
    for name, phase in phases:
        err: BaseException | None = None
        try:
            phase()
            # Injected after the body: a collective inside a phase (the handle
            # exchange in "map") is still entered by every rank.
            if fault == name:
                raise RuntimeError(f"injected fault in phase {name!r}")
        except Exception as e:  # noqa: BLE001 -- reported through the agreement
            err = e
        if not agree(err is None):
            try:
                cleanup()
            finally:
                where = "this" if err is not None else "another"
                raise SetupFailed(
                    f"Hy4 DCP IPC setup phase {name!r} failed on {where} rank"
                ) from err


# ---------------------------------------------------------------- device code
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
def _add_rn_f32(a, b):
    # Written out so no fast-math or flush-to-zero applies to the one addition.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _next_epoch(epoch_ptr, pid, MAX_EPOCH_C: tl.constexpr):
    old = tl.load(epoch_ptr + pid)
    if old >= MAX_EPOCH_C:
        _trap(old)
    return old + 1


@triton.jit
def _release(peer_flag_addr, slot, pid, e, WORLD_C: tl.constexpr):
    """bar.sync, then release e into the peer's flag ``slot + pid * WORLD``."""
    # Every thread's payload stores (and reads) happen before the flag.
    tl.debug_barrier()
    _st_release_sys(peer_flag_addr + (slot + pid * WORLD_C) * 8, e)


@triton.jit
def _wait(local_flag_addr, slot, pid, target, WORLD_C: tl.constexpr,
          MAX_SPINS_C: tl.constexpr):
    """Acquire-spin until this rank's flag ``slot + pid * WORLD`` is >= target."""
    wait_addr = local_flag_addr + (slot + pid * WORLD_C) * 8
    seen = _ld_acquire_sys(wait_addr)
    spins = 0
    while (seen < target) & (spins < MAX_SPINS_C):
        seen = _ld_acquire_sys(wait_addr)
        spins += 1
    if seen < target:
        _trap(wait_addr)


@triton.jit
def _hy4_ipc_gather_kernel(
    src_ptr,
    dst_ptr,
    peer_dst_ptr,
    epoch_ptr,
    local_flag_addr,
    peer_flag_addr,
    n_elems,
    width,
    dst_row_stride,
    col_off,
    my_slot,
    peer_slot,
    NUM_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_ALIGNED: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
    MAX_EPOCH_C: tl.constexpr,
):
    """All-gather of a contiguous ``[rows, width]`` block into the column slot
    ``col_off`` of a ``[rows, dst_row_stride]`` buffer, locally and on the peer."""
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    lanes = tl.arange(0, BLOCK)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        vals = tl.load(src_ptr + idx, mask=mask)
        if ROW_ALIGNED:
            row = start // width
            dst = row * dst_row_stride + col_off + (start - row * width) + lanes
        else:
            row = idx // width
            dst = row * dst_row_stride + col_off + (idx - row * width)
        tl.store(dst_ptr + dst, vals, mask=mask)
        tl.store(peer_dst_ptr + dst, vals, mask=mask)
    _release(peer_flag_addr, my_slot, pid, e, WORLD_C)
    _wait(local_flag_addr, peer_slot, pid, e, WORLD_C, MAX_SPINS_C)
    tl.store(epoch_ptr + pid, e)


@triton.jit
def _hy4_ipc_reduce_kernel(
    out_ptr,
    recv_ptr,
    peer_recv_ptr,
    res_ptr,
    epoch_ptr,
    local_flag_addr,
    peer_flag_addr,
    n_elems,
    width,
    src_row_stride,
    own_off,
    peer_off,
    my_slot,
    peer_slot,
    NUM_CTAS: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_ALIGNED: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
    MAX_EPOCH_C: tl.constexpr,
):
    """Reduce-scatter of two ranks over heads: push the peer's head half of the
    corrected output into the peer's receive buffer, then own half + received
    half (one correctly rounded BF16 addition) into ``res``."""
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    lanes = tl.arange(0, BLOCK)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        if ROW_ALIGNED:
            row = start // width
            src = row * src_row_stride + (start - row * width) + lanes
        else:
            row = idx // width
            src = row * src_row_stride + (idx - row * width)
        vals = tl.load(out_ptr + src + peer_off, mask=mask)
        tl.store(peer_recv_ptr + idx, vals, mask=mask)
    _release(peer_flag_addr, my_slot, pid, e, WORLD_C)
    _wait(local_flag_addr, peer_slot, pid, e, WORLD_C, MAX_SPINS_C)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        if ROW_ALIGNED:
            row = start // width
            src = row * src_row_stride + (start - row * width) + lanes
        else:
            row = idx // width
            src = row * src_row_stride + (idx - row * width)
        own = tl.load(out_ptr + src + own_off, mask=mask).to(tl.float32)
        got = tl.load(recv_ptr + idx, mask=mask, cache_modifier=".cg").to(tl.float32)
        tl.store(res_ptr + idx, _add_rn_f32(own, got).to(res_ptr.dtype.element_ty),
                 mask=mask)
    tl.store(epoch_ptr + pid, e)


@triton.jit
def _hy4_ipc_gather_staged_kernel(
    src_ptr,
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
    """S3b all-gather with its own lifetime (no Q/LSE/OUT chain around it):

    1. wait for the peer's ACK of e - 1 (it copied my previous push out of its
       staging), so this push never overwrites unread words;
    2. own block -> ``out[own_off:]``; own block -> peer staging; release DATA e;
    3. acquire the peer's DATA e; peer block (my staging) -> ``out[peer_off:]``;
    4. release ACK e (bar.sync first: every thread's staging reads are done).
    ``out`` is a fresh local tensor per call: the peer never writes it."""
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    lanes = tl.arange(0, BLOCK)
    _wait(local_flag_addr, ack_peer_slot, pid, e - 1, WORLD_C, MAX_SPINS_C)
    for start in range(pid * BLOCK, n_elems, NUM_CTAS * BLOCK):
        idx = start + lanes
        mask = idx < n_elems
        vals = tl.load(src_ptr + idx, mask=mask)
        tl.store(out_ptr + own_off + idx, vals, mask=mask)
        tl.store(peer_stage_ptr + idx, vals, mask=mask)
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
class _DeviceBytes:
    """``__cuda_array_interface__`` of ``nbytes`` at a raw local device address."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class _PeerPtr:
    """A peer-mapped address Triton takes as a pointer argument (it reads
    ``data_ptr()`` and ``dtype``; the 16-byte alignment check specialises it)."""

    __slots__ = ("_ptr", "dtype")

    def __init__(self, ptr: int, dtype: torch.dtype):
        self._ptr = int(ptr)
        self.dtype = dtype

    def data_ptr(self) -> int:
        return self._ptr


class IpcBuffer:
    """One zeroed CUDA IPC allocation per rank plus the peer's mapping and a
    local epoch table, built in agreed phases (``run_agreed_phases``).

    Collective over ``cpu_group``: every rank of the group constructs it at the
    same point. Raises ``SetupFailed`` on every rank together, after freeing
    whatever this rank had built, when any rank fails any phase.
    """

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        total_bytes: int,
        num_kinds: int,
        *,
        fault: str | None = None,
        agree: Callable[[bool], bool] | None = None,
    ) -> None:
        if world_size != WORLD or not 0 <= rank < WORLD:
            raise ValueError(f"Hy4 DCP IPC needs world size {WORLD}, rank in range")
        self.rank, self.peer = rank, 1 - rank
        self.device = torch.device(device)
        self.total_bytes = int(total_bytes)
        self.num_kinds = num_kinds
        self._cpu_group = cpu_group
        self._lib: Any = None
        self._local: ctypes.c_void_p | None = None
        self._handle: bytes | None = None
        self._peer_base: ctypes.c_void_p | None = None
        self.raw: torch.Tensor | None = None
        self.epochs: torch.Tensor | None = None
        if agree is None:
            from vllm.distributed.device_communicators.custom_all_reduce import (
                _all_ranks_true,
            )

            def agree(ok: bool) -> bool:
                return _all_ranks_true(cpu_group, ok)

        run_agreed_phases(
            [
                ("allocate", self._allocate),
                ("map", self._map),
                ("views", self._views),
            ],
            agree,
            self.close,
            fault,
        )
        assert self._local is not None and self._peer_base is not None
        self.local_addr = int(self._local.value)
        self.peer_addr = int(self._peer_base.value)

    # -- phases (each may fail on one rank only; the agreement follows) ------
    def _allocate(self) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self._lib = CudaRTLibrary()
        with torch.cuda.device(self.device):
            self._local = self._lib.cudaMalloc(self.total_bytes)
            self._lib.cudaMemset(self._local, 0, self.total_bytes)
            self._lib.cudaDeviceSynchronize()
            self._handle = bytes(self._lib.cudaIpcGetMemHandle(self._local))

    def _map(self) -> None:
        # Reached only when every rank allocated and exported: the exchange is
        # a collective every rank enters.
        import torch.distributed as dist

        from vllm.distributed.device_communicators.cuda_wrapper import (
            cudaIpcMemHandle_t,
        )

        handles: list[Any] = [None] * WORLD
        dist.all_gather_object(handles, self._handle, group=self._cpu_group)
        with torch.cuda.device(self.device):
            self._peer_base = self._lib.cudaIpcOpenMemHandle(
                cudaIpcMemHandle_t.from_buffer_copy(handles[self.peer])
            )

    def _views(self) -> None:
        assert self._local is not None
        self.raw = torch.as_tensor(
            _DeviceBytes(int(self._local.value), self.total_bytes), device=self.device
        )
        self.epochs = torch.zeros(
            (self.num_kinds, MAX_CTAS), dtype=torch.int64, device=self.device
        )
        torch.cuda.synchronize(self.device)

    def view(self, off: int, nbytes: int, dtype: torch.dtype) -> torch.Tensor:
        assert self.raw is not None
        return self.raw[off : off + nbytes].view(dtype)

    def close(self) -> None:
        """Free what was built; tolerates a partial build. Only once no kernel
        of any rank can touch the buffer (setup failure, or teardown)."""
        self.raw = None
        self.epochs = None
        if self._peer_base is not None and self._lib is not None:
            close = getattr(getattr(self._lib, "lib", None), "cudaIpcCloseMemHandle", None)
            if close is not None:
                close(self._peer_base)
            self._peer_base = None
        if self._local is not None and self._lib is not None:
            self._lib.cudaFree(self._local)
            self._local = None


class Hy4DcpIpcWorkspace:
    """Fixed peer buffers and epochs for one (DCP group, layout)."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        layout: Hy4IpcLayout,
        *,
        fault: str | None = None,
        agree: Callable[[bool], bool] | None = None,
    ) -> None:
        self.layout = layout
        self.buf = IpcBuffer(
            cpu_group, rank, world_size, device, layout.total_bytes, NUM_KINDS,
            fault=fault, agree=agree,
        )
        self.rank, self.peer, self.device = self.buf.rank, self.buf.peer, self.buf.device
        L, b = layout, self.buf
        self.flags = b.view(L.flags_off, L.flags_bytes, torch.int64)
        self.lse_buf = b.view(L.lse_off, L.lse_bytes, torch.float32)
        self.out_recv = b.view(L.out_off, L.out_bytes, torch.bfloat16)
        self.q_buf = b.view(L.q_off, L.q_bytes, torch.bfloat16)
        self.epochs = b.epochs
        self._peer_lse = _PeerPtr(b.peer_addr + L.lse_off, torch.float32)
        self._peer_out = _PeerPtr(b.peer_addr + L.out_off, torch.bfloat16)
        self._peer_q = _PeerPtr(b.peer_addr + L.q_off, torch.bfloat16)
        self._local_flags = b.local_addr + L.flags_off
        self._peer_flags = b.peer_addr + L.flags_off

    # -- collectives -----------------------------------------------------
    def _gather(
        self,
        kind: int,
        src: torch.Tensor,
        dst: torch.Tensor,
        peer_dst: _PeerPtr,
        rows: int,
        width: int,
    ) -> None:
        block = BLOCKS[kind]
        _hy4_ipc_gather_kernel[(CTAS[kind],)](
            src,
            dst,
            peer_dst,
            self.epochs[kind],
            self._local_flags,
            self._peer_flags,
            rows * width,
            width,
            WORLD * width,
            self.rank * width,
            flag_slot(kind, 0, self.rank),
            flag_slot(kind, 0, self.peer),
            NUM_CTAS=CTAS[kind],
            BLOCK=block,
            ROW_ALIGNED=row_aligned(width, block),
            WORLD_C=WORLD,
            MAX_SPINS_C=MAX_SPINS,
            MAX_EPOCH_C=MAX_EPOCH,
            num_warps=NUM_WARPS,
        )

    def gather_query(self, q: torch.Tensor) -> torch.Tensor:
        """``[B, Hl, Dq]`` -> ``[B, 2*Hl, Dq]``: the stock ``_gather_query``."""
        L = self.layout
        num_tokens = q.shape[0]
        width = L.q_heads * L.q_dim
        out = self.q_buf[: num_tokens * WORLD * width].view(
            num_tokens, L.heads, L.q_dim
        )
        self._gather(KIND_Q, q, out, self._peer_q, num_tokens, width)
        return out

    def gather_lse(self, lse: torch.Tensor) -> torch.Tensor:
        """``[B, H]`` -> ``[2, B, H]`` rank-major: the stock LSE all-gather."""
        num_tokens, heads = lse.shape
        width = num_tokens * heads
        out = self.lse_buf[: WORLD * width].view(WORLD, num_tokens, heads)
        self._gather(KIND_LSE, lse, out, self._peer_lse, 1, width)
        return out

    def reduce_heads(self, out: torch.Tensor) -> torch.Tensor:
        """Corrected ``[B, H, D]`` -> ``[B, H/2, D]`` summed over both ranks:
        the stock ``reduce_scatter(out, dim=1)``."""
        num_tokens, heads, dim = out.shape
        half = heads // WORLD
        width = half * dim
        res = out.new_empty((num_tokens, half, dim))
        recv = self.out_recv[: num_tokens * width]
        kind, block = KIND_OUT, BLOCKS[KIND_OUT]
        _hy4_ipc_reduce_kernel[(CTAS[kind],)](
            out,
            recv,
            self._peer_out,
            res,
            self.epochs[kind],
            self._local_flags,
            self._peer_flags,
            num_tokens * width,
            width,
            heads * dim,
            self.rank * width,
            self.peer * width,
            flag_slot(kind, 0, self.rank),
            flag_slot(kind, 0, self.peer),
            NUM_CTAS=CTAS[kind],
            BLOCK=block,
            ROW_ALIGNED=row_aligned(width, block),
            WORLD_C=WORLD,
            MAX_SPINS_C=MAX_SPINS,
            MAX_EPOCH_C=MAX_EPOCH,
            num_warps=NUM_WARPS,
        )
        return res

    def combine(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
    ) -> torch.Tensor:
        """The stock ``cp_lse_ag_out_rs`` (return_lse False) with its two NCCL
        collectives on peer buffers; mask and correction are the stock calls."""
        from vllm.v1.attention.ops.dcp import correct_attn_out, mask_dcp_empty_shards_

        lse = partial_lse.contiguous()
        mask_dcp_empty_shards_(lse, seq_lens, query_start_loc)
        lses = self.gather_lse(lse)
        out, _ = correct_attn_out(
            partial_output, lses, self.rank, None, is_lse_base_on_e=is_lse_base_on_e
        )
        return self.reduce_heads(out)

    def close(self) -> None:
        self.buf.close()


class Hy4DcpCandWorkspace:
    """S3b: peer staging, flags and epochs for the indexer candidate gather."""

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        layout: Hy4CandIpcLayout,
        *,
        fault: str | None = None,
        agree: Callable[[bool], bool] | None = None,
    ) -> None:
        self.layout = layout
        self.buf = IpcBuffer(
            cpu_group, rank, world_size, device, layout.total_bytes, CAND_KINDS,
            fault=fault, agree=agree,
        )
        self.rank, self.peer, self.device = self.buf.rank, self.buf.peer, self.buf.device
        L, b = layout, self.buf
        self.stage = b.view(L.stage_off, L.stage_bytes, torch.float32)
        self.epochs = b.epochs
        self._peer_stage = _PeerPtr(b.peer_addr + L.stage_off, torch.float32)
        self._local_flags = b.local_addr + L.flags_off
        self._peer_flags = b.peer_addr + L.flags_off

    def gather_candidates(self, packed: torch.Tensor) -> torch.Tensor:
        """``[T, K, 2]`` FP32 -> ``[2, T, K, 2]`` rank-major: the stock
        ``dcp_all_gather`` (``group.all_gather(x.unsqueeze(0), dim=0)``)."""
        n = packed.numel()
        out = packed.new_empty((WORLD,) + tuple(packed.shape))

        def slot(kind: int, r: int) -> int:
            return flag_slot(kind, 0, r, num_kinds=CAND_KINDS)

        _hy4_ipc_gather_staged_kernel[(CAND_CTAS,)](
            packed,
            out,
            self.stage,
            self._peer_stage,
            self.epochs[CAND_DATA],
            self._local_flags,
            self._peer_flags,
            n,
            self.rank * n,
            self.peer * n,
            slot(CAND_DATA, self.rank),
            slot(CAND_DATA, self.peer),
            slot(CAND_ACK, self.rank),
            slot(CAND_ACK, self.peer),
            NUM_CTAS=CAND_CTAS,
            BLOCK=CAND_BLOCK,
            WORLD_C=WORLD,
            MAX_SPINS_C=MAX_SPINS,
            MAX_EPOCH_C=MAX_EPOCH,
            num_warps=NUM_WARPS,
        )
        return out

    def close(self) -> None:
        self.buf.close()


_WORKSPACES: dict[tuple, Any] = {}


def agreed_workspace(group, device: torch.device, layout, factory):
    """One workspace per (DCP group, device, layout), shared by every layer of
    that shape (they run one after another on one stream). Collective on the
    first call for a key: peer access is agreed first, then ``factory`` runs
    its own agreed phases. A failure is cached as None (stock) on every rank."""
    key = (getattr(group, "unique_name", id(group)), str(device), layout)
    if key in _WORKSPACES:
        return _WORKSPACES[key]
    from vllm.distributed.device_communicators.custom_all_reduce import (
        _all_ranks_true,
    )
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        _reaches_every_peer,
    )

    ws = None
    try:
        peer_ok = _reaches_every_peer(group.cpu_group, device)
    except Exception:  # noqa: BLE001 -- reported through the agreement
        peer_ok = False
    if _all_ranks_true(group.cpu_group, peer_ok):
        try:
            ws = factory(
                group.cpu_group, group.rank_in_group, group.world_size, device, layout
            )
        except SetupFailed as err:
            logger.warning("MERLIN_HY4_DCP_IPC: stock collectives (%s)", err)
    else:
        logger.warning("MERLIN_HY4_DCP_IPC: no CUDA peer access; stock collectives")
    _WORKSPACES[key] = ws
    if ws is not None:
        logger.info(
            "MERLIN_HY4_DCP_IPC: DCP rank %d/%d %s, %d tokens, %d bytes per rank",
            group.rank_in_group,
            group.world_size,
            type(layout).__name__,
            layout.max_tokens,
            layout.total_bytes,
        )
    return ws


def get_workspace(group, device: torch.device, layout: Hy4IpcLayout):
    return agreed_workspace(group, device, layout, Hy4DcpIpcWorkspace)


def install(
    manager,
    vllm_config,
    *,
    num_heads: int,
    query_head_dim: int,
    output_head_dim: int,
    query_dtype: torch.dtype,
    output_dtype: torch.dtype,
    is_lse_base_on_e: bool,
    use_pcp: bool,
) -> bool:
    """Wrap ``manager.query_gather`` / ``manager.combine`` (an ``MLADCPManager``)
    when the switch is on and the shape is supported; True when installed.

    Only the stock callables are replaced (``MLADCPManager._gather_query`` and
    ``functools.partial(cp_lse_ag_out_rs, ...)``); a direct symmetric-memory
    path, A2A, PCP or anything else stays as built. Each wrapper falls back to
    the stock callable per call for prefill-sized or unsupported shapes. The
    manager is changed only after the workspace's last setup phase agreed.
    """
    if not dcp_ipc_requested():
        return False
    import functools

    from vllm.v1.attention.ops.dcp import cp_lse_ag_out_rs

    hf = getattr(vllm_config.model_config, "hf_config", None)
    reason = static_reason(
        world_size=manager.group.world_size,
        num_ubatches=manager.num_ubatches,
        use_pcp=use_pcp,
        use_a2a=manager.use_a2a,
        padded_num_heads=manager.padded_num_heads,
        architectures=getattr(hf, "architectures", None),
        query_dtype=query_dtype,
        output_dtype=output_dtype,
        max_tokens=manager.max_num_tokens,
    )
    stock_combine = manager.combine
    if reason is None and not (
        isinstance(stock_combine, functools.partial)
        and stock_combine.func is cp_lse_ag_out_rs
    ):
        reason = "combine is not the stock cp_lse_ag_out_rs"
    if reason is None and manager.query_gather != manager._gather_query:
        reason = "query gather is not the stock _gather_query"
    if reason is not None:
        logger.info_once("MERLIN_HY4_DCP_IPC: stock DCP collectives (%s)", reason)
        return False
    layout = Hy4IpcLayout(
        max_tokens=manager.max_num_tokens,
        q_heads=num_heads,
        q_dim=query_head_dim,
        out_dim=output_head_dim,
    )
    ws = get_workspace(manager.group, manager.device, layout)
    if ws is None:
        return False
    manager.combine = make_combine(ws, stock_combine, is_lse_base_on_e)
    manager.query_gather = make_query_gather(ws, manager.query_gather)
    manager.hy4_dcp_ipc = ws
    return True


def make_query_gather(
    ws: Hy4DcpIpcWorkspace, stock: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[[torch.Tensor], torch.Tensor]:
    def query_gather(query: torch.Tensor) -> torch.Tensor:
        if query_reason(query, ws.layout) is None:
            return ws.gather_query(query)
        return stock(query)

    return query_gather


def make_combine(ws: Hy4DcpIpcWorkspace, stock: Callable, is_lse_base_on_e: bool):
    def combine(
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if combine_reason(partial_output, partial_lse, ws.layout) is None:
            return ws.combine(
                partial_output, partial_lse, is_lse_base_on_e, seq_lens, query_start_loc
            )
        return stock(
            partial_output, partial_lse, seq_lens=seq_lens, query_start_loc=query_start_loc
        )

    return combine


def make_candidate_gather(ws: Hy4DcpCandWorkspace, stock: Callable):
    def gather(packed: torch.Tensor) -> torch.Tensor:
        if candidate_reason(packed, ws.layout) is None:
            return ws.gather_candidates(packed)
        return stock(packed)

    return gather


def install_indexer(indexer, vllm_config, device) -> bool:
    """S3b: give a ``FlashCompressedIndexer`` an IPC candidate gather
    (``indexer._hy4_ipc_gather``) when both switches are on; True when built.

    Built at model construction (before the KV profile and graph capture), only
    for the runtime DCP gather (``indexer.all_gather is None``: an injected
    gather keeps ownership). The forward uses it only when the whole forward
    fits the decode cap, so prefill stays stock even when a logits chunk fits.
    """
    if not indexer_ipc_requested():
        return False
    if indexer.all_gather is not None or not indexer.layout.sharded:
        return False
    if torch.device(device).type != "cuda":
        return False
    from vllm.distributed import get_dcp_group
    from vllm.merlin.hy4_kvshard import dcp_all_gather
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    group = get_dcp_group()
    parallel = vllm_config.parallel_config
    cap = get_dcp_workspace_max_num_tokens(vllm_config)
    reason = static_reason(
        world_size=group.world_size,
        num_ubatches=max(parallel.num_ubatches, 1),
        use_pcp=(getattr(parallel, "prefill_context_parallel_size", 1) or 1) > 1,
        use_a2a=parallel.dcp_comm_backend == "a2a",
        padded_num_heads=None,
        architectures=getattr(vllm_config.model_config.hf_config, "architectures", None),
        query_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        max_tokens=cap,
    )
    if reason is None and indexer.group_budget < 1:
        reason = "no candidate budget"
    if reason is not None:
        logger.info_once("MERLIN_HY4_DCP_IPC_INDEXER: stock gather (%s)", reason)
        return False
    layout = Hy4CandIpcLayout(max_tokens=cap, budget=indexer.group_budget)
    ws = agreed_workspace(group, torch.device(device), layout, Hy4DcpCandWorkspace)
    if ws is None:
        return False
    indexer._hy4_ipc_gather = make_candidate_gather(ws, dcp_all_gather())
    indexer._hy4_ipc_max_tokens = cap
    return True

