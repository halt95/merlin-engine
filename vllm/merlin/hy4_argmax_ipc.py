# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4.1 Flash: the drafter's token pick between two cards on peer buffers
(``MERLIN_HY4_ARGMAX_IPC=1``). The idea is brandon-nuttall's (GitHub #61); the
code is our own, on the buffers of ``hy4_dcp_ipc.py``.

With the vocabulary split over two cards, every DFly2.1 draft step ends in
``vocab_parallel_argmax``: each card sends its best (value, token) pair through
an NCCL all-gather, and about a dozen small launches then pick the winner. With
the switch on, one kernel writes the pair straight into the other card's memory
over PCIe P2P, waits for the other card's pair and writes the winning token.

The token is the same by construction. A pair holds the FP32 bits of a value
that is never NaN (``local_argmax_pair`` turns NaN into -inf) and a token ID.
``ordered`` maps those bits to integers in the order of the values, with -0
equal to +0, so the comparison is exact; equal values take the lower ID, as in
``argmax_from_pairs``. Setup compares both paths on the card once, and any
difference leaves the stock path in place.

Order of the memory accesses, as in ``hy4_dcp_ipc.py``: payload, then
``st.release.sys`` of the epoch into the other card's flag; ``ld.acquire.sys``
on the own flag, then the payload. Two slots taken in turn (epoch & 1) are
enough: a card starts epoch e + 2 only after the other card's release of
e + 1, which comes after that card has read slot e & 1. The epoch lives on the
card and only the kernel advances it, so captured graphs and eager calls mix.

Both cards take the same path on every call: it depends on the batch only. A
card that waits too long for the other ends the process with a CUDA error;
``explain_fault`` then names this switch in the log.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.merlin import hy4_dcp_ipc as D
from vllm.merlin.hy4_dcp_ipc import _next_epoch, _release, _wait
from vllm.merlin.stand_down import stand_down
from vllm.merlin.vocab_parallel_argmax import (
    _ID_MASK,
    _INDEX_SENTINEL,
    argmax_from_pairs,
    local_argmax_pair,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV = "MERLIN_HY4_ARGMAX_IPC"
STOCK = "the drafter's stock NCCL token exchange"
MAX_ROWS = 128  # draft requests per step; more take the stock path
SLOTS = 2
NUM_KINDS = 1
FLAG_BYTES = D._round_up(NUM_KINDS * D.MAX_CTAS * D.WORLD * 8)
SLOT_WORDS = MAX_ROWS * 2
TOTAL_BYTES = FLAG_BYTES + SLOTS * SLOT_WORDS * 4
INT32_MIN = torch.iinfo(torch.int32).min

_active = False


def requested() -> bool:
    from vllm.merlin.envs import read_registered

    return bool(read_registered(ENV))


def ordered(bits: torch.Tensor) -> torch.Tensor:
    """FP32 bits as int32 -> int32 in the order of the values, -0 == +0.
    The kernel does the same."""
    return torch.where(bits < 0, INT32_MIN - bits, bits)


@triton.jit(do_not_specialize=["rows", "my_slot", "peer_slot"])
def _hy4_argmax_ipc_kernel(
    pair_ptr,
    token_ptr,
    recv_ptr,
    peer_recv_ptr,
    epoch_ptr,
    local_flag_addr,
    peer_flag_addr,
    rows,
    my_slot,
    peer_slot,
    MAX_ROWS_C: tl.constexpr,
    ID_MASK_C: tl.constexpr,
    INT32_MIN_C: tl.constexpr,
    WORLD_C: tl.constexpr,
    MAX_SPINS_C: tl.constexpr,
    MAX_EPOCH_C: tl.constexpr,
):
    pid = tl.program_id(0)
    e = _next_epoch(epoch_ptr, pid, MAX_EPOCH_C)
    slot_off = (e & 1) * (MAX_ROWS_C * 2)
    row = tl.arange(0, MAX_ROWS_C)
    mask = row < rows

    bits = tl.load(pair_ptr + row * 2, mask=mask, other=0)
    token = tl.load(pair_ptr + row * 2 + 1, mask=mask, other=0)
    tl.store(peer_recv_ptr + slot_off + row * 2, bits, mask=mask)
    tl.store(peer_recv_ptr + slot_off + row * 2 + 1, token, mask=mask)
    _release(peer_flag_addr, my_slot, pid, e, WORLD_C)
    _wait(local_flag_addr, peer_slot, pid, e, WORLD_C, MAX_SPINS_C)

    # Past the L1 cache: the other card has just written these words.
    peer_bits = tl.load(
        recv_ptr + slot_off + row * 2, mask=mask, other=0, cache_modifier=".cg"
    )
    peer_token = tl.load(
        recv_ptr + slot_off + row * 2 + 1, mask=mask, other=0, cache_modifier=".cg"
    )
    key = tl.where(bits < 0, INT32_MIN_C - bits, bits)
    peer_key = tl.where(peer_bits < 0, INT32_MIN_C - peer_bits, peer_bits)
    # A negative ID carries a NaN block number this mode ignores.
    token = tl.where(token < 0, token & ID_MASK_C, token)
    peer_token = tl.where(peer_token < 0, peer_token & ID_MASK_C, peer_token)
    peer_wins = (peer_key > key) | ((peer_key == key) & (peer_token < token))
    tl.store(token_ptr + row, tl.where(peer_wins, peer_token, token).to(tl.int64), mask=mask)
    tl.store(epoch_ptr + pid, e)


def check_pairs(rank: int, rows: int, turn: int) -> torch.Tensor:
    """Pairs for the check at setup, known to both cards: random values, ties,
    both zeros, -inf on both sides, denormals, an empty shard, packed IDs."""
    gen = torch.Generator().manual_seed(61 + turn)
    values = torch.randn((rows, D.WORLD), generator=gen)
    tokens = torch.randint(0, 1 << 16, (rows, D.WORLD), generator=gen, dtype=torch.int32)
    tokens[:, 1] += 1 << 16
    inf = float("inf")
    special = [(1.5, 1.5), (0.0, -0.0), (-0.0, 0.0), (-inf, -inf), (-inf, -3.0), (1e-42, 2e-42),
               (-1e-42, -2e-42), (-1.0, -2.0), (inf, inf), (-0.0, -1e-42)]
    for i, pair in enumerate(special[: max(0, rows - 2)]):
        values[i] = torch.tensor(pair)
    if rows > 2:
        values[rows - 1, 1] = -inf  # an entirely padded shard
        tokens[rows - 1, 1] = _INDEX_SENTINEL
        tokens[rows - 2, 0] |= INT32_MIN | (3 << 20)
    bits = values.contiguous().view(torch.int32)
    return torch.stack((bits[:, rank], tokens[:, rank]), dim=-1)


class ArgmaxIpc:
    """Peer buffer and kernel of one TP2 group. Collective over ``cpu_group``;
    raises ``SetupFailed`` on both ranks together."""

    max_rows = MAX_ROWS

    def __init__(
        self,
        cpu_group: Any,
        rank: int,
        world_size: int,
        device: torch.device,
        *,
        agree: Callable[[bool], bool],
    ) -> None:
        self.buf = D.IpcBuffer(
            cpu_group, rank, world_size, device, TOTAL_BYTES, NUM_KINDS, agree=agree
        )
        self.rank, self.device = self.buf.rank, self.buf.device
        self.recv = self.buf.view(FLAG_BYTES, TOTAL_BYTES - FLAG_BYTES, torch.int32)
        self._peer_recv = D._PeerPtr(self.buf.peer_addr + FLAG_BYTES, torch.int32)
        # Compiled before either card runs it: a kernel that fails to compile on
        # one card must not leave the other one waiting.
        D.run_agreed_phases(
            [("compile", self._compile), ("check", self._check)], agree, self.close
        )

    def _launch_args(self, pair: torch.Tensor, token: torch.Tensor) -> tuple:
        assert self.buf.epochs is not None
        return (
            pair,
            token,
            self.recv,
            self._peer_recv,
            self.buf.epochs[0],
            self.buf.local_addr,
            self.buf.peer_addr,
            pair.shape[0],
            D.flag_slot(0, 0, self.buf.rank, num_kinds=NUM_KINDS),
            D.flag_slot(0, 0, self.buf.peer, num_kinds=NUM_KINDS),
        )

    _CONSTS = {
        "MAX_ROWS_C": MAX_ROWS,
        "ID_MASK_C": _ID_MASK,
        "INT32_MIN_C": INT32_MIN,
        "WORLD_C": D.WORLD,
        "MAX_SPINS_C": D.MAX_SPINS,
        "MAX_EPOCH_C": D.MAX_EPOCH,
        "num_warps": D.NUM_WARPS,
    }

    def _compile(self) -> None:
        pair = torch.zeros((1, 2), dtype=torch.int32, device=self.device)
        token = torch.zeros((1,), dtype=torch.int64, device=self.device)
        with torch.cuda.device(self.device):
            _hy4_argmax_ipc_kernel.warmup(*self._launch_args(pair, token), **self._CONSTS, grid=(1,))

    def _check(self) -> None:
        """Both paths on known pairs, over both slots. Every launch runs on both
        cards before the first comparison can fail on one of them."""
        cases = []
        for turn, rows in enumerate((1, MAX_ROWS, 8, MAX_ROWS)):
            pairs = [check_pairs(r, rows, turn) for r in range(D.WORLD)]
            got = self.pick(pairs[self.rank].to(self.device))
            cases.append((argmax_from_pairs(torch.cat(pairs, dim=-1)), got))
        torch.cuda.synchronize(self.device)
        for want, got in cases:
            if not torch.equal(want, got.cpu()):
                raise RuntimeError("the two paths pick different tokens")

    def pick(self, pair: torch.Tensor) -> torch.Tensor:
        """``[rows, 2]`` int32 pairs of this card -> ``[rows]`` int64 winners."""
        pair = pair.contiguous()
        token = torch.empty((pair.shape[0],), dtype=torch.int64, device=pair.device)
        _hy4_argmax_ipc_kernel[(1,)](*self._launch_args(pair, token), **self._CONSTS)
        return token

    def pick_tokens(self, local_logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
        """``vocab_parallel_argmax(local_logits, vocab_size)``, the same tokens."""
        start = self.rank * local_logits.shape[1]
        return self.pick(local_argmax_pair(local_logits, start, vocab_size))

    def close(self) -> None:
        self.recv = None
        self.buf.close()


def install(device: torch.device | None, *, local_pick: bool) -> ArgmaxIpc | None:
    """The exchange for the drafter on this stage, or None for the stock path.

    Called on every TP rank of the last stage while the drafter loads, before
    the KV pool is sized and before any graph is captured."""
    global _active
    if not requested():
        return None
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    reason = None
    if not local_pick:
        reason = "the drafter doesn't pick its tokens card by card (DFly2.1 with use_local_argmax_reduction does)"
    elif group.world_size != D.WORLD:
        reason = f"needs the model split over {D.WORLD} cards per stage"
    elif device is None or torch.device(device).type != "cuda":
        reason = "needs CUDA"
    if reason is not None:
        stand_down(logger, ENV, reason, STOCK)
        return None

    from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
    from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (
        _reaches_every_peer,
    )

    def agree(ok: bool) -> bool:
        return _all_ranks_true(group.cpu_group, ok)

    try:
        peer_ok = _reaches_every_peer(group.cpu_group, torch.device(device))
    except Exception:  # noqa: BLE001 -- reported through the agreement
        peer_ok = False
    if not agree(peer_ok):
        stand_down(logger, ENV, "no P2P access between the two cards", STOCK)
        return None
    try:
        ipc = ArgmaxIpc(
            group.cpu_group, group.rank_in_group, group.world_size, torch.device(device), agree=agree
        )
    except D.SetupFailed as err:
        stand_down(logger, ENV, "setup failed", STOCK, detail=f"{err}: {err.__cause__}")
        return None
    _active = True
    logger.info(
        "%s=1 active: TP rank %d/%d, up to %d requests per step, %d bytes per card, "
        "same tokens as the stock path in the check at setup",
        ENV, group.rank_in_group, group.world_size, MAX_ROWS, TOTAL_BYTES,
    )
    return ipc


def explain_fault() -> None:
    """After a CUDA fault: say that this exchange may be the cause."""
    if _active:
        logger.error(
            "%s=1 is on. If one card waits too long for the other in this exchange, the process "
            "ends with a CUDA error like this one. If it happens again, start with %s=0.",
            ENV, ENV,
        )
