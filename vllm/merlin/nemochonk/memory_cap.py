# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The device memory PyTorch keeps while a NemoChonk lane serves: one size for
the prefill's residual buffers, and a cap on the whole.

PyTorch keeps every buffer size it was asked for and gives unused ones back
only when a device allocation fails. Prompts of mixed lengths leave more than
1 GiB of such blocks per card, so a card can end up with a few MiB free, and
what allocates outside PyTorch (NCCL, CUDA itself, kernel loads) then has
nothing left. With a cap PyTorch takes the same path earlier: at the cap it
frees its unused blocks and tries again
(c10/cuda/CUDACachingAllocator.cpp, 2.14.0: ``alloc_block`` returns the same
error for the cap as for a failed ``cudaMalloc``, and ``malloc`` retries).

Set once start-up is complete, from what the device reports there, and lowered
when memory outside PyTorch has grown, which is checked at each step that
reads a prompt. ``MERLIN_NEMOCHONK_MEMORY_CAP=0`` turns it off.

Most of those blocks are the three-stream residual, rows x 3 x hidden size.
Steps of 3,584 to 4,096 rows ask for five sizes, and in rising order PyTorch
keeps all five. ``MERLIN_NEMOCHONK_RESIDUAL_BLOCKS`` (default on) takes the
buffers of the largest step once at start-up and hands them back, so every
smaller step reuses them. Same tensors, same results.
"""

from __future__ import annotations

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.merlin.nemochonk.scope import is_nemochonk

logger = init_logger(__name__)

MIB = 1 << 20
# Free memory the driver must keep reporting (nvidia-smi memory.free; its
# total minus used reads about 450 MiB more).
KEEP_FREE = 200 * MIB
# Growth outside PyTorch between two checks.
MARGIN = 32 * MIB
STEP = 8 * MIB  # smallest change that moves the cap; inside MARGIN
# Never cap below what a request may need beside the start-up allocations: a
# prefill step at full depth, an 8 MP image and the blocks a flush cannot free
# because part of them is in use (allocator replay of the 4 x 3090 lane: 1,429).
MIN_ROOM = 1440 * MIB
MIN_ROOM_ROWS = 4096  # the prefill step it was read at


def min_room(rows: int) -> int:
    """``MIN_ROOM`` for steps of up to ``rows`` tokens: a larger step's buffers
    grow with its rows, so the whole figure does; a smaller one keeps it."""
    return MIN_ROOM * max(rows, MIN_ROOM_ROWS) // MIN_ROOM_ROWS


def cap_bytes(total: int, free: int, reserved: int) -> int:
    """Bytes PyTorch may hold so that ``KEEP_FREE`` stays free."""
    outside = total - free - reserved
    return total - outside - KEEP_FREE - MARGIN


class MemoryCap:
    """The cap of one worker's device; ``limit`` is None while there is none."""

    def __init__(self) -> None:
        self.device: torch.device | None = None
        self.limit: int | None = None
        self.floor = 0
        self.min_room = MIN_ROOM

    def _read(self) -> tuple[int, int, int]:
        free, total = torch.cuda.mem_get_info(self.device)
        return total, free, torch.cuda.memory_reserved(self.device)

    def _set(self, limit: int) -> None:
        total = torch.cuda.get_device_properties(self.device).total_memory
        torch.cuda.set_per_process_memory_fraction(
            min(limit / total, 1.0), self.device
        )
        self.limit = limit

    def arm(self, device: torch.device) -> None:
        self.device = device
        total, free, reserved = self._read()
        limit = cap_bytes(total, free, reserved)
        self.floor = reserved + self.min_room
        facts = (
            f"PyTorch holds {reserved // MIB} MiB, {free // MIB} MiB free, "
            f"{(total - free - reserved) // MIB} MiB outside PyTorch"
        )
        if limit < self.floor:
            logger.info(
                "NemoChonk memory cap: not set, it would leave requests %d MiB "
                "and they may need %d (%s)",
                (limit - reserved) // MIB, self.min_room // MIB, facts,
            )  # fmt: skip
            return
        self._set(limit)
        logger.info(
            "NemoChonk memory cap: PyTorch may hold %d MiB, %d for requests; "
            "%d MiB stay free (%s)",
            limit // MIB, (limit - reserved) // MIB, KEEP_FREE // MIB, facts,
        )  # fmt: skip

    def refresh(self) -> None:
        """Before a step that reads a prompt: lower the cap by what memory
        outside PyTorch has taken since."""
        if self.limit is None:
            return
        total, free, reserved = self._read()
        limit = max(cap_bytes(total, free, reserved), self.floor)
        if self.limit - limit < STEP:
            return
        logger.info(
            "NemoChonk memory cap: %d -> %d MiB, %d MiB are now outside PyTorch",
            self.limit // MIB, limit // MIB, (total - free - reserved) // MIB,
        )  # fmt: skip
        self._set(limit)
        if reserved > limit:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            with gpu_sync_allowed():
                torch.cuda.empty_cache()


_cap = MemoryCap()


# Residual buffers a prefill step holds at once on the first and the last stage
# of the two-stage lanes (box samples, 12-22).
RESIDUAL_BUFFERS = (4, 6)


def reserve_residual_blocks(worker) -> None:
    """Leave PyTorch's cache with blocks for the residuals of the largest step."""
    config = worker.vllm_config
    parallel = config.parallel_config
    tp, pp = parallel.tensor_parallel_size, parallel.pipeline_parallel_size
    if (tp, pp) != (2, 2):
        return  # the buffer counts are known for this layout only
    rows = config.scheduler_config.max_num_batched_tokens
    needed = KEEP_FREE + MARGIN + min_room(rows)
    if torch.cuda.mem_get_info(worker.device)[0] < needed:
        return
    text = config.model_config.hf_text_config
    item = 4 if getattr(text, "residual_in_fp32", False) else 2
    size = rows * text.num_residual_streams * text.hidden_size * item
    count = RESIDUAL_BUFFERS[(worker.rank // tp) % pp]
    blocks = [
        torch.empty(size, dtype=torch.uint8, device=worker.device)
        for _ in range(count)
    ]
    del blocks
    logger.info(
        "NemoChonk residual blocks: %d of %d MiB kept for prefill steps of up to "
        "%d rows", count, size // MIB, rows,
    )  # fmt: skip


def arm(worker) -> None:
    """End of the worker's start-up; every other model is left alone."""
    if worker.device.type != "cuda" or not is_nemochonk(
        worker.vllm_config.model_config
    ):
        return
    if envs.MERLIN_NEMOCHONK_MEMORY_CAP:
        rows = worker.vllm_config.scheduler_config.max_num_batched_tokens
        _cap.min_room = min_room(rows)
        _cap.arm(worker.device)
    if envs.MERLIN_NEMOCHONK_RESIDUAL_BLOCKS:
        reserve_residual_blocks(worker)


def refresh() -> None:
    _cap.refresh()
