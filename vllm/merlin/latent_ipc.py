# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""LatentMoE width on the FlashInfer PCIe IPC all-reduce (``MERLIN_LATENT_IPC``).

Stock, the PCIe IPC workspace is tuned and prepared for the model's hidden
width only, so any other all-reduce width falls back to NCCL. Hy4 Flash's
LatentMoE reduces its routed output at ``routed_expert_hidden_size`` (1536)
before the up-projection (NemoChonk: ``moe_latent_size`` 768):
``MERLIN_LATENT_IPC=1`` tunes and prepares that width on the same workspace too
(its ``max_numel`` is sized by the hidden width, so a narrower row fits). The
reduction itself is the workspace's own: no change of dtype or summation, the
same kernel at another width.

The hooks in vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py
call :class:`Latent`; unset, blank or 0 leaves every shape and log line stock.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "MERLIN_LATENT_IPC"
PAIR_REDUCE_ENV = "MERLIN_HY4_PAIR_REDUCE"
NEMOCHONK_PAIR_REDUCE_ENV = "MERLIN_NEMOCHONK_PAIR_REDUCE"


def latent_ipc_requested(environ=None) -> bool:
    """1 = also prepare the LatentMoE latent width; unset/blank/0 = stock."""
    raw = ((os.environ if environ is None else environ).get(ENV, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{ENV} must be 0 or 1 (got {raw!r})")


def latent_extra_widths(hf_text_config, environ=None) -> tuple[int, ...]:
    """The model's LatentMoE routed width when asked for (Hy4 Flash:
    ``routed_expert_hidden_size`` 1536; NemoChonk names it ``moe_latent_size``,
    768), else nothing."""
    if not latent_ipc_requested(environ):
        return ()
    latent = getattr(hf_text_config, "routed_expert_hidden_size", None)
    if not latent and getattr(hf_text_config, "model_type", None) == "mistral_large5":
        # The Mistral Large 5 remap's name
        latent = getattr(hf_text_config, "moe_latent_size", None)
    return (int(latent),) if latent else ()


def latent_ipc_widths(hidden_dim: int, extra: Sequence[int]) -> tuple[int, ...]:
    """hidden_dim first, then each distinct positive extra width that fits the
    workspace (at most hidden_dim)."""
    out = [int(hidden_dim)]
    for width in extra:
        width = int(width)
        if width <= 0 or width > hidden_dim:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce: extra width %d skipped (must be "
                "1..hidden_dim %d)",
                width,
                hidden_dim,
            )
            continue
        if width not in out:
            out.append(width)
    return tuple(out)


def _read_switch(name: str, environ=None) -> bool:
    if environ is None:
        from vllm.merlin.envs import read_registered

        return bool(read_registered(name))
    raw = (environ.get(name, "") or "").strip()
    if raw in ("", "0"):
        return False
    if raw == "1":
        return True
    raise ValueError(f"{name} must be 0 or 1 (got {raw!r})")


def pair_reduce_capture_sizes(
    capture_sizes: Sequence[int],
    extra_widths: Sequence[int],
    environ=None,
) -> tuple[int, ...]:
    """Expand PCIe IPC capture sizes to cover Hy4 or NemoChonk packed pair shapes.

    - Hy4 (``MERLIN_HY4_PAIR_REDUCE=1``): packs ``(M, 1536)`` + ``(M, 3072)``
      into ``(3*M//2, 3072)`` (even ``M``) or ``(3*M, 1536)`` (odd ``M``).
    - NemoChonk (``MERLIN_NEMOCHONK_PAIR_REDUCE=1``, Lever #6a): packs
      ``(M, 768)`` + ``(M, 3072)`` into ``(5*M//4, 3072)`` (``M % 4 == 0``) or
      ``(5*M, 768)`` (otherwise).

    When both switches are off or ``extra_widths`` is empty, returns
    ``tuple(capture_sizes)`` unchanged.
    """
    base = tuple(capture_sizes)
    if not extra_widths:
        return base
    hy4_on = _read_switch(PAIR_REDUCE_ENV, environ)
    nck_on = _read_switch(NEMOCHONK_PAIR_REDUCE_ENV, environ)
    if not (hy4_on or nck_on):
        return base
    pos = sorted({int(size) for size in base if int(size) > 0})
    if not pos:
        return base
    expanded = set(pos)
    if hy4_on:
        max_hidden_batch = (3 * pos[-1] + 1) // 2
        for m in pos:
            if m % 2 == 0:
                expanded.add((3 * m) // 2)
            elif 3 * m <= max_hidden_batch:
                expanded.add(3 * m)
    if nck_on:
        from vllm.merlin.nemochonk.pair_reduce_sm86 import expanded_capture_sizes

        expanded.update(expanded_capture_sizes(pos))
    return tuple(sorted(expanded))


class Latent:
    """The hooks the PCIe IPC all-reduce wrapper calls."""

    extra = staticmethod(latent_extra_widths)
    widths = staticmethod(latent_ipc_widths)
    capture_sizes = staticmethod(pair_reduce_capture_sizes)

    @staticmethod
    def extra_sizes(model_config, capture_sizes: Sequence[int]):
        """``(extra_widths, capture_sizes)`` for the warmup: the extra IPC widths
        of the model, and the capture sizes expanded to cover the packed pair
        shapes (``pair_reduce_capture_sizes``; unchanged when pair-reduce
        switches are off or there are no extra widths)."""
        extra = latent_extra_widths(model_config.hf_text_config)
        return extra, pair_reduce_capture_sizes(capture_sizes, extra)

    @staticmethod
    def shapes(batches: Sequence[int], widths: Sequence[int]) -> list[tuple[int, int]]:
        """The (batch, width) shapes to prepare: every capture size per width."""
        return [(batch, width) for width in widths for batch in batches]

    @staticmethod
    def fits(comm, width: int) -> bool:
        """``should_use``'s width test: one of the prepared widths (the hidden
        width alone before setup or when stock)."""
        return width in getattr(comm, "widths", (comm.hidden_dim,))

    @staticmethod
    def log(comm, batches: Sequence[int]) -> None:
        """Record the prepared IPC shapes for pair-reduce admission, and log
        one line per rank when extra widths are on (the wrapper's own init
        line is info_once, first rank only, and the latent layers sit on PP1 too)."""
        from vllm.merlin.hy4_pair_reduce import (
            record_prepared_ipc_shapes as record_hy4_shapes,
        )
        from vllm.merlin.nemochonk.pair_reduce_sm86 import (
            record_prepared_ipc_shapes as record_nck_shapes,
        )

        record_hy4_shapes(batches, comm.widths, comm.hidden_dim)
        record_nck_shapes(batches, comm.widths, comm.hidden_dim)
        if len(comm.widths) > 1:
            import torch.distributed as dist

            logger.info(
                "MERLIN_LATENT_IPC: PCIe IPC all-reduce global rank %d, TP rank %d/%d, "
                "widths=%s (hidden %d + latent), max_tokens=%d",
                dist.get_rank() if dist.is_initialized() else 0,
                comm.rank,
                comm.world_size,
                comm.widths,
                comm.hidden_dim,
                batches[-1],
            )
