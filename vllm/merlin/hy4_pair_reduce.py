# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Pack independent Hy4 sums without commuting a projection with a sum.

MERLIN_HY4_PAIR_REDUCE (default off). On the Hy4
Flash TP2/TP4 + EP rows the MoE runs as MoE TP1/EP>=2 (EP>=2 from GitHub PR #21
by brandon-nuttall); the latent routed output (M, 1536) and the shared-expert
output (M, 3072) are then two independent TP sums. At TP2 the packed sum is
bitwise (a + b commutes); at TP4 the packed buffer may take another all-reduce
tactic and summation order, so TP4 output is not bitwise against the
unpacked path. With the switch on they travel in one all-reduce of a (3*M//2, 3072)
buffer for even M (e.g. (6, 3072) at M=4, (12, 3072) at M=8, (48, 3072) at
M=32) or a (3*M, 1536) buffer for odd M, strictly when that packed shape was
prepared on the PCIe IPC workspace at boot. Any shape boot did not prepare
retains the two incumbent reductions.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_decode_cap import decode_token_cap, stand_down_once

logger = init_logger(__name__)

LATENT_DIM = 1536
HIDDEN_DIM = 3072
PAIR_ROW_ELEMS = LATENT_DIM + HIDDEN_DIM

_UNSET = object()
_taken = 0
_prepared_shapes: frozenset[tuple[int, int]] | None = None


def packed_pair_shape(rows: int) -> tuple[int, int]:
    """2D ``(batch, width)`` shape produced by ``pack_pair`` for ``rows`` tokens."""
    if rows % 2 == 0:
        return ((3 * rows) // 2, HIDDEN_DIM)
    return (3 * rows, LATENT_DIM)


def prepared_ipc_shapes(
    batches: Sequence[int],
    widths: Sequence[int],
    hidden_dim: int = HIDDEN_DIM,
) -> frozenset[tuple[int, int]]:
    """Single source of truth for the PCIe IPC shapes boot prepares and fits."""
    pos = tuple(sorted({int(size) for size in batches if int(size) > 0}))
    if not pos:
        return frozenset()
    max_numel = pos[-1] * int(hidden_dim)
    from vllm.merlin.latent_ipc import Latent

    return frozenset(
        (int(batch), int(width))
        for batch, width in Latent.shapes(pos, widths)
        if int(batch) * int(width) <= max_numel
    )


def record_prepared_ipc_shapes(
    batches: Sequence[int],
    widths: Sequence[int],
    hidden_dim: int = HIDDEN_DIM,
) -> frozenset[tuple[int, int]]:
    """Record the exact ``(batch, width)`` shapes boot prepared on PCIe IPC."""
    global _prepared_shapes
    _prepared_shapes = prepared_ipc_shapes(batches, widths, hidden_dim)
    return _prepared_shapes


def set_prepared_shapes(
    shapes: Iterable[tuple[int, int]] | None,
) -> None:
    """Explicitly set or clear prepared IPC shapes (for unit tests)."""
    global _prepared_shapes
    _prepared_shapes = (
        None
        if shapes is None
        else frozenset((int(b), int(w)) for b, w in shapes)
    )


def get_prepared_shapes() -> frozenset[tuple[int, int]] | None:
    """Return the boot-recorded prepared IPC shapes, or None if not prepared."""
    return _prepared_shapes


def _can_pair_reason(
    routed: torch.Tensor,
    shared: torch.Tensor | None,
    *,
    max_tokens: int | None = None,
    prepared_shapes: object = _UNSET,
) -> str | None:
    if shared is None:
        return "shared_none"
    if routed.ndim != 2 or shared.ndim != 2:
        return "ndim"
    if routed.shape[0] != shared.shape[0]:
        return "row_mismatch"
    if routed.shape[1] != LATENT_DIM or shared.shape[1] != HIDDEN_DIM:
        return "width_mismatch"
    cap = decode_token_cap() if max_tokens is None else max_tokens
    if not (1 <= routed.shape[0] <= cap):
        return "m_out_of_range"
    if routed.dtype != torch.bfloat16 or shared.dtype != torch.bfloat16:
        return "dtype"
    if routed.device != shared.device:
        return "device_mismatch"
    if not (routed.is_contiguous() and shared.is_contiguous()):
        return "noncontiguous"
    shapes = _prepared_shapes if prepared_shapes is _UNSET else prepared_shapes
    if not shapes:  # nothing was prepared: the PCIe IPC all-reduce is not in use
        return "no_packed_shapes_without_pcie_ipc"
    if packed_pair_shape(routed.shape[0]) not in shapes:
        return "packed_shape_not_prepared"
    return None


def can_pair(
    routed: torch.Tensor,
    shared: torch.Tensor | None,
    *,
    max_tokens: int | None = None,
    prepared_shapes: object = _UNSET,
) -> bool:
    return (
        _can_pair_reason(
            routed,
            shared,
            max_tokens=max_tokens,
            prepared_shapes=prepared_shapes,
        )
        is None
    )


def pair_reduce_eligible(
    cfg,
    transform,
    routed: torch.Tensor,
    shared: torch.Tensor | None,
    already_reduced: bool,
    *,
    require_cuda: bool = True,
    max_tokens: int | None = None,
    prepared_shapes: object = _UNSET,
) -> bool:
    """The MoERunner gate: True when this step's two sums may share one collective.

    ``cfg`` is the runner's moe_config (TP2 + EP is MoE TP1/EP2, not TP2/EP2);
    ``transform`` is the routed output transform, which carries
    ``merlin_pair_reduce`` from the model build."""
    if not getattr(transform, "merlin_pair_reduce", False):
        return False
    if max_tokens is None:  # the model build stores the cap on the transform
        max_tokens = getattr(transform, "merlin_pair_reduce_cap", None)
    reason: str | None = None
    if cfg.tp_size != 1 or cfg.ep_size < 2 or cfg.dp_size != 1 or cfg.pcp_size != 1:
        reason = "parallel_topology"
    elif cfg.is_sequence_parallel or cfg.skip_final_all_reduce:
        reason = "parallel_flag"
    elif already_reduced:
        reason = "already_reduced"
    elif getattr(transform, "reduce_commutative", False):
        reason = "reduce_commutative"
    elif require_cuda and not routed.is_cuda:
        reason = "not_cuda"
    else:
        reason = _can_pair_reason(
            routed,
            shared,
            max_tokens=max_tokens,
            prepared_shapes=prepared_shapes,
        )
    if reason is not None:
        cap = decode_token_cap() if max_tokens is None else max_tokens
        stand_down_once(
            logger,
            "pair_reduce",
            reason,
            f"routed={tuple(routed.shape)} shared={None if shared is None else tuple(shared.shape)} cap={cap}",
        )
        return False
    return True


def note_paired() -> None:
    """Count a paired reduction; the first one logs once (a benchmark run counts only
    if this line is in its boot log). Under CUDA graphs this runs at capture."""
    global _taken
    _taken += 1
    if _taken == 1:
        logger.info(
            "HY4 paired TP2 reduction taken: routed (M, 1536) and shared (M, 3072) "
            "sums in one all-reduce (MERLIN_HY4_PAIR_REDUCE=1)"
        )


def paired_count() -> int:
    return _taken


def pack_pair(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    # Even M packs into (3*M//2, 3072) (hidden-width shape); odd M packs into
    # (3*M, 1536) (latent-width shape). Admission checks that the exact shape
    # was prepared at boot on the PCIe IPC workspace.
    # The copy does no arithmetic. Do not add shared to routed before TP sum.
    rows = routed.shape[0]
    flat = torch.cat((routed.reshape(-1), shared.reshape(-1)))
    return flat.view(*packed_pair_shape(rows))


def unpack_pair(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = packed.view(-1)
    rows = flat.numel() // PAIR_ROW_ELEMS
    split = rows * LATENT_DIM
    return flat[:split].view(rows, LATENT_DIM), flat[split:].view(rows, HIDDEN_DIM)
