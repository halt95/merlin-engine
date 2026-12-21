# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Bitwise TP2 paired MoE PCIe IPC all-reduce for NemoChonk (Lever #6a).

Gated by ``MERLIN_NEMOCHONK_PAIR_REDUCE=1`` (default off).

On NemoChonk's TP2 x PP2 + EP row (4x RTX 3090, PCIe P2P, no NVLink), each
``MistralLatentMoE`` block (28 trunk layers + 3 MTP draft steps = 31 calls per
step) produces two independent TP2 sums:
- routed latent output ``[M, 768]`` BF16 (``moe_latent_size = 768``),
- shared-expert partial output ``[M, 3072]`` BF16 (``hidden_size = 3072``).

Because ``768 + 3072 = 3840 = 5 * 768`` elements per token:
- when ``M % 4 == 0`` (e.g. ``c1`` verify ``M=4 -> (5, 3072)``, ``M=8 ->
  (10, 3072)``, ``M=16 -> (20, 3072)``, ``M=32 -> (40, 3072)``), packing puts
  both tensors into ``(5 * M // 4, 3072)``;
- for other ``M`` (e.g. ``M=1 -> (5, 768)``, ``M=2 -> (10, 768)``, ``M=3 ->
  (15, 768)``), packing puts both tensors into ``(5 * M, 768)``.

Both travel in ONE ``tensor_model_parallel_all_reduce`` on the FlashInfer PCIe
IPC workspace (prepared at boot via ``vllm/merlin/latent_ipc.py``), saving 31
TP2 PCIe P2P round-trips per step.

At TP2 the paired reduction is bitwise identical to two separate reductions
(BF16 addition ``a + b`` commutes, and no arithmetic occurs during pack/unpack).
Any shape not prepared at boot or above ``MAX_PAIR_TOKENS`` falls back cleanly
to the two separate TP all-reduces.

The model calls it through the registered op
``torch.ops.vllm.nemochonk_pair_reduce``. The model is compiled once with a
dynamic token count and no guards, usually before boot has prepared the IPC
shapes, so a decision taken in traced Python would be frozen at that point
(every later step on the fallback). The op decides on each call instead.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

ENV_NAME = "MERLIN_NEMOCHONK_PAIR_REDUCE"
LATENT_DIM = 768
HIDDEN_DIM = 3072
PAIR_ROW_ELEMS = LATENT_DIM + HIDDEN_DIM
MAX_PAIR_TOKENS = 64

_UNSET = object()
_prepared_shapes: frozenset[tuple[int, int]] | None = None
_paired_calls = 0


def pair_reduce_enabled() -> bool:
    """Whether NemoChonk TP2 paired MoE PCIe IPC all-reduce is enabled
    (``MERLIN_NEMOCHONK_PAIR_REDUCE=1``, default off)."""
    import vllm.envs as envs

    return bool(envs.MERLIN_NEMOCHONK_PAIR_REDUCE)


def packed_pair_shape(
    rows: int,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
) -> tuple[int, int]:
    """2D ``(batch, width)`` shape produced by ``pack_pair`` for ``rows`` tokens.

    Requires ``hidden_dim % latent_dim == 0`` (NemoChonk: ``3072 == 4 * 768``).
    When ``rows`` is a multiple of ``ratio = hidden_dim // latent_dim`` (4),
    returns ``((ratio + 1) * rows // ratio, hidden_dim)``; otherwise returns
    ``((ratio + 1) * rows, latent_dim)``.
    """
    if rows <= 0:
        raise ValueError(f"rows must be positive, got {rows}")
    if latent_dim <= 0 or hidden_dim <= 0 or hidden_dim % latent_dim != 0:
        raise ValueError(
            f"hidden_dim ({hidden_dim}) must be a positive multiple of "
            f"latent_dim ({latent_dim})"
        )
    ratio = hidden_dim // latent_dim
    if rows % ratio == 0:
        return (((ratio + 1) * rows) // ratio, hidden_dim)
    return ((ratio + 1) * rows, latent_dim)


def expanded_capture_sizes(
    capture_sizes: Sequence[int],
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
) -> tuple[int, ...]:
    """Expand PCIe IPC capture sizes to cover NemoChonk packed pair shapes."""
    pos = sorted({int(s) for s in capture_sizes if int(s) > 0})
    if not pos:
        return tuple(capture_sizes)
    ratio = hidden_dim // latent_dim
    max_hidden_batch = ((ratio + 1) * pos[-1] + ratio - 1) // ratio
    expanded = set(pos)
    for m in pos:
        if m > MAX_PAIR_TOKENS:
            continue
        b, w = packed_pair_shape(m, latent_dim, hidden_dim)
        if w == hidden_dim:
            expanded.add(b)
        elif b <= max_hidden_batch:
            expanded.add(b)
    return tuple(sorted(expanded))


def record_prepared_ipc_shapes(
    batches: Sequence[int],
    widths: Sequence[int],
    hidden_dim: int = HIDDEN_DIM,
) -> frozenset[tuple[int, int]]:
    """Record exact ``(batch, width)`` shapes boot prepared on PCIe IPC."""
    global _prepared_shapes
    pos = tuple(sorted({int(b) for b in batches if int(b) > 0}))
    if not pos:
        _prepared_shapes = frozenset()
        return _prepared_shapes
    max_numel = pos[-1] * int(hidden_dim)
    _prepared_shapes = frozenset(
        (int(b), int(w))
        for w in widths
        for b in pos
        if int(b) * int(w) <= max_numel
    )
    return _prepared_shapes


def set_prepared_shapes(shapes: Iterable[tuple[int, int]] | None) -> None:
    """Explicitly set or clear prepared IPC shapes (unit tests)."""
    global _prepared_shapes
    _prepared_shapes = (
        None
        if shapes is None
        else frozenset((int(b), int(w)) for b, w in shapes)
    )


def get_prepared_shapes() -> frozenset[tuple[int, int]] | None:
    return _prepared_shapes


def can_pair_reason(
    routed: torch.Tensor,
    shared: torch.Tensor,
    *,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
    max_tokens: int = MAX_PAIR_TOKENS,
    prepared_shapes: object = _UNSET,
    require_prepared: bool = True,
) -> str | None:
    if routed.ndim != 2 or shared.ndim != 2:
        return "ndim"
    if routed.shape[0] != shared.shape[0]:
        return "row_mismatch"
    if routed.shape[1] != latent_dim or shared.shape[1] != hidden_dim:
        return "width_mismatch"
    rows = int(routed.shape[0])
    if not (1 <= rows <= max_tokens):
        return "m_out_of_range"
    if routed.dtype != torch.bfloat16 or shared.dtype != torch.bfloat16:
        return "dtype"
    if routed.device != shared.device:
        return "device_mismatch"
    if not (routed.is_contiguous() and shared.is_contiguous()):
        return "noncontiguous"
    if require_prepared:
        shapes = _prepared_shapes if prepared_shapes is _UNSET else prepared_shapes
        target = packed_pair_shape(rows, latent_dim, hidden_dim)
        if shapes is None or target not in shapes:
            return "packed_shape_not_prepared"
    return None


def can_pair(
    routed: torch.Tensor,
    shared: torch.Tensor,
    *,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
    max_tokens: int = MAX_PAIR_TOKENS,
    prepared_shapes: object = _UNSET,
    require_prepared: bool = True,
) -> bool:
    return (
        can_pair_reason(
            routed,
            shared,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            max_tokens=max_tokens,
            prepared_shapes=prepared_shapes,
            require_prepared=require_prepared,
        )
        is None
    )


def pack_pair(
    routed: torch.Tensor,
    shared: torch.Tensor,
    *,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
) -> torch.Tensor:
    """Pack contiguous ``[M, latent_dim]`` + ``[M, hidden_dim]`` with no arithmetic."""
    rows = int(routed.shape[0])
    flat = torch.cat((routed.reshape(-1), shared.reshape(-1)))
    return flat.view(*packed_pair_shape(rows, latent_dim, hidden_dim))


def unpack_pair(
    packed: torch.Tensor,
    *,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack ``pack_pair`` output back into ``([M, latent_dim], [M, hidden_dim])``."""
    row_elems = latent_dim + hidden_dim
    flat = packed.view(-1)
    rows = flat.numel() // row_elems
    split = rows * latent_dim
    return flat[:split].view(rows, latent_dim), flat[split:].view(rows, hidden_dim)


def reduce_pair_or_fallback(
    routed: torch.Tensor,
    shared: torch.Tensor,
    *,
    all_reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
    latent_dim: int = LATENT_DIM,
    hidden_dim: int = HIDDEN_DIM,
    max_tokens: int = MAX_PAIR_TOKENS,
    prepared_shapes: object = _UNSET,
    require_prepared: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one paired TP2 all-reduce when eligible, else two separate ones."""
    global _paired_calls
    if all_reduce is None:
        from vllm.distributed import tensor_model_parallel_all_reduce

        all_reduce = tensor_model_parallel_all_reduce
    if can_pair(
        routed,
        shared,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        max_tokens=max_tokens,
        prepared_shapes=prepared_shapes,
        require_prepared=require_prepared,
    ):
        _paired_calls += 1
        if _paired_calls == 1:
            logger.info(
                "NemoChonk paired TP2 MoE all-reduce active: routed (M, %d) + "
                "shared (M, %d) packed into one PCIe IPC all-reduce (%s=1)",
                latent_dim,
                hidden_dim,
                ENV_NAME,
            )
        packed = pack_pair(
            routed, shared, latent_dim=latent_dim, hidden_dim=hidden_dim
        )
        reduced = all_reduce(packed)
        return unpack_pair(
            reduced, latent_dim=latent_dim, hidden_dim=hidden_dim
        )
    return all_reduce(routed), all_reduce(shared)


def paired_call_count() -> int:
    return _paired_calls


def require_unreduced_experts(experts: Any) -> None:
    """Refuse a layout whose experts still reduce their own output.

    FusedMoE ignores ``reduce_results=False`` for sequence-parallel and
    all2all layouts; pairing there would reduce the routed output twice."""
    if not experts.moe_config.skip_final_all_reduce:
        raise RuntimeError(
            f"{ENV_NAME}=1 is not supported on this MoE layout: the experts "
            "reduce their own output (sequence-parallel or all2all MoE)"
        )


def _pair_reduce_op(
    routed: torch.Tensor, shared: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    before = _paired_calls
    routed_out, shared_out = reduce_pair_or_fallback(
        routed,
        shared,
        latent_dim=int(routed.shape[1]),
        hidden_dim=int(shared.shape[1]),
    )
    if _paired_calls != before:
        # The two halves are views of one buffer, but the op declares two
        # independent outputs: give the small one its own storage.
        routed_out = routed_out.clone()
    return routed_out, shared_out


def _pair_reduce_op_fake(
    routed: torch.Tensor, shared: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(routed), torch.empty_like(shared)


direct_register_custom_op(
    op_name="nemochonk_pair_reduce",
    op_func=_pair_reduce_op,
    fake_impl=_pair_reduce_op_fake,
)


def pair_reduce(
    routed: torch.Tensor, shared: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """TP-reduce both MoE outputs exactly once (paired when eligible)."""
    return torch.ops.vllm.nemochonk_pair_reduce(routed, shared)
