# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""What DSpine2 reads from a Qwen4 target after verify and commit. Read-only.

`anchor_rows` and `GDNHistory` follow vLLM pull request #76908 (by lcz479); the
selection format, the E4M3 reader and the state slots are Merlin's."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


def anchor_rows(
    num_reqs: int, query_start_loc: torch.Tensor, num_rejected: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row of each request's last accepted token, and its accepted row count.

    With no accepted row the index is a placeholder: mask it by the count."""
    ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
    accepted = (ends - query_start_loc[:num_reqs]).clamp_min(0)
    return (ends - 1).clamp_min(0).long(), accepted


def select_positions(
    selected: torch.Tensor, length: torch.Tensor, k_sel: int, w_loc: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Target positions the drafter attends to: (positions, counts, dropped).

    ``selected`` [n, width] holds token positions of the target's own selection
    in any order, -1 where empty (without the trailing count column). Up to
    ``k_sel`` tokens of context every position is taken. Beyond that: the first
    ``k_sel - w_loc`` selected positions before the last ``w_loc``, in the given
    order, then the last ``w_loc``. ``dropped`` counts selected positions that
    did not fit."""
    n, width = selected.shape
    length = length.long()
    columns = torch.arange(k_sel, device=selected.device)
    cap, start = k_sel - w_loc, length - w_loc
    valid = (selected >= 0) & (selected < start[:, None])
    order = torch.where(valid, torch.arange(width, device=selected.device), width)
    order = order.argsort(dim=1)[:, :cap]
    found = valid.sum(1)
    kept = found.clamp_max(min(cap, width))
    long = selected.new_full((n, k_sel), -1).long()
    long[:, : order.shape[1]] = selected.long().gather(1, order)
    long.masked_fill_(columns >= kept[:, None], -1)
    tail = columns[:w_loc]
    long.scatter_(1, kept[:, None] + tail, start[:, None] + tail)
    is_long = length > k_sel
    short = torch.where(columns < length[:, None], columns, -1)
    positions = torch.where(is_long[:, None], long, short)
    counts = torch.where(is_long, kept + w_loc, length.clamp_min(0))
    dropped = torch.where(is_long, found - kept, 0)
    return positions.int(), counts.int(), dropped


def strongest_first(
    selected: torch.Tensor,
    query: torch.Tensor,
    keys: torch.Tensor,
    block_table: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """The selected positions [n, groups * ratio], best-scored group first.

    The authors cut the selection in the order their top-k returns it: best
    score first in their reference path, unspecified in their GPU kernel. This
    follows the reference path. Merlin's top-k returns ascending positions, so
    the order is rebuilt here from the target's own indexer ``query``
    [n, heads, dim] and compressed ``keys`` [pages, rows, 1, dim]; equal scores
    put the newer group first, as Merlin's selection does. Only for rows whose
    groups are all complete, that is with more than ``groups * ratio`` tokens of
    context: shorter rows are never cut."""
    groups = torch.div(selected[:, ::ratio].long(), ratio, rounding_mode="floor")
    # Newest first; the stable sort by score keeps it for ties.
    groups = groups.sort(dim=1, descending=True).values
    page_rows = keys.shape[1]
    column = groups.clamp_min(0) // page_rows
    valid = (groups >= 0) & (column < block_table.shape[1])
    page = block_table.gather(1, column.clamp_max(block_table.shape[1] - 1)).long()
    valid &= (page >= 0) & (page < keys.shape[0])
    rows = keys[page.clamp(0, keys.shape[0] - 1), groups.clamp_min(0) % page_rows, 0]
    score = torch.bmm(rows.float(), query.float().transpose(1, 2))
    score = score.clamp_min(0).sum(-1).masked_fill(~valid, -1)
    order = score.argsort(dim=1, descending=True, stable=True)
    groups = groups.masked_fill(~valid, -1).gather(1, order)[..., None]
    tokens = groups * ratio + torch.arange(ratio, device=groups.device)
    return tokens.masked_fill(groups < 0, -1).flatten(1)


def decode_e4m3(raw: torch.Tensor) -> torch.Tensor:
    """FP32 values of E4M3 bytes held as uint8 (exact, also without FP8 casts)."""
    if raw.dtype != torch.uint8:
        raw = raw.view(torch.uint8)
    raw = raw.int()
    exponent, mantissa = (raw >> 3) & 15, (raw & 7).float()
    normal = torch.ldexp(1.0 + mantissa / 8, exponent - 7)
    value = torch.where(exponent == 0, mantissa * 2.0**-9, normal)
    value = value.masked_fill((raw & 127) == 127, torch.nan)
    return torch.where(raw >= 128, -value, value)


def read_kv_rows(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    counts: torch.Tensor,
    block_size: int,
    *,
    head_dim: int,
    k_scale: float,
    v_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K and V [n, rows, heads, head_dim] in FP32 for logical ``positions``.

    ``cache`` is the target's pool [pages, heads, tokens, K + V] in BF16 or
    E4M3. Page 0 is the null page; padded and unmapped rows read as zero."""
    if cache.ndim != 4 or cache.shape[-1] != 2 * head_dim:
        raise ValueError("DSpine2 expects a QSA pool [pages, heads, tokens, K + V]")
    if cache.shape[2] != block_size:
        raise ValueError("DSpine2: QSA pool page and block sizes differ")
    columns = torch.arange(positions.shape[1], device=positions.device)
    pos = positions.long()
    block = pos.clamp_min(0) // block_size
    valid = (pos >= 0) & (columns < counts[:, None]) & (block < block_table.shape[1])
    page = block_table.gather(1, block.clamp_max(block_table.shape[1] - 1)).long()
    valid &= (page > 0) & (page < cache.shape[0])
    page = page.clamp(0, cache.shape[0] - 1)
    rows = cache.transpose(1, 2)[page, pos.clamp_min(0) % block_size]
    if cache.dtype == torch.bfloat16:
        rows, k_scale, v_scale = rows.float(), 1.0, 1.0
    elif cache.dtype in (torch.uint8, torch.float8_e4m3fn):
        rows = decode_e4m3(rows)
    else:
        raise ValueError(f"DSpine2 cannot read QSA KV of type {cache.dtype}")
    rows = rows.masked_fill(~valid[..., None, None], 0)
    return rows[..., :head_dim] * k_scale, rows[..., head_dim:] * v_scale


def committed_state_slots(metadata: Any, num_reqs: int) -> torch.Tensor:
    """Pool slot with each request's GDN state at its last accepted token.

    Valid only after the RecoverSSM commit and without prefix caching: the
    commit then writes back into the slot the verify read (column 0). Prompt
    rows wrote their state in the forward."""
    spec = metadata.spec_state_indices_tensor
    other = metadata.non_spec_state_indices_tensor
    masks = metadata.spec_sequence_masks
    if masks is None or spec is None:
        if other is None:
            raise RuntimeError("DSpine2: the target step carries no GDN state slots")
        return other[:num_reqs].long()
    if spec.shape[1] != 1:
        raise RuntimeError("DSpine2 reads GDN state only behind RecoverSSM")
    mask = masks[:num_reqs].bool()
    if other is None:
        # Every real row is a verify row; graph padding trails them.
        return spec[:num_reqs, 0].long()
    spec_row = (mask.long().cumsum(0) - 1).clamp_min(0)
    other_row = ((~mask).long().cumsum(0) - 1).clamp_min(0)
    return torch.where(
        mask,
        spec[spec_row.clamp_max(spec.shape[0] - 1), 0],
        other[other_row.clamp_max(other.shape[0] - 1)],
    ).long()


class GDNHistory:
    """The last three accepted inputs of the tapped GDN layers, per request."""

    def __init__(
        self, layers: Sequence[int], slots: int, hidden: int, device: torch.device
    ) -> None:
        self.rows = {
            layer: torch.zeros((slots, 3, hidden), dtype=torch.bfloat16, device=device)
            for layer in layers
        }
        self.valid = torch.zeros((slots, 3), dtype=torch.bool, device=device)

    def reset(self, slot: int | None = None) -> None:
        index = slice(None) if slot is None else slot
        self.valid[index] = False
        for rows in self.rows.values():
            rows[index] = 0

    def update(
        self,
        slots: torch.Tensor,
        last_rows: torch.Tensor,
        accepted: torch.Tensor,
        taps: dict[int, torch.Tensor],
    ) -> None:
        """Shift by the accepted count; rejected rows never enter."""
        columns = torch.arange(3, device=slots.device)
        shifted = accepted[:, None] + columns
        new = shifted >= 3
        old = (slots[:, None], shifted.clamp_max(2))
        source = (last_rows[:, None] + columns - 2).clamp_min(0)
        self.valid[slots] = new | self.valid[old]
        for layer, rows in self.rows.items():
            fresh = taps[layer][source].to(rows.dtype)
            rows[slots] = torch.where(new[..., None], fresh, rows[old])
