# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: one rotary table lookup per pass (``MERLIN_MUSE_ROPE_ONCE``, strict 0/1, default off).

The compiled model folds ``table[positions]`` into the QK-norm kernel of each layer. There every
element of every head fetches its cosine and sine through the position, 39 sliding layers times two
kernels, always the same rows. Here the model looks the rows up once, before the first layer, and
each layer rotates with them. The rotation is the same code as before (vllm/ir/ops/rotary_embedding.py),
fed with the same BF16 values. The compiled graph is another one, so the switch is a compile factor.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.ir.ops.rotary_embedding import _apply_rope


def switched_on() -> bool:
    import vllm.envs as envs

    return bool(envs.MERLIN_MUSE_ROPE_ONCE)


def lookup(rotary_emb: Any, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """[tokens, head_dim] cosines and sines. Sized by the hidden states, as the op itself does,
    so that positions and tokens stay separate symbols in the compiled graph."""
    rows = rotary_emb.cos_sin_cache.index_select(0, positions[: hidden_states.shape[0]])
    return rows.to(hidden_states.dtype)


def rotate(
    cos_sin: torch.Tensor, query: torch.Tensor, key: torch.Tensor, head_dim: int, is_neox: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = cos_sin.chunk(2, dim=-1)
    return _apply_rope(query, cos, sin, head_dim, is_neox), _apply_rope(key, cos, sin, head_dim, is_neox)
