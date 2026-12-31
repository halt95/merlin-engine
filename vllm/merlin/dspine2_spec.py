# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Fixed layer assignment of DSpine2 for Qwen4-35B-A3B.

Source: `DSpine2SpeculatorConfig` in vLLM pull request #76908 (by lcz479)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DSpine2Shape:
    hidden_size: int = 2048
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    block_size: int = 8
    pass1_topk: int = 1024
    # Selected target rows per layer: at most k_sel, the last w_loc always.
    k_sel: int = 2048
    w_loc: int = 512
    qsa_head_dim: int = 256
    qsa_layers: tuple[int, ...] = (23, 27, 31, 35, 39)
    gdn_layer_map: tuple[int | None, ...] = (None, None, 34, 34, 38)
    gdn_modes: tuple[str, ...] = (
        "none",
        "none",
        "readonly",
        "inblock_wy",
        "inblock_wy",
    )
    # Target layers whose attention input is tapped.
    feature_layers: tuple[int, ...] = (20, 24, 28, 32, 36)

    @property
    def gdn_layers(self) -> tuple[int, ...]:
        return tuple(sorted({i for i in self.gdn_layer_map if i is not None}))

    @property
    def aux_layers(self) -> tuple[int, ...]:
        return tuple(sorted({*self.feature_layers, *self.gdn_layers}))
