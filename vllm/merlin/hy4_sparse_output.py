# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Output/LSE storage shared by serial Hy4 attention calls on one stream."""
import torch


class SparseOutputWorkspace:
    def __init__(self, device, rows, heads, dtype, latent_dim=512):
        self.rows, self.heads, self.latent_dim = rows, heads, latent_dim
        self.output = torch.empty(rows * heads * latent_dim, dtype=dtype, device=device)
        self.lse = torch.empty(rows * heads, dtype=torch.float32, device=device)

    def views(self, rows, heads, latent_dim, dtype):
        if (
            rows > self.rows or heads > self.heads
            or latent_dim != self.latent_dim or dtype != self.output.dtype
        ):
            raise RuntimeError("Hy4 sparse output exceeds the startup reservation")
        count = rows * heads
        return (
            self.output[:count * latent_dim].view(rows, heads, latent_dim),
            self.lse[:count].view(rows, heads),
        )
