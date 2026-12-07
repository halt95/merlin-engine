# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Bounded lookup; one explicit host decision, outside all captured graphs."""
import torch

from vllm.merlin.hy4_accept import suffix_tokens


class Lookup:
    def __init__(self, history, lengths, width=3):
        self.history, self.lengths, self.width = history, lengths, width
        self.scratch = torch.empty(16, dtype=torch.int32, device=history.device)
        self.hit = torch.empty(1, dtype=torch.int32, device=history.device)

    def propose(self, mapping, num_sampled, out):
        if mapping.numel() != 1 or out.shape != (1, self.width):
            raise ValueError("lookup consumes one request")
        if self.history.device.type == "cpu":
            out.fill_(-1)
            slot = int(mapping[0])
            if slot < 0 or int(num_sampled[0]) <= 0:
                return False
            n = int(self.lengths[slot])
            if n + self.width > self.history.shape[1]:
                return False
            candidate = suffix_tokens(
                self.history[slot, :n].tolist(), self.width)
            if candidate is None:
                return False
            out[0].copy_(torch.tensor(candidate, dtype=out.dtype))
            return True

        from vllm.merlin.hy4_accept_kernels import find_suffix, finish_suffix

        find_suffix[(16,)](
            self.history, self.lengths, mapping, num_sampled, self.scratch,
            self.history.shape[1], K=self.width, BLOCK=256)
        finish_suffix[(1,)](
            self.history, mapping, self.scratch, self.hit, out,
            self.history.shape[1], K=self.width)
        # This synchronization is a measured policy cost, even on misses.
        return bool(self.hit.item())
