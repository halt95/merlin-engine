# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""IndexPool reuses sparse MLA partials before attention overwrites them.
Both are scratch, fully written before reading, serial on the same stream.
At CHUNK=1024, 32 gathered heads, MLA already reserves the 64 MiB logits cap.
"""

import torch

from vllm.merlin import hy4_kernels as kernels


class PrefillWorkspace:
    def __init__(self, owner, elements):
        if elements <= 0:
            raise ValueError("IndexPool workspace must be positive")
        self.device, self.elements = owner.device, elements
        # Model construction only. Later layers may enlarge this reservation.
        kernels.reserve_sparse_workspace(self.device, (elements + 511) // 512, 1)
        # Last stream that borrowed the IndexPool view.
        self.stream = torch.cuda.current_stream(owner.device) if owner.is_cuda else None

    @property
    def buffer(self):
        # Resolve after model load, so no view pins an earlier, smaller buffer.
        key = (self.device.type, self.device.index)
        return kernels._SPARSE_WORKSPACE[key][0][:self.elements]

    def view(self, rows, width, *, full_graph=False):
        # Keep the IndexPool alias out of CUDA graphs. Eager warm-up can borrow
        # it on the capture stream. graph_capture joins that stream on exit
        # before serving can touch the partials through any path.
        if full_graph:
            return None
        if self.device.type == "cuda":
            if torch.cuda.is_current_stream_capturing():
                return None
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != self.stream.cuda_stream:
                current.wait_stream(self.stream)
                self.stream = current
        if rows < 0 or width < 0 or rows * width > self.elements:
            raise ValueError("Hy4 IndexPool scratch exceeds its boot reservation")
        return self.buffer[:rows * width].view(rows, width)


def reserve(owner, elements):
    workspace = getattr(owner, "_hy4_prefill_workspace", None)
    if workspace is None:
        workspace = PrefillWorkspace(owner, elements)
        owner._hy4_prefill_workspace = workspace
    elif workspace.elements != elements:
        raise ValueError("Hy4 indexers disagree on their workspace budget")
    return workspace
