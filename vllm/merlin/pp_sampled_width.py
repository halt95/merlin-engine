# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Width of the sampled tokens the last pipeline stage sends to the others.

The wire is always K + 1 columns wide for a batch with drafts (1 without), but
batch-sharded sampling returns only the batch's own widest row: narrower when
the batch drafted at a lower K, or when its drafts were cut at the model length.
`pad_to_wire` closes that gap; the readers stop at `num_sampled`, so the padding
is never read.

`StageWidthCheck` (dynamic K only) makes both stages prove they planned the same
row widths: the last stage sends its own along with the counts, and an earlier
stage compares them on the host once they have arrived, without a sync.
"""

from collections import deque

import numpy as np
import torch

from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import async_tensor_h2d

FAILED = -1


def row_widths(input_batch) -> np.ndarray:
    """Tokens each request can sample this step: its drafts + 1."""
    drafts = input_batch.num_draft_tokens_per_req
    if drafts is None:
        return np.ones(input_batch.num_reqs, dtype=np.int32)
    return np.asarray(drafts, dtype=np.int32) + 1


def pad_to_wire(sampled: torch.Tensor, width: int, input_batch) -> torch.Tensor | None:
    """`sampled` at the wire width, or None if its shape does not fit the batch."""
    shape = tuple(sampled.shape)
    if shape == (input_batch.num_reqs, width):
        return sampled
    if shape != (input_batch.num_reqs, int(row_widths(input_batch).max())):
        return None
    if shape[1] > width:
        return None
    return torch.nn.functional.pad(sampled, (0, width - shape[1]))


def mismatch_text(sampled: torch.Tensor, width: int, input_batch) -> str:
    return (
        f"PP sampled-token width mismatch on the last stage: sampled "
        f"{tuple(sampled.shape)}, but the batch has {input_batch.num_reqs} "
        f"requests with row widths {row_widths(input_batch).tolist()} and the "
        f"other stages receive {width} columns"
    )


class StageWidthCheck:
    """Compares the stages' row widths. One pending entry per relayed step."""

    def __init__(self) -> None:
        self._pending: deque = deque()

    def attach(self, counts: torch.Tensor, input_batch, failed: bool) -> torch.Tensor:
        """Last stage: `counts` [2, n] plus a row of widths (FAILED if it raises)."""
        widths = row_widths(input_batch)
        if failed:
            widths = np.full_like(widths, FAILED)
        row = async_tensor_h2d(widths, device=counts.device).to(counts.dtype)
        return torch.cat((counts, row.unsqueeze(0)))

    def expect(self, row: torch.Tensor, input_batch, stream) -> None:
        """Earlier stage, on the broadcast stream right after the receive."""
        host = torch.empty(
            row.shape,
            dtype=row.dtype,
            pin_memory=row.is_cuda and is_pin_memory_available(),
        )
        host.copy_(row, non_blocking=True)
        self._pending.append((stream.record_event(), host, row_widths(input_batch)))

    def poll(self) -> None:
        """Raise for any arrived step whose widths differ. Never waits."""
        while self._pending and self._pending[0][0].query():
            _, host, mine = self._pending.popleft()
            theirs = host.numpy()
            if np.array_equal(theirs, mine):
                continue
            if (theirs == FAILED).all():
                raise RuntimeError(
                    "PP sampled-token width mismatch: the last stage could not "
                    f"send a batch with row widths {mine.tolist()}; see its error"
                )
            raise RuntimeError(
                "PP sampled-token width mismatch between stages: this stage "
                f"planned row widths {mine.tolist()}, the last stage "
                f"{theirs.tolist()}"
            )
