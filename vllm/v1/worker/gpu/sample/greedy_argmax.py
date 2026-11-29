# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Portable upstream greedy-argmax fallback for the 0.33 DSpark path."""

import torch


# Source: https://github.com/vllm-project/vllm/blob/eb7981b5f9/vllm/v1/worker/gpu/sample/greedy_argmax.py#L35-L46  # noqa: E501
def greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    # Upstream contract: NaN as -inf, first
    # ties. On NaN-free logits masked_fill is a no-op, so the result is
    # bitwise torch.argmax.
    """Like `logits.argmax(dim=-1)`, but treats NaNs as -inf.
    Ties resolve to the first index.
    """
    return logits.masked_fill(logits.isnan(), float("-inf")).argmax(dim=-1)
