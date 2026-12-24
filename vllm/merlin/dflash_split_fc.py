# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Muse Glimmer: the drafter's ``fc`` split over the cards (``MERLIN_MUSE_SPLIT_FC``, strict 0/1,
default off).

``fc`` joins five layers of the main model, 33,280 inputs to 6,656 outputs: 443 MB of BF16 that every
card reads whole. Here each card computes its share of the outputs, and one all-reduce of rows that are
0 outside that share puts them together: x + 0 = x, so the sum rounds nothing. It is the exchange the
main model runs after every block, same shape and same path, so it is captured in the drafter's graph
like the others.

1 request, 16 rows: 0.53 ms measured, half of it is 0.27, the exchange 0.014 (1.39 ms for 102 of them
measured), so about 0.25 ms less. 8 requests: 0.77 to 0.39 + 0.07, about 0.32 less. Weights: 221 MB less
per card at two cards. The product has another shape, so its last bit can differ, and with it a draft.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear, ReplicatedLinear

logger = init_logger(__name__)

SWITCH = "MERLIN_MUSE_SPLIT_FC"


def join(part: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """[rows, width / world] of every card -> [rows, width] on all of them."""
    width = part.shape[-1]
    full = part.new_zeros(part.shape[0], width * world)
    full[:, rank * width : (rank + 1) * width] = part
    return tensor_model_parallel_all_reduce(full)


class SplitFc(ColumnParallelLinear):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.return_bias or self.gather_output or self.bias is not None:
            raise ValueError(f"{SWITCH}: fc needs bias=False, return_bias=False and gather_output=False")

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        if input_.dim() != 2:
            raise ValueError(f"{SWITCH}: fc takes [rows, features], got {tuple(input_.shape)}")
        return join(super().forward(input_), self.tp_rank, self.tp_size)


def fc_cls(target_config: Any, draft_quant_config: Any) -> type:
    """``ReplicatedLinear`` as today, or the split one for a BF16 Muse drafter on several cards."""
    import vllm.envs as envs
    from vllm.v1.qwen35_series import MUSE_GLIMMER_ARCHS

    if not envs.MERLIN_MUSE_SPLIT_FC or getattr(target_config, "architecture", None) not in MUSE_GLIMMER_ARCHS:
        return ReplicatedLinear
    world = get_tensor_model_parallel_world_size()
    if world == 1:
        return ReplicatedLinear
    if draft_quant_config is not None:
        raise ValueError(f"{SWITCH}=1 supports the BF16 drafter only")
    logger.info_once(
        "%s active: card %d of %d computes its share of the drafter's fc", SWITCH, get_tensor_model_parallel_rank(), world
    )
    return SplitFc
