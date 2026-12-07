# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""``MERLIN_QWEN4_MOE_ALIGN_FUSED`` (strict 0/1, default 1).

The Marlin MoE align step (``moe_align_block_size`` +
``count_and_sort_expert_tokens``, two launches, 7.5 us per MoE layer on the
2x3090 TP2 profile of 2026-12-04) for Qwen4's 256 routed experts at decode
sizes (at most 8 tokens x top-8) runs as one Triton launch
(``vllm/merlin/hy4_chain_fuse_kernels.py``: the Hy4 512-expert kernel with the
expert count as a parameter). Only in a process that built a Qwen4 GDN layer
(``qwen4_decode_step.qwen4_official_built``; Flash-Next ``qwen4_exp`` stays on the stock align). Integer work only: every expert block
holds the same routed rows as stock (stock's own row order inside an expert
comes from atomics), and Marlin computes each row independently, so the
expert outputs are unchanged.
"""

import torch

from vllm.merlin import qwen4_decode_step as _step
from vllm.utils.torch_utils import direct_register_custom_op

QWEN4_ROUTED_EXPERTS = 256
ALIGN_MAX_ROWS = 8
ALIGN_MAX_TOPK = 8
ALIGN_BLOCKS = (8, 16, 32, 48, 64)

_ALIGN_ON: bool | None = None


def align_fused_on() -> bool:
    """MERLIN_QWEN4_MOE_ALIGN_FUSED, read once (before capture) and frozen."""
    global _ALIGN_ON
    if _ALIGN_ON is None:
        import vllm.envs as envs

        _ALIGN_ON = bool(envs.MERLIN_QWEN4_MOE_ALIGN_FUSED)
    return _ALIGN_ON


def align_applies(topk_ids, num_experts: int, block_size: int, expert_map,
                  ignore_invalid_experts: bool, pad_sorted_ids: bool,
                  return_scatter_idx: bool) -> bool:
    """The fused align serves exactly the Qwen4 decode call shape and falls
    back to stock for anything else (shape decided at trace time; the decode
    graphs are captured per size)."""
    if not (_step.qwen4_official_built() and num_experts == QWEN4_ROUTED_EXPERTS
            and align_fused_on()):
        return False
    if pad_sorted_ids or return_scatter_idx:
        return False
    if expert_map is not None and not ignore_invalid_experts:
        return False
    if not (topk_ids.dim() == 2 and 1 <= topk_ids.shape[0] <= ALIGN_MAX_ROWS
            and 1 <= topk_ids.shape[1] <= ALIGN_MAX_TOPK
            and topk_ids.dtype in (torch.int32, torch.int64)
            and block_size in ALIGN_BLOCKS
            and topk_ids.is_cuda and topk_ids.is_contiguous()
            and torch.version.hip is None):
        return False
    if expert_map is not None and not (
        expert_map.shape == (QWEN4_ROUTED_EXPERTS,)
        and expert_map.dtype == torch.int32 and expert_map.is_cuda
        and expert_map.is_contiguous() and expert_map.device == topk_ids.device
    ):
        return False
    return True


def align(topk_ids, block_size: int, expert_map):
    """(sorted_ids, expert_ids, num_tokens_post_pad), stock allocation sizes."""
    return torch.ops.vllm.qwen4_moe_align(topk_ids, expert_map, block_size)


def _align_sizes(n: int, block: int, experts: int) -> tuple[int, int]:
    # Stock moe_align_block_size allocation (pad_sorted_ids off).
    cap = n + experts * (block - 1)
    if n < experts:
        cap = min(n * block, cap)
    return cap, (cap + block - 1) // block


def _align_fake(ids: torch.Tensor, expert_map: torch.Tensor | None,
                block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap, blocks = _align_sizes(ids.numel(), block, QWEN4_ROUTED_EXPERTS)
    return (ids.new_empty((cap,), dtype=torch.int32),
            ids.new_empty((blocks,), dtype=torch.int32),
            ids.new_empty((1,), dtype=torch.int32))


def _align_impl(ids: torch.Tensor, expert_map: torch.Tensor | None,
                block: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.merlin.hy4_chain_fuse_kernels import align_experts

    out = _align_fake(ids, expert_map, block)
    align_experts(ids, expert_map, out, block, QWEN4_ROUTED_EXPERTS)
    return out


def _register() -> None:
    direct_register_custom_op(
        op_name="qwen4_moe_align", op_func=_align_impl, fake_impl=_align_fake,
        mutates_args=[], dispatch_key="CompositeExplicitAutograd",
        tags=(torch.Tag.needs_fixed_stride_order,),
    )


_register()
