# SPDX-License-Identifier: Apache-2.0
"""Pack independent Hy4 sums without commuting a projection with a sum.

MERLIN_HY4_PAIR_REDUCE (default off). On the Hy4
Flash TP2 + EP row the MoE runs as MoE TP1/EP2; the latent routed output
(4, 1536) and the shared-expert output (4, 3072) are then two independent TP2
sums. With the switch on they travel in one all-reduce of a (6, 3072) buffer.
"""
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_taken = 0


def can_pair(routed: torch.Tensor, shared: torch.Tensor | None) -> bool:
    return (
        shared is not None
        and routed.shape == (4, 1536)
        and shared.shape == (4, 3072)
        and routed.dtype == shared.dtype == torch.bfloat16
        and routed.device == shared.device
        and routed.is_contiguous()
        and shared.is_contiguous()
    )


def pair_reduce_eligible(
    cfg,
    transform,
    routed: torch.Tensor,
    shared: torch.Tensor | None,
    already_reduced: bool,
    *,
    require_cuda: bool = True,
) -> bool:
    """The MoERunner gate: True when this step's two sums may share one collective.

    ``cfg`` is the runner's moe_config (TP2 + EP is MoE TP1/EP2, not TP2/EP2);
    ``transform`` is the routed output transform, which carries
    ``merlin_pair_reduce`` from the model build."""
    return bool(
        getattr(transform, "merlin_pair_reduce", False)
        and cfg.tp_size == 1
        and cfg.ep_size == 2
        and cfg.dp_size == 1
        and cfg.pcp_size == 1
        and not cfg.is_sequence_parallel
        and not cfg.skip_final_all_reduce
        and not already_reduced
        and not getattr(transform, "reduce_commutative", False)
        and (routed.is_cuda or not require_cuda)
        and can_pair(routed, shared)
    )


def note_paired() -> None:
    """Count a paired reduction; the first one logs once (a benchmark run counts only
    if this line is in its boot log). Under CUDA graphs this runs at capture."""
    global _taken
    _taken += 1
    if _taken == 1:
        logger.info(
            "HY4 paired TP2 reduction taken: routed (4, 1536) and shared (4, 3072) "
            "sums in one all-reduce (MERLIN_HY4_PAIR_REDUCE=1)"
        )


def paired_count() -> int:
    return _taken


def pack_pair(routed: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
    # (6, 3072) is an already-prepared IPC shape; width 4608 is not.
    # The copy does no arithmetic. Do not add shared to routed before TP sum.
    return torch.cat((routed.reshape(-1), shared.reshape(-1))).view(6, 3072)


def unpack_pair(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flat = packed.view(-1)
    return flat[:6144].view(4, 1536), flat[6144:].view(4, 3072)
