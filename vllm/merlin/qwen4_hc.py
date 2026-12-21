# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Merlin switches on the Qwen4 NVIDIA ``GatedResidual`` (hyperconnection.py).

The upstream-owned file keeps only thin ```` call sites (its
upstream-budget allowance is a few lines); the choices live here:

- ``MERLIN_QWEN4_HC_FUSED``        ops/hc_fused.py     (``_use_hc_fused``)
- ``MERLIN_QWEN4_HC_PREFILL_FUSED`` ops/hc_prefill.py   (``_use_hc_prefill``)
- ``MERLIN_QWEN4_HC_SM8X_DOWN``     ops/hc_sm8x.py      (``_use_hc_sm8x_down``)
- ``MERLIN_QWEN4_HC_SM8X_SMALL_M``  ops/hc_sm8x.py      (``_use_hc_sm8x_small_m``)

Engine defaults: HC_FUSED on, the other three off (the shipped Qwen4 3090 rows
turn HC_PREFILL_FUSED on, envs.py). With the two sm8x switches off, which is
their default, they add nothing: each call site is guarded by the flags set in
``init_hc_switches``, so every path in ``GatedResidual`` runs as before them.
"""

from __future__ import annotations

import torch

from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.qwen4_exp.nvidia.ops.hc_fused import hc_fused_eligible, hc_fused_pre
from vllm.models.qwen4_exp.nvidia.ops.hc_prefill import (
    hc_prefill_eligible,
    hc_prefill_up_gate_mix,
)
from vllm.models.qwen4_exp.nvidia.ops.hc_sm8x import (
    hc_sm8x_down,
    hc_sm8x_down_eligible,
    hc_sm8x_small_m_eligible,
    hc_sm8x_up_gate_mix,
)


def init_hc_switches(module: torch.nn.Module, w_up: torch.Tensor) -> None:
    """Set the per-module flags, at the end of ``GatedResidual.__init__``."""
    module._use_hc_fused = hc_fused_eligible(module)
    module._use_hc_prefill = hc_prefill_eligible(module)
    module._use_hc_sm8x_down = hc_sm8x_down_eligible(module)
    module._use_hc_sm8x_small_m = hc_sm8x_small_m_eligible(module)
    if module._use_hc_sm8x_small_m:
        from vllm.v1.ple_offload.cuda_guard import cuda_guard_installed

        # The PLE offload process builds the model with CUDA blocked and never runs these kernels: nothing to warm up.
        if cuda_guard_installed():
            return
        from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import (
            hc_up_gate_mix_small_m,
        )

        # Covers M <= 31, ops/hc_sm8x.py's HC_SM8X_SMALL_M_MAX.
        hc_up_gate_mix_small_m.register_warmup(
            module.hidden_size,
            module.hc_lowrank,
            32,
            w_up.dtype,
            torch.accelerator.current_device_index(),
        )


def hc_pre(
    module: torch.nn.Module, xn: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The pre chain (block input, injection) when ``_use_hc_fused`` or
    ``_use_hc_sm8x_down`` is set.

    Fused: ``hc_fused_pre`` (it handles the sm8x switches itself). Otherwise
    the split-K down+SiLU of vllm#72080, then the module's own up/gate mix. The
    split-K route is only eligible on sm8x, where the sm90/sm100 down branches
    of ``_down_and_inject`` are never taken.
    """
    if module._use_hc_fused:
        return hc_fused_pre(module, xn)
    layer = module.input_mix_weight_down_block_inject
    if isinstance(layer, MergedColumnParallelLinear):
        lowrank, injection = hc_sm8x_down(
            xn, layer.weight, module.hc_lowrank, module.hc_count, True
        )
    else:
        lowrank, injection = module._down_and_inject(xn)
    return module._up_gate_mix(lowrank, xn), injection


def hc_up_gate_mix(
    module: torch.nn.Module,
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
) -> torch.Tensor:
    """Up/gate mix when ``_use_hc_prefill`` or ``_use_hc_sm8x_small_m`` is set
    (and the up projection is not LoRA-wrapped).

    The sm8x small-M op covers M <= 31; every other M runs the prefill op or the
    plain chain inside it, as with the small-M switch off.
    """
    if module._use_hc_sm8x_small_m:
        return hc_sm8x_up_gate_mix(
            lowrank, w_up, xn, module.hc_count, False, module._use_hc_prefill
        )
    return hc_prefill_up_gate_mix(lowrank, w_up, xn, module.hc_count)
