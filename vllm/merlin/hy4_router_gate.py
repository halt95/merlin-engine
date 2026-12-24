# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 MoE router gate held at the checkpoint's dtype.

The Hy4 gate is a ``GateLinear`` with fp32 parameters and fp32 logits. The
checkpoint stores it BF16 (``mlp.gate.weight`` is BF16 in the tencent/Hy4-flash
safetensors headers; the hy4rtn packs leave the gate unquantized), so the fp32
parameter is an exact upcast of BF16 values held at twice the bytes: [512,
3072] fp32 = 6 MiB per MoE layer, 63 MiB on the 21-layer last stage.

Where ``GateLinear`` has no fp32-weight kernel for this device (no SM90+/gfx950
tier: the 3090 path), its forward is tier 7: ``x.to(float32)`` and the
unquantized GEMM on the fp32 weight. ``CheckpointDtypeGate`` keeps the weight
at the dtype the checkpoint delivers and runs that same tier-7 GEMM on
``weight.to(float32)``: the same fp32 operands, so the same logits, bit for bit.
A checkpoint that delivers fp32 is stored fp32. Where a specialized fp32-weight
tier is eligible the layer is the stock ``GateLinear``.

That upcast is a captured copy kernel: [512, 3072] BF16 -> FP32 on
every MoE layer of every decode step (about 12 us each on a 3090, 41 layers).
With MERLIN_HY4_GATE_FP32=1 the layer keeps the fp32 parameter ``GateLinear``
built (the stock loader's exact upcast, once, at load), so the forward's
``weight.to(float32)`` returns the parameter itself and launches nothing: the
same fp32 operands and the same GEMM, at +3 MiB per MoE layer per rank. Default
off (the BF16-held weight above).

with MERLIN_HY4_FUSED_ROUTER=1, supported
decode inputs use a single Triton GEMV instead of the casts and GEMM. This
opt-in changes the FP32 reduction order; the stock selection kernel still
follows it in the MoE runner.
"""

from __future__ import annotations

import logging

import torch
from torch.nn import Parameter

import vllm.envs as envs
from vllm.merlin.hy4_fused_router import (
    fused_router_gate,
    fused_router_requested,
)
from vllm.merlin.stand_down import stand_down
from vllm.model_executor.layers.fused_moe import GateLinear
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform

logger = logging.getLogger("vllm.merlin.hy4_router_gate")

_STORABLE = (torch.bfloat16, torch.float16, torch.float32)
_logged_fp32_resident = False
_logged_fp32_stand_down = False


def fp32_resident_requested() -> bool:
    """MERLIN_HY4_GATE_FP32, read through vllm.envs (strict 0/1)."""
    return bool(envs.MERLIN_HY4_GATE_FP32)


def stores_checkpoint_dtype(gate: GateLinear) -> bool:
    """True when ``gate``'s forward is the tier-7 fp32 GEMM (nothing else reads the
    fp32 weight), so storing it narrower and upcasting at compute is exact."""
    return bool(
        current_platform.is_cuda()
        and gate.is_unquantized
        and gate.bias is None
        and gate.weight.dtype == torch.float32
        and gate.out_dtype == torch.float32
        and not gate.allow_specialized_router_gemm
        and not gate.allow_fp32_router_gemm
        and not gate.allow_ll_fp32w_gemm
        and not gate.allow_ll_bf16_gemm
        and not gate.allow_bf16x3_router_gemm
        and not gate.allow_rocm_bf16x3_router_gemm
    )


class CheckpointDtypeGate(GateLinear):
    def __init__(self, *args, storage_dtype: torch.dtype = torch.bfloat16, **kwargs):
        super().__init__(*args, **kwargs)
        self._fused_router_enabled = fused_router_requested()
        self.fp32_resident = False
        self.stores_checkpoint_dtype = stores_checkpoint_dtype(self)
        if not self.stores_checkpoint_dtype:
            if fp32_resident_requested():
                global _logged_fp32_stand_down
                if not _logged_fp32_stand_down:
                    _logged_fp32_stand_down = True
                    logger.warning(
                        "HY4 router gate INERT (MERLIN_HY4_GATE_FP32=1 is set "
                        "but gate stands down): gate does not use tier-7 "
                        "checkpoint-dtype storage"
                    )
            self._warn_fused_router("the router gate has a native FP32 kernel here")
            return
        if envs.VLLM_BATCH_INVARIANT:
            self._warn_fused_router("batch-invariant mode is on")
        elif not envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK:
            self._warn_fused_router("VLLM_USE_FUSED_MOE_GROUPED_TOPK is off")
        elif tuple(self.weight.shape) != (512, 3072):
            self._warn_fused_router(
                f"it needs a 512 x 3072 gate, not {tuple(self.weight.shape)}"
            )
        if fp32_resident_requested():
            if self._fused_router_enabled:
                raise ValueError(
                    "MERLIN_HY4_GATE_FP32 conflicts with MERLIN_HY4_FUSED_ROUTER "
                    "(the fused GEMV reads the BF16 weight)"
                )
            # Keep GateLinear's fp32 parameter and its stock loader: forward's
            # weight.to(float32) is then the parameter itself (no copy kernel).
            self.fp32_resident = True
            global _logged_fp32_resident
            if not _logged_fp32_resident:
                _logged_fp32_resident = True
                logger.info(
                    "HY4 router gate: FP32 weight resident (MERLIN_HY4_GATE_FP32=1), "
                    "no per-step upcast"
                )
            return
        old = self.weight
        new = Parameter(
            torch.empty(old.shape, dtype=storage_dtype, device=old.device),
            requires_grad=False,
        )
        attrs = dict(old.__dict__)
        attrs["weight_loader"] = self._checkpoint_dtype_loader
        self.register_parameter("weight", new)
        set_weight_attrs(new, attrs)

    def _warn_fused_router(self, reason: str) -> None:
        if self._fused_router_enabled:
            stand_down(
                logger, "MERLIN_HY4_FUSED_ROUTER", reason, "the stock router gate"
            )

    def _checkpoint_dtype_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        # Hold exactly what the checkpoint delivers: re-type the storage to its dtype.
        if loaded_weight.dtype != param.dtype:
            dtype = loaded_weight.dtype if loaded_weight.dtype in _STORABLE else torch.float32
            param.data = torch.empty(param.shape, dtype=dtype, device=param.device)
        if param.dtype != torch.bfloat16:
            self._warn_fused_router(f"the checkpoint's gate is {param.dtype}, not BF16")
        self.weight_loader(param, loaded_weight)

    def forward(self, x: torch.Tensor):
        if not self.stores_checkpoint_dtype:
            return super().forward(x)
        # The stock MoE router remains launch two.
        # Keep the shape decision inside the custom op, outside Dynamo tracing.
        if (
            self._fused_router_enabled
            and not envs.VLLM_BATCH_INVARIANT
            and envs.VLLM_USE_FUSED_MOE_GROUPED_TOPK
        ):
            return self._return(fused_router_gate(x, self.weight))
        # GateLinear tier 7 on the fp32 weight it would have held.
        x = x.to(torch.float32)
        weight = self.weight.to(torch.float32)
        if envs.VLLM_BATCH_INVARIANT and (
            current_platform.is_cuda_alike() or current_platform.is_xpu()
        ):
            from vllm.model_executor.determinism.batch_invariant import (
                linear_batch_invariant,
            )

            output = linear_batch_invariant(x, weight, None)
        else:
            output = self.quant_method._gemm_impl(self, x, weight, None)
        return self._return(output)
