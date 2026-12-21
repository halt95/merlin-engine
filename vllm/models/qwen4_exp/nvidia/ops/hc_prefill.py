# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 HyperConnection (NVIDIA): fused up projection + gate mix for prefill.

MERLIN_QWEN4_HC_PREFILL_FUSED (default off). Upstream vLLM #66791 ships
``_hc_up_gate_mix_triton_kernel`` (ops/hc.py), which runs the up projection and
the sigmoid gate mix in one kernel and never writes the ``[M, HC*H]`` gate to
HBM (about 10.9 GB per 4096-token chunk at H=2560). Upstream gates it on sm90.
Its arithmetic has no sm90 instruction, so this module lets sm8x use it for
``HC_PREFILL_MIN_M <= M <= HC_PREFILL_MAX_M`` tokens.

Output identity. The kernel rounds the gate to the activation dtype before the
sigmoid (as ``F.linear`` does) and mixes the streams in the order and with the
fp32 expression of ``hc_gate_mix``. The one thing it cannot prove off-device is
the accumulation order of the projection: it is one ascending-K chain of k16
MMAs, which is what cuBLAS's sm8x tensor-core kernels do at these shapes, but
cuBLAS's choice depends on shape and device. So the kernel is used only after a
one-time on-device probe found it bit-identical to the unfused chain
(``F.linear`` -> ``hc_gate_mix``) at every probe token count; any mismatch or
launch failure keeps the unfused chain and logs a warning. The CPU tests prove
the epilogue, tiling and masking with GEMM-exact inputs (any accumulation order
gives the same bits) and the dispatch and probe logic.
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.torch_utils import direct_register_custom_op

from .hc import (
    _hc_up_gate_mix_triton_kernel,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_triton_supported,
)

logger = init_logger(__name__)

# Prefill token counts that may take the fused kernel. Below the floor the
# unfused chain is faster (decode and verify widths); above the cap the probe
# has not run (its tensors would not fit beside a serving KV pool).
HC_PREFILL_MIN_M = 512
HC_PREFILL_MAX_M = 4096
# Token counts the probe runs: both ends, odd tails, and the 1.5x/2x steps
# where cuBLAS changes tile.
HC_PREFILL_PROBE_MS = (512, 513, 640, 777, 1000, 1024, 1500, 2048, 2049, 3000, 3333, 4095, 4096)
# Pipeline depths tried in order; depth changes no arithmetic, only whether the
# kernel fits sm86's 99 KiB of shared memory next to the epilogue layout.
HC_PREFILL_STAGES = (4, 3, 2)
_BLOCK_M, _BLOCK_N, _BLOCK_K = 64, 128, 32


def hc_prefill_launch(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
    num_stages: int,
) -> torch.Tensor:
    """The upstream kernel at ``num_stages`` (``hc_up_gate_mix_triton`` fixes 4)."""
    hidden = xn.shape[1] // 4
    rank = lowrank.shape[1]
    out = xn.new_empty(xn.shape[0], hidden)
    grid = (triton.cdiv(xn.shape[0], _BLOCK_M) * (xn.shape[1] // _BLOCK_N),)
    _hc_up_gate_mix_triton_kernel[grid](
        lowrank,
        w_up,
        xn,
        out,
        xn.shape[0],
        *lowrank.stride(),
        *w_up.stride(),
        *xn.stride(),
        hidden,
        rank,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        num_warps=4,
        num_stages=num_stages,
    )
    return out


def hc_prefill_reference(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    """The unfused chain ``lowrank`` (post-SiLU) takes without the switch."""
    gate = torch.nn.functional.linear(lowrank, w_up)
    return hc_gate_mix(xn, gate, hc_count)


def hc_prefill_device_ok(w_up: torch.Tensor) -> bool:
    """sm8x (Ampere / Ada) with a shape the kernel supports."""
    return bool(
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(80)
        and hc_up_gate_mix_triton_supported(w_up, 4)
    )


# Per (device, weight shape, dtype, HC): the verified pipeline depth, or 0 when
# the kernel is not used.
_VERIFIED: dict[tuple, int] = {}


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.view(torch.int16), b.view(torch.int16)))


def hc_prefill_probe(w_up: torch.Tensor, hc_count: int) -> int:
    """Fused vs unfused on this device at every token count in
    ``HC_PREFILL_PROBE_MS``; returns the first pipeline depth that launches and
    matches bit for bit at all of them, else 0. Never raises."""
    D, R = w_up.shape
    gen = torch.Generator(device=w_up.device)
    gen.manual_seed(0x4C5)
    last_error: str | None = None
    for stages in HC_PREFILL_STAGES:
        try:
            for m in HC_PREFILL_PROBE_MS:
                # Pad the row like the merged down+inject output so the probe
                # also covers a strided low-rank view.
                lr_full = torch.randn(
                    m, R + 16, device=w_up.device, dtype=w_up.dtype, generator=gen
                ).mul_(4)
                lowrank = hc_silu(lr_full[:, :R], hc_count)
                xn = torch.randn(
                    m, D, device=w_up.device, dtype=w_up.dtype, generator=gen
                )
                ref = hc_prefill_reference(lowrank, w_up, xn, hc_count)
                got = hc_prefill_launch(lowrank, xn, w_up, stages)
                if not _bits_equal(ref, got):
                    # An order mismatch is not a pipeline-depth problem.
                    last_error = f"differs from the cuBLAS chain at M={m}"
                    break
            else:
                return stages
            break
        except Exception as e:  # noqa: BLE001 - OutOfResources, compile errors
            last_error = f"{type(e).__name__} at num_stages={stages}: {e}"
    logger.warning(
        "Qwen4 HC prefill fused up/gate-mix: NOT used (%s); the unfused cuBLAS "
        "chain runs. MERLIN_QWEN4_HC_PREFILL_FUSED=1 is on but has no effect.",
        last_error,
    )
    return 0


def hc_prefill_verified_stages(w_up: torch.Tensor, hc_count: int) -> int:
    """Probe once per (device, shape); 0 = keep the unfused chain.

    Probing syncs and allocates, so it never runs inside a CUDA graph capture:
    there the unfused chain runs and the probe waits for an eager call."""
    key = (w_up.device, tuple(w_up.shape), w_up.dtype, hc_count)
    stages = _VERIFIED.get(key)
    if stages is None:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        with torch.no_grad():
            stages = hc_prefill_probe(w_up, hc_count)
        _VERIFIED[key] = stages
        if stages:
            logger.info(
                "Qwen4 HC prefill fused up/gate-mix: bit-identical to the cuBLAS "
                "chain at %d probe token counts in [%d, %d]; used for M in "
                "[%d, %d] (num_stages=%d)",
                len(HC_PREFILL_PROBE_MS),
                min(HC_PREFILL_PROBE_MS),
                max(HC_PREFILL_PROBE_MS),
                HC_PREFILL_MIN_M,
                HC_PREFILL_MAX_M,
                stages,
            )
    return stages


def hc_prefill_stages_for(
    num_tokens: int, w_up: torch.Tensor, hc_count: int
) -> int:
    """Pipeline depth for the fused kernel at ``num_tokens`` rows, or 0."""
    if num_tokens < HC_PREFILL_MIN_M:
        return 0
    if not hc_prefill_device_ok(w_up) or hc_count != 4:
        return 0
    # The start-up profile step can be wider than the cap (a 4,096 chunk has a step budget of 4,176). Probe there too: otherwise
    # the probe and its compile wait for the first real prompt, with the KV pool already allocated.
    stages = hc_prefill_verified_stages(w_up, hc_count)
    return stages if num_tokens <= HC_PREFILL_MAX_M else 0


def _hc_prefill_up_gate_mix(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    """``lowrank`` is the post-SiLU low-rank activation [M, R]."""
    stages = hc_prefill_stages_for(xn.shape[0], w_up, hc_count)
    if stages:
        return hc_prefill_launch(lowrank, xn, w_up, stages)
    return hc_prefill_reference(lowrank, w_up, xn, hc_count)


def _hc_prefill_up_gate_mix_fake(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del lowrank, w_up
    return xn.new_empty((xn.shape[0], xn.shape[1] // hc_count))


# An opaque op: the per-M choice runs with concrete sizes at call/capture time,
# never at trace time.
direct_register_custom_op(
    op_name="qwen4_exp_nv_hc_prefill_up_gate_mix",
    op_func=_hc_prefill_up_gate_mix,
    fake_impl=_hc_prefill_up_gate_mix_fake,
)


def hc_prefill_up_gate_mix(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_nv_hc_prefill_up_gate_mix(
        lowrank, w_up, xn, hc_count
    )


def hc_prefill_eligible(module: torch.nn.Module) -> bool:
    """Whether a GatedResidual routes its up/gate-mix through the prefill op
    (decided at init). The M and probe decisions happen per call."""
    import vllm.envs as envs

    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm

    up = module.input_mix_weight_up
    return bool(
        envs.MERLIN_QWEN4_HC_PREFILL_FUSED
        and current_platform.is_cuda()
        and not envs.VLLM_BATCH_INVARIANT
        and hc_prefill_device_ok(up.weight)
        # The probe compares against exactly this GEMM (F.linear).
        and is_stock_unquantized_gemm(
            getattr(up.quant_method, "_gemm_impl", None), up.weight
        )
    )


def hc_prefill_serves_fused_pre(w_up: torch.Tensor) -> bool:
    """MERLIN_QWEN4_HC_FUSED's op (ops/hc_fused.py) asks this for M above its
    own range; the module-level eligibility already ran there."""
    import vllm.envs as envs

    return bool(envs.MERLIN_QWEN4_HC_PREFILL_FUSED) and hc_prefill_device_ok(w_up)


__all__ = [
    "HC_PREFILL_MAX_M",
    "HC_PREFILL_MIN_M",
    "hc_prefill_eligible",
    "hc_prefill_launch",
    "hc_prefill_probe",
    "hc_prefill_reference",
    "hc_prefill_serves_fused_pre",
    "hc_prefill_stages_for",
    "hc_prefill_up_gate_mix",
]
