# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Full-vocabulary BF16 draft projection, opt-in and graph-hashed.

M=1 uses an error-compensated FP32 SIMT reduction. BF16 products are exact
in FP32 for the normal finite range; TwoSum retains addition residuals.
This removes the uncorrected tensor-core accumulation of the earlier
four-card draft-head prototype at M=1. M>=2 retains that prototype's fixed
tensor-core reduction. The BF16 weights and output representation are
unchanged.

Split/full identity is required at the SAME request count, including the
supported graph padding. A single request must never pad to M>=2 (the
split planner enforces this). Row-alone equivalence across M=1 and M>=2
is deliberately not claimed. Numerical admission is the strict FP32
comparison in tests/merlin/test_draft_head_gemm_gpu.py; no accuracy waiver.
"""

from __future__ import annotations

from functools import cache

import torch

from vllm import flashnext_family
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

KNOB = "VLLM_MERLIN_DRAFT_HEAD_KERNEL"

# MTP drafters accepted by the deterministic draft-head kernel and the
# four-card draft-head attach gate.
ALLOWED_MTP_ARCHES: tuple[str, ...] = (
    flashnext_family.CANONICAL_ARCH["mtp"],
    "Qwen3_5MoeMTP",
)

# Tensor-core configuration. Changes here can change the M>=2 logits' bits:
# they are part of the kernel's definition, not tuning knobs.
BLOCK_N = 64  # vocabulary rows per program
BLOCK_M = 16  # request rows per tensor-core tile (smallest BF16 MMA M)
BLOCK_K = 128  # K per step; Flash-Next K = 2560 = 20 steps
NUM_WARPS = 4
# Pipeline depth only (no effect on the arithmetic): 4 x (64 x 128 + 128 x 16)
# BF16 = 80 KiB of shared memory for one M tile, 3 stages (72 KiB) for two;
# both fit the 99 KiB per block of sm_86 and sm_89.
NUM_STAGES = 4
NUM_STAGES_WIDE = 3
MAX_M_TILES = 2  # up to 32 request rows in one pass over W
# Accumulation across K blocks. True: each block's tensor-core dot starts from
# zero and the block sums are added in IEEE FP32, in block order, so the
# tensor core's internal accumulator only ever sums BLOCK_K products. False:
# the dot accumulates into the running sum inside the tensor core for all of
# K. Both are deterministic; True bounds the tensor core's reduced-precision
# accumulation to one block. Part of the kernel's definition.
FRESH_BLOCK_ACC = True


def is_enabled() -> bool:
    import vllm.envs as envs

    return bool(envs.VLLM_MERLIN_DRAFT_HEAD_KERNEL)


@triton.jit
def _two_sum(a, b):
    s = a + b
    z = s - a
    e = (a - (s - z)) + (b - z)
    return s, e


@triton.jit
def _merge_sum(ah, al, bh, bl):
    h, e = _two_sum(ah, bh)
    return _two_sum(h, (al + bl) + e)


@triton.jit
def _gemv_compensated(x, w, y, N, K: tl.constexpr, SW: tl.constexpr):
    # Four vocabulary rows, 256 lanes along K. Ten iterations at K=2560.
    # No atomics, split-K workspace, autotuning or BF16 partial sums.
    n = tl.program_id(0) * 4 + tl.arange(0, 4)
    k = tl.arange(0, 256)
    hi = tl.zeros((4, 256), tl.float32)
    lo = tl.zeros((4, 256), tl.float32)
    for start in range(tl.cdiv(K, 256)):
        kk = start * 256 + k
        xv = tl.load(x + kk, kk < K, 0).to(tl.float32)
        wv = tl.load(
            w + n[:, None] * SW + kk[None, :],
            (n[:, None] < N) & (kk[None, :] < K),
            0,
        ).to(tl.float32)
        hi, err = _two_sum(hi, wv * xv[None, :])
        lo = lo + err
    hi, lo = tl.reduce((hi, lo), 1, _merge_sum)
    tl.store(y + n, (hi + lo).to(tl.bfloat16), n < N)


@triton.jit
def _draft_head_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    M_TILE: tl.constexpr,
    FRESH_ACC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = (pid_m * M_TILE) * BLOCK_M + tl.arange(0, BLOCK_M * M_TILE)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_N, BLOCK_M * M_TILE), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        x = tl.load(
            x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None],
            mask=mask_m[None, :],
            other=0.0,
        )
        if FRESH_ACC:
            acc += tl.dot(w, x)
        else:
            acc = tl.dot(w, x, acc)
    out = acc.to(tl.bfloat16)
    tl.store(
        out_ptr + offs_m[None, :] * stride_om + offs_n[:, None],
        out,
        mask=mask_n[:, None] & mask_m[None, :],
    )


def unsupported_reason(weight: torch.Tensor) -> str | None:
    """Why the kernel cannot serve this head, or None."""
    if not weight.is_cuda:
        return "a CUDA device"
    major, _ = torch.cuda.get_device_capability(weight.device)
    if major < 8:
        return "compute capability 8.0 or newer (BF16 tensor cores)"
    if weight.dtype != torch.bfloat16:
        return f"a BF16 head weight (got {weight.dtype})"
    if weight.dim() != 2 or weight.stride(1) != 1:
        return "a 2-D head weight with contiguous rows"
    if weight.shape[1] % BLOCK_K:
        return f"a hidden size that is a multiple of {BLOCK_K} (got {weight.shape[1]})"
    return None


def det_linear(
    x: torch.Tensor, weight: torch.Tensor, fresh_acc: bool = FRESH_BLOCK_ACC
) -> torch.Tensor:
    """``x @ weight.T`` in BF16 with the fixed order above. x: [M, K] BF16.
    ``fresh_acc`` exists for the accuracy comparison in the GPU test; the
    engine always uses the module's ``FRESH_BLOCK_ACC``."""
    m, k = x.shape
    n = weight.shape[0]
    assert weight.shape[1] == k and x.dtype == weight.dtype == torch.bfloat16
    assert x.device == weight.device and x.is_cuda
    assert weight.stride(1) == 1 and k % BLOCK_K == 0
    if x.stride(1) != 1:
        x = x.contiguous()
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    if m == 1:
        _gemv_compensated[(triton.cdiv(n, 4),)](
            x, weight, out, n,
            K=k, SW=weight.stride(0),
            num_warps=4, enable_fp_fusion=False,
        )
        return out
    m_tile = 1 if m <= BLOCK_M else MAX_M_TILES
    grid = (triton.cdiv(n, BLOCK_N), triton.cdiv(m, BLOCK_M * m_tile))
    _draft_head_kernel[grid](
        x,
        weight,
        out,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        BLOCK_N=BLOCK_N,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        M_TILE=m_tile,
        FRESH_ACC=fresh_acc,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES if m_tile == 1 else NUM_STAGES_WIDE,
    )
    return out


class DraftHeadGemm:
    """The draft passes' head projection with the deterministic kernel."""

    def __init__(self, lm_head, logits_processor, vocab_size: int):
        self.lm_head = lm_head
        self.logits_processor = logits_processor
        self.vocab_size = vocab_size

    def __call__(self, hidden_states: torch.Tensor) -> torch.Tensor:
        local = det_linear(hidden_states, self.lm_head.weight)
        if self.lm_head.tp_size > 1:
            local = self.logits_processor._gather_logits(local)
        return local[..., : self.vocab_size]


def warm_kernels(weight: torch.Tensor, max_rows: int = 16) -> None:
    """Compile the deterministic draft-head Triton kernels before serving."""
    if not weight.is_cuda:
        return
    if unsupported_reason(weight) is not None:
        return
    rows = (1, 2) if max_rows <= BLOCK_M else (1, 2, BLOCK_M + 1)
    k = weight.shape[1]
    with torch.inference_mode():
        for m in rows:
            dummy = torch.zeros((m, k), dtype=torch.bfloat16, device=weight.device)
            det_linear(dummy, weight)
    torch.accelerator.synchronize(weight.device)


@cache
def _log_once(device: str) -> None:
    logger.info_once(
        "%s: draft passes project through the deterministic head kernel on %s "
        "(BLOCK_N=%d BLOCK_M=%d BLOCK_K=%d warps=%d stages=%d)",
        KNOB,
        device,
        BLOCK_N,
        BLOCK_M,
        BLOCK_K,
        NUM_WARPS,
        NUM_STAGES,
        scope="process",
    )


def build(draft_model, local_argmax: bool = False) -> DraftHeadGemm | None:
    """Last stage, at draft-model load: the kernel's projection when the switch
    is on; refuses (with the reason) a head it cannot serve."""
    if not is_enabled():
        return None
    if local_argmax:
        raise ValueError(
            f"{KNOB}=1 is not compatible with use_local_argmax_reduction "
            "(that path never computes the draft logits)."
        )
    if type(draft_model).__name__ not in ALLOWED_MTP_ARCHES:
        raise ValueError(
            f"{KNOB}=1 supports Flash-Next and Qwen3.5-MoE MTP drafters only, "
            f"got {type(draft_model).__name__}."
        )
    if getattr(draft_model, "draft_vocab_ids", None) is not None:
        raise ValueError(f"{KNOB}=1 requires the full draft vocabulary.")
    head = getattr(draft_model, "lm_head", None)
    lp = getattr(draft_model, "logits_processor", None)
    if head is None or lp is None or not hasattr(head, "weight"):
        raise ValueError(f"{KNOB}=1 needs a draft model with lm_head and logits.")
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if type(head.quant_method) is not UnquantizedEmbeddingMethod:
        raise ValueError(
            f"{KNOB}=1 needs the plain BF16 head, got "
            f"{type(head.quant_method).__name__}."
        )
    if lp.logits_as_input or lp.soft_cap is not None or lp.scale != 1.0:
        raise ValueError(f"{KNOB}=1 needs plain draft logits (no soft cap, no scale).")
    reason = unsupported_reason(head.weight)
    if reason is not None:
        raise ValueError(f"{KNOB}=1 needs {reason}.")
    _log_once(str(head.weight.device))
    return DraftHeadGemm(head, lp, lp.org_vocab_size)


def build_for_speculator(speculator) -> DraftHeadGemm:
    """Switch on, last stage, at draft load: the projection for a speculator
    whose draft passes go through ``DraftModelSpeculator.compute_draft_logits``
    (the hook that uses it). Speculators that project their own way (one head
    per MTP module, a subclass override) or lack the attributes the kernel
    needs are refused by name rather than left on cuBLAS silently."""
    from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

    name = type(speculator).__name__
    if speculator.vllm_config.lora_config is not None:
        raise ValueError(f"{KNOB}=1 does not support LoRA head adapters.")
    if (
        getattr(type(speculator), "compute_draft_logits", None)
        is not DraftModelSpeculator.compute_draft_logits
    ):
        raise ValueError(
            f"{KNOB}=1: {name} computes its draft logits itself, so the kernel "
            "would not be used; turn the switch off for this drafter."
        )
    model = getattr(speculator, "model", None)
    config = getattr(speculator, "speculative_config", None)
    local_argmax = getattr(config, "use_local_argmax_reduction", None)
    if model is None or local_argmax is None:
        raise ValueError(
            f"{KNOB}=1: {name} carries no draft model or speculative config to "
            "build the draft-head kernel from."
        )
    return build(model, bool(local_argmax))


__all__ = [
    "ALLOWED_MTP_ARCHES",
    "BLOCK_K",
    "DraftHeadGemm",
    "build",
    "build_for_speculator",
    "det_linear",
    "is_enabled",
    "unsupported_reason",
    "warm_kernels",
]
