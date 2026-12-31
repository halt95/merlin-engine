# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 HyperConnection small-M decode kernels on sm8x.

Two opt-in switches, both off by default (off = the existing ops run,
unchanged):

- ``MERLIN_QWEN4_HC_SM8X_DOWN`` (upstream vllm#72080): the merged down+inject
  projection runs as a split-K Triton GEMM (fp32 partials, one reduce
  epilogue) for decode token counts, instead of cuBLAS. The bf16 rounding
  point is the same as the Linear's, but the fp32 summation order differs, so
  the result is not bit-identical (upstream: ~39 % of outputs differ by one
  bf16 ulp, closer to an fp32 reference). On sm_86 with Qwen4-35B-A3B's shape
  it also picks the tiles measured on an RTX 3090 (_SM86_DOWN_TILES),
  and hc_fused's up kernel takes 16 instead of 8 outputs per program there.
  That up tile is bit-identical (hc_fused's probe checks it on the device).
- ``MERLIN_QWEN4_HC_SM8X_SMALL_M`` (upstream vllm#72822): the CuTe DSL small-M
  up-projection + sigmoid + 4-stream mean (``hc_up_gate_mix_small_m``, which
  ships SM80+ but was dispatched on SM90/SM100 only) runs on sm8x for
  1 <= M <= 31. Not bit-identical (upstream tested at atol/rtol 1e-2), and it
  replaces MERLIN_QWEN4_HC_FUSED's bit-identical kernel at those M when on.

Both choices are made per call with concrete token counts inside opaque custom
ops (never at trace time), and every M outside a kernel's range runs exactly
the chain the switch-off path runs.

With MERLIN_QWEN4_HC_SM8X_DOWN set, each worker logs one line: "... active" at
the first split-K launch (normally while the graphs are captured), or
stand_down's "is set but does not run" with the reason. Switch off: no line.
"""

import torch
import torch.nn.functional as F

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

from .hc import hc_gate_mix, hc_silu, hc_up_gate_mix_small_m_supported

logger = init_logger(__name__)

# vllm#72822 on SM80: the CuTe small-M kernel for M < 32.
HC_SM8X_SMALL_M_MAX = 31


# ---------------------------------------------------------------------------
# vllm#72080: split-K down+inject GEMM (+ SiLU)
# ---------------------------------------------------------------------------
def hc_sm8x_down_max_m(k: int) -> int:
    """Largest M the split-K kernel takes (upstream's A100/A10/L40S/L4/3080
    sweep: never slower than Linear + hc_silu up to here)."""
    return 32 if k > 8192 else 64


def hc_sm8x_down_supported(weight: torch.Tensor, rank: int, hc_count: int) -> bool:
    """Static eligibility: sm8x, fp16/bf16, K a multiple of BLOCK_K 128 x 8."""
    return bool(
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(80)
        and weight.dim() == 2
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.shape[1] % 1024 == 0
        and weight.shape[0] >= rank + hc_count
        and weight.stride(1) == 1
    )


# (SPLIT_K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for one and for
# eight DFlash2 requests (8 and 64 rows), RTX 3090, cold weights inside CUDA
# graphs, 80 down + up pairs: 1.498 -> 1.306 ms and 2.553 -> 1.971 ms
# against cuBLAS down + the 8-output up tile. 33-63 rows run the 64-row grid.
# 1-7 and 9-32 rows were not measured and keep upstream's tiles.
_SM86_DOWN_TILES = {8: (8, 16, 32, 128, 4, 3), 64: (16, 64, 64, 64, 4, 3)}


def hc_sm86_tile_rows(num_tokens: int, rank: int, hc_count: int, k: int) -> int:
    """The measured size (8 or 64) whose tiles serve num_tokens, else 0."""
    if (rank, hc_count, k) != (256, 4, 8192):
        return 0
    rows = 8 if num_tokens == 8 else 64 if 32 < num_tokens <= 64 else 0
    if rows and current_platform.get_device_capability() == (8, 6):
        return rows
    return 0


def hc_sm86_up_block_j(num_tokens: int, rank: int, hc_count: int, k: int) -> int:
    """Outputs per program of hc_fused's up kernel beside the split-K down."""
    return 16 if hc_sm86_tile_rows(num_tokens, rank, hc_count, k) else 8


def _hc_down_config(num_tokens: int, n: int, k: int, num_sms: int) -> tuple[int, ...]:
    """(SPLIT_K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages).

    Tiles by M bucket (upstream's RTX 3080 sweep); SPLIT_K is the smallest
    power of two giving at least 2 programs per SM, so the weight read uses
    every SM.
    """
    block_m = min(triton.next_power_of_2(num_tokens), 32)
    block_n, block_k, warps = (16, 128, 2) if num_tokens <= 8 else (32, 64, 4)
    tiles = triton.cdiv(n, block_n) * triton.cdiv(num_tokens, block_m)
    split_k = 1
    while (
        tiles * split_k < 2 * num_sms
        and split_k < 32
        and k % (2 * split_k * block_k) == 0
    ):
        split_k *= 2
    return split_k, block_m, block_n, block_k, warps, 3


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_partial_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    num_tokens,
    stride_x,
    stride_w,
    K_SPLIT: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    pid_k = tl.program_id(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(pid_k * K_SPLIT, (pid_k + 1) * K_SPLIT, BLOCK_K):
        a = tl.load(
            x_ptr + offs_m[:, None] * stride_x + (k + offs_k)[None, :],
            mask=offs_m[:, None] < num_tokens,
            other=0.0,
        )
        b = tl.load(
            w_ptr + offs_n[:, None] * stride_w + (k + offs_k)[None, :],
            mask=offs_n[:, None] < N,
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
    ws = ws_ptr + (pid_k * num_tokens + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(ws, acc, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < N))


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_epilogue_kernel(
    ws_ptr,
    lowrank_ptr,
    inj_ptr,
    num_tokens,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    APPLY_SILU: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offs = tl.arange(0, triton.next_power_of_2(N))
    acc = tl.zeros(offs.shape, tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(ws_ptr + (s * num_tokens + row) * N + offs, offs < N, 0.0)
    # The Linear's bf16 rounding point; hc_silu reads that rounded value.
    v = acc.to(lowrank_ptr.dtype.element_ty)
    if APPLY_SILU:
        x = v.to(tl.float32) / HC
        tl.store(lowrank_ptr + row * RANK + offs, x * tl.sigmoid(x), offs < RANK)
    else:
        tl.store(lowrank_ptr + row * RANK + offs, v, offs < RANK)
    tl.store(inj_ptr + row * HC + offs - RANK, v, (offs >= RANK) & (offs < N))


def hc_down_silu_triton(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    rank: int,
    hc_count: int,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-K down+inject GEMM (+ SiLU) for small M (the caller caps M per K).

    Returns ``(lowrank, injection)``, both contiguous: ``lowrank`` is
    ``hc_silu`` of the bf16-rounded projection when ``apply_silu`` (the
    unfused chain's input to the up projection), the rounded projection
    itself otherwise (MERLIN_QWEN4_HC_FUSED's input). Same values as the
    Linear (+ hc_silu) up to the fp32 summation order. The 16-row pad of
    ``w_down`` is never read.
    """
    num_tokens, K = xn.shape
    assert xn.stride(1) == 1 and w_down.stride(1) == 1
    assert w_down.shape[1] == K
    n = rank + hc_count
    rows = hc_sm86_tile_rows(num_tokens, rank, hc_count, K)
    split_k, block_m, block_n, block_k, warps, stages = (
        _SM86_DOWN_TILES[rows]
        if rows
        else _hc_down_config(num_tokens, n, K, num_compute_units(xn.device.index))
    )
    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc_count)
    if num_tokens == 0:
        return lowrank, injection
    ws = xn.new_empty(split_k, num_tokens, n, dtype=torch.float32)
    grid = (triton.cdiv(n, block_n), split_k, triton.cdiv(num_tokens, block_m))
    _hc_down_partial_kernel[grid](
        xn,
        w_down,
        ws,
        num_tokens,
        xn.stride(0),
        w_down.stride(0),
        K_SPLIT=K // split_k,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    _hc_down_epilogue_kernel[(num_tokens,)](
        ws,
        lowrank,
        injection,
        num_tokens,
        N=n,
        RANK=rank,
        HC=hc_count,
        SPLIT_K=split_k,
        APPLY_SILU=apply_silu,
    )
    return lowrank, injection


def hc_down_reference(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    rank: int,
    hc_count: int,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The switch-off chain: stock Linear (F.linear), split, hc_silu."""
    down = F.linear(xn, w_down)
    lowrank = down[:, :rank]
    injection = down[:, rank : rank + hc_count].contiguous()
    if apply_silu:
        return hc_silu(lowrank, hc_count), injection
    return lowrank.contiguous(), injection


_down_active_logged = False


def _log_down_active(num_tokens: int, rank: int, hc_count: int, k: int) -> None:
    """The proof line, once per process, from a launch and not from the
    eligibility check. Box kits match it up to "active"."""
    global _down_active_logged
    _down_active_logged = True
    logger.info(
        "[merlin] qwen4_hc_sm8x: MERLIN_QWEN4_HC_SM8X_DOWN=1 active (split-K down "
        "projection at 1 to %d rows per step, %s; first launch at %d rows)",
        hc_sm8x_down_max_m(k),
        "RTX 3090 tiles at 8 and 33 to 64 rows"
        if hc_sm86_tile_rows(8, rank, hc_count, k)
        else "general tiles",
        num_tokens,
    )


def _hc_sm8x_down(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int, apply_silu: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = xn.shape
    if 1 <= M <= hc_sm8x_down_max_m(K) and xn.stride(1) == 1:
        if not _down_active_logged:
            _log_down_active(M, rank, hc_count, K)
        return hc_down_silu_triton(xn, w_down, rank, hc_count, apply_silu)
    return hc_down_reference(xn, w_down, rank, hc_count, apply_silu)


def _hc_sm8x_down_fake(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int, apply_silu: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    del w_down, apply_silu
    M = xn.shape[0]
    return xn.new_empty((M, rank)), xn.new_empty((M, hc_count))


# Opaque: the per-M choice runs with concrete sizes at call/capture time.
direct_register_custom_op(
    op_name="qwen4_exp_nv_hc_sm8x_down",
    op_func=_hc_sm8x_down,
    fake_impl=_hc_sm8x_down_fake,
)


def hc_sm8x_down(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int, apply_silu: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.qwen4_exp_nv_hc_sm8x_down(
        xn, w_down, rank, hc_count, apply_silu
    )


# ---------------------------------------------------------------------------
# vllm#72822: CuTe DSL small-M up/gate mix on sm8x
# ---------------------------------------------------------------------------
def _small_m_inputs_ok(low: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor) -> bool:
    return (
        low.stride(1) == 1
        and low.stride(0) % 8 == 0
        and low.data_ptr() % 16 == 0
        and xn.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_sm8x_small_m(
    low: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """``hc_up_gate_mix_small_m`` (post-SiLU ``low``); imported lazily so the
    switch-off path never imports CuTe DSL from here."""
    from .cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m

    return hc_up_gate_mix_small_m(low, xn, w_up)


def _hc_sm8x_up_gate_mix(
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
    hc_count: int,
    pre_silu: bool,
    prefill: bool,
) -> torch.Tensor:
    """``pre_silu``: ``lowrank`` is the raw down projection (the
    MERLIN_QWEN4_HC_FUSED chain); else it is hc_silu's output (the unfused
    chain, which takes MERLIN_QWEN4_HC_PREFILL_FUSED's op when ``prefill``)."""
    M = xn.shape[0]
    if 1 <= M <= HC_SM8X_SMALL_M_MAX:
        low = hc_silu(lowrank, hc_count) if pre_silu else lowrank
        if _small_m_inputs_ok(low, xn, w_up):
            return hc_sm8x_small_m(low, xn, w_up)
    if pre_silu:
        from .hc_fused import _hc_up_gate_mix

        return _hc_up_gate_mix(lowrank, w_up, xn, hc_count)
    if prefill:
        from .hc_prefill import _hc_prefill_up_gate_mix

        return _hc_prefill_up_gate_mix(lowrank, w_up, xn, hc_count)
    return hc_gate_mix(xn, F.linear(lowrank, w_up), hc_count)


def _hc_sm8x_up_gate_mix_fake(
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
    hc_count: int,
    pre_silu: bool,
    prefill: bool,
) -> torch.Tensor:
    del lowrank, w_up, pre_silu, prefill
    return xn.new_empty((xn.shape[0], xn.shape[1] // hc_count))


direct_register_custom_op(
    op_name="qwen4_exp_nv_hc_sm8x_up_gate_mix",
    op_func=_hc_sm8x_up_gate_mix,
    fake_impl=_hc_sm8x_up_gate_mix_fake,
)


def hc_sm8x_up_gate_mix(
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
    hc_count: int,
    pre_silu: bool,
    prefill: bool,
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_nv_hc_sm8x_up_gate_mix(
        lowrank, w_up, xn, hc_count, pre_silu, prefill
    )


# ---------------------------------------------------------------------------
# Eligibility (decided once per GatedResidual at init)
# ---------------------------------------------------------------------------
def _stock_gemm(layer: torch.nn.Module) -> bool:
    """The fallbacks call F.linear, so the layer must compute exactly that."""
    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm

    return is_stock_unquantized_gemm(
        getattr(getattr(layer, "quant_method", None), "_gemm_impl", None),
        layer.weight,
    )


def hc_sm8x_down_eligible(module: torch.nn.Module) -> bool:
    import vllm.envs as envs

    # A final mixer (use_combine False) has no merged down+inject projection.
    if not envs.MERLIN_QWEN4_HC_SM8X_DOWN or not module.use_combine:
        return False
    layer = module.input_mix_weight_down_block_inject
    reason = None
    if envs.VLLM_BATCH_INVARIANT:
        reason = "batch-invariant mode is on"
    elif module._use_hc_down_silu:  # the sm90 CuTe route keeps its path
        reason = "this card runs the native down + SiLU kernel"
    elif not hc_sm8x_down_supported(layer.weight, module.hc_lowrank, module.hc_count):
        reason = "the card is not sm_8x, or the layer's shape or dtype is not covered"
    elif not _stock_gemm(layer):
        reason = "the down projection is quantized or runs another GEMM"
    if reason is None:
        return True
    from vllm.merlin.stand_down import stand_down

    stand_down(
        logger, "MERLIN_QWEN4_HC_SM8X_DOWN", reason, "the stock down projection"
    )
    return False


def hc_sm8x_small_m_eligible(module: torch.nn.Module) -> bool:
    import vllm.envs as envs

    if not envs.MERLIN_QWEN4_HC_SM8X_SMALL_M:
        return False
    up = module.input_mix_weight_up
    return bool(
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(80)
        and not envs.VLLM_BATCH_INVARIANT
        and hc_up_gate_mix_small_m_supported(up.weight, module.hc_count)
        and _stock_gemm(up)
    )


__all__ = [
    "HC_SM8X_SMALL_M_MAX",
    "hc_down_reference",
    "hc_down_silu_triton",
    "hc_sm86_tile_rows",
    "hc_sm86_up_block_j",
    "hc_sm8x_down",
    "hc_sm8x_down_eligible",
    "hc_sm8x_down_max_m",
    "hc_sm8x_down_supported",
    "hc_sm8x_small_m",
    "hc_sm8x_small_m_eligible",
    "hc_sm8x_up_gate_mix",
]
