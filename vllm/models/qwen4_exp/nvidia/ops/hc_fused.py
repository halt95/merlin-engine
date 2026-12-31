# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Qwen4 HyperConnection (NVIDIA): fused SiLU -> up GEMM -> gate mix.

MERLIN_QWEN4_HC_FUSED. See the comment above HC_FUSED_MAX_M for why the fused
kernel is bit-identical and why it is gated by an on-device probe.
"""

import torch

from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .hc import hc_gate_mix, hc_silu
from .hc_prefill import (
    hc_prefill_launch,
    hc_prefill_serves_fused_pre,
    hc_prefill_stages_for,
)

from .hc_sm8x import hc_sm8x_down, hc_sm8x_up_gate_mix, hc_sm86_up_block_j

# SiLU -> up projection -> gate mix in one kernel.
# The unfused chain is hc_silu (bf16 out) -> F.linear (cuBLAS, fp32 accumulate,
# bf16 out) -> hc_gate_mix. The fused kernel keeps every rounding point of that
# chain (bf16 SiLU output, bf16 gate) and accumulates the projection as one
# ascending-K chain of k16 MMAs, which is what the cuBLAS small-M tensor-core
# kernels do. It is not what every cuBLAS kernel does (M=1 takes a GEMV with
# another order), and the choice depends on shape and device, so the fused
# kernel is only used at token counts where a one-time on-device probe proved
# it bit-identical to the unfused chain (_hc_fused_verified_counts).
HC_FUSED_MAX_M = 64
# Flash-Next, RTX 3090, 96 calls of its shape: the fused kernel saves 0.05 to 0.17 ms per step up to 16 rows
# and costs 0.04 to 0.09 ms at 32 and 64. Above the limit its layers run the unfused chain (same bits).
HC_FUSED_MAX_M_FLASH_NEXT = 16
# This process's limit; hc_fused_eligible sets it when a layer takes the fused chain (one model per process).
_max_m = HC_FUSED_MAX_M


@triton.jit
def _hc_silu_up_gate_mix_kernel(
    lr_ptr,
    w_ptr,
    x_ptr,
    y_ptr,
    M,
    stride_lr,
    stride_w,
    stride_x,
    stride_y,
    R: tl.constexpr,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    tl.static_assert(HC == 4, "the stream split below is written for HC == 4")
    pid_j = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    rows = offs_m.to(tl.int64)
    # One GEMM tile covers all HC streams of BLOCK_J outputs: tile column
    # c = j * HC + s reads up-weight row s * HC_DIM + j.
    cols = tl.arange(0, BLOCK_J * HC)
    w_rows = (cols % HC) * HC_DIM + pid_j * BLOCK_J + cols // HC

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Up projection over ascending K chunks (one fp32 accumulator chain, as
    # the unfused GEMM). The A chunk is hc_silu, rounded to the activation
    # dtype exactly as its store does.
    acc_g = tl.zeros([BLOCK_M, BLOCK_J * HC], dtype=tl.float32)
    for k in tl.static_range(0, R, BLOCK_K):
        offs_r = k + tl.arange(0, BLOCK_K)
        a = tl.load(
            lr_ptr + rows[:, None] * stride_lr + offs_r[None, :],
            mask_m[:, None],
            other=0.0,
        ).to(tl.float32) / HC
        a = (a * tl.sigmoid(a)).to(w_ptr.dtype.element_ty)
        w = tl.load(w_ptr + w_rows[:, None].to(tl.int64) * stride_w + offs_r[None, :])
        acc_g = tl.dot(a, tl.trans(w), acc_g)
    # The gate is materialized in the activation dtype by the unfused GEMM.
    g = acc_g.to(w_ptr.dtype.element_ty).to(tl.float32)
    g = tl.reshape(g, [BLOCK_M, BLOCK_J, 2, 2])
    g_even, g_odd = tl.split(g)  # streams {0, 2} and {1, 3}
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)

    # hc_gate_mix: the same stream order and fp32 expression.
    offs_j = pid_j * BLOCK_J + tl.arange(0, BLOCK_J)
    x_base = x_ptr + rows[:, None] * stride_x + offs_j[None, :]
    x0 = tl.load(x_base, mask_m[:, None], other=0.0)
    x1 = tl.load(x_base + HC_DIM, mask_m[:, None], other=0.0)
    x2 = tl.load(x_base + 2 * HC_DIM, mask_m[:, None], other=0.0)
    x3 = tl.load(x_base + 3 * HC_DIM, mask_m[:, None], other=0.0)
    acc = tl.zeros([BLOCK_M, BLOCK_J], dtype=tl.float32)
    acc += tl.sigmoid(g0) * x0.to(tl.float32)
    acc += tl.sigmoid(g1) * x1.to(tl.float32)
    acc += tl.sigmoid(g2) * x2.to(tl.float32)
    acc += tl.sigmoid(g3) * x3.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        y_ptr + rows[:, None] * stride_y + offs_j[None, :], acc, mask_m[:, None]
    )


def hc_fused_shape_ok(
    lowrank_dim: int, hyper_dim: int, hc_count: int, dtype: torch.dtype
) -> bool:
    """Static eligibility of the fused SiLU/up/gate-mix kernel."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if hc_count != 4 or hyper_dim % hc_count:
        return False
    hc_dim = hyper_dim // hc_count
    return lowrank_dim % 64 == 0 and lowrank_dim <= 1024 and hc_dim % 16 == 0


def _hc_up_block_j(M: int, R: int, D: int, hc_count: int) -> int:
    """Outputs per program: 8, or the sm_86 tile measured together with the
    split-K down projection when MERLIN_QWEN4_HC_SM8X_DOWN is on."""
    import vllm.envs as envs

    if not envs.MERLIN_QWEN4_HC_SM8X_DOWN:
        return 8
    return hc_sm86_up_block_j(M, R, hc_count, D)


def hc_silu_up_gate_mix(
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
    hc_count: int,
    block_j: int | None = None,
) -> torch.Tensor:
    """Fused ``hc_gate_mix(xn, F.linear(hc_silu(lowrank), w_up))``.

    ``lowrank`` is the pre-SiLU down projection [M, R] (unit inner stride; a
    column slice is fine), ``w_up`` the up weight [HC*H, R], ``xn`` the
    normalized multi-stream state [M, HC*H]. Returns the block input [M, H].
    ``block_j`` (tests, benchmarks) overrides the outputs per program.
    """
    M, R = lowrank.shape
    D, R_w = w_up.shape
    assert R_w == R and xn.shape == (M, D)
    assert lowrank.stride(1) == 1 and w_up.stride(1) == 1 and xn.stride(1) == 1
    assert hc_fused_shape_ok(R, D, hc_count, w_up.dtype)
    hc_dim = D // hc_count
    out = xn.new_empty(M, hc_dim)
    if M == 0:
        return out
    # 3060 sweep (sm86): 8 outputs x 4 streams per program; 2 warps up to
    # M=32, 4 warps with one 64-row block above.
    if M <= 32:
        block_m, num_warps = max(16, triton.next_power_of_2(M)), 2
    else:
        block_m, num_warps = 64, 4
    if block_j is None:
        block_j = _hc_up_block_j(M, R, D, hc_count)
    _hc_silu_up_gate_mix_kernel[(hc_dim // block_j, triton.cdiv(M, block_m))](
        lowrank,
        w_up,
        xn,
        out,
        M,
        lowrank.stride(0),
        w_up.stride(0),
        xn.stride(0),
        out.stride(0),
        R=R,
        HC_DIM=hc_dim,
        HC=hc_count,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_K=64,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=num_warps,
    )
    return out


def hc_silu_up_gate_mix_reference(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    """The unfused chain (MERLIN_QWEN4_HC_FUSED=0 runs the same three ops)."""
    gate = torch.nn.functional.linear(hc_silu(lowrank, hc_count), w_up)
    return hc_gate_mix(xn, gate, hc_count)


# Token counts proven bit-identical, per (device, weight shape, dtype, HC,
# MERLIN_QWEN4_HC_SM8X_DOWN).
_HC_FUSED_VERIFIED: dict[tuple, frozenset[int]] = {}


def _hc_fused_probe(w_up: torch.Tensor, hc_count: int) -> frozenset[int]:
    """Fused vs unfused on this device at every M in 1..the row limit.

    A different accumulation order changes the rounded bf16 gate only near a
    rounding boundary, so each M runs enough trials to cover at least 512K
    outputs (M=1, the cuBLAS GEMV order, mismatches about 1 output in 4K).
    """
    D, R = w_up.shape
    gen = torch.Generator(device=w_up.device)
    gen.manual_seed(0x4C4)
    ok = []
    for m in range(1, _max_m + 1):
        trials = max(4, -(-256 // m))
        diff = torch.zeros((), dtype=torch.int64, device=w_up.device)
        for _ in range(trials):
            # Pad the row like the merged down+inject output so the probe also
            # covers a strided low-rank view.
            lr_full = torch.randn(
                m, R + 16, device=w_up.device, dtype=w_up.dtype, generator=gen
            ).mul_(4)
            lr = lr_full[:, :R]
            xn = torch.randn(m, D, device=w_up.device, dtype=w_up.dtype, generator=gen)
            ref = hc_silu_up_gate_mix_reference(lr, w_up, xn, hc_count)
            got = hc_silu_up_gate_mix(lr, w_up, xn, hc_count)
            diff += (ref.view(torch.int16) != got.view(torch.int16)).sum()
        if int(diff) == 0:
            ok.append(m)
    return frozenset(ok)


def _hc_fused_verified_counts(w_up: torch.Tensor, hc_count: int) -> frozenset[int]:
    import vllm.envs as envs

    # The switch changes the up tile at some M, so it needs its own proof.
    wide = envs.MERLIN_QWEN4_HC_SM8X_DOWN
    key = (w_up.device, tuple(w_up.shape), w_up.dtype, hc_count, wide, _max_m)
    counts = _HC_FUSED_VERIFIED.get(key)
    if counts is None:
        if torch.cuda.is_current_stream_capturing():
            # Probing syncs; never inside a capture. Fall back, probe later.
            return frozenset()
        counts = _hc_fused_probe(w_up, hc_count)
        _HC_FUSED_VERIFIED[key] = counts
        from vllm.logger import init_logger

        missing = sorted(set(range(1, _max_m + 1)) - counts)
        init_logger(__name__).info(
            "Qwen4 HC fused SiLU/up/gate-mix: bit-identical at %d of %d token "
            "counts (1..%d); unfused at %s",
            len(counts),
            _max_m,
            _max_m,
            missing if missing else "none",
        )
    return counts


def _hc_up_gate_mix(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    M = xn.shape[0]
    if 1 <= M <= _max_m and M in _hc_fused_verified_counts(w_up, hc_count):
        return hc_silu_up_gate_mix(lowrank, w_up, xn, hc_count)
    # MERLIN_QWEN4_HC_PREFILL_FUSED (ops/hc_prefill.py): sm8x prefill widths.
    if hc_prefill_serves_fused_pre(w_up):
        stages = hc_prefill_stages_for(M, w_up, hc_count)
        if stages:
            return hc_prefill_launch(hc_silu(lowrank, hc_count), xn, w_up, stages)
    return hc_silu_up_gate_mix_reference(lowrank, w_up, xn, hc_count)


def _hc_up_gate_mix_fake(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    del lowrank, w_up
    return xn.new_empty((xn.shape[0], xn.shape[1] // hc_count))


# An opaque op: the per-M choice runs with concrete sizes at call/capture time,
# never at trace time.
direct_register_custom_op(
    op_name="qwen4_exp_nv_hc_up_gate_mix",
    op_func=_hc_up_gate_mix,
    fake_impl=_hc_up_gate_mix_fake,
)


def hc_up_gate_mix(
    lowrank: torch.Tensor, w_up: torch.Tensor, xn: torch.Tensor, hc_count: int
) -> torch.Tensor:
    return torch.ops.vllm.qwen4_exp_nv_hc_up_gate_mix(lowrank, w_up, xn, hc_count)


_FLASH_NEXT_LOGGED = False


def _log_flash_next_hc_fused() -> None:
    """Once per process: the Flash-Next opt-in was taken (the decision is made
    per layer at init; the probe's line follows at the first decode call)."""
    global _FLASH_NEXT_LOGGED
    if _FLASH_NEXT_LOGGED:
        return
    _FLASH_NEXT_LOGGED = True
    from vllm.logger import init_logger

    init_logger(__name__).info(
        "MERLIN_QWEN4_HC_FUSED=1: Flash-Next hyper-connection layers take the "
        "fused SiLU/up/gate-mix chain up to %d rows.",
        HC_FUSED_MAX_M_FLASH_NEXT,
    )


def hc_fused_eligible(module: torch.nn.Module) -> bool:
    """Whether a GatedResidual takes the fused pre chain (decided at init)."""
    global _max_m
    import vllm.envs as envs

    from vllm.merlin.qwen4_decode_step import (
        flash_next_opted_in,
        official_qwen4_process,
    )
    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm

    if not envs.MERLIN_QWEN4_HC_FUSED:
        return False
    up = module.input_mix_weight_up
    reason = None
    # Official Qwen 4 (None = no vLLM config set, i.e. a unit test building the
    # layer); Flash-Next (qwen4_exp) keeps the 3.0.2.4 chain unless the switch
    # is set to 1 explicitly.
    if official_qwen4_process() is False and not flash_next_opted_in(
        "MERLIN_QWEN4_HC_FUSED"
    ):
        reason = "it is for the official Qwen 4 models (Flash-Next needs it set to 1)"
    elif not current_platform.is_cuda():
        reason = "it needs a CUDA card"
    elif envs.VLLM_BATCH_INVARIANT:
        reason = "batch-invariant mode is on"
    # The sm90 CuTe down+SiLU route keeps its own path.
    elif module.use_combine and module._use_hc_down_silu:
        reason = "this card runs the native down + SiLU kernel"
    # The probe compares against exactly this GEMM (F.linear; 0.35's CUDA
    # stock is cuda_unquantized_gemm, not default_unquantized_gemm).
    elif not is_stock_unquantized_gemm(
        getattr(up.quant_method, "_gemm_impl", None), up.weight
    ):
        reason = "the up projection is quantized or runs another GEMM"
    elif not hc_fused_shape_ok(
        module.hc_lowrank, module.hyper_hidden_size, module.hc_count, up.weight.dtype
    ):
        reason = "the layer's shape or dtype is not covered"
    if reason is None:
        _max_m = HC_FUSED_MAX_M
        if flash_next_opted_in("MERLIN_QWEN4_HC_FUSED"):
            _max_m = HC_FUSED_MAX_M_FLASH_NEXT
            _log_flash_next_hc_fused()
        return True
    from vllm.logger import init_logger
    from vllm.merlin.stand_down import asked, stand_down

    if asked("MERLIN_QWEN4_HC_FUSED"):  # on by default where it applies
        stand_down(
            init_logger(__name__), "MERLIN_QWEN4_HC_FUSED", reason, "the unfused HC chain"
        )
    return False


def hc_fused_pre(
    module: torch.nn.Module, xn: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Down(+inject) projection -> fused SiLU/up/gate mix; returns
    (block_input, injection) as the unfused GatedResidual pre chain does."""
    # MERLIN_QWEN4_HC_SM8X_DOWN / _SMALL_M (both off
    # by default; off, this function runs exactly as before)
    if module.use_combine:
        if getattr(module, "_use_hc_sm8x_down", False) and isinstance(
            module.input_mix_weight_down_block_inject, MergedColumnParallelLinear
        ):
            # The raw (pre-SiLU) projection: the fused op applies the SiLU.
            lowrank, injection = hc_sm8x_down(
                xn,
                module.input_mix_weight_down_block_inject.weight,
                module.hc_lowrank,
                module.hc_count,
                False,
            )
        else:
            down_and_injection = module.input_mix_weight_down_block_inject(xn)
            split_sizes = [module.hc_lowrank, module.hc_count, module.pad_size]
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
    else:
        lowrank, injection = module.input_mix_weight_down(xn), None
    if getattr(module, "_use_hc_sm8x_small_m", False) and isinstance(
        module.input_mix_weight_up, ReplicatedLinear
    ):
        block_input = hc_sm8x_up_gate_mix(
            lowrank, module.input_mix_weight_up.weight, xn, module.hc_count, True, False
        )
    else:
        block_input = hc_up_gate_mix(
            lowrank, module.input_mix_weight_up.weight, xn, module.hc_count
        )
    return block_input, injection


__all__ = [
    "HC_FUSED_MAX_M",
    "HC_FUSED_MAX_M_FLASH_NEXT",
    "hc_fused_eligible",
    "hc_fused_pre",
    "hc_fused_shape_ok",
    "hc_silu_up_gate_mix",
    "hc_silu_up_gate_mix_reference",
    "hc_up_gate_mix",
]
