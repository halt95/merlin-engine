# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""sm_86 Triton fused HyperConnection down projection + SiLU epilogue.

Computes the merged mHC down+inject projection and applies the production
BF16 rounding boundary before ``silu(bf16(acc) / hc_count)`` on the low-rank
slice while forwarding raw ``bf16(acc)`` injection logits and skipping trailing
cuBLAS alignment padding columns.

Uses ``@triton.jit(do_not_specialize=["M"])`` so pre-warmed specializations
serve every batch token count up to ``max_fused_m`` with zero runtime Triton
compiles or ``tl.constexpr`` bloat. Non-``sm_86`` GPUs, batch-invariant mode,
and oversized batches fall back cleanly to the stock linear + ``hc_silu`` path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .hc import hc_silu

logger = init_logger(__name__)


@dataclass(frozen=True)
class _HcDotConfig:
    bm: int
    bn: int
    bk: int
    splitk: int
    num_warps: int
    num_stages: int


_SM86_HC_CFG_M1 = _HcDotConfig(16, 32, 128, 8, 4, 2)
_SM86_HC_CFG_M2_16 = _HcDotConfig(16, 32, 128, 4, 8, 3)
_SM86_HC_CFG_M17_PLUS = _HcDotConfig(32, 32, 128, 4, 4, 3)

_REDUCE_BLOCK_ELEMS = 512
_SM86_HC_VERIFIED_SHAPES: frozenset[tuple[int, int, int]] = frozenset({
    (320, 4, 10240),
})
_REGISTERED_SHAPES: set[tuple[int, int, int]] = set()
_LOGGED_ACTIVE = False

if HAS_TRITON:

    @triton.jit(do_not_specialize=["M"])
    def _hc_down_silu_dot_kernel(
        x_ptr,
        w_ptr,
        part_ptr,
        M,
        K: tl.constexpr,
        KCHUNK: tl.constexpr,
        RANK_C: tl.constexpr,
        HC_C: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ) -> None:
        TOTAL_N_C: tl.constexpr = RANK_C + HC_C
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_s = tl.program_id(2)

        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        mask_m = rm < M
        mask_n = rn < TOTAL_N_C

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        k0 = pid_s * KCHUNK
        for k in range(k0, k0 + KCHUNK, BK):
            rk = k + tl.arange(0, BK)
            xa = tl.load(
                x_ptr + rm[:, None] * K + rk[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            wa = tl.load(
                w_ptr + rn[:, None] * K + rk[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc += tl.dot(xa, tl.trans(wa))

        base = (
            pid_s.to(tl.int64) * M * TOTAL_N_C
            + rm[:, None].to(tl.int64) * TOTAL_N_C
            + rn[None, :]
        )
        tl.store(
            part_ptr + base,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit(do_not_specialize=["M"])
    def _hc_reduce_silu_split_kernel(
        part_ptr,
        lr_ptr,
        inj_ptr,
        M,
        RANK_C: tl.constexpr,
        HC_C: tl.constexpr,
        SPLITK: tl.constexpr,
        BLOCK_ELEMS: tl.constexpr,
    ) -> None:
        TOTAL_N_C: tl.constexpr = RANK_C + HC_C
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK_ELEMS + tl.arange(0, BLOCK_ELEMS)
        total = M * TOTAL_N_C
        mask = offs < total

        rs = tl.arange(0, SPLITK)
        vals = tl.load(
            part_ptr + rs[:, None].to(tl.int64) * total + offs[None, :],
            mask=mask[None, :],
            other=0.0,
        )
        # Round partial sum to BF16 before SiLU/scale to match Linear -> hc_silu.
        acc_bf16 = tl.sum(vals, axis=0).to(tl.bfloat16)

        row = offs // TOTAL_N_C
        col = offs % TOTAL_N_C

        lr_mask = mask & (col < RANK_C)
        val = acc_bf16.to(tl.float32) / HC_C
        silu_val = (val * tl.sigmoid(val)).to(tl.bfloat16)
        tl.store(lr_ptr + row * RANK_C + col, silu_val, mask=lr_mask)

        inj_mask = mask & (col >= RANK_C)
        inj_col = tl.maximum(col - RANK_C, 0)
        tl.store(inj_ptr + row * HC_C + inj_col, acc_bf16, mask=inj_mask)


def _get_sm_count(device_index: int | None = None) -> int:
    if not torch.cuda.is_available():
        return 0
    try:
        idx = torch.cuda.current_device() if device_index is None else device_index
        return int(torch.cuda.get_device_properties(idx).multi_processor_count)
    except Exception:
        return 0


def max_fused_m_for_sm_count(sm_count: int) -> int:
    """Return the token-count cutoff above which unfused cuBLAS is faster."""
    if sm_count <= 0:
        return 0
    return 64 if sm_count <= 68 else 32


def select_hc_down_silu_sm86_config(
    m: int, sm_count: int
) -> _HcDotConfig | None:
    """Select verified Triton Split-K config for ``M`` and SM count, or None."""
    max_m = max_fused_m_for_sm_count(sm_count)
    if m < 1 or m > max_m:
        return None
    if m == 1:
        return _SM86_HC_CFG_M1
    if m <= 16:
        return _SM86_HC_CFG_M2_16
    return _SM86_HC_CFG_M17_PLUS


def is_hc_down_silu_sm86_supported(
    rank: int,
    hc: int,
    k: int,
) -> bool:
    """True when the fused sm_86 Triton path can serve this projection."""
    if not HAS_TRITON or not current_platform.is_cuda():
        return False
    cap = current_platform.get_device_capability()
    if cap is None or cap.to_int() != 86:
        return False
    if not bool(envs.VLLM_QWEN4_EXP_SM86_HC_FUSED):
        return False
    return (int(rank), int(hc), int(k)) in _SM86_HC_VERIFIED_SHAPES


def register_hc_down_silu_sm86_shape(rank: int, hc: int, k: int) -> None:
    """Record a fused HC shape for boot-time Triton warmup & binary preload."""
    shape = (int(rank), int(hc), int(k))
    if shape in _SM86_HC_VERIFIED_SHAPES:
        _REGISTERED_SHAPES.add(shape)


def _launch_hc_down_silu_sm86(
    x: torch.Tensor,
    weight: torch.Tensor,
    lowrank: torch.Tensor,
    inj: torch.Tensor,
    rank: int,
    hc: int,
    cfg: _HcDotConfig,
) -> None:
    m, k = x.shape
    total_n = rank + hc
    kchunk = k // cfg.splitk
    part = torch.empty((cfg.splitk, m, total_n), device=x.device, dtype=torch.float32)

    grid = (triton.cdiv(m, cfg.bm), triton.cdiv(total_n, cfg.bn), cfg.splitk)
    _hc_down_silu_dot_kernel[grid](
        x,
        weight,
        part,
        m,
        K=k,
        KCHUNK=kchunk,
        RANK_C=rank,
        HC_C=hc,
        BM=cfg.bm,
        BN=cfg.bn,
        BK=cfg.bk,
        num_warps=cfg.num_warps,
        num_stages=cfg.num_stages,
    )

    r_grid = (triton.cdiv(m * total_n, _REDUCE_BLOCK_ELEMS),)
    _hc_reduce_silu_split_kernel[r_grid](
        part,
        lowrank,
        inj,
        m,
        RANK_C=rank,
        HC_C=hc,
        SPLITK=cfg.splitk,
        BLOCK_ELEMS=_REDUCE_BLOCK_ELEMS,
        num_warps=4,
        num_stages=1,
    )


def _hc_down_silu_sm86_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    lowrank: torch.Tensor,
    inj: torch.Tensor,
    rank: int,
    hc: int,
) -> None:
    global _LOGGED_ACTIVE
    m = x.shape[0]
    k = x.shape[1]
    sm_count = _get_sm_count(x.device.index if x.is_cuda else None)
    cfg = select_hc_down_silu_sm86_config(m, sm_count)
    if (
        cfg is not None
        and HAS_TRITON
        and not envs.VLLM_BATCH_INVARIANT
        and bool(envs.VLLM_QWEN4_EXP_SM86_HC_FUSED)
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.dim() == 2
        and weight.dim() == 2
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.shape[0] >= rank + hc
        and k == weight.shape[1]
        and (int(rank), int(hc), int(k)) in _SM86_HC_VERIFIED_SHAPES
        and k % (cfg.splitk * cfg.bk) == 0
    ):
        if not _LOGGED_ACTIVE:
            _LOGGED_ACTIVE = True
            logger.info(
                "Qwen4Exp sm_86 fused hc_down_silu ACTIVE: rank=%d hc=%d K=%d "
                "max_m=%d sm_count=%d",
                rank,
                hc,
                k,
                max_fused_m_for_sm_count(sm_count),
                sm_count,
            )
        _launch_hc_down_silu_sm86(x, weight, lowrank, inj, rank, hc, cfg)
        return

    down_and_inj = torch.nn.functional.linear(x, weight)
    lowrank.copy_(hc_silu(down_and_inj[:, :rank].contiguous(), hc))
    inj.copy_(down_and_inj[:, rank : rank + hc])


def _hc_down_silu_sm86_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    lowrank: torch.Tensor,
    inj: torch.Tensor,
    rank: int,
    hc: int,
) -> None:
    return None


direct_register_custom_op(
    op_name="qwen4_exp_hc_down_silu_sm86",
    op_func=_hc_down_silu_sm86_op,
    mutates_args=["lowrank", "inj"],
    fake_impl=_hc_down_silu_sm86_fake,
)


def hc_down_silu_sm86(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused HyperConnection down projection + SiLU on sm_86."""
    lowrank = x.new_empty((x.shape[0], rank))
    inj = x.new_empty((x.shape[0], hc))
    torch.ops.vllm.qwen4_exp_hc_down_silu_sm86(x, weight, lowrank, inj, rank, hc)
    return lowrank, inj


def warm_hc_down_silu_sm86(
    device: torch.device | str | int | None = None,
) -> int:
    """Compile and preload all registered sm_86 HC down+SiLU buckets at boot."""
    if not HAS_TRITON or not current_platform.is_cuda():
        return 0
    cap = current_platform.get_device_capability()
    if cap is None or cap.to_int() != 86:
        return 0
    if not bool(envs.VLLM_QWEN4_EXP_SM86_HC_FUSED) or not _REGISTERED_SHAPES:
        return 0

    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.type != "cuda":
        return 0

    sm_count = _get_sm_count(dev.index)
    max_m = max_fused_m_for_sm_count(sm_count)
    sample_ms = [m for m in (1, 4, 24) if m <= max_m]
    if not sample_ms:
        return 0

    warmed = 0
    distinct_dots: set[tuple[int, int, int, int, int, int, int, int, int]] = set()
    distinct_reduces: set[tuple[int, int, int]] = set()
    with torch.inference_mode():
        for rank, hc, k in sorted(_REGISTERED_SHAPES):
            w = torch.zeros((rank + hc, k), dtype=torch.bfloat16, device=dev)
            x_full = torch.zeros((max(sample_ms), k), dtype=torch.bfloat16, device=dev)
            for m in sample_ms:
                cfg = select_hc_down_silu_sm86_config(m, sm_count)
                if cfg is not None:
                    distinct_dots.add(
                        (
                            k,
                            rank,
                            hc,
                            cfg.bm,
                            cfg.bn,
                            cfg.bk,
                            cfg.splitk,
                            cfg.num_warps,
                            cfg.num_stages,
                        )
                    )
                    distinct_reduces.add((rank, hc, cfg.splitk))
                hc_down_silu_sm86(x_full[:m], w, rank, hc)
                warmed += 1
            del w, x_full
    torch.cuda.synchronize(dev)

    from vllm.merlin.triton_preload import preload_triton_kernels

    preload_triton_kernels(
        _hc_down_silu_dot_kernel,
        _hc_reduce_silu_split_kernel,
        label="Qwen4Exp sm_86 hc_down_silu",
        expected=len(distinct_dots) + len(distinct_reduces),
    )
    return warmed


__all__ = [
    "hc_down_silu_sm86",
    "is_hc_down_silu_sm86_supported",
    "max_fused_m_for_sm_count",
    "register_hc_down_silu_sm86_shape",
    "select_hc_down_silu_sm86_config",
    "warm_hc_down_silu_sm86",
]
