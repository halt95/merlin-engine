# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inert opt-in fused BF16 transpose(0, 1) + sigmoid gate helper for ``b4``.

Not wired into model execution (default-off: ``enabled=False``). Intended to
pair with future ``MERLIN_HY4_BF16_GEMM=1`` (``b4``) contiguous ``[H, M, D]``
BMM routes so ``x.transpose(0, 1).reshape(M, H * D) * gate.sigmoid()`` runs in
one coalesced Triton pass (bitwise against the standalone expression; never
wired default-on in place of strided ``torch.bmm(..., out=out.transpose(0, 1))``
unless proven bitwise).
"""

from __future__ import annotations

from typing import Any

import torch

BLOCK_D = 256
_MAX_GRID_YZ = 65535


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _stock_transpose_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    h, m, d = x.shape
    result = x.transpose(0, 1).reshape(m, h * d) * gate.sigmoid()
    if out is not None:
        out.copy_(result)
        return out
    return result


def transpose_gate_supported(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> bool:
    """True when ``x [H, M, D]`` and ``gate [M, H * D]`` can take the fused CUDA kernel."""
    if torch.version.hip is not None:
        return False
    if x.ndim != 3 or gate.ndim != 2:
        return False
    h, m, d = x.shape
    if h < 1 or m < 1 or d < 1:
        return False
    if h > _MAX_GRID_YZ or (d + BLOCK_D - 1) // BLOCK_D > _MAX_GRID_YZ:
        return False
    if gate.shape != (m, h * d):
        return False
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        return False
    if not (x.is_cuda and gate.is_cuda and x.device == gate.device):
        return False
    if not (x.is_contiguous() and gate.is_contiguous()):
        return False
    if out is not None:
        if (
            out.ndim != 2
            or out.shape != gate.shape
            or out.dtype != torch.bfloat16
            or not out.is_cuda
            or out.device != x.device
            or not out.is_contiguous()
        ):
            return False
        # Cross-CTA transpose read/write races whenever out aliases x, or when
        # out partially overlaps gate at a different offset.
        if _shares_storage(out, x):
            return False
        if _shares_storage(out, gate) and out.data_ptr() != gate.data_ptr():
            return False
    return True


def _warm_transpose_gate_case(heads: int, head_dim: int) -> None:
    from vllm.merlin import hy4_residual_fusion_kernels as kernels
    from vllm.model_executor.warmup.jit_warmup_triton_helper import (
        TritonWarmupTensor,
    )

    bf16 = TritonWarmupTensor(torch.bfloat16)
    kernels._attention_transpose_gate.warmup(
        bf16,
        bf16,
        bf16,
        4,
        H=int(heads),
        D=int(head_dim),
        BLOCK_D=BLOCK_D,
        num_warps=4,
        enable_fp_fusion=False,
        grid=(1, 1, 1),
    )


_TRANSPOSE_GATE_WARMUP_KERNEL: Any = None


def _get_transpose_gate_warmup_kernel():
    global _TRANSPOSE_GATE_WARMUP_KERNEL
    if _TRANSPOSE_GATE_WARMUP_KERNEL is None:
        from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

        class _Hy4TransposeGateWarmupKernel(VllmJitKernel[tuple[int, int]]):
            def get_warmup_keys(
                self, heads: int, head_dim: int
            ) -> list[tuple[int, int]]:
                return [(int(heads), int(head_dim))]

            def compile(self, compile_key: tuple[int, int]) -> None:
                _warm_transpose_gate_case(*compile_key)

        _TRANSPOSE_GATE_WARMUP_KERNEL = _Hy4TransposeGateWarmupKernel()
    return _TRANSPOSE_GATE_WARMUP_KERNEL


def warm_transpose_gate_kernel(heads: int, head_dim: int) -> int:
    """Compile the single ``do_not_specialize=["M"]`` binary for ``(heads, head_dim)``."""
    kernel = _get_transpose_gate_warmup_kernel()
    keys = kernel.get_warmup_keys(heads, head_dim)
    kernel.compile_many(keys)
    return len(keys)


def register_transpose_gate_warmup(heads: int, head_dim: int) -> None:
    """Register ``_attention_transpose_gate`` with the active ``JitWarmupRegistry``."""
    _get_transpose_gate_warmup_kernel().register_warmup(int(heads), int(head_dim))


def attention_transpose_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    *,
    enabled: bool = False,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x.transpose(0, 1).reshape(M, H * D) * gate.sigmoid()`` bitwise.

    Defaults to ``enabled=False`` (stock fallback); opt-in callers pass
    ``enabled=True`` once gated behind ``MERLIN_HY4_BF16_GEMM=1`` (``b4``).
    """
    if not enabled or not transpose_gate_supported(x, gate, out=out):
        return _stock_transpose_gate(x, gate, out=out)
    from vllm.merlin import hy4_residual_fusion_kernels as kernels

    h, m, d = x.shape
    result = torch.empty_like(gate) if out is None else out
    grid = (m, h, (d + BLOCK_D - 1) // BLOCK_D)
    kernels._attention_transpose_gate[grid](
        x,
        gate,
        result,
        m,
        H=h,
        D=d,
        BLOCK_D=BLOCK_D,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result
