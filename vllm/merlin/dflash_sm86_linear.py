# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Modified by the Merlin project; see NOTICE.
"""Pure-BF16 sm_86 draft linear and head routing for DFlash / DFlash2."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.logger import init_logger
from vllm.merlin import draft_head_gemm, qwen4_draft_splitk
from vllm.merlin.envs import read_registered
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


def sm86_draft_linear_enabled() -> bool:
    """Return True when sm_86 BF16 draft linear routing is enabled."""
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability((8, 6))
        and bool(read_registered("MERLIN_DFLASH_SM86_LINEAR"))
    )


def should_route_sm86_draft_linear(m: int, n: int, k: int) -> str:
    """Return ``'det'`` or ``'cublas'`` for BF16 ``(m, k) @ (k, n)``.

    On sm_86, cuBLAS BF16 GEMMs are under-occupied at small batch sizes
    (M <= 16, i.e. c=1..2 draft steps), where ``det_linear`` wins across
    all eligible draft shapes (N >= 1024, K % 128 == 0, excluding skinny-K
    wide shapes with N >= 6144 and K < 1024). At M > 16 (c >= 3), cuBLAS
    remains untouched to guarantee zero concurrency regression.
    """
    if m <= 0 or m > 16 or k < 256 or (k % 128) != 0 or n < 1024:
        return "cublas"
    if n >= 6144 and k < 1024:
        return "cublas"
    return "det"


@torch.library.custom_op("vllm::merlin_sm86_draft_linear", mutates_args=())
def _merlin_sm86_draft_linear(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    out_shape = (*x.shape[:-1], weight.shape[0])
    k = x.shape[-1]
    x2d = x.reshape(-1, k)
    m = x2d.shape[0]
    n = weight.shape[0]
    if (
        m == 0
        or x2d.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x2d.is_cuda
        or not weight.is_cuda
        or weight.stride(1) != 1
    ):
        return F.linear(x, weight)

    if qwen4_draft_splitk.switch_on() and qwen4_draft_splitk.config_for(m, n, k):
        out = qwen4_draft_splitk.splitk_linear(x2d, weight)
    elif should_route_sm86_draft_linear(m, n, k) == "det":
        out = draft_head_gemm.det_linear(x2d, weight)
    else:
        out = F.linear(x2d, weight)
    return out.reshape(out_shape)


@_merlin_sm86_draft_linear.register_fake
def _merlin_sm86_draft_linear_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def sm86_draft_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute pure-BF16 ``x @ weight.T`` routed for sm_86 draft workloads."""
    return torch.ops.vllm.merlin_sm86_draft_linear(x, weight)


class Sm86DraftLinearMethod(UnquantizedLinearMethod):
    """UnquantizedLinearMethod subclass routing eligible BF16 calls via sm_86 kernels."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = getattr(layer, "weight", None)
        if (
            bias is None
            and w is not None
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and x.is_cuda
            and w.is_cuda
        ):
            return sm86_draft_linear(x, w)
        return super().apply(layer, x, bias)


def install_sm86_draft_linear(model: nn.Module) -> int:
    """Wrap eligible draft LinearBase layers on sm_86 without touching GatedResidual or LM heads."""
    if not sm86_draft_linear_enabled():
        qwen4_draft_splitk.log_state([], linear_on=False)
        return 0

    wrapped = 0
    shapes: list[tuple[int, int]] = []

    def _visit(mod: nn.Module) -> None:
        nonlocal wrapped
        if type(mod).__name__ == "GatedResidual":
            return
        if isinstance(mod, (ParallelLMHead, VocabParallelEmbedding)):
            return
        if (
            isinstance(mod, LinearBase)
            and type(getattr(mod, "quant_method", None)) is UnquantizedLinearMethod
            and getattr(mod, "bias", None) is None
        ):
            w = getattr(mod, "weight", None)
            if (
                isinstance(w, torch.Tensor)
                and w.ndim == 2
                and w.dtype == torch.bfloat16
                and w.shape[0] >= 1024
                and w.shape[1] >= 256
                and (w.shape[1] % 128) == 0
            ):
                mod.quant_method = Sm86DraftLinearMethod()
                wrapped += 1
                shapes.append((w.shape[0], w.shape[1]))
        for child in mod.children():
            _visit(child)

    _visit(model)
    qwen4_draft_splitk.log_state(shapes, linear_on=True)
    if wrapped > 0:
        logger.info_once(
            "MERLIN_DFLASH_SM86_LINEAR active: wrapped %d draft BF16 linears on sm_86",
            wrapped,
            scope="process",
        )
    return wrapped


def warm_draft_linear(runner: Any) -> int:
    """Launch the draft kernel once with 16 rows before READY; returns the launches.

    Triton builds it once more for a row count that 16 divides, and up to 16 rows
    come here. The draft graphs launch it with 16 rows only if a number of requests
    times the draft length gives 16: not with one to three seats on Flash-Next or
    one on Qwen4. The last 16 tokens of a prompt then compiled it while serving.
    A start whose draft graphs do is left as it is."""
    speculator = getattr(runner, "speculator", None)
    model = getattr(speculator, "model", None)
    if not isinstance(model, nn.Module) or not sm86_draft_linear_enabled():
        return 0
    graphs = getattr(getattr(speculator, "query_cudagraph_manager", None), "_capture_descs", {})
    if any(desc.num_tokens == 16 for descs in graphs.values() for desc in descs):
        return 0
    weights = []
    for mod in model.modules():
        if type(getattr(mod, "quant_method", None)) is Sm86DraftLinearMethod:
            weights.append(mod.weight)
        weights.append(getattr(mod, "_fused_kv_weight", None))
    seen: set[tuple] = set()
    for weight in weights:
        if (
            not isinstance(weight, torch.Tensor)
            or weight.dtype != torch.bfloat16
            or not weight.is_cuda
            or weight.stride(1) != 1
            or should_route_sm86_draft_linear(16, *weight.shape) != "det"
        ):
            continue
        # What Triton tells apart in the weight's sizes.
        key = tuple(size % 16 == 0 for size in (*weight.shape, weight.stride(0)))
        if key in seen:
            continue
        seen.add(key)
        with torch.inference_mode():
            x = torch.zeros((16, weight.shape[1]), dtype=weight.dtype, device=weight.device)
            draft_head_gemm.det_linear(x, weight)
    if seen:
        torch.cuda.synchronize(runner.device)
    return len(seen)


class _Sm86DraftHeadQuantMethod:
    """QuantMethod proxy dispatching eligible small-M draft head GEMMs cleanly."""

    def __init__(self, orig_lm_head: nn.Module) -> None:
        self._lm_head = orig_lm_head

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer
        orig = self._lm_head
        w = getattr(orig, "weight", None)
        if (
            bias is None
            and isinstance(
                getattr(orig, "quant_method", None),
                (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
            )
            and isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and x.is_cuda
            and w.is_cuda
            and w.stride(1) == 1
            and (w.shape[1] % 128) == 0
            and x.reshape(-1, x.shape[-1]).shape[0] <= 16
        ):
            return sm86_draft_linear(x, w)
        return orig.quant_method.apply(orig, x, bias=bias)


class Sm86DraftLMHeadProxy:
    """Zero-copy wrapper over ``lm_head`` routing small-M BF16 projections via sm_86."""

    def __init__(self, lm_head: nn.Module) -> None:
        self._lm_head = lm_head
        self.quant_method = _Sm86DraftHeadQuantMethod(lm_head)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lm_head, name)
