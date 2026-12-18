# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Schedule unchanged router and latent-down operations together."""

import torch

from vllm.logger import init_logger
from vllm.merlin.hy4_decode_cap import decode_token_cap, stand_down_once
from vllm.utils.multi_stream_utils import execute_in_parallel

logger = init_logger(__name__)

_LOGGED: set[str] = set()


def _log_once(reason):
    """One line per stand-down reason per worker process, only when asked for."""
    if reason in _LOGGED:
        return
    _LOGGED.add(reason)
    logger.warning(
        "HY4 router/down overlap INERT (MERLIN_HY4_ROUTER_DOWN_OVERLAP=1 is set "
        "but gate and down run serially): %s",
        reason,
    )


def _is_supported_gemm(gemm_impl, default_gemm, weight=None):
    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm

    # The BF16 GEMM wrapper keeps the stock callable it replaced. On 0.35 that
    # is cuda_unquantized_gemm, not default_unquantized_gemm (stock_gemm.py).
    inner = getattr(gemm_impl, "_hy4_bf16_gemm_wrapped", gemm_impl)
    return inner is default_gemm or is_stock_unquantized_gemm(inner, weight)


def capture_allows_overlap():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context

    # FULL is one capture across the streams. A breakable segment must stay serial.
    return not BreakableCUDAGraphCapture.is_active() or (
        get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
    )


class RouterDownOverlap:
    def __init__(self, stream, events, max_tokens=None):
        self.stream = stream
        self.events = events
        # Built by the model under the engine config; the forward runs without it.
        self.max_tokens = decode_token_cap() if max_tokens is None else max_tokens
        self.overlapped_count = 0

    def accepts(self, x):
        cap = self.max_tokens
        reason = None
        if not x.is_cuda:
            reason = "not_cuda"
        elif x.dtype != torch.bfloat16:
            reason = "dtype"
        elif len(x.shape) != 2:
            reason = "ndim"
        elif not (1 <= x.shape[0] <= cap):
            reason = "m_out_of_range"
        elif x.shape[1] != 3072:
            reason = "width"
        elif not x.is_contiguous():
            reason = "noncontiguous"
        if reason is not None:
            stand_down_once(
                logger,
                "router_down_overlap",
                reason,
                f"shape={tuple(x.shape)} dtype={x.dtype} cap={cap}",
            )
            return False
        return True

    def __call__(self, owner, x):
        enable = capture_allows_overlap()
        gate, down = execute_in_parallel(
            lambda: owner.gate(x),
            [lambda: owner.routed_expert_down_proj(x)],
            self.events[0],
            [self.events[1]],
            [self.stream],
            enable=enable,
            default_first=True,
        )
        if enable:
            self.overlapped_count += 1
        latent = down[0][0]
        if latent.is_cuda:
            # The latent is allocated on aux and consumed by the main-stream MoE.
            from vllm.utils.torch_utils import current_stream

            latent.record_stream(current_stream())
        return gate[0], latent


def stand_down_reason(owner):
    """Why overlap stands down for ``owner`` even though requested, or None."""
    from vllm import envs
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.utils import default_unquantized_gemm

    down = getattr(owner, "routed_expert_down_proj", None)
    if down is None:
        return "no routed_expert_down_proj"
    method = getattr(down, "quant_method", None)
    if type(method) is not UnquantizedLinearMethod:
        return f"quant_method is {type(method).__name__}, not UnquantizedLinearMethod"
    if not _is_supported_gemm(
        method._gemm_impl, default_unquantized_gemm, getattr(down, "weight", None)
    ):
        return "routed_expert_down_proj uses a non-stock _gemm_impl"
    if envs.VLLM_BATCH_INVARIANT:
        return "batch-invariant mode is on"
    cfg = owner.experts.moe_config
    if cfg.tp_size != 1 or cfg.ep_size not in (2, 4) or cfg.dp_size != 1 or cfg.pcp_size != 1:
        return (
            f"MoE layout is tp={cfg.tp_size}/ep={cfg.ep_size}"
            f"/dp={cfg.dp_size}/pcp={cfg.pcp_size}, not tp=1/ep={{2,4}}/dp=1/pcp=1"
        )
    if cfg.is_sequence_parallel or owner.experts.enable_dbo:
        return "sequence parallel or DBO is enabled"
    if not down.weight.is_cuda:
        return "down weight is not on CUDA"
    if down.weight.dtype != torch.bfloat16:
        return f"down weight dtype is {down.weight.dtype}, not torch.bfloat16"
    if tuple(down.weight.shape) != (1536, 3072):
        return f"down weight shape is {tuple(down.weight.shape)}, not (1536, 3072)"
    if torch.version.hip is not None:
        return "HIP device is not supported"
    capability = torch.cuda.get_device_capability(down.weight.device)
    if capability != (8, 6):
        return f"the device is sm_{capability[0]}{capability[1]}, not sm_86"
    return None


def make_overlap(owner):
    from vllm.utils.torch_utils import aux_stream

    reason = stand_down_reason(owner)
    if reason is not None:
        _log_once(reason)
        return None
    stream = aux_stream()
    if stream is None:
        _log_once("aux_stream() is unavailable")
        return None
    return RouterDownOverlap(stream, (torch.cuda.Event(), torch.cuda.Event()))
