# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Hy4 BF16 GEMM: experimental sm86 BF16 routes; qualification is required."""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# (M, N, K) -> deterministic split-K count. None explicitly selects stock.
# The table is deliberately finite: M=1, larger M, vocab, FP32 and quantized
# methods are not candidates. Delete a failing row or set its value to None.
# Qualification on real captures, one RTX 3090, 2026-11-25 (1,552
# cases). A row stays only if it is both accurate and faster; None runs
# stock. "bar": failed the accuracy bar (per sample, no further from
# the FP32 reference than stock). "slower": passed it but was slower than
# stock in the same run's per-shape timing.
LINEAR_ROUTES = {
    (4, 1536, 3072): 4, (6, 1536, 3072): None,  # latent down/gate-up; M=6 bar
    (4, 3072, 1536): None, (6, 3072, 1536): None,  # latent up: bar
    (4, 3072, 768): None, (6, 3072, 768): None,    # shared down: bar
    (4, 1024, 3072): None, (6, 1024, 3072): None,  # q_a: slower (13.3 vs 9.1 us)
    (4, 576, 3072): 8, (6, 576, 3072): 8,    # kv_a
    (4, 2048, 1024): None, (6, 2048, 1024): None,  # index query: bar
    (4, 128, 3072): 16, (6, 128, 3072): 16,  # index key
    (4, 16, 3072): 24, (6, 16, 3072): 24,    # index head weights
}
# (heads, M, N, K), logical [heads,M,K] @ [heads,K,N].
BMM_ROUTES = {
    (16, 4, 512, 192): 1, (16, 6, 512, 192): 1,
    (32, 4, 512, 192): 1, (32, 6, 512, 192): 1,
    (16, 4, 256, 512): None, (16, 6, 256, 512): None,  # bar (and slower)
    (32, 4, 256, 512): None, (32, 6, 256, 512): None,  # slower (14.0 vs 13.7 us)
}

# TP4-only sm_86 routes (M=4..32 + H=8 TP4+DCP2 BMM), keeping TP2 identical to stock.
TP4_LINEAR_ROUTES = {
    # routed_expert_down_proj
    (4, 1536, 3072): 12, (6, 1536, 3072): None, (8, 1536, 3072): 8,
    (12, 1536, 3072): 6, (16, 1536, 3072): 4, (24, 1536, 3072): 4, (32, 1536, 3072): None,
    # routed_expert_up_proj: bar
    (4, 3072, 1536): None, (6, 3072, 1536): None, (8, 3072, 1536): None,
    (12, 3072, 1536): None, (16, 3072, 1536): None, (24, 3072, 1536): None, (32, 3072, 1536): None,
    # TP4 shared_experts.gate_up_proj
    (4, 768, 3072): 16, (6, 768, 3072): 16, (8, 768, 3072): 16,
    (12, 768, 3072): 16, (16, 768, 3072): 16, (24, 768, 3072): 16, (32, 768, 3072): 16,
    # TP4 shared_experts.down_proj
    (4, 3072, 384): 12, (6, 3072, 384): 4, (8, 3072, 384): 4,
    (12, 3072, 384): 4, (16, 3072, 384): 1, (24, 3072, 384): None, (32, 3072, 384): None,
    # q_a_proj: M<=16 slower; M=24,32 faster
    (4, 1024, 3072): None, (6, 1024, 3072): None, (8, 1024, 3072): None,
    (12, 1024, 3072): None, (16, 1024, 3072): None,
    (24, 1024, 3072): 12, (32, 1024, 3072): 12,
    # kv_a_proj_with_mqa
    (4, 576, 3072): 16, (6, 576, 3072): 16, (8, 576, 3072): 16,
    (12, 576, 3072): 16, (16, 576, 3072): 16, (24, 576, 3072): 16, (32, 576, 3072): 16,
    # indexer.query_projection: bar
    (4, 2048, 1024): None, (6, 2048, 1024): None, (8, 2048, 1024): None,
    (12, 2048, 1024): None, (16, 2048, 1024): None, (24, 2048, 1024): None, (32, 2048, 1024): None,
    # indexer.token_key_projection
    (4, 128, 3072): 24, (6, 128, 3072): 24, (8, 128, 3072): 24,
    (12, 128, 3072): 24, (16, 128, 3072): 24, (24, 128, 3072): 24, (32, 128, 3072): 24,
    # indexer.head_weight_projection
    (4, 16, 3072): 24, (6, 16, 3072): 24, (8, 16, 3072): 24,
    (12, 16, 3072): 24, (16, 16, 3072): 24, (24, 16, 3072): 24, (32, 16, 3072): 24,
}
TP4_BMM_ROUTES = {
    # TP4+DCP2 q_absorb (H=8) & TP4 q_absorb (H=16)
    (8, 4, 512, 192): 1, (8, 6, 512, 192): 1, (8, 8, 512, 192): 1,
    (8, 12, 512, 192): 1, (8, 16, 512, 192): 1, (8, 24, 512, 192): 1, (8, 32, 512, 192): 1,
    (16, 4, 512, 192): 1, (16, 6, 512, 192): 1, (16, 8, 512, 192): 1,
    (16, 12, 512, 192): 1, (16, 16, 512, 192): 1, (16, 24, 512, 192): 1, (16, 32, 512, 192): 1,
    # TP4+DCP2 o_proj_absorb (H=8); TP4 (H=16): bar
    (8, 4, 256, 512): 4, (8, 6, 256, 512): 4, (8, 8, 256, 512): 4,
    (8, 12, 256, 512): 4, (8, 16, 256, 512): 4, (8, 24, 256, 512): 4, (8, 32, 256, 512): 4,
    (16, 4, 256, 512): None, (16, 6, 256, 512): None, (16, 8, 256, 512): None,
    (16, 12, 256, 512): None, (16, 16, 256, 512): None, (16, 24, 256, 512): None, (16, 32, 256, 512): None,
}
_ACTIVE_LINEAR_ROUTES = LINEAR_ROUTES
_ACTIVE_BMM_ROUTES = BMM_ROUTES


def routes_for_tp(tp_size: int | None = None):
    """Return ``(linear_routes, bmm_routes)`` for ``tp_size`` (TP2 keeps stock tables)."""
    if tp_size == 4:
        return TP4_LINEAR_ROUTES, TP4_BMM_ROUTES
    return LINEAR_ROUTES, BMM_ROUTES


SUFFIXES = (
    ".routed_expert_down_proj", ".routed_expert_up_proj",
    ".shared_experts.gate_up_proj", ".shared_experts.down_proj",
    ".q_a_proj", ".kv_a_proj_with_mqa",
    ".indexer.query_projection", ".indexer.token_key_projection",
    ".indexer.head_weight_projection",
)


def linear_key(x, w):
    if x.ndim == w.ndim == 2 and x.shape[1] == w.shape[1]:
        return (x.shape[0], w.shape[0], x.shape[1])
    return None


def bmm_key(x, w):
    if (x.ndim == w.ndim == 3 and x.shape[0] == w.shape[0]
            and x.shape[2] == w.shape[1]):
        return (x.shape[0], x.shape[1], w.shape[2], x.shape[2])
    return None


def _bf16_cuda(x, w):
    return (x.is_cuda and x.device == w.device
            and x.dtype == w.dtype == torch.bfloat16
            and all(s > 0 for s in x.stride() + w.stride()))


def linear_split(x, w, bias=None, *, linear_routes=None):
    if (bias is not None or not _bf16_cuda(x, w)
            or x.ndim != 2 or w.ndim != 2
            or x.stride(1) != 1 or not w.is_contiguous()):
        return None
    tbl = _ACTIVE_LINEAR_ROUTES if linear_routes is None else linear_routes
    return tbl.get(linear_key(x, w))


def _launch(x, w, out, splits):
    from vllm.merlin.hy4_bf16_gemm_kernels import matmul_out
    matmul_out(x, w, out, splits)


def linear(x, w, splits):
    out = x.new_empty((x.shape[0], w.shape[0]))
    _launch(x.unsqueeze(0), w.t().unsqueeze(0), out.unsqueeze(0), splits)
    return out


def wrap_linear(stock, enabled, *, linear_routes=None):
    if not enabled:
        return stock

    def routed(layer, x, w, bias=None):
        splits = linear_split(x, w, bias, linear_routes=linear_routes)
        if splits is None:
            return stock(layer, x, w, bias)
        return linear(x, w, splits)

    routed._hy4_bf16_gemm_wrapped = stock
    return routed


def bmm(x, w, *, out, enabled=True, bmm_routes=None):
    if not enabled:
        return torch.bmm(x, w, out=out)
    key = bmm_key(x, w)
    tbl = _ACTIVE_BMM_ROUTES if bmm_routes is None else bmm_routes
    splits = tbl.get(key)
    if (splits is None or not _bf16_cuda(x, w)
            or out.device != x.device or out.dtype != x.dtype
            or tuple(out.shape) != (x.shape[0], x.shape[1], w.shape[2])
            or any(s <= 0 for s in out.stride())):
        return torch.bmm(x, w, out=out)
    _launch(x, w, out, splits)
    return out


def routed_rows(tp_size: int | None = None):
    """``(linear, bmm)``: the table rows that do not run stock."""
    lin_tbl, bmm_tbl = routes_for_tp(tp_size) if tp_size is not None else (_ACTIVE_LINEAR_ROUTES, _ACTIVE_BMM_ROUTES)
    return (sum(v is not None for v in lin_tbl.values()),
            sum(v is not None for v in bmm_tbl.values()))


def inert_reason():
    """Why the word, though set, changes nothing in this process, or None."""
    from vllm import envs
    from vllm.distributed import get_tensor_model_parallel_world_size
    if envs.VLLM_BATCH_INVARIANT:
        return "batch-invariant mode is on"
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "no NVIDIA CUDA device"
    capability = torch.cuda.get_device_capability()
    if capability != (8, 6):
        return f"the device is sm_{capability[0]}{capability[1]}, not sm_86"
    tp_size = get_tensor_model_parallel_world_size()
    if tp_size not in (2, 4):
        return f"TP is {tp_size}, not 2 or 4"
    return None


_LOGGED = False


def _log_once(reason, tp_size: int | None = None):
    """One line per worker process: which routes ran, or why none did."""
    global _LOGGED
    if _LOGGED:
        return
    _LOGGED = True
    lin_tbl, bmm_tbl = routes_for_tp(tp_size) if tp_size is not None else (_ACTIVE_LINEAR_ROUTES, _ACTIVE_BMM_ROUTES)
    linear_rows = sum(v is not None for v in lin_tbl.values())
    bmm_rows = sum(v is not None for v in bmm_tbl.values())
    total = len(lin_tbl) + len(bmm_tbl)
    if reason is None:
        logger.info(
            "HY4 BF16 GEMM ACTIVE (MERLIN_HY4_BF16_GEMM=1, TP=%s): routed table rows=%d "
            "of %d (linear %d, bmm %d)",
            tp_size, linear_rows + bmm_rows, total, linear_rows, bmm_rows,
        )
    else:
        logger.warning(
            "HY4 BF16 GEMM INERT (MERLIN_HY4_BF16_GEMM=1 is set but every GEMM "
            "runs stock): %s; routed table rows=%d of %d",
            reason, linear_rows + bmm_rows, total,
        )


def install(owner):
    # Freeze dispatch before compilation/capture. Off does not walk modules,
    # import/register Triton ops, inspect CUDA, or replace a stock callable.
    global _ACTIVE_LINEAR_ROUTES, _ACTIVE_BMM_ROUTES
    from vllm.merlin.envs import read_registered
    if not read_registered("MERLIN_HY4_BF16_GEMM"):
        return
    from vllm.distributed import get_tensor_model_parallel_world_size
    tp_size = get_tensor_model_parallel_world_size()
    reason = inert_reason()
    if reason is None:
        _ACTIVE_LINEAR_ROUTES, _ACTIVE_BMM_ROUTES = routes_for_tp(tp_size)
    _log_once(reason, tp_size)
    if reason is not None:
        return
    from vllm.merlin import hy4_bf16_gemm_kernels  # noqa: F401
    from vllm.merlin.stock_gemm import is_stock_unquantized_gemm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    for layer in owner.modules():
        method = getattr(layer, "quant_method", None)
        # 0.35's CUDA stock GEMM is cuda_unquantized_gemm, not 0.32's
        # default_unquantized_gemm (stock_gemm.py).
        if (type(method) is UnquantizedLinearMethod
                and getattr(layer, "prefix", "").endswith(SUFFIXES)
                and is_stock_unquantized_gemm(
                    method._gemm_impl, getattr(layer, "weight", None))):
            method._gemm_impl = wrap_linear(
                method._gemm_impl, True, linear_routes=_ACTIVE_LINEAR_ROUTES)
    if hasattr(owner, "mla_attn"):
        owner.mla_attn._hy4_bf16_gemm = True


def bmm_transpose_gate(x, w, gate, *, enabled=False, fuse_gate=False, out=None):
    """Inert opt-in helper for ``MERLIN_HY4_BF16_GEMM=1`` (``b4``; not wired default-on).

    With defaults (``enabled=False, fuse_gate=False``), runs the verbatim stock
    ``MLAAttention._v_up_proj`` strided ``torch.bmm(x, w, out=buf.transpose(0, 1))``
    followed by ``* gate.sigmoid()``. When opted in, runs contiguous
    ``[H, M, V]`` ``bmm`` followed by ``attention_transpose_gate``; changing
    cuBLAS output strides is not guaranteed bitwise, so
    this helper must stay behind ``MERLIN_HY4_BF16_GEMM`` (default 0) unless
    proven bitwise against strided ``torch.bmm``.
    """
    if not enabled and not fuse_gate:
        h, m, v = x.shape[0], x.shape[1], w.shape[2]
        buf = x.new_empty((m, h, v))
        torch.bmm(x, w, out=buf.transpose(0, 1))
        result = buf.reshape(m, h * v) * gate.sigmoid()
        if out is not None:
            out.copy_(result)
            return out
        return result
    from vllm.merlin.hy4_transpose_gate import attention_transpose_gate

    hmd = x.new_empty((x.shape[0], x.shape[1], w.shape[2]))
    bmm(x, w, out=hmd, enabled=enabled)
    return attention_transpose_gate(hmd, gate, enabled=fuse_gate, out=out)
