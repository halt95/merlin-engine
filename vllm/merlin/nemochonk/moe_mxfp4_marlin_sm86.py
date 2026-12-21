# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""NemoChonk routed experts on sm_86: non-gated MXFP4 Marlin (W4A16).

Upstream serves the MXFP4 experts as MXFP4 x MXFP8 through FlashInfer CuTe
DSL (SM100) or Humming (SM90); its quant config has min capability 90. On
sm_86 the experts run on Merlin's Marlin MoE (`use_mxfp4_w4a16`, BF16
activations). Two things in Merlin assume gated (SwiGLU) experts and are
replaced here for NemoChonk's latent, non-gated, tanh-clamped squared-ReLU
experts:

- `prepare_moe_mxfp4_layer_for_marlin` derives N as `w13.shape[1] // 2`; for
  non-gated w1 ([E, N, K/2]) that halves N and the w2 shape assert fails.
  `prepare_mxfp4_experts_for_marlin_sm86` takes the shard count.
- `MoEActivation` has no clamped squared ReLU; `clamped_relu2_activation_func`
  is a Marlin `activation_func` (the hook `fused_marlin_moe` already takes).

Expert shapes (params.json, 12-17): hidden 3072 -> latent 768 (dense, outside
the experts) -> per expert w1 [4096, 768], relu2, w2 [768, 4096]; 512 experts,
top-10, one shared expert, MXFP4 group 32 with E8M0 scales.
"""

import os
from dataclasses import asdict, dataclass

import torch

from vllm.triton_utils import tl, tldevice, triton

MXFP4_GROUP = 32
MARLIN_MIN_THREAD_N = 64
MARLIN_MIN_THREAD_K = 128
MARLIN_TILE = 16


# ------------------------------------------------------------ activation


def clamped_relu2_ref(x: torch.Tensor, clamp_scale: float) -> torch.Tensor:
    """Upstream's experts activation (`moe.clamped_relu2`): tanh clamp in fp32,
    rounded to the input dtype, then relu and square."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


@triton.jit
def _tanh(y, USE_LIBDEVICE: tl.constexpr):
    if USE_LIBDEVICE:
        return tldevice.tanh(y)
    # Triton's CPU interpreter has no libdevice: tanh from exp (a few ulp).
    t = tl.exp(-2.0 * tl.abs(y))
    r = (1.0 - t) / (1.0 + t)
    return tl.where(y < 0, -r, r)


@triton.jit
def _clamped_relu2_kernel(
    x_ptr,
    out_ptr,
    num_cols,
    x_row_stride,
    out_row_stride,
    clamp_scale,
    inv_clamp_scale,
    BLOCK: tl.constexpr,
    USE_LIBDEVICE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < num_cols
    x = tl.load(x_ptr + row * x_row_stride + cols, mask=mask, other=0.0)
    y = x.to(tl.float32) * inv_clamp_scale
    clamped = (clamp_scale * _tanh(y, USE_LIBDEVICE)).to(x.dtype)
    r = tl.maximum(clamped.to(tl.float32), 0.0)
    o = (r * r).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * out_row_stride + cols, o, mask=mask)


def clamped_relu2(
    x: torch.Tensor, clamp_scale: float, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Triton version of `clamped_relu2_ref` (no PDL on sm_86). Rows may be
    strided (the last dim must be contiguous), as in the MoE activation
    caches."""
    if out is None:
        out = torch.empty_like(x)
    assert out.shape == x.shape
    x2 = x if x.dim() == 2 else x.reshape(-1, x.shape[-1])
    o2 = out if out.dim() == 2 else out.view(-1, out.shape[-1])
    assert x2.stride(-1) == 1 and o2.stride(-1) == 1
    rows, cols = x2.shape
    if rows and cols:
        block = 1024
        _clamped_relu2_kernel[(rows, triton.cdiv(cols, block))](
            x2,
            o2,
            cols,
            x2.stride(0),
            o2.stride(0),
            float(clamp_scale),
            1.0 / float(clamp_scale),
            BLOCK=block,
            USE_LIBDEVICE=os.environ.get("TRITON_INTERPRET") != "1",
            num_warps=4,
        )
    return out


def clamped_relu2_activation_func(clamp_scale: float):
    """A `fused_marlin_moe(activation_func=...)` callback: writes
    `relu2(clamp(input))` into `output` ([M*topk, N]) for non-gated experts.
    Pass `activation=MoEActivation.RELU2_NO_MUL` so Marlin sizes w13 as one
    shard; the callback ignores the enum and applies the clamp."""

    def _act(activation, output: torch.Tensor, input: torch.Tensor, **_: object) -> None:
        assert output.shape == input.shape, "non-gated: one w13 shard"
        clamped_relu2(input, clamp_scale, out=output)

    return _act


# --------------------------------------------------------- weight prep


def mxfp4_expert_shapes(e: int, n: int, k: int, w13_shards: int) -> dict[str, tuple[int, ...]]:
    """Transport (checkpoint) shapes of packed MXFP4 experts: w13 [E, S*N, K/2]
    and w2 [E, K, N/2] uint8, scales [E, rows, cols/32] E8M0."""
    return {
        "w13": (e, w13_shards * n, k // 2),
        "w2": (e, k, n // 2),
        "w13_scale": (e, w13_shards * n, k // MXFP4_GROUP),
        "w2_scale": (e, k, n // MXFP4_GROUP),
    }


def check_marlin_mxfp4_moe_shape(n: int, k: int, w13_shards: int) -> list[str]:
    """Marlin tile constraints for both expert GEMMs; [] when supported.
    GEMM1: size_n = S*N, size_k = K. GEMM2: size_n = K, size_k = N."""
    problems = []
    for name, size_n, size_k in (("w13", w13_shards * n, k), ("w2", k, n)):
        if size_n % MARLIN_MIN_THREAD_N:
            problems.append(f"{name}: size_n={size_n} not a multiple of {MARLIN_MIN_THREAD_N}")
        if size_k % MARLIN_MIN_THREAD_K:
            problems.append(f"{name}: size_k={size_k} not a multiple of {MARLIN_MIN_THREAD_K}")
        if size_k % MXFP4_GROUP:
            problems.append(f"{name}: size_k={size_k} not a multiple of the MXFP4 group {MXFP4_GROUP}")
    return problems


def convert_experts_in_place(weight: torch.Tensor, convert) -> torch.Tensor:
    """``convert(weight[i])`` for every expert, written back into ``weight``'s own
    memory: Marlin's layout of an expert has the size of its transport form, so a
    layer needs room for one expert and not for a second copy of all of them
    (768 MiB for w13 + w2 each at 512 experts per card, which three 24 GB cards
    do not have while loading). The input's old contents are gone afterwards."""
    data = weight.detach()
    if not data.is_contiguous():
        data = data.contiguous()
    e = data.shape[0]
    rows = data.view(torch.uint8).reshape(e, -1)
    shape = dtype = None
    for i in range(e):
        out = convert(data[i]).contiguous()
        if shape is None:
            shape, dtype = tuple(out.shape), out.dtype
            if out.numel() * out.element_size() != rows.shape[1]:
                raise ValueError(
                    f"expert of {rows.shape[1]} bytes became {tuple(out.shape)} {out.dtype}"
                )
        rows[i].copy_(out.view(torch.uint8).reshape(-1))
    return rows.view(dtype).view(e, *shape)


def prepare_mxfp4_experts_for_marlin_sm86(
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    *,
    w13_shards: int,
    params_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`prepare_moe_mxfp4_layer_for_marlin` with the w13 shard count explicit
    (1 = non-gated NemoChonk experts, 2 = gated). CUDA only (Marlin repack).
    The results live in the inputs' memory (``convert_experts_in_place``)."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        mxfp4_marlin_process_scales,
    )

    e = w13.shape[0]
    n = w13.shape[1] // w13_shards
    k = w13.shape[2] * 2
    shapes = mxfp4_expert_shapes(e, n, k, w13_shards)
    for name, t in (("w13", w13), ("w2", w2), ("w13_scale", w13_scale), ("w2_scale", w2_scale)):
        assert tuple(t.shape) == shapes[name], f"{name}: {tuple(t.shape)} != {shapes[name]}"
    problems = check_marlin_mxfp4_moe_shape(n, k, w13_shards)
    assert not problems, "; ".join(problems)
    dims = {"w13": (w13_shards * n, k), "w2": (k, n)}

    def experts(w: torch.Tensor, name: str) -> torch.Tensor:
        size_n, size_k = dims[name]
        return convert_experts_in_place(
            w,
            lambda x: ops.gptq_marlin_repack(
                b_q_weight=x.view(torch.int32).T.contiguous(),
                size_k=size_k,
                size_n=size_n,
                num_bits=4,
            ),
        )

    def scales(s: torch.Tensor, name: str) -> torch.Tensor:
        size_n, size_k = dims[name]
        return convert_experts_in_place(
            s,
            lambda x: mxfp4_marlin_process_scales(
                marlin_permute_scales(
                    s=x.view(torch.float8_e8m0fnu).to(params_dtype).T,
                    size_k=size_k,
                    size_n=size_n,
                    group_size=MXFP4_GROUP,
                )
            ),
        )

    return (
        experts(w13, "w13"),
        experts(w2, "w2"),
        scales(w13_scale, "w13"),
        scales(w2_scale, "w2"),
    )


# ------------------------------------------------------------ rank plan


@dataclass(frozen=True)
class MoeRankPlan:
    tp: int
    ep: int
    local_experts: int
    n_local: int
    k: int
    w13_bytes: int
    w2_bytes: int
    scale_bytes: int
    expert_bytes_per_layer: int
    expert_gib_all_layers: float
    marlin_problems: tuple[str, ...]
    cache13_elems_per_token: int
    cache2_elems_per_token: int

    def as_dict(self) -> dict:
        return asdict(self)


def nemochonk_moe_rank_plan(
    *,
    num_experts: int = 512,
    top_k: int = 10,
    latent: int = 768,
    expert_hidden: int = 4096,
    num_moe_layers: int = 28,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
) -> MoeRankPlan:
    """Per-rank MXFP4 expert shapes, bytes and Marlin checks for one layout.

    With EP the experts split across `ep` ranks and N stays whole; without EP
    (`ep == 1`) TP splits N. `pp` divides the MoE layers (balanced stages).
    Intermediate cache sizes are per routed token (x top_k), BF16 elements.
    """
    assert num_experts % ep == 0
    local_e = num_experts // ep
    n_local = expert_hidden if ep > 1 else expert_hidden // tp
    k = latent
    shapes = mxfp4_expert_shapes(local_e, n_local, k, 1)
    nbytes = {name: int(torch.Size(s).numel()) for name, s in shapes.items()}
    per_layer = sum(nbytes.values())
    layers = -(-num_moe_layers // pp)
    return MoeRankPlan(
        tp=tp,
        ep=ep,
        local_experts=local_e,
        n_local=n_local,
        k=k,
        w13_bytes=nbytes["w13"],
        w2_bytes=nbytes["w2"],
        scale_bytes=nbytes["w13_scale"] + nbytes["w2_scale"],
        expert_bytes_per_layer=per_layer,
        expert_gib_all_layers=per_layer * layers / 2**30,
        marlin_problems=tuple(check_marlin_mxfp4_moe_shape(n_local, k, 1)),
        cache13_elems_per_token=top_k * max(n_local, k),
        cache2_elems_per_token=top_k * n_local,
    )
