# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Torch references for Inkling2 model-port qualification.

Math and rounding boundaries follow upstream vLLM pull requests:
https://github.com/vllm-project/vllm/pull/69028 and
https://github.com/vllm-project/vllm/pull/67325.
These are references, not serving substitutes.
"""

from __future__ import annotations

import torch


def rms_norm_reference(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
    return value if weight is None else value * weight.float()


def linear_k_groups_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """FP32 accumulation and ordered addition of 1024-wide K groups."""
    if x.shape[-1] != weight.shape[-1] or x.shape[-1] == 0:
        raise ValueError("Nonempty matching projection widths are required")
    partials = [
        x[..., start:start + 1024].float()
        @ weight[:, start:start + 1024].float().t()
        for start in range(0, x.shape[-1], 1024)
    ]
    total = partials[0]
    for partial in partials[1:]:
        total = total + partial
    return total.to(out_dtype)


def attn_res_reference(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    normalize_values: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Upstream softmax block mix, optionally followed by RMSNorm."""
    values = torch.cat((stack, last.unsqueeze(0))).float()
    if addend is not None:
        values[-1] = values[-1] + addend.float()
    inverse_rms = torch.rsqrt(values.square().mean(-1) + eps)
    scores = torch.einsum("ntd,qd,nt->qtn", values, queries.float(), inverse_rms)
    probabilities = scores.softmax(-1)
    if normalize_values:
        values = values * inverse_rms[..., None]
    mixed = torch.einsum("qtn,ntd->qtd", probabilities, values)
    if norm_weight is None:
        return mixed
    normalized = rms_norm_reference(mixed, norm_weight[:, None], norm_eps)
    return normalized.to(last.dtype)


def short_conv_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor | None = None,
    dynamic: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal conv with the last W-1 unconvolved input rows as state.

    Static weights are [C,W]. Dynamic weights are [W,C], with dynamic
    deltas [T,H,W]. Tap accumulation runs current-to-oldest as upstream.
    """
    width = weight.shape[1] if dynamic is None else weight.shape[0]
    if width < 1:
        raise ValueError("Convolution width must be positive")
    channels = x.shape[1]
    if state is None:
        state = x.new_zeros((width - 1, channels))
    if state.shape != (width - 1, channels) or state.dtype != x.dtype:
        raise ValueError("Convolution state shape/dtype mismatch")
    if dynamic is None:
        if weight.shape != (channels, width):
            raise ValueError("Static convolution weight shape mismatch")
    elif (
        weight.shape != (width, channels)
        or dynamic.shape[0] != x.shape[0]
        or dynamic.shape[2] != width
        or channels % dynamic.shape[1]
    ):
        raise ValueError("Dynamic convolution shape mismatch")

    history = torch.cat((state, x)).float()
    accumulated = torch.zeros_like(x, dtype=torch.float32)
    for lag in range(width):
        first = width - 1 - lag
        value = history[first:first + x.shape[0]]
        if dynamic is None:
            coefficient = weight[:, width - 1 - lag].float()
        else:
            head_dim = channels // dynamic.shape[1]
            coefficient = weight[lag].float() + dynamic[:, :, lag].float().repeat_interleave(
                head_dim, dim=1
            )
        accumulated = accumulated + value * coefficient
    scale = (width * (2 if dynamic is not None else 1) + 1) ** -0.5
    output = ((accumulated + x.float()) * scale).to(x.dtype)
    next_state = (
        torch.cat((state, x))[-(width - 1):].clone()
        if width > 1
        else x.new_empty((0, channels))
    )
    return output, next_state


def pair_rms_norm_reference(
    dest: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """Normalize the two inputs separately, then concatenate in BF16."""
    dest = dest.expand_as(message)
    pair = torch.stack((dest, message), dim=2)
    return rms_norm_reference(pair).bfloat16().flatten(2)


def blend_rms_norm_reference(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    gain, forget = gain_forget.float().chunk(2, dim=-1)
    value = (1.0 - forget.tanh()) * dest.float() + gain.tanh() * message.float()
    return rms_norm_reference(value, norm_weight[:, None], norm_eps).bfloat16()


def message_controller_reference(
    dest: torch.Tensor,
    message: torch.Tensor,
    down: torch.Tensor,
    gain: torch.Tensor,
    forget: torch.Tensor,
) -> torch.Tensor:
    """One controller's FP32 blend, before the sublayer output norm."""
    pair = torch.stack((dest, message), dim=1)
    normalized = rms_norm_reference(pair).bfloat16().flatten(1)
    hidden = linear_k_groups_reference(normalized, down, torch.bfloat16)
    gain_value = hidden.float() @ gain.float().t()
    forget_value = hidden.float() @ forget.float().t()
    return (
        (1.0 - forget_value.tanh()) * dest.float()
        + gain_value.tanh() * message.float()
    )
