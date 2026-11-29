# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2 fixed-loop cache geometry for the vLLM 0.33 backport."""

from collections.abc import Mapping
from dataclasses import replace
from math import lcm
import re

import torch

from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

_MISSING = object()
_CACHE_NAME = re.compile(
    r"(?P<layer>.+\.layers\.\d+)\."
    r"(?P<kind>attn|conv_state)(?:\.pass(?P<pass>[1-9]\d*))?"
)


def _get(config, name, default=_MISSING):
    value = (
        config.get(name, default)
        if isinstance(config, Mapping)
        else getattr(config, name, default)
    )
    if value is _MISSING:
        raise ValueError(f"Missing Inkling config field: {name}")
    return value


def _text(config):
    return _get(config, "text_config", None) or config


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def visits(config) -> tuple[tuple[int, int], ...]:
    """Return (weight layer, pass) in fixed-loop execution order."""
    config = _text(config)
    count = _positive(_get(config, "num_hidden_layers"), "num_hidden_layers")
    loop = _get(config, "loop_config", None)
    if (
        _get(config, "loop_share_cache", False)
        or _get(config, "loop_num_passes", None) is not None
        or (loop is not None and _get(loop, "is_varloop", False))
    ):
        raise ValueError("This helper supports fixed, unshared Mini caches only")
    if loop is None:
        return tuple((layer, 0) for layer in range(count))
    start = _get(loop, "core_start")
    end = _get(loop, "core_end")
    passes = _positive(_get(loop, "num_passes"), "num_passes")
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 < start < end <= count
        or passes < 2
    ):
        raise ValueError("Invalid fixed-loop range or pass count")
    return (
        tuple((layer, 0) for layer in range(start))
        + tuple(
            (layer, pass_id)
            for pass_id in range(passes)
            for layer in range(start, end)
        )
        + tuple((layer, 0) for layer in range(end, count))
    )


def attention_spec(
    vllm_config,
    num_kv_heads: int,
    head_dim: int,
    sliding_window: int | None,
) -> KVCacheSpec:
    """Equivalent of upstream's layer_config in the 0.33 spec API."""
    kwargs = dict(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        ),
    )
    if sliding_window is not None:
        return SlidingWindowSpec(**kwargs, sliding_window=sliding_window)
    return FullAttentionSpec(**kwargs)


def layer_specs(
    config,
    tp: int,
    kv_dtype: str,
    *,
    block_size: int = 64,
    prefix: str = "model.layers",
    conv_block_size: int | None = None,
) -> dict[str, KVCacheSpec]:
    """Expected per-layer specs before planner padding or grouping.

    Conv uses replicated hidden streams, BF16, and a zero-width V plane.
    Main FP8 specs describe byte storage; encoding and scales are separate.
    """
    config = _text(config)
    _positive(tp, "tp")
    _positive(block_size, "block_size")
    dtypes = {
        "fp8": torch.uint8,
        "fp8_e4m3": torch.uint8,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if kv_dtype not in dtypes:
        raise ValueError("Use fp8_e4m3, fp8, bf16, or bfloat16 explicitly")
    hidden = _positive(_get(config, "hidden_size"), "hidden_size")
    kernel = _positive(_get(config, "sconv_kernel_size"), "sconv_kernel_size")
    if conv_block_size is None:
        conv_block_size = kernel
    _positive(conv_block_size, "conv_block_size")
    if conv_block_size % kernel:
        raise ValueError("conv_block_size must be a multiple of sconv_kernel_size")
    window = _positive(_get(config, "sliding_window_size"), "sliding_window_size")
    local = set(_get(config, "local_layer_ids"))
    count = _get(config, "num_hidden_layers")
    if any(type(layer) is not int or not 0 <= layer < count for layer in local):
        raise ValueError("Invalid local_layer_ids")
    specs = {}
    for layer, pass_id in visits(config):
        is_local = layer in local
        heads = _get(config, "num_key_value_heads")
        dim = _get(config, "head_dim")
        if is_local:
            heads = _get(config, "swa_num_key_value_heads", None) or heads
            dim = _get(config, "swa_head_dim", None) or dim
        _positive(heads, "num_key_value_heads")
        _positive(dim, "head_dim")
        if heads % tp or heads < tp:
            raise ValueError("TP must divide the KV head count without replication")
        heads //= tp
        if hidden % heads:
            raise ValueError("Replicated hidden streams must divide local KV heads")
        suffix = f".pass{pass_id}" if pass_id else ""
        name = f"{prefix}.{layer}"
        kwargs = dict(
            block_size=block_size,
            num_kv_heads=heads,
            head_size=dim,
            dtype=dtypes[kv_dtype],
        )
        specs[f"{name}.attn{suffix}"] = (
            SlidingWindowSpec(**kwargs, sliding_window=window)
            if is_local
            else FullAttentionSpec(**kwargs)
        )
        raw_width = 2 * dim + 2 * (hidden // heads)
        padded_width = 1 << (raw_width - 1).bit_length()
        specs[f"{name}.conv_state{suffix}"] = SlidingWindowSpec(
            block_size=conv_block_size,
            num_kv_heads=heads,
            head_size=padded_width,
            head_size_v=0,
            dtype=torch.bfloat16,
            sliding_window=kernel,
        )
    return specs


def validate_layer_specs(
    config,
    tp: int,
    kv_dtype: str,
    actual: Mapping[str, KVCacheSpec],
    *,
    block_size: int = 64,
    prefix: str = "model.layers",
    conv_block_size: int | None = None,
) -> None:
    """Validate the collected registry before the planner adjusts specs."""
    expected = layer_specs(
        config, tp, kv_dtype, block_size=block_size, prefix=prefix,
        conv_block_size=conv_block_size,
    )
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"Inkling cache registry mismatch: {missing=}, {extra=}")
    # Allocation policy does not change the physical conv geometry.
    geometry = {
        name: replace(spec, sconv_tail=None)
        if isinstance(spec, SlidingWindowSpec) else spec
        for name, spec in actual.items()
    }
    wrong = [name for name, spec in expected.items() if geometry[name] != spec]
    if wrong:
        raise ValueError(f"Inkling cache geometry mismatch: {wrong}")


def loop_cache_alignment(cache_config: KVCacheConfig) -> int | None:
    """Recognize the target-only loop layout without affecting other lanes."""
    entries = []
    for group in cache_config.kv_cache_groups:
        # Non-Inkling mount callers may supply only a group's KV spec.
        # No names means no positive loop-layout identification.
        if not getattr(group, "layer_names", ()):
            return None
        if (
            group.is_eagle_group
            or group.host_resident
            or group.slots_per_block != 1
        ):
            return None
        for name in group.layer_names:
            match = _CACHE_NAME.fullmatch(name)
            if match is None:
                return None
            spec = group.kv_cache_spec
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            entries.append((match, spec))
    if not entries or not any(match["pass"] for match, _ in entries):
        return None
    keys = {"attn": set(), "conv_state": set()}
    alignment = 1
    for match, spec in entries:
        kind = match["kind"]
        key = (match["layer"], int(match["pass"] or 0))
        if key in keys[kind]:
            raise ValueError("Duplicate Inkling pass cache")
        keys[kind].add(key)
        if (
            type(spec) not in (FullAttentionSpec, SlidingWindowSpec)
            or not spec.prefix_cacheable
        ):
            raise ValueError("Inkling pass caches must be ordinary paged caches")
        if kind == "conv_state" and (
            type(spec) is not SlidingWindowSpec
            or spec.dtype != torch.bfloat16
            or spec.head_size_v != 0
        ):
            raise ValueError("Inkling conv cache must retain its BF16 packed layout")
        alignment = lcm(alignment, spec.block_size)
    if keys["attn"] != keys["conv_state"]:
        raise ValueError("Every Inkling attention pass needs its own conv cache")
    by_layer = {}
    for layer, pass_id in keys["attn"]:
        by_layer.setdefault(layer, set()).add(pass_id)
    if any(ids != set(range(max(ids) + 1)) for ids in by_layer.values()):
        raise ValueError("Inkling pass numbering must start at zero without gaps")
    return alignment
