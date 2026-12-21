# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling 2 fixed-loop cache geometry.

on vLLM 0.35 (vllm#61452: no SlidingWindowSpec) a
layer's window and sconv tail live on its manager policy, so the helpers here
build and read ``KVCacheLayerConfig`` (AttentionSpec + FullAttentionManager /
SlidingWindowManager / InklingSconvTailManager) instead of window specs.
"""

from collections.abc import Mapping
from math import lcm
import re

import torch

from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    get_block_table_width,
)


def _managers():
    # Lazy: single_type_kv_cache_manager imports kv_cache_interface.
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        InklingSconvTailManager,
        SlidingWindowManager,
    )

    return FullAttentionManager, SlidingWindowManager, InklingSconvTailManager


def _window_managers():
    _, swa, sconv = _managers()
    return (swa, sconv)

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
) -> KVCacheLayerConfig:
    """Upstream's layer_config for one Inkling attention layer (0.35 API)."""
    full, swa, _ = _managers()
    spec = AttentionSpec(
        block_size=vllm_config.cache_config.block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_dim,
        dtype=kv_cache_dtype_str_to_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.model_config
        ),
    )
    if sliding_window is not None:
        return swa.layer_config(spec, sliding_window=sliding_window)
    return full.layer_config(spec)


def layer_specs(
    config,
    tp: int,
    kv_dtype: str,
    *,
    block_size: int = 64,
    prefix: str = "model.layers",
    conv_block_size: int | None = None,
) -> dict[str, KVCacheLayerConfig]:
    """Expected per-layer configs before planner padding or grouping.

    Conv uses replicated hidden streams, BF16, and a zero-width V plane.
    Main FP8 specs describe byte storage; encoding and scales are separate.
    0.35: each entry is a layer config (spec + window manager policy); the
    conv entry is a plain SlidingWindowManager window (no sconv tail).
    """
    full, swa, _ = _managers()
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
        attn = AttentionSpec(**kwargs)
        specs[f"{name}.attn{suffix}"] = (
            swa.layer_config(attn, sliding_window=window)
            if is_local
            else full.layer_config(attn)
        )
        raw_width = 2 * dim + 2 * (hidden // heads)
        padded_width = 1 << (raw_width - 1).bit_length()
        conv = AttentionSpec(
            block_size=conv_block_size,
            num_kv_heads=heads,
            head_size=padded_width,
            head_size_v=0,
            dtype=torch.bfloat16,
        )
        specs[f"{name}.conv_state{suffix}"] = swa.layer_config(
            conv, sliding_window=kernel, same_step_hits=False
        )
    return specs


def _geometry(layer: KVCacheLayerConfig) -> tuple:
    """A layer's physical geometry: its spec and window, not the allocation
    policy (an sconv tail changes the manager, not the conv layout)."""
    window = getattr(layer.manager_config.params, "sliding_window", None)
    return (layer.spec, window)


def validate_layer_specs(
    config,
    tp: int,
    kv_dtype: str,
    actual: Mapping[str, KVCacheLayerConfig],
    *,
    block_size: int = 64,
    prefix: str = "model.layers",
    conv_block_size: int | None = None,
) -> None:
    """Validate the collected registry (layer configs) before the planner
    adjusts specs."""
    expected = layer_specs(
        config, tp, kv_dtype, block_size=block_size, prefix=prefix,
        conv_block_size=conv_block_size,
    )
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f"Inkling cache registry mismatch: {missing=}, {extra=}")
    # Allocation policy (an sconv tail) does not change the physical geometry.
    wrong = [
        name
        for name, layer in expected.items()
        if _geometry(actual[name]) != _geometry(layer)
    ]
    if wrong:
        raise ValueError(f"Inkling cache geometry mismatch: {wrong}")


def loop_cache_alignment(
    cache_config: KVCacheConfig, *, allow_eagle: bool = False
) -> int | None:
    """Recognize the Inkling loop layout without affecting other lanes.

    When ``allow_eagle`` is True, ordinary paged EAGLE/DSpark draft groups are
    admitted alongside the paired target attention/conv passes and their block
    sizes are folded into the returned alignment.

    0.35 (vllm#66234 removed ``is_eagle_group``): a draft group is a group none
    of whose layer names is an Inkling target cache name; a group mixing both
    is not the loop layout. Policies are read from the group's manager.
    """
    full, swa, sconv = _managers()
    paged = (full, swa, sconv)
    entries = []
    eagle_block_sizes: list[int] = []
    for group in cache_config.kv_cache_groups:
        # Non-Inkling mount callers may supply only a group's KV spec.
        # No names means no positive loop-layout identification.
        names = list(getattr(group, "layer_names", ()) or ())
        if not names:
            return None
        if getattr(group, "host_resident", False) or getattr(
            group, "slots_per_block", 1
        ) != 1:
            return None
        manager_cls = getattr(group, "manager_cls", None)
        # The DSpark draft SWA groups
        # are DFlashSlidingWindowManager (a SlidingWindowManager subclass, 0.35
        # vllm#64109): an exact-class test left the Inkling lane unrecognized (no
        # complete-tail alignment, no answer units, D=64 credits).
        cacheable = (
            isinstance(manager_cls, type)
            and issubclass(manager_cls, paged)
            and group.prefix_cacheable
        )
        matches = [_CACHE_NAME.fullmatch(name) for name in names]
        if not any(matches):
            if not allow_eagle or not cacheable:
                return None
            eagle_block_sizes.append(group.block_size)
            continue
        if not all(matches):
            return None
        for match, name in zip(matches, names):
            entries.append((match, group, group.kv_cache_specs[name]))
    if not entries or not any(match["pass"] for match, _, _ in entries):
        return None
    keys = {"attn": set(), "conv_state": set()}
    alignment = 1
    for match, group, spec in entries:
        kind = match["kind"]
        key = (match["layer"], int(match["pass"] or 0))
        if key in keys[kind]:
            raise ValueError("Duplicate Inkling pass cache")
        keys[kind].add(key)
        if (
            type(spec) is not AttentionSpec
            or group.manager_cls not in paged
            or not group.prefix_cacheable
        ):
            raise ValueError("Inkling pass caches must be ordinary paged caches")
        if kind == "conv_state" and (
            group.manager_cls not in (swa, sconv)
            or spec.dtype != torch.bfloat16
            or spec.head_size_v != 0
        ):
            raise ValueError("Inkling conv cache must retain its BF16 packed layout")
        alignment = lcm(alignment, group.block_size)
    if keys["attn"] != keys["conv_state"]:
        raise ValueError("Every Inkling attention pass needs its own conv cache")
    by_layer = {}
    for layer, pass_id in keys["attn"]:
        by_layer.setdefault(layer, set()).add(pass_id)
    if any(ids != set(range(max(ids) + 1)) for ids in by_layer.values()):
        raise ValueError("Inkling pass numbering must start at zero without gaps")
    for size in eagle_block_sizes:
        alignment = lcm(alignment, size)
    return alignment


def ring_block_table_width(group, vllm_config) -> int | None:
    """Ring block-table width of one KV cache group, or None.

    Only a group managed by ``InklingSconvTailManager`` (an sconv_tail conv
    state; 0.35 keeps the tail on the manager policy, vllm#61452) gets a ring
    row in the V2 worker's ``BlockTables``; every other group keeps its
    position-indexed row. The width is padded to the manager's block-table
    token alignment, as the full row is.
    """
    from vllm.v1.core.single_type_kv_cache_manager import sconv_tail_of

    config = getattr(group, "manager_config", None)
    if config is None or sconv_tail_of(config) is None:
        return None
    manager_cls = config.manager_cls
    width = manager_cls.ring_block_table_width(config, group.block_size, vllm_config)
    return get_block_table_width(
        width,
        group.block_size,
        token_alignment=manager_cls.block_table_token_alignment,
    )


def ring_off_reason(vllm_config, dcp_size: int) -> str | None:
    """Why no KV group may get a ring block table whatever its spec says, or
    None. The sconv_tail spec allows no KV connector except the host-RAM KV
    tier (kv_host_tier.keeps_sconv_tail); any other kv_transfer_config keeps
    the position-indexed rows."""
    from vllm.merlin import kv_host_tier

    if (
        getattr(vllm_config, "kv_transfer_config", None) is not None
        and not kv_host_tier.keeps_sconv_tail(vllm_config)
    ):
        return "kv_transfer_config set (--kv-transfer-config)"
    if dcp_size != 1:
        return f"decode context parallel size {dcp_size} > 1"
    return None


def ring_boot_message(
    off_reason: str | None,
    ring_widths: list[int | None],
    full_widths: list[int],
    use_ring: list[bool],
) -> str:
    """The one boot line the model runner logs where it chooses the rings.

    "Ring block tables ON: <n> of <m> groups, group id: ring width/full width,
    ..." or "Ring block tables OFF: <reason>". The reference-host kit greps
    "Ring block tables".
    """
    on = [i for i, flag in enumerate(use_ring) if flag]
    if on:
        listing = ", ".join(f"{i}: {ring_widths[i]}/{full_widths[i]}" for i in on)
        return (
            f"Ring block tables ON: {len(on)} of {len(use_ring)} groups, "
            f"group id: ring width/full width, {listing}"
        )
    if off_reason is not None:
        reason = off_reason
    elif not any(w is not None for w in ring_widths):
        reason = (
            "sconv_tail off (no KV cache group is an sconv_tail conv state: "
            "VLLM_INKLING2_SCONV_TAIL=0, not an sm8x Inkling 2 conv layer at "
            "TP 1/2/4, or PCP, prefix_match_unit or prefix retention is set)"
        )
    else:
        wide = ", ".join(
            f"group {i}: ring width {w} >= full width {full_widths[i]}"
            for i, w in enumerate(ring_widths)
            if w is not None
        )
        reason = f"not narrower ({wide})"
    return f"Ring block tables OFF: {reason}"
