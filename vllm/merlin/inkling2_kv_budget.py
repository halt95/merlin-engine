# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Per-GPU Inkling cache sizing; never a substitute for the measured pin.

on vLLM 0.35 (vllm#61452: no SlidingWindowSpec) a
layer's window and sconv tail live on its manager policy, so pages come from
the manager's ``max_admission_blocks`` (same formula as the 0.33
``SlidingWindowSpec.max_admission_blocks_per_request``), not from the spec.
"""

from dataclasses import dataclass

from vllm.merlin.inkling2_kv_groups import layer_specs
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupRole,
    ManagerConfig,
)


def _positive(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _managers():
    # Lazy: single_type_kv_cache_manager imports kv_cache_interface.
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        InklingSconvTailManager,
        SlidingWindowManager,
    )

    return FullAttentionManager, SlidingWindowManager, InklingSconvTailManager


def _is_window(manager_config: ManagerConfig) -> bool:
    _, swa, sconv = _managers()
    return manager_config.manager_cls in (swa, sconv)


def _pages(manager_config: ManagerConfig, block_size, max_len, max_in_flight_tokens):
    full, swa, sconv = _managers()
    cls = manager_config.manager_cls
    if cls in (swa, sconv):
        return cls.max_admission_blocks(
            manager_config, block_size, max_in_flight_tokens, max_len
        )
    if cls is full:
        return cdiv(max_len, block_size)
    raise ValueError(f"Unsupported Inkling cache manager: {cls.__name__}")


@dataclass(frozen=True)
class Budget:
    full_bytes: int
    sliding_bytes: int
    conv_bytes: int
    streams: int
    max_len: int
    max_in_flight_tokens: int

    @property
    def total_bytes(self) -> int:
        return self.full_bytes + self.sliding_bytes + self.conv_bytes


def breakdown(
    config,
    tp: int,
    kv_dtype: str,
    max_len: int,
    streams: int,
    *,
    max_in_flight_tokens: int = 2048,
    block_size: int = 64,
) -> Budget:
    """Layer-page admission bound, before allocator grouping and padding.

    Each stream independently receives the specified inflight allowance.
    The default is a declared 2048-token assumption, not engine discovery.
    Conv storage stays BF16 for both candidate and reference budgets.
    """
    for name, value in (
        ("max_len", max_len),
        ("streams", streams),
        ("max_in_flight_tokens", max_in_flight_tokens),
    ):
        _positive(value, name)
    totals = {"full": 0, "sliding": 0, "conv": 0}
    for name, layer in layer_specs(
        config, tp, kv_dtype, block_size=block_size
    ).items():
        kind = (
            "conv"
            if ".conv_state" in name
            else "sliding"
            if _is_window(layer.manager_config)
            else "full"
        )
        totals[kind] += (
            streams
            * _pages(
                layer.manager_config,
                layer.spec.block_size,
                max_len,
                max_in_flight_tokens,
            )
            * layer.spec.page_size_bytes
        )
    return Budget(
        totals["full"],
        totals["sliding"],
        totals["conv"],
        streams,
        max_len,
        max_in_flight_tokens,
    )


def budget(
    config,
    tp: int,
    kv_dtype: str,
    max_len: int,
    streams: int,
    *,
    max_in_flight_tokens: int = 2048,
    block_size: int = 64,
) -> int:
    """Return per-GPU layer-page bytes; use engine_pool_budget for placement."""
    return breakdown(
        config,
        tp,
        kv_dtype,
        max_len,
        streams,
        max_in_flight_tokens=max_in_flight_tokens,
        block_size=block_size,
    ).total_bytes


@dataclass(frozen=True)
class EngineBudget:
    blocks_per_request: int
    bytes_per_pool_block: int
    required_blocks: int
    required_bytes: int
    configured_blocks: int
    configured_bytes: int
    capacity_streams: int

    @property
    def fits(self) -> bool:
        return self.required_blocks <= self.configured_blocks


def engine_pool_budget(
    cache_config: KVCacheConfig,
    max_len: int,
    streams: int,
    *,
    max_in_flight_tokens: int,
) -> EngineBudget:
    """Size the resolved default, single-device-backing pool.

    Use the actual worker config, not a synthesized layer-spec dictionary.
    KVCacheTensor.size describes the shared backing; summing tensor sizes
    would count aliases repeatedly. A null pool block is reserved.

    Caller must use the default single-backing builder, no DCP, and the
    actual model max length and VllmConfig.max_in_flight_tokens. Custom
    multiple-backing builders are outside this API's contract.
    """
    for name, value in (
        ("max_len", max_len),
        ("streams", streams),
        ("max_in_flight_tokens", max_in_flight_tokens),
        ("num_blocks", cache_config.num_blocks),
    ):
        _positive(value, name)
    if not cache_config.kv_cache_groups or not cache_config.kv_cache_tensors:
        raise ValueError("A materialized worker cache config is required")
    blocks_per_request = 0
    for group in cache_config.kv_cache_groups:
        # 0.35 groups carry no draft flag (vllm#66234 removed is_eagle_group);
        # non-default roles (e.g. the HiSparse indexer) still need their own sizing.
        if (
            group.host_resident
            or group.slots_per_block != 1
            or group.role != KVCacheGroupRole.DEFAULT
        ):
            raise ValueError("Host, slot-packed, and non-default groups need separate sizing")
        blocks_per_request += _pages(
            group.manager_config, group.block_size, max_len, max_in_flight_tokens
        )
    tensors = cache_config.kv_cache_tensors
    if any(t.host_resident or t.slots_per_block != 1 for t in tensors):
        raise ValueError("Expected ordinary device pool tensors")
    sizes = {tensor.size for tensor in tensors}
    if len(sizes) != 1:
        raise ValueError("Expected the default single shared device backing")
    configured_bytes = sizes.pop()
    if (
        configured_bytes <= 0
        or configured_bytes % cache_config.num_blocks
    ):
        raise ValueError("Backing size must be an integral number of pool rows")
    row_bytes = configured_bytes // cache_config.num_blocks
    required_blocks = 1 + streams * blocks_per_request
    return EngineBudget(
        blocks_per_request=blocks_per_request,
        bytes_per_pool_block=row_bytes,
        required_blocks=required_blocks,
        required_bytes=required_blocks * row_bytes,
        configured_blocks=cache_config.num_blocks,
        configured_bytes=configured_bytes,
        capacity_streams=(cache_config.num_blocks - 1) // blocks_per_request,
    )
