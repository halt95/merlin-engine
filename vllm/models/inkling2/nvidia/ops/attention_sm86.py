# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Inkling2 relative-bias paged attention on sm_8x (Ampere / Ada).

The entry points and signatures of `ops/attention_sm90.py`, on the same
Triton `_rel_attention_kernel`: prefill and chunked prefill
(`MODE_OUT_LSE`), decode and DSpark verify (`MODE_GATED` /
`MODE_PARTIAL`, through `ops/attention.py`), and the DSpark draft block
(`rel_logits` None). The kernel has no capability gate of its own:

- On sm_80/86 (`not has_hw_fp8_kv_decode()`), FP8 KV is read through a `uint8`
  view of the cache. `_load_fp8_kv` then takes `load_fp8_kv_sw`
  (`vllm/merlin/inkling2_fp8kv_sw.py`), bit-identical to `cvt.rn.f16x2.e4m3x2`
  for every byte.
- On sm_89 (`has_hw_fp8_kv_decode()`), the `uint8` KV cache view is
  reinterpreted as `float8_e4m3fn` on load so `_load_fp8_kv` takes hardware
  `cvt.rn.f16x2.e4m3x2` (exact across all 256 byte codes) without changing the
  underlying `uint8` storage view.
- The prologue's K/V store (`ops/sconv.py` `_kv_conv_tile` via
  `inkling2_kv_store.store_unit_kv`) always encodes with `f32_to_e4m3_sw` on
  sm_8x (including sm_89, where Triton 3.8 double-rounds fp32->fp8e4nv).

Tiles are upstream's (`_block_m` 16/32/64/128 rows, BLOCK_N 128 up to 32
rows and 64 above, 8 warps at 128 rows, 2 stages). The 128x64 tile with D 128
in BF16 is the largest; `tests/merlin_cpu/test_inkling2_attn_sm86_gpu.py`
records its registers, spills and shared memory against the 3090's per-block
opt-in limit, and is the NCU target.

Selected by `nvidia/attention.py` and `ops/attention.py` through
`vllm.merlin.inkling2_sm86.is_sm86_path()`.
"""

import torch

from vllm.merlin.inkling2_fp8kv_sw import hw_fp8_view, sw_fp8_view
from vllm.merlin.inkling2_sm86 import has_hw_fp8_kv_decode

from .attention_sm90 import MODE_GATED, MODE_OUT_LSE, MODE_PARTIAL
from .attention_sm90 import rel_attention as _rel_attention_sm90

__all__ = ["MODE_GATED", "MODE_OUT_LSE", "MODE_PARTIAL", "rel_attention"]


def _kv_load_view(cache: torch.Tensor) -> torch.Tensor:
    """Reinterpret 8-bit FP8 KV caches for the active sm8x decode path.

    sm_89 uses `float8_e4m3fn` so `_load_fp8_kv` runs `cvt.rn.f16x2.e4m3x2`;
    sm_80/86 keeps `uint8` so `_load_fp8_kv` runs `load_fp8_kv_sw`.
    16-bit caches pass through untouched.
    """
    return hw_fp8_view(cache) if has_hw_fp8_kv_decode() else sw_fp8_view(cache)


def rel_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor | None,
    rel_logits: torch.Tensor | None,
    gate: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
    mode: int,
    v_scale: float = 1.0,
) -> None:
    """`attention_sm90.rel_attention` with sm8x FP8 KV load view routing.

    On sm_80/86, 8-bit FP8 KV caches are viewed as `uint8` for software decode;
    on sm_89, they are viewed as `float8_e4m3fn` for hardware
    `cvt.rn.f16x2.e4m3x2` decode. 16-bit caches pass through.
    """
    _rel_attention_sm90(
        q,
        _kv_load_view(key_cache),
        _kv_load_view(value_cache),
        out,
        lse,
        rel_logits,
        gate,
        sinks,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max_query_len,
        softmax_scale=softmax_scale,
        window=window,
        num_splits=num_splits,
        mode=mode,
        v_scale=v_scale,
    )
