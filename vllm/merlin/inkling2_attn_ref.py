# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Torch references for Inkling2 attention on sm_86. CPU-safe.

Two independent references of one computation:

- `dense_rel_attention_ref` is the model's formula on per-request K/V and the
  unsheared relative logits `rel[t, h, d]` (`d` = query position - key
  position): `score = q.k * scale + rel[t, h, d]` for `0 <= d < extent`
  (0 beyond), causal, keys `d < window` if `window`. Upstream's
  `tests/models/inkling2/test_attention.py` `_ref_attention` (vLLM
  contributors, Apache-2.0) is the same formula.
- `rel_attention_ref` mirrors `ops/attention_sm90.py` `_rel_attention_kernel`
  as launched by `rel_attention`: paged caches with a block table, the sheared
  relative logits of `attention_prologue`, split-KV partials (split `s` of
  `S` takes key blocks `n_lo + s, n_lo + s + S, ...`), the DSpark draft mode,
  the three output modes and FP8 KV as E4M3 bytes.

`shear_rel_logits` builds the sheared layout from the unsheared logits; it
generalises upstream's test helper of the same name to any extent (upstream
hard-codes extent 1024 as `n_max - 10`).
"""

import math

import torch

from vllm.merlin.inkling2_fp8kv_sw import decode_e4m3_ref, encode_e4m3_ref

SHEAR_TILE = 128
LN2 = math.log(2.0)


def kernel_tiles(max_query_len: int, group: int) -> tuple[int, int]:
    """`(BLOCK_M, BLOCK_N)` of `rel_attention`'s launch (upstream `_block_m`
    and its BLOCK_N rule)."""
    rows = max_query_len * group
    block_m = 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128
    block_n = 64 if block_m >= 128 else 128 if block_m <= 32 else 64
    return block_m, block_n


def shear_rel_logits(
    rel_logits: torch.Tensor,
    seqs: list[tuple[int, int]],
    is_local: bool,
    tile: int = SHEAR_TILE,
) -> torch.Tensor:
    """The sheared `(T + 128, H, extent + 256)` layout of `attention_prologue`.

    Token `i` of a request with `past` cached keys sits in a `tile`-token
    query tile ending at `tile_end`; with `n_max = cdiv(past + tile_end, 128)`
    column `c` holds key `c + n_max * 128 - (extent + 256)`. Columns right of
    the diagonal are -inf; columns past the extent are -inf (window layers) or
    0 (full layers). Rows past the tokens are NaN (never read).
    """
    tokens, heads, extent = rel_logits.shape
    assert extent > 0
    e_pad = extent + 256
    out = rel_logits.new_full((tokens + 128, heads, e_pad), float("nan"))
    cols = torch.arange(e_pad, device=rel_logits.device)
    start = 0
    for q_len, kv_len in seqs:
        idx = torch.arange(q_len, device=rel_logits.device)
        pos = kv_len - q_len + idx
        tile_end = ((idx // tile + 1) * tile).clamp(max=q_len)
        n_max = (kv_len - q_len + tile_end + 127) // 128
        dist = pos[:, None] - (cols[None] + n_max[:, None] * 128 - e_pad)
        valid = (dist >= 0) & (dist < extent)
        rel = rel_logits[start : start + q_len]
        vals = rel.gather(2, dist.clamp(0, extent - 1)[:, None].expand(-1, heads, -1))
        pad = torch.where(
            (dist < 0) | is_local,
            torch.tensor(float("-inf"), device=rel_logits.device),
            torch.tensor(0.0, device=rel_logits.device),
        ).to(rel_logits.dtype)
        out[start : start + q_len] = torch.where(valid[:, None], vals, pad[:, None])
        start += q_len
    return out


def kv_values(cache: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cache values as the kernel sees them: E4M3 bytes (`uint8` or
    `float8_e4m3fn`) decoded exactly, 16-bit caches cast; then `dtype`."""
    if cache.dtype in (torch.uint8, torch.float8_e4m3fn):
        return decode_e4m3_ref(cache.view(torch.uint8)).to(dtype)
    return cache.to(dtype)


def dense_rel_attention_ref(
    q: torch.Tensor,
    keys: list[torch.Tensor],
    values: list[torch.Tensor],
    rel_logits: torch.Tensor | None,
    seqs: list[tuple[int, int]],
    softmax_scale: float,
    window: int,
    draft: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 `(T, H, D)` output and natural-log `(T, H)` LSE.

    `keys[i]` / `values[i]` are request `i`'s `(kv_len, H_kv, D)` K/V;
    `rel_logits` the unsheared `(T, H, extent)` logits (None: no bias).
    `draft` puts every query of a request at its last key.
    """
    dev = q.device
    num_tokens, num_heads, head_dim = q.shape
    out = torch.zeros(num_tokens, num_heads, head_dim, device=dev)
    lse = torch.full((num_tokens, num_heads), float("-inf"), device=dev)
    start = 0
    for (q_len, kv_len), k, v in zip(seqs, keys, values):
        group = num_heads // k.shape[1]
        k = k.float().repeat_interleave(group, dim=1)
        v = v.float().repeat_interleave(group, dim=1)
        tok = torch.arange(q_len, device=dev)
        pos = torch.full_like(tok, kv_len - 1) if draft else kv_len - q_len + tok
        dist = pos[:, None] - torch.arange(kv_len, device=dev)[None]
        visible = dist >= 0
        if window > 0:
            visible &= dist < window
        qr = q[start : start + q_len].float()
        scores = torch.einsum("qhd,khd->hqk", qr, k) * softmax_scale
        if rel_logits is not None and not draft:
            extent = rel_logits.shape[2]
            rel = rel_logits[start : start + q_len].float().transpose(0, 1)
            idx = dist.clamp(0, extent - 1).expand(num_heads, -1, -1)
            in_extent = (dist >= 0) & (dist < extent)
            scores = scores + rel.gather(2, idx).masked_fill(~in_extent, 0.0)
        scores = scores.masked_fill(~visible, float("-inf"))
        o, row_lse = _softmax_rows(scores, v)
        out[start : start + q_len] = o
        lse[start : start + q_len] = row_lse
        start += q_len
    return out, lse


def rel_attention_ref(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_sheared: torch.Tensor | None,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
    num_splits: int = 1,
    chunk: int = 256,
    v_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_rel_attention_kernel`'s maths over paged caches, in fp32 on the CPU.

    `softmax_scale` is what the kernel receives: with calibrated FP8 KV scales
    it already holds the K scale (`fold_k_scale`), and `v_scale` multiplies every
    output after the softmax normalisation, as the kernel does (the LSE does
    not involve V).

    `key_cache` / `value_cache` are `(blocks, page, H_kv, D)` (16-bit, or
    E4M3 bytes); `rel_sheared` the `(T + 128, H, extent + 256)` sheared
    logits, None for the DSpark draft. Returns `(out, lse, out_part,
    lse2_part)`: the merged fp32 `(T, H, D)` output and natural-log `(T, H)`
    LSE (what `MODE_OUT_LSE` writes), and the `MODE_PARTIAL` split partials,
    fp32 `(S, T, H, D)` and log2 `(S, T, H)` (-inf and 0 for an empty split).
    Rows of tokens past `cu_seqlens_q[-1]` stay 0 / -inf. Runs on `q`'s
    device, `chunk` query tokens at a time.
    """
    dev = q.device
    num_tokens, num_heads, head_dim = q.shape
    page, num_kv_heads = key_cache.shape[1:3]
    group = num_heads // num_kv_heads
    block_m, block_n = kernel_tiles(max_query_len, group)
    tokens_per_tile = block_m // group
    k_all = kv_values(key_cache, q.dtype).float().flatten(0, 1)
    v_all = kv_values(value_cache, q.dtype).float().flatten(0, 1)
    table = block_table.long()
    seqlens = cache_seqlens.cpu().tolist()
    cu = cu_seqlens_q.cpu().tolist()
    rel = None if rel_sheared is None else rel_sheared.float()
    draft = rel is None
    e_pad = 0 if rel is None else rel.shape[2]
    extent = e_pad - 256
    zero = torch.zeros((), device=dev)

    shape = (num_splits, num_tokens, num_heads)
    out_part = torch.zeros(*shape, head_dim, device=dev)
    lse2_part = torch.full(shape, float("-inf"), device=dev)
    out = torch.zeros(num_tokens, num_heads, head_dim, device=dev)
    lse = torch.full((num_tokens, num_heads), float("-inf"), device=dev)
    for req, kv_len in enumerate(seqlens):
        q_start, q_len = cu[req], cu[req + 1] - cu[req]
        if q_len == 0:
            continue
        past = kv_len - q_len
        keys = torch.arange(kv_len, device=dev)
        slots = table[req, keys // page] * page + keys % page
        k = k_all[slots].repeat_interleave(group, dim=1)
        v = v_all[slots].repeat_interleave(group, dim=1)
        for c0 in range(0, q_len, chunk):
            tok = torch.arange(c0, min(c0 + chunk, q_len), device=dev)
            rows_t = q_start + tok
            first_tok = tok // tokens_per_tile * tokens_per_tile
            if draft:
                pos = torch.full_like(tok, kv_len - 1)
                pos_lo = pos
            else:
                pos = past + tok
                pos_lo = past + first_tok
            n_lo = torch.zeros_like(tok)
            if window > 0:
                n_lo = (pos_lo - (window - 1)).clamp(min=0) // block_n
            dist = pos[:, None] - keys[None]
            visible = dist >= 0
            if window > 0:
                visible &= dist < window
            scores = torch.einsum("qhd,khd->hqk", q[rows_t].float(), k)
            scores = scores * softmax_scale
            if not draft:
                assert rel is not None
                tile_end = ((tok // SHEAR_TILE + 1) * SHEAR_TILE).clamp(max=q_len)
                rel_base = (past + tile_end + 127) // 128 * 128 - e_pad
                col = keys[None] - rel_base[:, None]
                in_extent = visible & (dist < extent)
                assert bool(((col >= 0) & (col < e_pad))[in_extent].all())
                rel_rows = rel[rows_t].transpose(0, 1)
                idx = col.clamp(0, e_pad - 1).expand(num_heads, -1, -1)
                scores = scores + torch.where(in_extent, rel_rows.gather(2, idx), zero)
            scores = scores.masked_fill(~visible, float("-inf"))
            split_of = (keys[None] // block_n - n_lo[:, None]) % num_splits
            if num_splits > 1:
                for split in range(num_splits):
                    masked = scores.masked_fill(~(split_of == split), float("-inf"))
                    o_s, l_s = _softmax_rows(masked, v)
                    out_part[split, rows_t] = o_s * v_scale
                    lse2_part[split, rows_t] = l_s / LN2
            o_all, l_all = _softmax_rows(scores, v)
            o_all = o_all * v_scale
            if num_splits == 1:
                out_part[0, rows_t] = o_all
                lse2_part[0, rows_t] = l_all / LN2
            out[rows_t] = o_all
            lse[rows_t] = l_all
    return out, lse, out_part, lse2_part


def _softmax_rows(
    scores: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """`(q, H, D)` output and natural-log `(q, H)` LSE of `(H, q, k)` scores;
    rows without a finite score give 0 and -inf."""
    row_lse = scores.logsumexp(-1)
    has = torch.isfinite(row_lse)
    safe = torch.where(has, row_lse, torch.zeros((), device=scores.device))
    probs = torch.where(has[..., None], (scores - safe[..., None]).exp(), 0.0)
    return torch.einsum("hqk,khd->qhd", probs, v), row_lse.T


def combine_partials_ref(
    out_part: torch.Tensor, lse2_part: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge `(S, T, H, D)` partials with log2 LSEs into `(T, H, D)` and a
    natural-log `(T, H)` LSE (what `_rel_decode_combine_kernel` computes
    before the gate)."""
    lse_max = lse2_part.max(0).values
    lse_max = torch.where(torch.isinf(lse_max), torch.zeros(()), lse_max)
    w = torch.exp2(lse2_part - lse_max)
    w_sum = w.sum(0)
    o = (out_part * (w / torch.where(w_sum == 0, torch.ones(()), w_sum))[..., None])
    return o.sum(0), (torch.log2(w_sum) + lse_max) * LN2


def gate_sink_ref(
    out: torch.Tensor, lse: torch.Tensor, gate: torch.Tensor, sinks: torch.Tensor
) -> torch.Tensor:
    """fp32 `(T, H * D)` `out * sigmoid(gate) * sigmoid(lse - sink)` per head
    (`MODE_GATED` and `gate_sink`)."""
    num_tokens, num_heads, head_dim = out.shape
    scale = torch.sigmoid(lse - sinks.float()).repeat_interleave(head_dim, dim=1)
    return out.reshape(num_tokens, -1) * torch.sigmoid(gate.float()) * scale


def kv_store_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    clip_threshold: float,
    norm_eps: float,
    clip_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 K/V as `_kv_conv_tile` stores them after the short conv: per
    `(token, head)` row of `D`, K scaled to an L2 norm of at most
    `clip_threshold`, V RMS-normed without gamma. The fp8 store encodes these
    fp32 values (`encode_e4m3_ref` / `f32_to_e4m3_sw`)."""
    k = k.float()
    v = v.float()
    sum_sq = (k * k).sum(-1, keepdim=True)
    norm = sum_sq.sqrt()
    k = k * torch.clamp(clip_threshold / (norm + clip_eps), max=1.0)
    v = v * torch.rsqrt((v * v).sum(-1, keepdim=True) / v.shape[-1] + norm_eps)
    return k, v


def store_kv_bytes_ref(values: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """E4M3 bytes of fp32 values, as the sm_86 prologue writes them: with a
    calibrated scale the kernel multiplies by the fp32 `1 / scale` first."""
    if scale != 1.0:
        values = values.float() * torch.tensor(1.0 / scale, dtype=torch.float32)
    return encode_e4m3_ref(values)


def fold_k_scale(softmax_scale: float, k_scale: float) -> float:
    """The softmax scale the kernels get for a cache stored at `k_scale`: the
    scores are `(q . k_decoded) * softmax_scale * k_scale` and the relative
    bias is added after the product, so the fold is exact."""
    return softmax_scale * k_scale


def dequant_kv_ref(codes: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """fp32 values a scaled cache holds: the decoded E4M3 byte times its scale."""
    return decode_e4m3_ref(codes.view(torch.uint8)) * scale


def e4m3_encode_cases(seed: int = 7, n_random: int = 200_000) -> torch.Tensor:
    """fp32 encoder test values: every E4M3 value, every midpoint (ties) and
    its fp32 neighbours, both signs; log-uniform randoms over 2^-30..2^10;
    zeros, subnormal edges, 448..480, overflow and infinities."""
    gen = torch.Generator().manual_seed(seed)
    codes = torch.arange(256, dtype=torch.int32)
    codes = codes[(codes & 0x7F) != 0x7F].to(torch.uint8)
    pos = torch.unique(decode_e4m3_ref(codes).abs())
    mids = (pos[1:] + pos[:-1]) / 2  # exact in fp32
    near = torch.cat(
        [
            torch.nextafter(mids, torch.zeros_like(mids)),
            torch.nextafter(mids, torch.full_like(mids, 1e9)),
        ]
    )
    expo = torch.empty(n_random).uniform_(-30.0, 10.0, generator=gen)
    sign = torch.randint(0, 2, (n_random,), generator=gen) * 2 - 1
    special = torch.tensor(
        [0.0, -0.0, 448.0, 449.0, 464.0, 465.0, 480.0, 1e30, -1e30]
        + [2.0**-6, 2.0**-9, 1.5 * 2.0**-9, 2.5 * 2.0**-9, 2.0**-10, 1e-45, -1e-45]
        + [math.inf, -math.inf]
    )
    cases = [pos, -pos, mids, -mids, near, -near, sign * torch.exp2(expo), special]
    return torch.cat(cases).float()


def log_scaling_tau_ref(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1))`
    (`ops/attention.py` `compute_log_scaling_tau`)."""
    ratio = torch.clamp((positions.float() + 1) * (1.0 / n_floor), min=1.0)
    return 1.0 + alpha * torch.log(ratio)
