#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""fitq_score.py -- exact full-vocabulary FP64 KLD / TV / top-1 / bitsets / perplexity scorer.

Drop-in replacement for the earlier kit-local fitq_score.py:
  - Preserves all existing score-*.json keys and FP64 KL math (kldump_lib.py when present).
  - Adds per-position Total Variation (arXiv:2610.00694): tv = 0.5 * sum_v |p_v - q_v| in FP64,
    reported in all/by_cat/by_think/by_answer_offset/ci95 and per_row_tv_sum.
  - Adds compact packed bitsets per row (128 B raw per 1024-token row, base64-encoded):
    per_row_top1_bitset, per_row_top1tie_bitset, plus per_row_argmax_sha256 for exact McNemar flips
    and determinism checks without re-reading multi-GB shard dumps.
  - Adds --sentinel mode (two rows, exact, chunked): streams CHUNK-sized logit slices so peak RAM
    stays bounded at 131k, checks kldump-manifest.json parity (same B pack checkpoint, matching
    sentinel_2 corpus_sha256, same engine_tree_sha), and verifies bit-identical logits, zero argmax
    flips, zero KL, and zero TV.
  - Guards KL non-negativity in FP64 (clamps [-1e-12, 0) rounding noise to 0; refuses < -1e-12).

Exit codes: 0 scored/PASS, 1 sentinel FAIL (non-exact), 2 refused (nothing written).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import sys
import time

# --pypath DIR (before numpy is imported): a directory holding numpy, for hosts without it installed (python -I ignores PYTHONPATH)
for _i, _a in enumerate(sys.argv):
    if _a == "--pypath" and _i + 1 < len(sys.argv):
        sys.path.insert(0, sys.argv[_i + 1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402


class _FallbackRefused(RuntimeError):
    pass


class _FallbackKldump:
    """Pure-numpy FP64 math fallback used only when kldump_lib.py is not beside fitq_score.py (unit tests)."""

    Refused = _FallbackRefused
    MANIFEST_NAME = "kldump-manifest.json"
    __file__ = __file__

    @staticmethod
    def log_softmax(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        m = x.max(axis=1, keepdims=True)
        y = x - m
        return y - np.log(np.exp(y).sum(axis=1, keepdims=True))

    @staticmethod
    def kl_rows(lp: np.ndarray, lq: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", np.exp(lp), lp - lq)

    @staticmethod
    def load_dump(ddir: str):
        raise _FallbackRefused("kldump_lib.py is required to read logit dump directories")

    @staticmethod
    def split_warmup(reqs, warm, arm, v2=0):
        raise _FallbackRefused("kldump_lib.py is required to split dump warmups")

    @staticmethod
    def load_manifest(path: str):
        raise _FallbackRefused("kldump_lib.py is required to load dump manifests")

    @staticmethod
    def check_manifests(mR, mQ, ref_dir, quant_dir, corpus_sha):
        raise _FallbackRefused("kldump_lib.py is required to verify dump manifests")


try:
    import kldump_lib as K  # noqa: E402
except ImportError:
    K = _FallbackKldump  # type: ignore[assignment]

CHUNK = 64
KL_NEG_TOL = -1e-12
SENTINEL_ROWS = 2
Refused = K.Refused
FITQ = {
    "kld_mean": 0.0372, "kld_p95": 0.161, "kld_p99": 0.629, "top1_pct": 95.47,
    "ppl_bf16": 1.3266, "ppl_arm": 1.3552, "ppl_delta_pct": 2.16, "positions": 135985, "rows": 164,
    "floor": {"kld_mean": 0.0116, "kld_p95": 0.055, "kld_p99": 0.210, "top1_pct": 97.61, "ppl_delta_pct": 0.03, "rows": 12},
}
_G: dict = {}


def pack_bitset(arr: np.ndarray) -> str:
    """Pack a 1-D boolean array into a compact little-endian base64 string (128 B raw per 1024 bits)."""
    b = np.asarray(arr, dtype=np.bool_)
    if b.ndim != 1:
        raise ValueError(f"pack_bitset expects 1-D bool array, got shape {b.shape}")
    return base64.b64encode(np.packbits(b, bitorder="little").tobytes()).decode("ascii")


def unpack_bitset(encoded: str, n: int) -> np.ndarray:
    """Decode a base64 bitset back to a 1-D boolean array of length n."""
    raw = np.frombuffer(base64.b64decode(encoded.encode("ascii")), dtype=np.uint8)
    bits = np.unpackbits(raw, bitorder="little")
    if len(bits) < n:
        raise ValueError(f"bitset has {len(bits)} bits, need {n}")
    return bits[:n].astype(np.bool_)


def tv_rows(lr: np.ndarray, lq: np.ndarray) -> np.ndarray:
    """Exact FP64 Total Variation distance per position: 0.5 * sum_v |p_v - q_v| (arXiv:2610.00694)."""
    tv = 0.5 * np.abs(np.exp(lr) - np.exp(lq)).sum(axis=1)
    return np.clip(tv, 0.0, 1.0)


def kl_rows_guarded(lr: np.ndarray, lq: np.ndarray) -> np.ndarray:
    """Exact FP64 KL(P || Q) with non-negativity guard against -1e-16 cancellation noise."""
    kl = np.asarray(K.kl_rows(lr, lq), dtype=np.float64)
    if float(kl.min()) < KL_NEG_TOL:
        raise Refused(f"non-physical negative KL {float(kl.min()):.3e} < {KL_NEG_TOL}")
    return np.maximum(kl, 0.0)


def score_logits_chunk(a: np.ndarray, b: np.ndarray, targets: np.ndarray, vcut: int = 0) -> dict[str, np.ndarray]:
    """Score one contiguous chunk of logits (a=ref, b=arm, shape [m, V]) in FP64."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    if a64.shape != b64.shape or a64.ndim != 2:
        raise Refused(f"logit chunk shape mismatch: {a64.shape} vs {b64.shape}")
    if not (np.isfinite(a64).all() and np.isfinite(b64).all()):
        raise Refused("non-finite logit in chunk")
    lr = K.log_softmax(a64)
    lq = K.log_softmax(b64)
    kl = kl_rows_guarded(lr, lq)
    tv = tv_rows(lr, lq)
    ar = a64.argmax(axis=1)
    aq = b64.argmax(axis=1)
    top1 = ar == aq
    ix = np.arange(len(aq))
    tie = a64[ix, aq] == a64.max(axis=1)
    tg = np.asarray(targets, dtype=np.int64)
    if len(tg) != len(aq):
        raise Refused(f"target length {len(tg)} != chunk rows {len(aq)}")
    lp_r = lr[ix, tg]
    lp_q = lq[ix, tg]
    res = {
        "kl": kl,
        "tv": tv,
        "top1": top1,
        "tie": tie,
        "lp_r": lp_r,
        "lp_q": lp_q,
        "nll_r": -lp_r,
        "nll_q": -lp_q,
        "argmax_q": aq.astype(np.int32),
    }
    if vcut:
        res["klc"] = kl_rows_guarded(K.log_softmax(a64[:, :vcut]), K.log_softmax(b64[:, :vcut]))
    return res


def score_synthetic_row(a: np.ndarray, b: np.ndarray, targets: np.ndarray, vcut: int = 0) -> dict[str, np.ndarray]:
    """Score a full row of synthetic logits in CHUNK-sized slices (identical path to score_row)."""
    n = len(targets)
    out = {k: np.empty(n, np.float64) for k in ("kl", "tv", "nll_r", "nll_q", "lp_r", "lp_q")}
    out["top1"] = np.empty(n, bool)
    out["tie"] = np.empty(n, bool)
    out["argmax_q"] = np.empty(n, np.int32)
    if vcut:
        out["klc"] = np.empty(n, np.float64)
    for k0 in range(0, n, CHUNK):
        k1 = min(k0 + CHUNK, n)
        ch = score_logits_chunk(a[k0:k1], b[k0:k1], targets[k0:k1], vcut=vcut)
        s = slice(k0, k1)
        for key, val in ch.items():
            out[key][s] = val
    return out


def sentinel_compare_chunk(a_raw: np.ndarray, b_raw: np.ndarray, rid: int) -> tuple[int, int, float, int, float, float]:
    """Compare one CHUNK-sized logit slice in FP64 -> (positions, n_diff, max_diff, flips, max_kl, max_tv)."""
    a = np.asarray(a_raw, dtype=np.float64)
    b = np.asarray(b_raw, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise Refused(f"sentinel row {rid}: shape mismatch {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise Refused(f"sentinel row {rid}: non-finite logits")
    m = int(a.shape[0])
    if m == 0:
        return 0, 0, 0.0, 0, 0.0, 0.0
    diff = np.abs(a - b)
    n_diff = int(np.count_nonzero(diff))
    max_diff = float(diff.max()) if diff.size else 0.0
    flips = int(np.count_nonzero(a.argmax(axis=1) != b.argmax(axis=1)))
    if n_diff == 0:
        # Both arrays are finite and bitwise identical -> KL == 0 and TV == 0 without extra vocab-sized buffers.
        return m, 0, 0.0, 0, 0.0, 0.0
    lr, lq = K.log_softmax(a), K.log_softmax(b)
    max_kl = float(kl_rows_guarded(lr, lq).max())
    max_tv = float(tv_rows(lr, lq).max())
    return m, n_diff, max_diff, flips, max_kl, max_tv


def sentinel_compare_iter(
    row_specs,
    *,
    expect_rows: int = SENTINEL_ROWS,
    chunk: int = CHUNK,
) -> dict:
    """Streaming chunked determinism sentinel over (rid, expect_n_pos, vocab, chunk_iter) entries.

    Bounds peak RAM to O(chunk * vocab) instead of holding whole 1024 x V FP64 rows simultaneously.
    """
    specs = list(row_specs)
    if expect_rows > 0 and len(specs) != expect_rows:
        raise Refused(f"determinism sentinel expects exactly {expect_rows} rows, got {len(specs)}")
    per_row = []
    row_ids: list[int] = []
    exact_all = True
    max_diff_all = 0.0
    total_diffs = 0
    total_flips = 0
    max_kl_all = 0.0
    max_tv_all = 0.0
    total_pos = 0
    for rid, expect_pos, vocab, chunk_iter in specs:
        row_pos = 0
        row_diffs = 0
        row_max_diff = 0.0
        row_flips = 0
        row_max_kl = 0.0
        row_max_tv = 0.0
        for a_ch, b_ch in chunk_iter:
            a_arr = np.asarray(a_ch)
            b_arr = np.asarray(b_ch)
            if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape != b_arr.shape:
                raise Refused(f"sentinel row {rid}: chunk shape mismatch {a_arr.shape} vs {b_arr.shape}")
            if int(a_arr.shape[1]) != int(vocab):
                raise Refused(f"sentinel row {rid}: chunk vocab {a_arr.shape[1]} != expected {vocab}")
            m, nd, md, fl, mkl, mtv = sentinel_compare_chunk(a_arr, b_arr, rid)
            row_pos += m
            row_diffs += nd
            row_max_diff = max(row_max_diff, md)
            row_flips += fl
            row_max_kl = max(row_max_kl, mkl)
            row_max_tv = max(row_max_tv, mtv)
        if row_pos != int(expect_pos):
            raise Refused(f"sentinel row {rid}: compared {row_pos} positions, expected {expect_pos}")
        row_exact = (row_diffs == 0) and (row_flips == 0) and (row_max_kl == 0.0) and (row_max_tv == 0.0)
        exact_all = exact_all and row_exact
        max_diff_all = max(max_diff_all, row_max_diff)
        total_diffs += row_diffs
        total_flips += row_flips
        max_kl_all = max(max_kl_all, row_max_kl)
        max_tv_all = max(max_tv_all, row_max_tv)
        total_pos += row_pos
        row_ids.append(int(rid))
        per_row.append({
            "row_id": int(rid),
            "positions": row_pos,
            "vocab": int(vocab),
            "exact": row_exact,
            "nonzero_logit_diffs": row_diffs,
            "max_abs_logit_diff": row_max_diff,
            "argmax_flips": row_flips,
            "max_kl": row_max_kl,
            "max_tv": row_max_tv,
        })
    return {
        "mode": "sentinel",
        "rows": len(row_ids),
        "row_ids": row_ids,
        "positions": total_pos,
        "chunk": int(chunk),
        "exact": exact_all,
        "verdict": "PASS" if exact_all else "FAIL",
        "nonzero_logit_diffs": total_diffs,
        "max_abs_logit_diff": max_diff_all,
        "argmax_flips": total_flips,
        "max_kl": max_kl_all,
        "max_tv": max_tv_all,
        "per_row": per_row,
    }


def sentinel_compare_arrays(
    rows_a: list[np.ndarray],
    rows_b: list[np.ndarray],
    row_ids: list[int],
    *,
    expect_rows: int = SENTINEL_ROWS,
    chunk: int = CHUNK,
) -> dict:
    """Determinism sentinel (default 2 rows, exact, chunked): bit-identical logits, 0 flips, 0 KL, 0 TV."""
    if len(rows_a) != len(rows_b) or len(rows_a) != len(row_ids):
        raise Refused(f"sentinel row count mismatch: {len(rows_a)}, {len(rows_b)}, {len(row_ids)}")
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    specs = []
    for rid, a_raw, b_raw in zip(row_ids, rows_a, rows_b):
        a = np.asarray(a_raw)
        b = np.asarray(b_raw)
        if a.shape != b.shape or a.ndim != 2:
            raise Refused(f"sentinel row {rid}: shape mismatch {a.shape} vs {b.shape}")
        n_pos, vocab = int(a.shape[0]), int(a.shape[1])

        def _gen(aa=a, bb=b, n=n_pos, ch=chunk):
            for k0 in range(0, n, ch):
                k1 = min(k0 + ch, n)
                yield aa[k0:k1], bb[k0:k1]

        specs.append((int(rid), n_pos, vocab, _gen()))
    return sentinel_compare_iter(specs, expect_rows=expect_rows, chunk=chunk)


def _init(ref_dir, quant_dir, warm_r, warm_q, corpus_path, mode, vcut, v2_r=0, v2_q=0):
    _G["corpus"] = json.load(open(corpus_path, encoding="utf-8"))["rows"]
    _G["occ_r"] = occurrences(ref_dir, warm_r, "R", v2_r)
    _G["occ_q"] = occurrences(quant_dir, warm_q, "Q", v2_q) if quant_dir else None
    _G["mode"] = mode
    _G["vcut"] = vcut


def occurrences(ddir, warm, arm, v2=0):
    header, reqs = K.load_dump(ddir)
    real, _ = K.split_warmup(reqs, warm, arm, v2)
    occ: dict = {}
    for r in sorted(real, key=lambda r: r.done["seq"]):
        occ.setdefault(hashlib.sha1(json.dumps(r.ids).encode()).hexdigest(), []).append(r)
    return occ


def row_key(ids):
    return hashlib.sha1(json.dumps(ids).encode()).hexdigest()


def pair_of(i):
    row = _G["corpus"][i]
    k = row_key(row["ids"])
    r = _G["occ_r"].get(k)
    if _G["mode"] == "floor":
        if not r or len(r) < 2:
            return None
        return r[0], r[1], row
    q = _G["occ_q"].get(k)
    if not r or not q:
        raise Refused(f"row {i} ({row['pid']}): no request in {'the reference' if not r else 'the arm'} dump with its prompt ids")
    if len(q) != 1:
        raise Refused(f"row {i}: {len(q)} requests with these ids in the arm dump (want 1)")
    return r[0], q[0], row


def score_row(i):
    pr = pair_of(i)
    if pr is None:
        return None
    R, Q, row = pr
    ids = row["ids"]
    p = row["score_from"]
    L = len(ids)
    for nm, x in (("R", R), ("Q", Q)):
        if (x.first, x.last) != (p - 1, L - 2):
            raise Refused(f"row {i}: {nm} dump scored {x.first}..{x.last}, the corpus wants {p - 1}..{L - 2}")
    if R.vocab != Q.vocab:
        raise Refused(f"row {i}: vocab width differs {R.vocab} vs {Q.vocab}")
    vcut = _G["vcut"]
    n = L - p
    out = {k: np.empty(n, np.float64) for k in ("kl", "tv", "nll_r", "nll_q", "lp_r", "lp_q")}
    out["top1"] = np.empty(n, bool)
    out["tie"] = np.empty(n, bool)
    out["argmax_q"] = np.empty(n, np.int32)
    if vcut:
        out["klc"] = np.empty(n, np.float64)
    for k0 in range(p - 1, L - 1, CHUNK):
        k1 = min(k0 + CHUNK, L - 1)
        a = R.rows(k0, k1)
        b = Q.rows(k0, k1)
        tg = np.asarray(ids[k0 + 1 : k1 + 1], dtype=np.int64)
        try:
            ch = score_logits_chunk(a, b, tg, vcut=vcut)
        except Refused as exc:
            raise Refused(f"row {i} positions {k0}..{k1 - 1}: {exc}") from None
        s = slice(k0 - (p - 1), k1 - (p - 1))
        for key, val in ch.items():
            out[key][s] = val
    return i, out


def stats(kl, top1, tie, nr, nq, tv=None, rows_idx=None):
    n = len(kl)
    ppl_r, ppl_q = math.exp(nr.mean()), math.exp(nq.mean())
    d = {
        "positions": int(n),
        "kld_mean": float(kl.mean()),
        "kld_median": float(np.median(kl)),
        "kld_p90": float(np.percentile(kl, 90)),
        "kld_p95": float(np.percentile(kl, 95)),
        "kld_p99": float(np.percentile(kl, 99)),
        "kld_max": float(kl.max()),
        "top1_pct": float(100 * top1.mean()),
        "top1_tie_ok_pct": float(100 * (top1 | tie).mean()),
        "ppl_ref": ppl_r,
        "ppl_arm": ppl_q,
        "ppl_delta_pct": float(100 * (ppl_q / ppl_r - 1)),
        "nll_ref": float(nr.mean()),
        "nll_arm": float(nq.mean()),
    }
    if tv is not None:
        d.update({
            "tv_mean": float(tv.mean()),
            "tv_median": float(np.median(tv)),
            "tv_p90": float(np.percentile(tv, 90)),
            "tv_p95": float(np.percentile(tv, 95)),
            "tv_p99": float(np.percentile(tv, 99)),
            "tv_max": float(tv.max()),
        })
    return d


def bootstrap(rows, B=2000, B2=300, seed=1):
    """rows: list of dict arrays per row. Cluster bootstrap over rows."""
    rng = np.random.default_rng(seed)
    nrow = len(rows)
    n = np.array([len(r["kl"]) for r in rows], float)
    s_kl = np.array([r["kl"].sum() for r in rows])
    s_t1 = np.array([r["top1"].sum() for r in rows], float)
    s_nr = np.array([r["nll_r"].sum() for r in rows])
    s_nq = np.array([r["nll_q"].sum() for r in rows])
    has_tv = all("tv" in r for r in rows)
    s_tv = np.array([r["tv"].sum() for r in rows]) if has_tv else None
    mean = np.empty(B)
    top = np.empty(B)
    pd = np.empty(B)
    tv_m = np.empty(B) if has_tv else None
    for b in range(B):
        ix = rng.integers(0, nrow, nrow)
        N = n[ix].sum()
        mean[b] = s_kl[ix].sum() / N
        top[b] = 100 * s_t1[ix].sum() / N
        pd[b] = 100 * (math.exp(s_nq[ix].sum() / N) / math.exp(s_nr[ix].sum() / N) - 1)
        if tv_m is not None and s_tv is not None:
            tv_m[b] = s_tv[ix].sum() / N
    p95 = np.empty(B2)
    p99 = np.empty(B2)
    for b in range(B2):
        ix = rng.integers(0, nrow, nrow)
        kl = np.concatenate([rows[j]["kl"] for j in ix])
        p95[b], p99[b] = np.percentile(kl, [95, 99])
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]  # noqa: E731
    out = {
        "resamples": B,
        "resamples_percentiles": B2,
        "kld_mean": ci(mean),
        "top1_pct": ci(top),
        "ppl_delta_pct": ci(pd),
        "kld_p95": ci(p95),
        "kld_p99": ci(p99),
    }
    if tv_m is not None:
        out["tv_mean"] = ci(tv_m)
    return out


def cat(rows, meta, key):
    out = {}
    has_tv = all("tv" in r for r in rows)
    keys = ("kl", "top1", "tie", "nll_r", "nll_q") + (("tv",) if has_tv else ())
    for v in sorted({m[key] for m in meta}):
        sel = [r for r, m in zip(rows, meta) if m[key] == v]
        c = {k: np.concatenate([r[k] for r in sel]) for k in keys}
        out[v] = dict(stats(c["kl"], c["top1"], c["tie"], c["nll_r"], c["nll_q"], c.get("tv")), rows=len(sel))
    return out


def build_score_doc(
    rows: list[dict[str, np.ndarray]],
    idx: list[int],
    meta: list[dict],
    *,
    arm: str,
    mode: str,
    corpus_sha256: str,
    vocab_width: int,
    ref_label: str = "",
    quant_label: str | None = None,
    workers: int = 1,
    manifests=None,
    vcut: int = 0,
    wall_s: int = 0,
) -> dict:
    """Assemble the score-*.json payload from scored row arrays (shared by dump CLI and synthetic tests)."""
    c = {k: np.concatenate([r[k] for r in rows]) for k in ("kl", "tv", "top1", "tie", "nll_r", "nll_q")}
    out = {
        "title": f"FITQ-style comparison: {'BF16 batch-2 vs batch-1 (noise floor)' if mode == 'floor' else arm + ' vs BF16'}",
        "date": time.strftime("%Y-%m-%d %H:%MZ", time.gmtime()),
        "arm": arm,
        "mode": mode,
        "corpus_sha256": corpus_sha256,
        "rows": len(rows),
        "row_ids": idx,
        "vocab_width": int(vocab_width),
        "all": stats(c["kl"], c["top1"], c["tie"], c["nll_r"], c["nll_q"], c["tv"]),
        "ci95": bootstrap(rows),
        "by_cat": cat(rows, meta, "cat"),
        "by_think": cat(rows, meta, "think"),
        "fitq_card": FITQ,
        "inputs": {
            "ref": ref_label,
            "quant": quant_label,
            "chunk": CHUNK,
            "workers": workers,
            "scorer_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
            "reader_sha256": hashlib.sha256(open(K.__file__, "rb").read()).hexdigest(),
        },
        "per_row_n": [int(len(r["kl"])) for r in rows],
        "per_row_kld_sum": [float(r["kl"].sum()) for r in rows],
        "per_row_tv_sum": [float(r["tv"].sum()) for r in rows],
        "per_row_top1_n": [int(r["top1"].sum()) for r in rows],
        "per_row_top1tie_n": [int((r["top1"] | r["tie"]).sum()) for r in rows],
        "per_row_top1_bitset": [pack_bitset(r["top1"]) for r in rows],
        "per_row_top1tie_bitset": [pack_bitset(r["top1"] | r["tie"]) for r in rows],
        "per_row_argmax_sha256": [
            hashlib.sha256(np.asarray(r["argmax_q"], dtype=np.int32).tobytes()).hexdigest() for r in rows
        ],
        "per_row_nll_ref_sum": [float(r["nll_r"].sum()) for r in rows],
        "per_row_nll_arm_sum": [float(r["nll_q"].sum()) for r in rows],
        "manifests": manifests,
        "scored_answer_tokens_by_row": [int(len(r["kl"])) for r in rows],
        "wall_s": wall_s,
    }
    if vcut:
        out["all_vcut"] = {"vcut": vcut, "kld_mean": float(np.concatenate([r["klc"] for r in rows]).mean())}
    off = np.concatenate([np.arange(len(r["kl"])) for r in rows])
    out["by_answer_offset"] = {}
    for lo, hi in ((0, 128), (128, 512), (512, 10**9)):
        m = (off >= lo) & (off < hi)
        if m.any():
            out["by_answer_offset"][f"{lo}-{hi if hi < 10**9 else 'end'}"] = stats(
                c["kl"][m], c["top1"][m], c["tie"][m], c["nll_r"][m], c["nll_q"][m], c["tv"][m]
            )
    return out


def run_sentinel_dumps(a) -> int:
    t0 = time.time()
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    crows = corpus["rows"]
    csha = hashlib.sha256(open(a.corpus, "rb").read()).hexdigest()
    mans = None
    pack_path = a.pack
    ckpt_hashes = None
    engine_tree = None
    try:
        if len(crows) != a.expect_sentinel_rows:
            raise Refused(f"sentinel corpus has {len(crows)} rows, expected {a.expect_sentinel_rows}")
        if not a.no_manifest:
            mR = K.load_manifest(os.path.join(a.ref, K.MANIFEST_NAME))
            mQ = K.load_manifest(os.path.join(a.quant, K.MANIFEST_NAME))
            K.check_manifests(mR, mQ, a.ref, a.quant, csha)
            if os.path.normpath(mR["checkpoint"]) != os.path.normpath(mQ["checkpoint"]):
                raise Refused(
                    f"sentinel dumps come from different checkpoints: {mR['checkpoint']} vs {mQ['checkpoint']}"
                )
            if pack_path and os.path.normpath(pack_path) != os.path.normpath(mQ["checkpoint"]):
                raise Refused(f"--pack {pack_path} != sentinel manifest checkpoint {mQ['checkpoint']}")
            pack_path = mQ["checkpoint"]
            ckpt_hashes = mQ["checkpoint_hashes"]
            engine_tree = mQ["engine_tree_sha"]
            mans = {"ref": mR, "quant": mQ}
        _init(a.ref, a.quant, a.warmup_ref, a.warmup_quant, a.corpus, "pack", 0, a.v2warmup_ref, a.v2warmup_quant)
        row_specs = []
        for i in range(len(crows)):
            R, Q, row = pair_of(i)
            p, L = row["score_from"], len(row["ids"])
            for nm, x in (("R", R), ("Q", Q)):
                if (x.first, x.last) != (p - 1, L - 2):
                    raise Refused(f"sentinel row {i}: {nm} dump scored {x.first}..{x.last}, want {p - 1}..{L - 2}")
            if R.vocab != Q.vocab:
                raise Refused(f"sentinel row {i}: vocab width differs {R.vocab} vs {Q.vocab}")

            def _chunks(R_req=R, Q_req=Q, start=p - 1, stop=L - 1, ch=CHUNK):
                for k0 in range(start, stop, ch):
                    k1 = min(k0 + ch, stop)
                    yield R_req.rows(k0, k1), Q_req.rows(k0, k1)

            row_specs.append((i, L - p, R.vocab, _chunks()))
        res = sentinel_compare_iter(row_specs, expect_rows=a.expect_sentinel_rows, chunk=CHUNK)
    except Refused as e:
        print(f"FITQ SENTINEL REFUSED: {e}", file=sys.stderr)
        return 2
    res["corpus_sha256"] = csha
    res["inputs"] = {"ref": a.ref, "quant": a.quant}
    res["manifests"] = mans
    res["pack"] = pack_path
    res["checkpoint_hashes"] = ckpt_hashes
    res["engine_tree_sha"] = engine_tree
    res["wall_s"] = round(time.time() - t0)
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(
        f"FITQ SENTINEL {res['verdict']} rows {res['rows']} positions {res['positions']} "
        f"exact={res['exact']} max_abs_diff={res['max_abs_logit_diff']:.3e} "
        f"argmax_flips={res['argmax_flips']} max_kl={res['max_kl']:.3e} max_tv={res['max_tv']:.3e} -> {a.out}",
        flush=True,
    )
    return 0 if res["exact"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus")
    ap.add_argument("--ref")
    ap.add_argument("--quant")
    ap.add_argument("--out")
    ap.add_argument("--arm", default="arm")
    ap.add_argument("--pack", help="pack checkpoint path for --sentinel provenance (cross-checked with manifest)")
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--sentinel", action="store_true", help="determinism sentinel mode: two rows, exact chunked logit match")
    ap.add_argument("--expect-sentinel-rows", type=int, default=SENTINEL_ROWS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--vcut", type=int, default=0)
    ap.add_argument("--warmup-ref", type=int, default=0)
    ap.add_argument("--warmup-quant", type=int, default=0)
    ap.add_argument("--v2warmup-ref", type=int, default=0)
    ap.add_argument("--v2warmup-quant", type=int, default=0)
    ap.add_argument("--allow-tree-mismatch", action="store_true")
    ap.add_argument("--no-manifest", action="store_true", help="skip the kldump-manifest/1 checks (dry runs only)")
    ap.add_argument("--engine-lp-ref")
    ap.add_argument("--engine-lp-quant")
    ap.add_argument("--pypath")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.sentinel:
        if not (a.corpus and a.ref and a.quant and a.out):
            ap.error("--sentinel requires --corpus --ref --quant --out")
        return run_sentinel_dumps(a)
    if not (a.corpus and a.ref and a.out and (a.quant or a.floor)):
        ap.error("--corpus --ref --out and (--quant or --floor) are required")
    t0 = time.time()
    mode = "floor" if a.floor else "pack"
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    crows = corpus["rows"]
    csha = hashlib.sha256(open(a.corpus, "rb").read()).hexdigest()
    mans = None
    try:
        if not a.no_manifest:
            mR = K.load_manifest(os.path.join(a.ref, K.MANIFEST_NAME))
            if a.floor:
                mQ = dict(mR, arm=mR["arm"] + "-bs2")
            else:
                mQ = K.load_manifest(os.path.join(a.quant, K.MANIFEST_NAME))
            mQc = dict(mQ, engine_tree_sha=mR["engine_tree_sha"]) if (a.allow_tree_mismatch and not a.floor) else mQ
            K.check_manifests(mR, mQc, a.ref, a.ref if a.floor else a.quant, csha)
            mans = {
                "ref": mR,
                "quant": None if a.floor else mQ,
                "tree_mismatch_allowed": bool(a.allow_tree_mismatch and mR["engine_tree_sha"] != mQ["engine_tree_sha"]),
            }
        _init(a.ref, a.quant if not a.floor else None, a.warmup_ref, a.warmup_quant, a.corpus, mode, a.vcut, a.v2warmup_ref, a.v2warmup_quant)
        import multiprocessing as mp
        todo = list(range(len(crows)))
        if a.workers > 1:
            ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
            with ctx.Pool(
                a.workers,
                initializer=_init,
                initargs=(a.ref, a.quant if not a.floor else None, a.warmup_ref, a.warmup_quant, a.corpus, mode, a.vcut, a.v2warmup_ref, a.v2warmup_quant),
            ) as pool:
                res = []
                for k, x in enumerate(pool.imap_unordered(score_row, todo, chunksize=1)):
                    res.append(x)
                    if k % 8 == 0:
                        print(f"FITQ SCORE {a.arm} {k + 1}/{len(todo)} wall {time.time() - t0:.0f}s", flush=True)
        else:
            res = []
            for k, i in enumerate(todo):
                res.append(score_row(i))
                if k % 8 == 0:
                    print(f"FITQ SCORE {a.arm} {k + 1}/{len(todo)} wall {time.time() - t0:.0f}s", flush=True)
    except Refused as e:
        print(f"FITQ SCORE REFUSED: {e}", file=sys.stderr)
        return 2
    res = sorted([x for x in res if x is not None], key=lambda x: x[0])
    if not a.floor and len(res) != len(crows):
        print(f"FITQ SCORE REFUSED: {len(res)} rows scored of {len(crows)}", file=sys.stderr)
        return 2
    if a.floor and not res:
        print("FITQ SCORE REFUSED: no row occurs twice in the reference dump (no floor pass)", file=sys.stderr)
        return 2
    idx = [i for i, _ in res]
    rows = [o for _, o in res]
    meta = [crows[i] for i in idx]
    vocab_w = int(next(iter(_G["occ_r"].values()))[0].vocab)
    out = build_score_doc(
        rows, idx, meta,
        arm=a.arm, mode=mode, corpus_sha256=csha, vocab_width=vocab_w,
        ref_label=a.ref, quant_label=a.quant, workers=a.workers,
        manifests=mans, vcut=a.vcut, wall_s=round(time.time() - t0),
    )
    for key, f, arr in (("ref", a.engine_lp_ref, "lp_r"), ("quant", a.engine_lp_quant, "lp_q")):
        if f:
            e = {x["i"]: x["lp"] for x in json.load(open(f))["rows"] if x.get("pass_", "main") == "main"}
            d = []
            for i, r in zip(idx, rows):
                if i in e and len(e[i]) == len(r[arr]):
                    d.append(np.abs(np.asarray(e[i], float) - r[arr]))
            if d:
                d = np.concatenate(d)
                out.setdefault("engine_lp_check", {})[key] = {
                    "positions": int(len(d)),
                    "max_abs": float(d.max()),
                    "mean_abs": float(d.mean()),
                }
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    s = out["all"]
    ci = out["ci95"]
    print(
        f"FITQ SCORE DONE {a.arm} rows {len(rows)} positions {s['positions']}: "
        f"KLD mean {s['kld_mean']:.5f} {ci['kld_mean']} p95 {s['kld_p95']:.4f} p99 {s['kld_p99']:.4f} | "
        f"TV mean {s['tv_mean']:.5f} {ci['tv_mean']} | top-1 {s['top1_pct']:.2f}% | "
        f"ppl {s['ppl_ref']:.4f} -> {s['ppl_arm']:.4f} ({s['ppl_delta_pct']:+.2f}%) wall {out['wall_s']}s -> {a.out}",
        flush=True,
    )
    return 0


def selftest():
    """Closed-form check: KL, TV, ties, bitsets, and chunked 2-row determinism sentinel."""
    lr = np.log(np.array([[0.5, 0.3, 0.2]]))
    lq = np.log(np.array([[0.4, 0.4, 0.2]]))
    kl = kl_rows_guarded(lr, lq)[0]
    want_kl = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.4)
    assert abs(kl - want_kl) < 1e-12, (kl, want_kl)
    tv = tv_rows(lr, lq)[0]
    want_tv = 0.5 * (abs(0.5 - 0.4) + abs(0.3 - 0.4) + abs(0.2 - 0.2))
    assert abs(tv - want_tv) < 1e-12, (tv, want_tv)
    bits = np.array([True, False, True, True, False, False, True, False, True, False], dtype=np.bool_)
    assert np.array_equal(unpack_bitset(pack_bitset(bits), len(bits)), bits)
    x = np.array([[1.0, 3.0, 3.0]])
    assert x.argmax(1)[0] == 1 and x[0, 2] == x.max()
    s = stats(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([1, 1, 0, 1], bool),
        np.array([0, 0, 1, 0], bool),
        np.array([0.1, 0.2, 0.3, 0.4]),
        np.array([0.2, 0.3, 0.4, 0.5]),
        np.array([0.0, 0.1, 0.2, 0.3]),
    )
    assert abs(s["kld_mean"] - 1.5) < 1e-12 and abs(s["tv_mean"] - 0.15) < 1e-12
    assert s["top1_pct"] == 75.0 and s["top1_tie_ok_pct"] == 100.0 and abs(s["ppl_ref"] - math.exp(0.25)) < 1e-12
    r0 = np.array([[2.0, 1.0, 0.0], [0.5, 1.5, 0.0], [1.2, 0.3, 0.1]])
    r1 = np.array([[0.0, 3.0, 1.0], [1.0, 0.0, 2.0], [0.2, 0.4, 2.5]])
    sp = sentinel_compare_arrays([r0, r1], [r0.copy(), r1.copy()], [0, 1], chunk=2)
    assert sp["verdict"] == "PASS" and sp["exact"] is True and sp["positions"] == 6
    r1_bad = r1.copy()
    r1_bad[2, 1] += 1e-5
    sf = sentinel_compare_arrays([r0, r1], [r0.copy(), r1_bad], [0, 1], chunk=2)
    assert sf["verdict"] == "FAIL" and sf["exact"] is False and sf["nonzero_logit_diffs"] == 1
    print("FITQ SCORE SELFTEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
