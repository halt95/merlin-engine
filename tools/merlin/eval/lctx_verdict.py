#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""lctx_verdict.py - LCTXKLD R4 verdict (stdlib only).

Usage:
  lctx_verdict.py kld OUTDIR "A1 B1" --manifest BUNDLE_MANIFEST.json --sentinel SENTINEL.json [--expand-rows 153]
  lctx_verdict.py kld OUTDIR "A1 B1" --manifest BUNDLE_MANIFEST.json --sentinel S1.json S2.json [--expand-rows 153]
  lctx_verdict.py merge --bundle-dir DIR --screen-score S72.json --expand-score S81.json --out OUT153.json
  lctx_verdict.py merge --manifest M.json --screen-corpus C72.json --expand-corpus C81.json --confirm-corpus C153.json \\
                        --screen-score S72.json --expand-score S81.json --out OUT153.json
  lctx_verdict.py sentinel SENTINEL.json [--rows 2] [--expect-corpus-sha SHA] [--expect-pack PATH]
  lctx_verdict.py sentinel SCORE_BOOT1.json SCORE_BOOT2.json [--rows 2] [--expect-corpus-sha SHA] [--expect-pack PATH]
  lctx_verdict.py compare OLD_SCORE.json NEW_SCORE.json      (re-score check at rtol 1e-9, ints/bitsets exact)
  lctx_verdict.py needle OUTDIR "A1 B1"
  lctx_verdict.py selftest

Ship gate per gating class (32k, 131k; pre-registered):
  - Frozen corpus pinning: accepts ONLY the frozen screen_72 or confirm_153 corpus sha256 recorded
    in the bundle manifest.json (refuses any other corpus, including legacy 32-row corpora or
    unverified bundles built without calibration disjointness checks).
  - Frozen prompt pool: the bundle manifest must record source_prompts_sha256 == FROZEN_PROMPTS_SHA256
    (the 288-prompt R4 held-out set, a012d83b...). The superseded FITQ pool (ffbac25e..., which
    overlapped the calibration rows) and any other pool are refused (INCOMPLETE).
  - Required run-bound determinism sentinel: --sentinel is mandatory. Its corpus_sha256 must equal
    the bundle sentinel_2 sha256, and its pack checkpoint identity (plus checkpoint_hashes and
    engine_tree_sha when present) must match the run's B pack. A stale PASS from another pack,
    another tree, or another corpus is rejected (INCOMPLETE).
  - Strict top-1 paired row-cluster bootstrap one-sided 95% lower bound >= -0.20 pt
  - KLD ratio (B / A) paired row-cluster bootstrap one-sided 95% upper bound <= 1.05x
  - Three-way per-class call:
      PASS         : top-1 LB95 >= -0.20 pt AND KLD ratio UB95 <= 1.05x
      FAIL         : top-1 UB95 < -0.20 pt OR KLD ratio LB95 > 1.05x
                     OR (rows >= expand_rows [153] and either PASS bar is not met)
      INCONCLUSIVE : neither definitively failed, at least one CI straddles its bar,
                     and rows < expand_rows -> triggers pre-registered expansion to 153 rows/class
                     by running expand_81 and merging with screen_72 via `lctx_verdict.py merge`.
  - Statistical note: the two-look sequential design (72 rows screen, then 153 rows
    confirm on INCONCLUSIVE), each evaluated at one-sided 5%, has a ~8% overall false-PASS rate at
    the -0.20 pt / 1.05x boundary. This is the chosen design (no alpha-spending adjustment). At 153
    rows, every gating class is re-evaluated on all 153 rows and any class not meeting PASS becomes
    FAIL (including a class that had passed at 72).
  - Overall KLD verdict: PASS if all gating classes PASS and bound sentinel PASS; FAIL if any
    gating class FAIL or bound sentinel FAIL; INCONCLUSIVE if no FAIL and >= 1 gating class
    INCONCLUSIVE; INCOMPLETE on missing/bad/unbound/unfrozen inputs.

Diagnostics reported alongside (not bars):
  - Paired two-sided 95% CIs for strict top-1 delta, tie-tolerant top-1 delta, KLD delta, KLD ratio, TV delta.
  - Pooled-across-classes lines (all rows + gating-only rows).
  - Exact position-level McNemar flips from per_row_top1_bitset / per_row_top1tie_bitset when present
    (descriptive, given within-row dependence); backward compatible with legacy score-*.json lacking bitsets/TV.
  - Depth penalty per arm vs ctrl (same tails).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import sys

KLD_RATIO = 1.05
TOP1_PT = 0.20
BOOT_N = 5000
SEED = 27
GATING = ("32k", "131k")
INFO = ("ctrl",)
SCREEN_ROWS = 72
EXPAND_DELTA_ROWS = 81
EXPANSION_ROWS = 153
SENTINEL_ROWS = 2
TWO_LOOK_FALSE_PASS_NOTE = (
    "Two-look sequential gate (72 rows screen, then 153 rows confirm on INCONCLUSIVE), "
    "each at one-sided 5%, has a ~8% false-PASS rate at the -0.20 pt / 1.05x boundary (pre-registered design)."
)
REQUIRED_PER_ROW_FIELDS = (
    "per_row_n",
    "per_row_kld_sum",
    "per_row_top1_n",
    "per_row_top1tie_n",
    "per_row_nll_ref_sum",
    "per_row_nll_arm_sum",
)
OPTIONAL_PER_ROW_NUM_FIELDS = ("per_row_tv_sum", "scored_answer_tokens_by_row")
OPTIONAL_PER_ROW_STR_FIELDS = ("per_row_top1_bitset", "per_row_top1tie_bitset", "per_row_argmax_sha256")
mean = lambda xs: sum(xs) / len(xs)  # noqa: E731

# Frozen held-out prompt pool the 72/153 corpora must be built from (same pin as
# mklctx_corpus.FROZEN_PROMPTS_SHA256 and corpus_spec.json). Any other pool, above all the superseded
# FITQ pool that overlapped the calibration rows, cannot reach a PASS.
FROZEN_PROMPTS_SHA256 = "a012d83b4d781e785ea62bd903d31d1c3df2c03d100f8d22c11ee397d4585eb0"
REFUSED_PROMPT_SETS = {
    "ffbac25e88cef6563776a1eed7d4b88854be2b3de153241103703d1d977987b2": "earlier FITQ prompts.jsonl overlaps calibration rows",
}
# Relative tolerance for comparing re-scored numeric fields (the KL non-negativity clamp moves values in
# [-1e-12, 0) to 0, so a re-score differs from an old kit score in the last bits, never bytewise).
RESCORE_RTOL = 1e-9


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_path(val) -> str | None:
    if not isinstance(val, str) or not val.strip():
        return None
    return os.path.normpath(val.strip())


def _extract_pack_identity(doc: dict) -> dict:
    """Extract normalized pack/checkpoint provenance from a score-*.json or sentinel JSON."""
    mans = doc.get("manifests")
    qman = mans.get("quant") if isinstance(mans, dict) else None
    rman = mans.get("ref") if isinstance(mans, dict) else None
    checkpoint = _norm_path(qman.get("checkpoint")) if isinstance(qman, dict) else None
    checkpoint_hashes = _norm_path(qman.get("checkpoint_hashes")) if isinstance(qman, dict) else None
    engine_tree_sha = qman.get("engine_tree_sha") if isinstance(qman, dict) and isinstance(qman.get("engine_tree_sha"), str) else None
    ref_checkpoint = _norm_path(rman.get("checkpoint")) if isinstance(rman, dict) else None
    if checkpoint is None:
        checkpoint = _norm_path(doc.get("pack")) or _norm_path(doc.get("checkpoint"))
    if checkpoint_hashes is None:
        checkpoint_hashes = _norm_path(doc.get("checkpoint_hashes"))
    if engine_tree_sha is None and isinstance(doc.get("engine_tree_sha"), str) and doc["engine_tree_sha"]:
        engine_tree_sha = doc["engine_tree_sha"]
    return {
        "checkpoint": checkpoint,
        "checkpoint_hashes": checkpoint_hashes,
        "engine_tree_sha": engine_tree_sha,
        "ref_checkpoint": ref_checkpoint,
    }


def load_bundle_manifest(path: str) -> dict:
    """Load and validate an R4 corpus bundle manifest.json written by mklctx_corpus.py."""
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"unreadable bundle manifest {path}: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != "lctx-corpus-bundle/1":
        raise ValueError(f"{path}: schema {doc.get('schema') if isinstance(doc, dict) else None!r} != 'lctx-corpus-bundle/1'")
    disj = doc.get("disjoint_check")
    if not isinstance(disj, dict) or disj.get("overlaps") != 0:
        raise ValueError(f"{path}: manifest disjoint_check missing or non-zero overlaps")
    if int(disj.get("calib_rows", 0)) <= 0 and int(disj.get("calib_shas", 0)) <= 0:
        raise ValueError(f"{path}: manifest was built without calibration inputs (calib_rows=0, calib_shas=0)")
    src = doc.get("source_prompts_sha256")
    if src in REFUSED_PROMPT_SETS:
        raise ValueError(f"{path}: bundle built from a superseded prompt pool {src}: {REFUSED_PROMPT_SETS[src]}")
    if src != FROZEN_PROMPTS_SHA256:
        raise ValueError(f"{path}: manifest source_prompts_sha256 {src!r} != frozen held-out pool {FROZEN_PROMPTS_SHA256}")
    files = doc.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{path}: manifest missing 'files'")
    for key in ("screen_72", "confirm_153", "sentinel_2"):
        entry = files.get(key)
        if not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str) or not entry["sha256"]:
            raise ValueError(f"{path}: manifest missing files.{key}.sha256")
    return doc


def split_boots(boots: list[str]) -> tuple[list[str], list[str]]:
    return [b for b in boots if b.startswith("A")], [b for b in boots if b.startswith("B")]


def decode_bitset(encoded: str, n: int) -> list[int]:
    """Decode a little-endian base64 bitset (matching numpy.packbits(..., bitorder='little'))."""
    raw = base64.b64decode(encoded.encode("ascii"))
    if len(raw) * 8 < n:
        raise ValueError(f"bitset has {len(raw) * 8} bits, need {n}")
    out: list[int] = []
    for byte in raw:
        for shift in range(8):
            out.append((byte >> shift) & 1)
            if len(out) == n:
                return out
    return out


def class_stats(sc: dict, rows_idx, pos: list[int]):
    """Per-boot summary over row indices pos -> (kld, top1_pct, tie_pct, ppl_delta, tv_or_none)."""
    n = sum(sc["per_row_n"][p] for p in pos)
    kld_m = sum(sc["per_row_kld_sum"][p] for p in pos) / n
    t1_pct = 100.0 * sum(sc["per_row_top1_n"][p] for p in pos) / n
    tie_pct = 100.0 * sum(sc["per_row_top1tie_n"][p] for p in pos) / n
    ppl_d = 100.0 * (
        math.exp((sum(sc["per_row_nll_arm_sum"][p] for p in pos) - sum(sc["per_row_nll_ref_sum"][p] for p in pos)) / n)
        - 1.0
    )
    tv_m = (sum(sc["per_row_tv_sum"][p] for p in pos) / n) if "per_row_tv_sum" in sc else None
    return kld_m, t1_pct, tie_pct, ppl_d, tv_m


def boot_delta_stats(per_row_diff: list[float], per_row_n: list[int], rnd: random.Random, scale: float = 1.0) -> dict:
    """Paired row-cluster bootstrap for a weighted ratio-of-sums delta (scale * sum(diff) / sum(n))."""
    k = len(per_row_diff)
    bs = []
    for _ in range(BOOT_N):
        ix = [rnd.randrange(k) for _ in range(k)]
        bs.append(scale * sum(per_row_diff[i] for i in ix) / sum(per_row_n[i] for i in ix))
    bs.sort()
    return {
        "ci95": [bs[int(0.025 * BOOT_N)], bs[int(0.975 * BOOT_N) - 1]],
        "lb95": bs[int(0.05 * BOOT_N)],
        "ub95": bs[int(0.95 * BOOT_N) - 1],
    }


def boot_ratio_stats(per_row_a: list[float], per_row_b: list[float], rnd: random.Random) -> dict:
    """Paired row-cluster bootstrap for B / A ratio (sum(B) / sum(A))."""
    k = len(per_row_a)
    bs = []
    for _ in range(BOOT_N):
        ix = [rnd.randrange(k) for _ in range(k)]
        sa = sum(per_row_a[i] for i in ix)
        sb = sum(per_row_b[i] for i in ix)
        if sa > 0.0:
            bs.append(sb / sa)
        elif sb == 0.0:
            bs.append(1.0)
        else:
            bs.append(float("inf"))
    bs.sort()
    return {
        "ci95": [bs[int(0.025 * BOOT_N)], bs[int(0.975 * BOOT_N) - 1]],
        "lb95": bs[int(0.05 * BOOT_N)],
        "ub95": bs[int(0.95 * BOOT_N) - 1],
    }


def boot_ci(per_row_diff: list[float], per_row_n: list[int], rnd: random.Random) -> list[float]:
    """Legacy helper returning two-sided 95% CI [lo, hi]."""
    return boot_delta_stats(per_row_diff, per_row_n, rnd)["ci95"]


def mcnemar_flips(sc_a: dict, sc_b: dict, pos: list[int], key: str = "per_row_top1_bitset") -> dict | None:
    """Exact paired position-level McNemar flip table from packed bitsets (descriptive)."""
    if key not in sc_a or key not in sc_b:
        return None
    n11 = n10 = n01 = n00 = 0
    for p in pos:
        n = int(sc_a["per_row_n"][p])
        ba = decode_bitset(sc_a[key][p], n)
        bb = decode_bitset(sc_b[key][p], n)
        for a_ok, b_ok in zip(ba, bb):
            if a_ok and b_ok:
                n11 += 1
            elif a_ok and not b_ok:
                n10 += 1
            elif not a_ok and b_ok:
                n01 += 1
            else:
                n00 += 1
    total = n11 + n10 + n01 + n00
    flips = n10 + n01
    chi2 = (max(0, abs(n01 - n10) - 1) ** 2) / flips if flips > 0 else 0.0
    return {
        "positions": total,
        "both_match": n11,
        "a_only_regress": n10,
        "b_only_improve": n01,
        "both_miss": n00,
        "flips": flips,
        "net_flips": n01 - n10,
        "flip_rate_pct": (100.0 * flips / total) if total else 0.0,
        "mcnemar_chi2_cc_descriptive": chi2,
    }


def _check_pack_binding(
    sid: dict,
    expected_pack: dict,
    *,
    label: str,
    check_ref_same_pack: bool = False,
) -> list[str]:
    errs: list[str] = []
    want_ckpt = expected_pack.get("checkpoint")
    if not want_ckpt:
        errs.append(f"{label}: B-arm score has no checkpoint identity to bind sentinel against")
        return errs
    if not sid.get("checkpoint"):
        errs.append(f"{label}: sentinel has no pack/checkpoint identity (refusing unbound sentinel)")
    elif sid["checkpoint"] != want_ckpt:
        errs.append(f"{label}: sentinel pack {sid['checkpoint']!r} != B pack {want_ckpt!r} (stale/wrong pack)")
    if check_ref_same_pack and sid.get("ref_checkpoint") and sid["ref_checkpoint"] != want_ckpt:
        errs.append(f"{label}: sentinel ref pack {sid['ref_checkpoint']!r} != B pack {want_ckpt!r}")
    if expected_pack.get("checkpoint_hashes") and sid.get("checkpoint_hashes"):
        if sid["checkpoint_hashes"] != expected_pack["checkpoint_hashes"]:
            errs.append(
                f"{label}: sentinel checkpoint_hashes {sid['checkpoint_hashes']!r} "
                f"!= B pack {expected_pack['checkpoint_hashes']!r}"
            )
    if expected_pack.get("engine_tree_sha") and sid.get("engine_tree_sha"):
        if sid["engine_tree_sha"] != expected_pack["engine_tree_sha"]:
            errs.append(
                f"{label}: sentinel engine_tree_sha {sid['engine_tree_sha']!r} "
                f"!= B pack {expected_pack['engine_tree_sha']!r}"
            )
    return errs


def check_sentinel_scores(
    sc1: dict,
    sc2: dict,
    expect_rows: int = SENTINEL_ROWS,
    *,
    expected_corpus_sha: str | None = None,
    expected_pack: dict | None = None,
) -> dict:
    """Compare two score-*.json files on the determinism sentinel (default 2 rows, exact)."""
    bad: list[str] = []
    if sc1.get("rows") != expect_rows or sc2.get("rows") != expect_rows:
        bad.append(f"sentinel row counts ({sc1.get('rows')}, {sc2.get('rows')}) != expected {expect_rows}")
    if sc1.get("row_ids") != sc2.get("row_ids") or len(sc1.get("row_ids") or []) != expect_rows:
        bad.append("sentinel row_ids differ or wrong length")
    if sc1.get("corpus_sha256") != sc2.get("corpus_sha256") or not sc1.get("corpus_sha256"):
        bad.append("sentinel corpus_sha256 missing or differs between boots")
    elif expected_corpus_sha is not None and sc1.get("corpus_sha256") != expected_corpus_sha:
        bad.append(f"sentinel corpus_sha256 {sc1.get('corpus_sha256')} != bundle sentinel_2 {expected_corpus_sha}")
    if sc1.get("per_row_n") != sc2.get("per_row_n") or len(sc1.get("per_row_n") or []) != expect_rows:
        bad.append("sentinel per_row_n differs or wrong length")
    for field in REQUIRED_PER_ROW_FIELDS:
        if field not in sc1 or field not in sc2:
            bad.append(f"sentinel missing required field {field}")
        elif len(sc1[field]) != expect_rows or len(sc2[field]) != expect_rows:
            bad.append(f"sentinel field {field} length ({len(sc1[field])}, {len(sc2[field])}) != {expect_rows}")
    for opt in ("per_row_tv_sum", "per_row_top1_bitset", "per_row_top1tie_bitset", "per_row_argmax_sha256"):
        in1, in2 = (opt in sc1), (opt in sc2)
        if in1 != in2:
            bad.append(f"sentinel optional field {opt} present in only one score file")
        elif in1 and (len(sc1[opt]) != expect_rows or len(sc2[opt]) != expect_rows):
            bad.append(f"sentinel field {opt} length ({len(sc1[opt])}, {len(sc2[opt])}) != {expect_rows}")
    if expected_pack is not None:
        bad.extend(_check_pack_binding(_extract_pack_identity(sc1), expected_pack, label="sentinel boot 1"))
        bad.extend(_check_pack_binding(_extract_pack_identity(sc2), expected_pack, label="sentinel boot 2"))
    if bad:
        return {
            "kind": "lctx-sentinel",
            "verdict": "INCOMPLETE",
            "exact": False,
            "rows": sc1.get("rows"),
            "corpus_sha256": sc1.get("corpus_sha256"),
            "why": "; ".join(bad),
            "diffs": [],
        }

    diffs = []
    for field in ("per_row_kld_sum", "per_row_top1_n", "per_row_top1tie_n", "per_row_nll_ref_sum", "per_row_nll_arm_sum"):
        a, b = sc1[field], sc2[field]
        for idx, (va, vb) in enumerate(zip(a, b)):
            if va != vb:
                diffs.append({"field": field, "row_pos": idx, "a": va, "b": vb, "abs_diff": abs(va - vb)})
    for opt_num in ("per_row_tv_sum",):
        if opt_num in sc1 and opt_num in sc2:
            for idx, (va, vb) in enumerate(zip(sc1[opt_num], sc2[opt_num])):
                if va != vb:
                    diffs.append({"field": opt_num, "row_pos": idx, "a": va, "b": vb, "abs_diff": abs(va - vb)})
    for opt_str in ("per_row_top1_bitset", "per_row_top1tie_bitset", "per_row_argmax_sha256"):
        if opt_str in sc1 and opt_str in sc2:
            for idx, (va, vb) in enumerate(zip(sc1[opt_str], sc2[opt_str])):
                if va != vb:
                    diffs.append({"field": opt_str, "row_pos": idx, "mismatch": True})
    exact = len(diffs) == 0
    return {
        "kind": "lctx-sentinel",
        "verdict": "PASS" if exact else "FAIL",
        "exact": exact,
        "rows": expect_rows,
        "positions": int(sum(sc1["per_row_n"])),
        "corpus_sha256": sc1.get("corpus_sha256"),
        "pack": _extract_pack_identity(sc1).get("checkpoint"),
        "diffs": diffs,
        "why": "2-row determinism sentinel exact" if exact else f"determinism sentinel non-exact: {len(diffs)} field mismatch(es)",
    }


def check_sentinel_file(
    path: str,
    expect_rows: int = SENTINEL_ROWS,
    *,
    expected_corpus_sha: str | None = None,
    expected_pack: dict | None = None,
) -> dict:
    """Validate a fitq_score.py --sentinel JSON result and enforce corpus + B-pack binding."""
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"kind": "lctx-sentinel", "verdict": "INCOMPLETE", "exact": False, "why": f"unreadable sentinel file {path}: {exc}"}
    bad: list[str] = []
    if not isinstance(doc, dict) or doc.get("mode") != "sentinel":
        return {"kind": "lctx-sentinel", "verdict": "INCOMPLETE", "exact": False, "why": f"{path}: mode={doc.get('mode') if isinstance(doc, dict) else None!r} != 'sentinel'"}
    if doc.get("rows") != expect_rows:
        bad.append(f"sentinel rows {doc.get('rows')} != expected {expect_rows}")
    if "row_ids" in doc and len(doc["row_ids"]) != expect_rows:
        bad.append(f"sentinel row_ids len {len(doc['row_ids'])} != expected {expect_rows}")
    if "per_row" in doc and len(doc["per_row"]) != expect_rows:
        bad.append(f"sentinel per_row len {len(doc['per_row'])} != expected {expect_rows}")
    if expected_corpus_sha is not None:
        if doc.get("corpus_sha256") != expected_corpus_sha:
            bad.append(f"sentinel corpus_sha256 {doc.get('corpus_sha256')} != bundle sentinel_2 {expected_corpus_sha}")
    sid = _extract_pack_identity(doc)
    if expected_pack is not None:
        bad.extend(_check_pack_binding(sid, expected_pack, label="sentinel", check_ref_same_pack=True))
    if bad:
        return {
            "kind": "lctx-sentinel",
            "verdict": "INCOMPLETE",
            "exact": False,
            "rows": doc.get("rows"),
            "corpus_sha256": doc.get("corpus_sha256"),
            "pack": sid.get("checkpoint"),
            "why": "; ".join(bad),
        }
    exact = bool(
        doc.get("exact") is True
        and doc.get("verdict") == "PASS"
        and doc.get("nonzero_logit_diffs", 1) == 0
        and doc.get("argmax_flips", 1) == 0
        and float(doc.get("max_abs_logit_diff", 1.0)) == 0.0
        and float(doc.get("max_kl", 0.0)) == 0.0
        and float(doc.get("max_tv", 0.0)) == 0.0
    )
    return {
        "kind": "lctx-sentinel",
        "verdict": "PASS" if exact else "FAIL",
        "exact": exact,
        "rows": int(doc["rows"]),
        "positions": int(doc.get("positions", 0)),
        "corpus_sha256": doc.get("corpus_sha256"),
        "pack": sid.get("checkpoint"),
        "max_abs_logit_diff": float(doc.get("max_abs_logit_diff", 0.0)),
        "argmax_flips": int(doc.get("argmax_flips", 0)),
        "why": "2-row determinism sentinel exact" if exact else (
            f"determinism sentinel non-exact: max_abs_diff={doc.get('max_abs_logit_diff')} flips={doc.get('argmax_flips')}"
        ),
    }


def compare_scores(old: dict, new: dict, *, rtol: float = RESCORE_RTOL) -> dict:
    """Compare two score-*.json files field by field (re-score of the same run against an older score).

    Integer fields and strings (counts, row ids, bitsets, hashes) must be identical; float fields
    must agree to a relative tolerance (default 1e-9) with an absolute floor of rtol * 1e-3, because the
    FP64 KL clamp in fitq_score.py differs from the earlier kit scorer in the last bits.
    """
    diffs: list[dict] = []
    keys = sorted(k for k in set(old) | set(new) if k.startswith("per_row_") or k in ("rows", "row_ids", "corpus_sha256"))
    for k in keys:
        if k not in old or k not in new:
            # fields added by the new scorer (TV, bitsets, argmax hashes) are not a mismatch
            if (k in old) != (k in new) and k in OPTIONAL_PER_ROW_NUM_FIELDS + OPTIONAL_PER_ROW_STR_FIELDS:
                continue
            diffs.append({"field": k, "why": "present in only one score file"})
            continue
        a, b = old[k], new[k]
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append({"field": k, "why": f"length {len(a)} != {len(b)}"})
                continue
            for i, (x, y) in enumerate(zip(a, b)):
                if _num_differs(x, y, rtol):
                    diffs.append({"field": k, "index": i, "old": x, "new": y})
        elif _num_differs(a, b, rtol):
            diffs.append({"field": k, "old": a, "new": b})
    return {"equal": not diffs, "rtol": rtol, "diffs": diffs}


def _num_differs(x, y, rtol: float) -> bool:
    if isinstance(x, bool) or isinstance(y, bool) or isinstance(x, str) or isinstance(y, str):
        return x != y
    if isinstance(x, int) and isinstance(y, int):
        return x != y
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        if not (math.isfinite(x) and math.isfinite(y)):
            # NaN / inf never compare equal: every comparison with NaN is False and inf - inf is NaN,
            # which would otherwise slip through the tolerance test as "equal".
            return True
        return abs(x - y) > rtol * max(abs(x), abs(y)) + rtol * 1e-3
    return x != y


def _summary_from_per_row(doc: dict, indices: list[int]) -> dict:
    """Recompute mean KLD/TV/top-1/PPL summary over row indices (stdlib only, for merged scores)."""
    n = sum(int(doc["per_row_n"][i]) for i in indices)
    if n <= 0:
        raise ValueError("cannot summarize empty row subset")
    kld_m = sum(float(doc["per_row_kld_sum"][i]) for i in indices) / n
    t1 = 100.0 * sum(int(doc["per_row_top1_n"][i]) for i in indices) / n
    tie = 100.0 * sum(int(doc["per_row_top1tie_n"][i]) for i in indices) / n
    nll_r = sum(float(doc["per_row_nll_ref_sum"][i]) for i in indices) / n
    nll_q = sum(float(doc["per_row_nll_arm_sum"][i]) for i in indices) / n
    ppl_r, ppl_q = math.exp(nll_r), math.exp(nll_q)
    out = {
        "positions": int(n),
        "kld_mean": kld_m,
        "top1_pct": t1,
        "top1_tie_ok_pct": tie,
        "ppl_ref": ppl_r,
        "ppl_arm": ppl_q,
        "ppl_delta_pct": 100.0 * (ppl_q / ppl_r - 1.0),
        "nll_ref": nll_r,
        "nll_arm": nll_q,
    }
    if "per_row_tv_sum" in doc:
        out["tv_mean"] = sum(float(doc["per_row_tv_sum"][i]) for i in indices) / n
    return out


def merge_expansion_scores(
    screen_score: dict,
    expand_score: dict,
    screen_corpus: dict,
    expand_corpus: dict,
    confirm_corpus: dict,
    manifest: dict,
    *,
    screen_corpus_sha: str | None = None,
    expand_corpus_sha: str | None = None,
    confirm_corpus_sha: str | None = None,
) -> dict:
    """Merge a 72-row screen score with an 81-row expand delta score into a 153-row confirm score.

    Checks parent_153_sha256 on both slices, bundle manifest shas, pack/arm provenance parity,
    disjointness + exact union against confirm_153 rows, and remaps all per_row_* arrays into
    confirm_153 row order so lctx_verdict.kld produces identical results to scoring all 153 rows.
    """
    files = manifest.get("files") or {}
    for key in ("screen_72", "expand_81", "confirm_153"):
        if key not in files or not files[key].get("sha256"):
            raise ValueError(f"bundle manifest missing files.{key}.sha256")
    want_screen = files["screen_72"]["sha256"]
    want_expand = files["expand_81"]["sha256"]
    want_confirm = files["confirm_153"]["sha256"]

    if screen_corpus_sha is not None and screen_corpus_sha != want_screen:
        raise ValueError(f"screen corpus sha {screen_corpus_sha} != manifest screen_72 {want_screen}")
    if expand_corpus_sha is not None and expand_corpus_sha != want_expand:
        raise ValueError(f"expand corpus sha {expand_corpus_sha} != manifest expand_81 {want_expand}")
    if confirm_corpus_sha is not None and confirm_corpus_sha != want_confirm:
        raise ValueError(f"confirm corpus sha {confirm_corpus_sha} != manifest confirm_153 {want_confirm}")

    if screen_score.get("corpus_sha256") != want_screen:
        raise ValueError(f"screen score corpus_sha256 {screen_score.get('corpus_sha256')} != manifest screen_72 {want_screen}")
    if expand_score.get("corpus_sha256") != want_expand:
        raise ValueError(f"expand score corpus_sha256 {expand_score.get('corpus_sha256')} != manifest expand_81 {want_expand}")
    if screen_corpus.get("parent_153_sha256") != want_confirm:
        raise ValueError(f"screen corpus parent_153_sha256 {screen_corpus.get('parent_153_sha256')} != confirm_153 {want_confirm}")
    if expand_corpus.get("parent_153_sha256") != want_confirm:
        raise ValueError(f"expand corpus parent_153_sha256 {expand_corpus.get('parent_153_sha256')} != confirm_153 {want_confirm}")

    if screen_score.get("mode") != expand_score.get("mode"):
        raise ValueError(f"score mode mismatch: {screen_score.get('mode')} vs {expand_score.get('mode')}")
    if screen_score.get("vocab_width") != expand_score.get("vocab_width"):
        raise ValueError(f"vocab_width mismatch: {screen_score.get('vocab_width')} vs {expand_score.get('vocab_width')}")
    arm_s, arm_e = str(screen_score.get("arm", "")), str(expand_score.get("arm", ""))
    if arm_s and arm_e and arm_s[0] != arm_e[0]:
        raise ValueError(f"cannot merge scores from different arms: {arm_s!r} vs {arm_e!r}")

    pid_s = _extract_pack_identity(screen_score)
    pid_e = _extract_pack_identity(expand_score)
    for k in ("checkpoint", "ref_checkpoint", "checkpoint_hashes", "engine_tree_sha"):
        if pid_s.get(k) != pid_e.get(k):
            raise ValueError(f"provenance mismatch on {k}: screen {pid_s.get(k)!r} != expand {pid_e.get(k)!r}")

    def _index_slice(score: dict, corpus: dict, label: str) -> dict[str, tuple[dict, int]]:
        crows = corpus["rows"]
        rids = score.get("row_ids")
        if not isinstance(rids, list) or len(rids) != len(crows) or score.get("rows") != len(crows):
            raise ValueError(f"{label}: score rows/row_ids do not cover all {len(crows)} corpus rows")
        if set(rids) != set(range(len(crows))):
            raise ValueError(f"{label}: score row_ids are not a permutation of 0..{len(crows) - 1}")
        for field in REQUIRED_PER_ROW_FIELDS:
            if field not in score or len(score[field]) != len(crows):
                raise ValueError(f"{label}: missing or mis-sized field {field}")
        pos_by_rid = {int(rid): pos for pos, rid in enumerate(rids)}
        by_pid: dict[str, tuple[dict, int]] = {}
        for ci, crow in enumerate(crows):
            pid = crow["pid"]
            if pid in by_pid:
                raise ValueError(f"{label}: duplicate pid {pid!r}")
            by_pid[pid] = (crow, pos_by_rid[ci])
        return by_pid

    screen_map = _index_slice(screen_score, screen_corpus, "screen_72")
    expand_map = _index_slice(expand_score, expand_corpus, "expand_81")
    overlap_pids = set(screen_map) & set(expand_map)
    if overlap_pids:
        raise ValueError(f"screen_72 and expand_81 share pids (not disjoint): {sorted(overlap_pids)[:5]}")

    confirm_rows = confirm_corpus["rows"]
    confirm_pids = [r["pid"] for r in confirm_rows]
    if len(set(confirm_pids)) != len(confirm_rows):
        raise ValueError("confirm_153 corpus has duplicate pids")
    if (set(screen_map) | set(expand_map)) != set(confirm_pids):
        raise ValueError("screen_72 U expand_81 pids do not equal confirm_153 pids")

    opt_fields: list[str] = []
    for field in OPTIONAL_PER_ROW_NUM_FIELDS + OPTIONAL_PER_ROW_STR_FIELDS:
        in_s, in_e = (field in screen_score), (field in expand_score)
        if in_s != in_e:
            raise ValueError(f"optional field {field} present in only one slice (screen={in_s}, expand={in_e})")
        if in_s:
            if len(screen_score[field]) != len(screen_corpus["rows"]) or len(expand_score[field]) != len(expand_corpus["rows"]):
                raise ValueError(f"optional field {field} length mismatch")
            opt_fields.append(field)

    remap: list[tuple[dict, int]] = []
    for crow in confirm_rows:
        pid = crow["pid"]
        if pid in screen_map:
            srow, spos = screen_map[pid]
            src_score = screen_score
        else:
            srow, spos = expand_map[pid]
            src_score = expand_score
        for key in ("cat", "tail", "score_from", "ids"):
            if srow.get(key) != crow.get(key):
                raise ValueError(f"row {pid}: slice field {key!r} differs from confirm_153")
        remap.append((src_score, spos))

    merged: dict = {
        "title": f"Merged R4 expansion score ({arm_s or 'arm'}): screen_72 + expand_81 -> confirm_153",
        "arm": arm_s or arm_e,
        "mode": screen_score.get("mode", "pack"),
        "corpus_sha256": want_confirm,
        "rows": len(confirm_rows),
        "row_ids": list(range(len(confirm_rows))),
        "vocab_width": screen_score.get("vocab_width"),
        "manifests": screen_score.get("manifests"),
    }
    if screen_score.get("pack") is not None:
        merged["pack"] = screen_score["pack"]
    if screen_score.get("checkpoint_hashes") is not None:
        merged["checkpoint_hashes"] = screen_score["checkpoint_hashes"]
    if screen_score.get("engine_tree_sha") is not None:
        merged["engine_tree_sha"] = screen_score["engine_tree_sha"]
    if isinstance(screen_score.get("inputs"), dict):
        merged["inputs"] = dict(screen_score["inputs"])

    for field in list(REQUIRED_PER_ROW_FIELDS) + opt_fields:
        merged[field] = [src_score[field][spos] for src_score, spos in remap]

    all_idx = list(range(len(confirm_rows)))
    merged["all"] = _summary_from_per_row(merged, all_idx)
    by_cat: dict = {}
    for c in sorted({r["cat"] for r in confirm_rows}):
        c_idx = [i for i, r in enumerate(confirm_rows) if r["cat"] == c]
        by_cat[c] = dict(_summary_from_per_row(merged, c_idx), rows=len(c_idx))
    merged["by_cat"] = by_cat
    merged["merged"] = {
        "from_screen_sha256": want_screen,
        "from_expand_sha256": want_expand,
        "confirm_153_sha256": want_confirm,
        "screen_rows": len(screen_corpus["rows"]),
        "expand_rows": len(expand_corpus["rows"]),
        "total_rows": len(confirm_rows),
    }
    return merged


def _evaluate_subset(
    sc: dict[str, dict],
    A: list[str],
    B: list[str],
    pos: list[int],
    *,
    expand_rows: int,
    seed: int = SEED,
) -> dict:
    """Compute paired class/pooled statistics and the pre-registered non-inferiority calls over indices pos."""
    st = {b: class_stats(sc[b], None, pos) for b in A + B}
    kA = [st[b][0] for b in A]
    kB = [st[b][0] for b in B]
    tA = [st[b][1] for b in A]
    tB = [st[b][1] for b in B]
    Am, Bm = mean(kA), mean(kB)
    noiseA = (max(kA) - min(kA)) if len(kA) >= 2 else None
    tAm, tBm = mean(tA), mean(tB)
    tieAm = mean([st[b][2] for b in A])
    tieBm = mean([st[b][2] for b in B])
    pplA = mean([st[b][3] for b in A])
    pplB = mean([st[b][3] for b in B])

    n = [int(sc[A[0]]["per_row_n"][p]) for p in pos]
    rA_kld = [mean([sc[b]["per_row_kld_sum"][p] for b in A]) for p in pos]
    rB_kld = [mean([sc[b]["per_row_kld_sum"][p] for b in B]) for p in pos]
    rA_t1 = [mean([sc[b]["per_row_top1_n"][p] for b in A]) for p in pos]
    rB_t1 = [mean([sc[b]["per_row_top1_n"][p] for b in B]) for p in pos]
    rA_tie = [mean([sc[b]["per_row_top1tie_n"][p] for b in A]) for p in pos]
    rB_tie = [mean([sc[b]["per_row_top1tie_n"][p] for b in B]) for p in pos]

    kld_delta_boot = boot_delta_stats([y - x for x, y in zip(rA_kld, rB_kld)], n, random.Random(seed))
    kld_ratio_boot = boot_ratio_stats(rA_kld, rB_kld, random.Random(seed))
    top1_boot = boot_delta_stats([y - x for x, y in zip(rA_t1, rB_t1)], n, random.Random(seed), scale=100.0)
    tie_boot = boot_delta_stats([y - x for x, y in zip(rA_tie, rB_tie)], n, random.Random(seed), scale=100.0)

    has_tv = all("per_row_tv_sum" in sc[b] for b in A + B)
    tv_info: dict = {}
    if has_tv:
        rA_tv = [mean([sc[b]["per_row_tv_sum"][p] for b in A]) for p in pos]
        rB_tv = [mean([sc[b]["per_row_tv_sum"][p] for b in B]) for p in pos]
        tvAm = mean([st[b][4] for b in A])
        tvBm = mean([st[b][4] for b in B])
        tv_boot = boot_delta_stats([y - x for x, y in zip(rA_tv, rB_tv)], n, random.Random(seed))
        tv_info = {
            "tv_A": tvAm,
            "tv_B": tvBm,
            "tv_delta": tvBm - tvAm,
            "tv_delta_ci95": tv_boot["ci95"],
        }

    flips_strict = mcnemar_flips(sc[A[0]], sc[B[0]], pos, "per_row_top1_bitset")
    flips_tie = mcnemar_flips(sc[A[0]], sc[B[0]], pos, "per_row_top1tie_bitset")

    n_rows = len(pos)
    ratio = (Bm / Am) if Am > 0.0 else (1.0 if Bm == 0.0 else float("inf"))

    # Ship gate per class (pre-registered):
    #   top-1: strict one-sided 95% LB >= -0.20 pt
    #   KLD  : ratio one-sided 95% UB <= 1.05x
    # Note: Two looks (72 rows screen, then 153 rows confirm on INCONCLUSIVE), each at
    # one-sided 5%, yield an overall ~8% false-PASS rate at the -0.20 pt / 1.05x boundary. At 153
    # rows, every gating class is evaluated on all 153 rows and any non-PASS becomes FAIL.
    if top1_boot["lb95"] >= -TOP1_PT:
        top1_status = "PASS"
    elif top1_boot["ub95"] < -TOP1_PT or n_rows >= expand_rows:
        top1_status = "FAIL"
    else:
        top1_status = "INCONCLUSIVE"

    if kld_ratio_boot["ub95"] <= KLD_RATIO:
        kld_status = "PASS"
    elif kld_ratio_boot["lb95"] > KLD_RATIO or n_rows >= expand_rows:
        kld_status = "FAIL"
    else:
        kld_status = "INCONCLUSIVE"

    if top1_status == "FAIL" or kld_status == "FAIL":
        cls_verdict = "FAIL"
    elif top1_status == "PASS" and kld_status == "PASS":
        cls_verdict = "PASS"
    else:
        cls_verdict = "INCONCLUSIVE"

    entry = {
        "rows": n_rows,
        "positions": int(sum(n)),
        "kld_A": Am,
        "kld_B": Bm,
        "kld_noise_A": noiseA,
        "kld_ratio": ratio,
        "kld_delta": Bm - Am,
        "kld_delta_ci95": kld_delta_boot["ci95"],
        "kld_ratio_ci95": kld_ratio_boot["ci95"],
        "kld_ratio_lb95": kld_ratio_boot["lb95"],
        "kld_ratio_ub95": kld_ratio_boot["ub95"],
        "kld_ok": kld_status == "PASS",
        "kld_status": kld_status,
        "top1_A": tAm,
        "top1_B": tBm,
        "top1_delta_pt": tBm - tAm,
        "top1_delta_ci95": top1_boot["ci95"],
        "top1_lb95": top1_boot["lb95"],
        "top1_ub95": top1_boot["ub95"],
        "top1_ok": top1_status == "PASS",
        "top1_status": top1_status,
        "top1_tie_A": tieAm,
        "top1_tie_B": tieBm,
        "top1_tie_delta_pt": tieBm - tieAm,
        "top1_tie_delta_ci95": tie_boot["ci95"],
        "ppl_delta_A": pplA,
        "ppl_delta_B": pplB,
        "class_verdict": cls_verdict,
        "boots_kld_A": kA,
        "boots_kld_B": kB,
        "per_row_kld_A": [x / m for x, m in zip(rA_kld, n)],
        "per_row_kld_B": [y / m for y, m in zip(rB_kld, n)],
    }
    entry.update(tv_info)
    if flips_strict is not None:
        entry["flips_strict"] = flips_strict
    if flips_tie is not None:
        entry["flips_tie"] = flips_tie
    return entry


def _provenance_problems(sc: dict[str, dict], A: list[str], B: list[str]) -> list[str]:
    """A/B provenance: one shared BF16 reference, one pack per arm, and A's pack is not B's.

    Without this a stale A score taken against another reference, an A arm of mixed packs, or an A arm
    accidentally scored on the B pack would still produce a PASS/FAIL that reads as a pack effect.
    """
    if not A or not B:
        return []
    ids = {b: _extract_pack_identity(sc[b]) for b in A + B}
    out: list[str] = []
    for b in A:
        if not ids[b].get("checkpoint"):
            out.append(f"A boot {b} lacks pack checkpoint identity (manifests.quant.checkpoint or pack)")
    a_first = ids[A[0]].get("checkpoint")
    if a_first:
        for b in A[1:]:
            ck = ids[b].get("checkpoint")
            if ck and ck != a_first:
                out.append(f"A boot {b} pack {ck!r} != {A[0]} pack {a_first!r} (A boots must share one pack)")
    b_first = ids[B[0]].get("checkpoint")
    if a_first and b_first and any(ids[b].get("checkpoint") == b_first for b in A):
        out.append(f"A pack is the same pack as B ({b_first!r}): nothing to compare")
    for b in A + B:
        if not ids[b].get("ref_checkpoint"):
            out.append(f"boot {b} lacks the BF16 reference checkpoint identity (manifests.ref.checkpoint)")
    refs = {ids[b]["ref_checkpoint"] for b in A + B if ids[b].get("ref_checkpoint")}
    if len(refs) > 1:
        out.append(f"A and B were scored against different reference checkpoints: {sorted(refs)}")
    return out


def _row_problems(sc: dict[str, dict], names: list[str], n_corpus: int) -> list[str]:
    """Each frozen corpus row is scored exactly once, per-row vectors line up, and no score is non-finite."""
    out: list[str] = []
    fields = list(REQUIRED_PER_ROW_FIELDS)
    for b in names:
        doc = sc[b]
        rid = doc.get("row_ids")
        if not isinstance(rid, list) or any(not isinstance(i, int) or isinstance(i, bool) for i in rid):
            out.append(f"{b} row_ids missing or not a list of integers")
            continue
        if any(i < 0 for i in rid):
            out.append(f"{b} row_ids has negative ids")
        elif len(set(rid)) != len(rid):
            out.append(f"{b} row_ids repeats a row (each frozen row must be scored exactly once)")
        elif sorted(rid) != list(range(n_corpus)):
            out.append(f"{b} row_ids do not cover each of the {n_corpus} frozen corpus rows exactly once")
        if doc.get("rows") != len(rid):
            out.append(f"{b} rows {doc.get('rows')!r} != len(row_ids) {len(rid)}")
        for f in fields + [f for f in OPTIONAL_PER_ROW_NUM_FIELDS + OPTIONAL_PER_ROW_STR_FIELDS if f in doc]:
            v = doc.get(f)
            if not isinstance(v, list):
                out.append(f"{b} lacks per-row field {f}")
            elif len(v) != len(rid):
                out.append(f"{b} {f} has length {len(v)} != {len(rid)} row_ids")
            elif f in fields or f in OPTIONAL_PER_ROW_NUM_FIELDS:
                if any(isinstance(x, float) and not math.isfinite(x) for x in v):
                    out.append(f"{b} {f} holds a non-finite score (NaN/inf)")
    return out


def kld(
    outdir: str,
    boots: list[str],
    *,
    manifest_path: str | None = None,
    sentinel_paths: list[str] | None = None,
    expand_rows: int = EXPANSION_ROWS,
    expect_sentinel_rows: int = SENTINEL_ROWS,
):
    lines: list[str] = []
    res: dict = {
        "kind": "lctx-kld",
        "schema": "lctx-verdict/2",
        "design": "pre-registered two-look non-inferiority gate",
        "boots": boots,
        "bars": {
            "top1_lb95_min_pt": -TOP1_PT,
            "kld_ratio_ub95_max": KLD_RATIO,
            "expand_rows": expand_rows,
            "two_look_false_pass_rate_note": TWO_LOOK_FALSE_PASS_NOTE,
        },
        "verdict": None,
        "classes": {},
    }
    A, B = split_boots(boots)
    sc: dict[str, dict] = {}
    bad: list[str] = []
    for b in boots:
        p = os.path.join(outdir, f"score-{b}.json")
        if not os.path.isfile(p):
            bad.append(f"{b}: no score-{b}.json")
            continue
        sc[b] = json.load(open(p, encoding="utf-8"))

    corpus = None
    corpus_file_sha = None
    corpus_path = os.path.join(outdir, "corpus.json")
    try:
        raw_corpus = open(corpus_path, "rb").read()
        corpus_file_sha = sha256_bytes(raw_corpus)
        corpus = json.loads(raw_corpus.decode("utf-8"))["rows"]
    except (OSError, ValueError, KeyError):
        bad.append("no readable corpus.json in the run dir")

    manifest = None
    allowed_shas: dict[str, str] = {}
    expected_sentinel_sha: str | None = None
    if not manifest_path:
        bad.append("missing frozen bundle manifest (--manifest is required; only frozen 72/153 corpora are accepted)")
    else:
        try:
            manifest = load_bundle_manifest(manifest_path)
            screen_sha = manifest["files"]["screen_72"]["sha256"]
            confirm_sha = manifest["files"]["confirm_153"]["sha256"]
            expected_sentinel_sha = manifest["files"]["sentinel_2"]["sha256"]
            allowed_shas = {screen_sha: "screen_72", confirm_sha: "confirm_153"}
        except ValueError as exc:
            bad.append(f"invalid bundle manifest: {exc}")

    A = [b for b in A if b in sc]
    B = [b for b in B if b in sc]
    if len(A) < 1:
        bad.append("no scored A boot")
    if len(B) < 1:
        bad.append("no scored B boot")

    corpus_role = None
    if corpus_file_sha is not None and allowed_shas:
        if corpus_file_sha not in allowed_shas:
            bad.append(
                f"corpus.json sha256 {corpus_file_sha} is not the frozen screen_72 or confirm_153 corpus "
                f"(allowed: {sorted(allowed_shas)})"
            )
        else:
            corpus_role = allowed_shas[corpus_file_sha]
            res["corpus_sha256"] = corpus_file_sha
            res["corpus_role"] = corpus_role

    b_pack: dict | None = None
    if B:
        b_pack = _extract_pack_identity(sc[B[0]])
        if not b_pack.get("checkpoint"):
            bad.append(f"score-{B[0]}.json lacks B-pack checkpoint identity (manifests.quant.checkpoint or pack)")
        else:
            for b in B[1:]:
                bi = _extract_pack_identity(sc[b])
                if bi.get("checkpoint") != b_pack["checkpoint"]:
                    bad.append(f"B boot {b} pack {bi.get('checkpoint')!r} != {B[0]} pack {b_pack['checkpoint']!r}")
    bad.extend(_provenance_problems(sc, A, B))

    sentinel_res = None
    if not sentinel_paths:
        bad.append("missing determinism sentinel (--sentinel is required)")
    else:
        if len(sentinel_paths) == 1:
            sentinel_res = check_sentinel_file(
                sentinel_paths[0],
                expect_rows=expect_sentinel_rows,
                expected_corpus_sha=expected_sentinel_sha,
                expected_pack=b_pack,
            )
        elif len(sentinel_paths) == 2:
            try:
                s1 = json.load(open(sentinel_paths[0], encoding="utf-8"))
                s2 = json.load(open(sentinel_paths[1], encoding="utf-8"))
                sentinel_res = check_sentinel_scores(
                    s1,
                    s2,
                    expect_rows=expect_sentinel_rows,
                    expected_corpus_sha=expected_sentinel_sha,
                    expected_pack=b_pack,
                )
            except (OSError, ValueError) as exc:
                sentinel_res = {"kind": "lctx-sentinel", "verdict": "INCOMPLETE", "exact": False, "why": str(exc)}
        else:
            bad.append(f"sentinel expects 1 or 2 paths, got {len(sentinel_paths)}")
        if sentinel_res is not None:
            res["sentinel"] = sentinel_res
            lines.append(f"[sentinel] verdict {sentinel_res['verdict']} :: {sentinel_res['why']}")
            if sentinel_res["verdict"] == "INCOMPLETE":
                bad.append("sentinel incomplete: " + sentinel_res["why"])

    if not bad:
        bad.extend(_row_problems(sc, A + B, len(corpus)))
    if not bad:
        rid = sc[A[0]]["row_ids"]
        for b in A + B:
            if sc[b]["corpus_sha256"] != corpus_file_sha:
                bad.append(f"{b} corpus_sha256 {sc[b]['corpus_sha256']} != corpus.json {corpus_file_sha}")
            elif sc[b]["row_ids"] != rid:
                bad.append(f"{b} scored different rows than {A[0]}")
            elif sc[b]["per_row_n"] != sc[A[0]]["per_row_n"]:
                bad.append(f"{b} per_row_n differs from {A[0]}")
        if not bad and (max(rid) >= len(corpus) or any(sc[b]["rows"] != len(rid) for b in sc)):
            bad.append("score row ids do not fit corpus.json")
        if not bad and corpus_role is not None:
            want_rows = SCREEN_ROWS if corpus_role == "screen_72" else expand_rows
            for c in GATING:
                cnt = sum(1 for i in rid if corpus[i]["cat"] == c)
                if cnt != want_rows:
                    bad.append(f"gating class {c} has {cnt} rows, frozen {corpus_role} requires {want_rows}")

    res["boots_ok"] = {"A": A, "B": B}
    if bad:
        res["verdict"] = "INCOMPLETE"
        res["why"] = "; ".join(bad)
        last = "LCTXKLD VERDICT INCOMPLETE :: " + res["why"]
        res["verdict_line"] = last
        return res, lines, last

    rid = sc[A[0]]["row_ids"]
    classes = [c for c in dict.fromkeys(corpus[i]["cat"] for i in rid)]
    fails: list[str] = []
    inconclusives: list[str] = []
    rowkld: dict[str, dict] = {}

    for c in classes:
        pos = [p for p, i in enumerate(rid) if corpus[i]["cat"] == c]
        ev = _evaluate_subset(sc, A, B, pos, expand_rows=expand_rows)
        rowkld[c] = {
            "A": ev.pop("per_row_kld_A"),
            "B": ev.pop("per_row_kld_B"),
            "tails": [corpus[rid[p]].get("tail") for p in pos],
        }
        kA = ev.pop("boots_kld_A")
        kB = ev.pop("boots_kld_B")
        gating = c in GATING
        ev["gating"] = gating
        res["classes"][c] = ev

        tv_part = (
            f" | TV A {ev['tv_A']:.5f} B {ev['tv_B']:.5f} (B-A {ev['tv_delta']:+.5f} CI [{ev['tv_delta_ci95'][0]:+.5f}, {ev['tv_delta_ci95'][1]:+.5f}])"
            if "tv_A" in ev else ""
        )
        flip_part = (
            f" | flips {ev['flips_strict']['flips']} (net {ev['flips_strict']['net_flips']:+d}, rate {ev['flips_strict']['flip_rate_pct']:.3f}%)"
            if "flips_strict" in ev else ""
        )
        noise_part = f", noise {ev['kld_noise_A']:.5f}" if ev["kld_noise_A"] is not None else ""
        lines.append(
            f"[{c}{'' if gating else ' info'}] rows {ev['rows']} positions {ev['positions']} | "
            f"KLD A {ev['kld_A']:.5f} (boots {', '.join(f'{x:.5f}' for x in kA)}{noise_part}) "
            f"B {ev['kld_B']:.5f} (boots {', '.join(f'{x:.5f}' for x in kB)}) "
            f"B/A {ev['kld_ratio']:.4f} CI95 [{ev['kld_ratio_ci95'][0]:.4f}, {ev['kld_ratio_ci95'][1]:.4f}] "
            f"UB95 {ev['kld_ratio_ub95']:.4f} (bar <= {KLD_RATIO:.2f}x: {ev['kld_status']}) | "
            f"top-1 A {ev['top1_A']:.3f}% B {ev['top1_B']:.3f}% "
            f"(B-A {ev['top1_delta_pt']:+.3f} pt CI95 [{ev['top1_delta_ci95'][0]:+.3f}, {ev['top1_delta_ci95'][1]:+.3f}] "
            f"LB95 {ev['top1_lb95']:+.3f} pt; bar >= -{TOP1_PT:.2f} pt: {ev['top1_status']}) | "
            f"tie-top1 {ev['top1_tie_delta_pt']:+.3f} pt{tv_part}{flip_part} | "
            f"PPL delta A {ev['ppl_delta_A']:+.2f}% B {ev['ppl_delta_B']:+.2f}% | "
            f"class {ev['class_verdict']}"
        )
        if gating:
            if ev["class_verdict"] == "FAIL":
                if ev["kld_status"] == "FAIL":
                    fails.append(f"{c}: KLD ratio UB95 {ev['kld_ratio_ub95']:.4f} > {KLD_RATIO:.2f}x (LB95 {ev['kld_ratio_lb95']:.4f}, rows {ev['rows']})")
                if ev["top1_status"] == "FAIL":
                    fails.append(f"{c}: top-1 LB95 {ev['top1_lb95']:+.3f} pt < -{TOP1_PT:.2f} pt (UB95 {ev['top1_ub95']:+.3f}, rows {ev['rows']})")
            elif ev["class_verdict"] == "INCONCLUSIVE":
                inconclusives.append(c)

    # Pooled diagnostics (information, never overrides per-class gating)
    all_pos = list(range(len(rid)))
    gating_pos = [p for p, i in enumerate(rid) if corpus[i]["cat"] in GATING]
    pooled_all = _evaluate_subset(sc, A, B, all_pos, expand_rows=expand_rows)
    for k in ("per_row_kld_A", "per_row_kld_B", "boots_kld_A", "boots_kld_B"):
        pooled_all.pop(k, None)
    res["pooled"] = pooled_all
    lines.append(
        f"[pooled all info] rows {pooled_all['rows']} positions {pooled_all['positions']} | "
        f"KLD B/A {pooled_all['kld_ratio']:.4f} UB95 {pooled_all['kld_ratio_ub95']:.4f} | "
        f"top-1 B-A {pooled_all['top1_delta_pt']:+.3f} pt CI95 [{pooled_all['top1_delta_ci95'][0]:+.3f}, {pooled_all['top1_delta_ci95'][1]:+.3f}] "
        f"LB95 {pooled_all['top1_lb95']:+.3f} pt | tie-top1 {pooled_all['top1_tie_delta_pt']:+.3f} pt"
    )
    if gating_pos and len(gating_pos) != len(all_pos):
        pooled_g = _evaluate_subset(sc, A, B, gating_pos, expand_rows=expand_rows)
        for k in ("per_row_kld_A", "per_row_kld_B", "boots_kld_A", "boots_kld_B"):
            pooled_g.pop(k, None)
        res["pooled_gating"] = pooled_g
        lines.append(
            f"[pooled gating info] rows {pooled_g['rows']} positions {pooled_g['positions']} | "
            f"KLD B/A {pooled_g['kld_ratio']:.4f} UB95 {pooled_g['kld_ratio_ub95']:.4f} | "
            f"top-1 B-A {pooled_g['top1_delta_pt']:+.3f} pt CI95 [{pooled_g['top1_delta_ci95'][0]:+.3f}, {pooled_g['top1_delta_ci95'][1]:+.3f}] "
            f"LB95 {pooled_g['top1_lb95']:+.3f} pt"
        )

    # Depth penalty per arm (information): same tail at depth vs at ~3K
    if "ctrl" in rowkld:
        ct = {t: (a, b) for t, a, b in zip(rowkld["ctrl"]["tails"], rowkld["ctrl"]["A"], rowkld["ctrl"]["B"])}
        rnd = random.Random(SEED)
        res["depth_penalty"] = {}
        for c in GATING:
            if c not in rowkld:
                continue
            ts = [(t, a, b) for t, a, b in zip(rowkld[c]["tails"], rowkld[c]["A"], rowkld[c]["B"]) if t in ct]
            if not ts:
                continue
            out = {}
            for arm, idx in (("A", 1), ("B", 2)):
                d = [x[idx] - ct[x[0]][idx - 1] for x in ts]
                bs = sorted(mean([d[rnd.randrange(len(d))] for _ in d]) for _ in range(BOOT_N))
                out[arm] = {"mean": mean(d), "ci95": [bs[int(0.025 * BOOT_N)], bs[int(0.975 * BOOT_N) - 1]], "tails": len(d)}
            res["depth_penalty"][c] = out
            lines.append(
                f"[depth penalty {c} vs ctrl, same {out['A']['tails']} tails, info] KLD(depth) - KLD(~3K): "
                f"A {out['A']['mean']:+.5f} CI [{out['A']['ci95'][0]:+.5f}, {out['A']['ci95'][1]:+.5f}]; "
                f"B {out['B']['mean']:+.5f} CI [{out['B']['ci95'][0]:+.5f}, {out['B']['ci95'][1]:+.5f}]"
            )

    missing = [c for c in GATING if c not in res["classes"]]
    if sentinel_res is not None and sentinel_res["verdict"] == "FAIL":
        res["verdict"] = "FAIL"
        res["why"] = sentinel_res["why"]
    elif missing:
        res["verdict"] = "INCOMPLETE"
        res["why"] = "gating class(es) %s have no scored rows" % ",".join(missing)
    elif fails:
        res["verdict"] = "FAIL"
        res["why"] = "; ".join(fails)
    elif inconclusives:
        res["verdict"] = "INCONCLUSIVE"
        res["expansion"] = {
            "needed": True,
            "target_rows": expand_rows,
            "delta_rows": expand_rows - SCREEN_ROWS,
            "merge_command": "lctx_verdict.py merge --bundle-dir <BUNDLE_DIR> --screen-score <S72> --expand-score <S81> --out <S153>",
            "classes": inconclusives,
            "reason": f"pre-registered expansion to {expand_rows} rows/class (run expand_81 and merge with screen_72)",
        }
        res["why"] = f"inconclusive on {','.join(inconclusives)}: expand via expand_81 + merge to {expand_rows} rows/class"
    else:
        res["verdict"] = "PASS"
        res["why"] = "per-class strict top-1 LB95 >= -0.20 pt and KLD UB95 <= 1.05x met on 32k and 131k"

    last = f"LCTXKLD VERDICT {res['verdict']} :: {res['why']}"
    g = [c for c in GATING if c in res["classes"]]
    if g:
        last += " :: " + " | ".join(
            f"{c} KLD A {res['classes'][c]['kld_A']:.5f} B {res['classes'][c]['kld_B']:.5f} "
            f"(x{res['classes'][c]['kld_ratio']:.4f}, UB95 x{res['classes'][c]['kld_ratio_ub95']:.4f}) "
            f"top-1 A {res['classes'][c]['top1_A']:.3f}% B {res['classes'][c]['top1_B']:.3f}% "
            f"(LB95 {res['classes'][c]['top1_lb95']:+.3f} pt)"
            for c in g
        )
    res["verdict_line"] = last
    return res, lines, last


def needle(outdir, boots):
    res = {"kind": "needle", "arms": {}}
    lines = []
    missing = []
    errs = 0
    for arm in "AB":
        bs = [b for b in boots if b.startswith(arm)]
        per = {}
        for b in bs:
            f = os.path.join(outdir, f"needle-{b}.json")
            if not os.path.exists(f):
                missing.append(b)
                continue
            for c in json.load(open(f, encoding="utf-8"))["cells"]:
                e = per.setdefault(str(c["depth"]), {"hits": 0, "valid": 0, "total": 0, "errors": 0, "pos": {}})
                e["total"] += 1
                if c["error"]:
                    e["errors"] += 1
                    errs += 1
                    continue
                e["valid"] += 1
                e["hits"] += 1 if c["hit"] else 0
                pp = e["pos"].setdefault("%g%%" % (100 * c["pos"]), [0, 0])
                pp[0] += 1 if c["hit"] else 0
                pp[1] += 1
        res["arms"][arm] = per
    depths = sorted(set(res["arms"]["A"]) | set(res["arms"]["B"]), key=int)
    for d in depths:
        for arm in "AB":
            e = res["arms"][arm].get(d)
            lines.append(
                "depth %s arm %s: %s"
                % (
                    d,
                    arm,
                    (
                        "%d/%d hits (cells %d, errors %d) positions %s"
                        % (
                            e["hits"],
                            e["valid"],
                            e["total"],
                            e["errors"],
                            " ".join(
                                "%s:%d/%d" % (k, v[0], v[1])
                                for k, v in sorted(e["pos"].items(), key=lambda kv: float(kv[0][:-1]))
                            ),
                        )
                    )
                    if e
                    else "NO CELLS",
                )
            )
    why = []
    if missing:
        why.append("missing needle file(s) for %s" % " ".join(missing))
    if not depths:
        why.append("no cells")
    if errs:
        why.append("%d cell(s) errored or were skipped (infrastructure, not misses)" % errs)
    for d in depths:
        a, b = res["arms"]["A"].get(d), res["arms"]["B"].get(d)
        if not a or not b or a["total"] != b["total"]:
            why.append("depth %s: arms ran different cell counts" % d)
    verdict = "INCOMPLETE" if why else "PASS"
    fails = []
    if not why:
        for d in depths:
            a, b = res["arms"]["A"][d], res["arms"]["B"][d]
            if b["hits"] < a["hits"]:
                fails.append("depth %s: B %d/%d < A %d/%d" % (d, b["hits"], b["valid"], a["hits"], a["valid"]))
        if fails:
            verdict = "FAIL"
            why = fails
        for d in depths:
            a, b = res["arms"]["A"][d], res["arms"]["B"][d]
            if a["hits"] == 0 and b["hits"] == 0:
                lines.append("INFO depth %s: both arms retrieved 0 (the lane cannot retrieve at this depth; not a pack difference)" % d)
    res["verdict"] = verdict
    res["why"] = "; ".join(why)
    last = "LCTXNEEDLE VERDICT %s :: %s%s" % (
        verdict,
        " | ".join(
            "%s A %s B %s"
            % (
                d,
                ("%d/%d" % (res["arms"]["A"][d]["hits"], res["arms"]["A"][d]["valid"])) if d in res["arms"]["A"] else "-",
                ("%d/%d" % (res["arms"]["B"][d]["hits"], res["arms"]["B"][d]["valid"])) if d in res["arms"]["B"] else "-",
            )
            for d in depths
        ),
        (" :: " + res["why"]) if res["why"] else "",
    )
    res["verdict_line"] = last
    return res, lines, last


def write(outdir, res, lines, last):
    with open(os.path.join(outdir, "RESULT.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    with open(os.path.join(outdir, "RESULT.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines + [last]) + "\n")
    print("\n".join(lines + [last]))


def selftest():
    import tempfile

    d = tempfile.mkdtemp()
    rows_153 = []
    for cls in ("ctrl", "32k", "131k"):
        for t in range(EXPANSION_ROWS):
            rows_153.append({"i": len(rows_153), "pid": f"{cls}-t{t:03d}", "cat": cls, "tail": t, "score_from": 0, "ids": [t, t + 1]})
    c153 = {"rows": rows_153}
    c153_bytes = (json.dumps(c153, separators=(",", ":")) + "\n").encode("utf-8")
    c153_sha = sha256_bytes(c153_bytes)
    r72 = [dict(r, i=idx) for idx, r in enumerate([r for r in rows_153 if r["tail"] < SCREEN_ROWS])]
    r81 = [dict(r, i=idx) for idx, r in enumerate([r for r in rows_153 if r["tail"] >= SCREEN_ROWS])]
    c72 = {"parent_153_sha256": c153_sha, "rows": r72}
    c81 = {"parent_153_sha256": c153_sha, "rows": r81}
    csent = {"parent_153_sha256": c153_sha, "rows": [r72[SCREEN_ROWS], r72[2 * SCREEN_ROWS]]}
    c72_bytes = (json.dumps(c72, separators=(",", ":")) + "\n").encode("utf-8")
    c81_bytes = (json.dumps(c81, separators=(",", ":")) + "\n").encode("utf-8")
    csent_bytes = (json.dumps(csent, separators=(",", ":")) + "\n").encode("utf-8")
    c72_sha, c81_sha, csent_sha = sha256_bytes(c72_bytes), sha256_bytes(c81_bytes), sha256_bytes(csent_bytes)

    manifest = {
        "schema": "lctx-corpus-bundle/1",
        "source_prompts_sha256": FROZEN_PROMPTS_SHA256,
        "disjoint_check": {"overlaps": 0, "calib_rows": 10, "calib_shas": 0},
        "files": {
            "screen_72": {"file": "c72.json", "sha256": c72_sha, "rows": len(r72)},
            "expand_81": {"file": "c81.json", "sha256": c81_sha, "rows": len(r81)},
            "confirm_153": {"file": "c153.json", "sha256": c153_sha, "rows": len(rows_153)},
            "sentinel_2": {"file": "csent.json", "sha256": csent_sha, "rows": 2},
        },
    }
    mp = os.path.join(d, "manifest.json")
    open(mp, "w", encoding="utf-8", newline="\n").write(json.dumps(manifest))
    open(os.path.join(d, "corpus.json"), "wb").write(c72_bytes)
    N = len(r72)
    pack_b = "/packs/selftest-B"
    tree_sha = "a" * 40

    def mk_sc(b, kl_list, t1_list, csha, n_rows):
        pack = "/packs/selftest-A" if b.startswith("A") else pack_b
        return {
            "arm": b,
            "mode": "pack",
            "vocab_width": 16,
            "row_ids": list(range(n_rows)),
            "rows": n_rows,
            "corpus_sha256": csha,
            "per_row_n": [100] * n_rows,
            "per_row_kld_sum": [100.0 * k for k in kl_list],
            "per_row_top1_n": list(t1_list),
            "per_row_top1tie_n": list(t1_list),
            "per_row_nll_ref_sum": [10.0] * n_rows,
            "per_row_nll_arm_sum": [10.5] * n_rows,
            "manifests": {"ref": {"checkpoint": "/packs/selftest-BF16"}, "quant": {"checkpoint": pack, "engine_tree_sha": tree_sha}},
            "all": {},
        }

    def sc(b, kl_list, t1_list):
        json.dump(mk_sc(b, kl_list, t1_list, c72_sha, N), open(os.path.join(d, f"score-{b}.json"), "w"))

    sent_p = os.path.join(d, "sentinel-B.json")
    sent_doc = {
        "mode": "sentinel", "rows": 2, "row_ids": [0, 1], "positions": 200, "exact": True,
        "verdict": "PASS", "nonzero_logit_diffs": 0, "max_abs_logit_diff": 0.0, "argmax_flips": 0,
        "max_kl": 0.0, "max_tv": 0.0, "corpus_sha256": csent_sha, "pack": pack_b, "engine_tree_sha": tree_sha,
    }
    open(sent_p, "w", encoding="utf-8").write(json.dumps(sent_doc))

    # PASS with frozen manifest + bound sentinel
    sc("A1", [0.05 + 0.0005 * (i % SCREEN_ROWS) for i in range(N)], [94] * N)
    sc("B1", [0.048 + 0.0005 * (i % SCREEN_ROWS) for i in range(N)], [94] * N)
    r, _, last = kld(d, ["A1", "B1"], manifest_path=mp, sentinel_paths=[sent_p])
    assert r["verdict"] == "PASS" and "depth_penalty" in r and "pooled" in r, last

    # Refusals: missing manifest, missing sentinel, stale sentinel from wrong pack
    r_nm, _, _ = kld(d, ["A1", "B1"], sentinel_paths=[sent_p])
    assert r_nm["verdict"] == "INCOMPLETE"
    r_ns, _, _ = kld(d, ["A1", "B1"], manifest_path=mp)
    assert r_ns["verdict"] == "INCOMPLETE"
    stale_p = os.path.join(d, "sentinel-stale.json")
    open(stale_p, "w", encoding="utf-8").write(json.dumps(dict(sent_doc, pack="/packs/other-stale")))
    r_st, _, _ = kld(d, ["A1", "B1"], manifest_path=mp, sentinel_paths=[stale_p])
    assert r_st["verdict"] == "INCOMPLETE"

    # FAIL on KLD UB > 1.05x
    sc("B1", [0.07 + 0.0005 * (i % SCREEN_ROWS) for i in range(N)], [94] * N)
    r, _, last = kld(d, ["A1", "B1"], manifest_path=mp, sentinel_paths=[sent_p])
    assert r["verdict"] == "FAIL" and "32k" in r["why"], last

    # FAIL on top-1 LB < -0.20 pt
    sc("B1", [0.05 + 0.0005 * (i % SCREEN_ROWS) for i in range(N)], [90] * N)
    r, _, last = kld(d, ["A1", "B1"], manifest_path=mp, sentinel_paths=[sent_p])
    assert r["verdict"] == "FAIL" and "top-1" in r["why"], last

    # INCONCLUSIVE on noisy 32k top-1 straddling -0.20 pt (72 < 153)
    t1_inc = [94] * N
    for idx in range(SCREEN_ROWS, 2 * SCREEN_ROWS):
        t1_inc[idx] = 91 if idx % 2 == 0 else 97
    sc("B1", [0.05 + 0.0005 * (i % SCREEN_ROWS) for i in range(N)], t1_inc)
    r, _, last = kld(d, ["A1", "B1"], manifest_path=mp, sentinel_paths=[sent_p])
    assert r["verdict"] == "INCONCLUSIVE" and r["expansion"]["target_rows"] == EXPANSION_ROWS, last

    # Merge 72 + 81 -> 153 and verify kld() accepts confirm_153
    s72_a = mk_sc("A1", [0.05] * N, [94] * N, c72_sha, N)
    s81_a = mk_sc("A1", [0.05] * len(r81), [94] * len(r81), c81_sha, len(r81))
    s72_b = mk_sc("B1", [0.048] * N, [94] * N, c72_sha, N)
    s81_b = mk_sc("B1", [0.048] * len(r81), [94] * len(r81), c81_sha, len(r81))
    m_a = merge_expansion_scores(s72_a, s81_a, c72, c81, c153, manifest, screen_corpus_sha=c72_sha, expand_corpus_sha=c81_sha, confirm_corpus_sha=c153_sha)
    m_b = merge_expansion_scores(s72_b, s81_b, c72, c81, c153, manifest, screen_corpus_sha=c72_sha, expand_corpus_sha=c81_sha, confirm_corpus_sha=c153_sha)
    d153 = os.path.join(d, "confirm153")
    os.makedirs(d153, exist_ok=True)
    open(os.path.join(d153, "corpus.json"), "wb").write(c153_bytes)
    json.dump(m_a, open(os.path.join(d153, "score-A1.json"), "w"))
    json.dump(m_b, open(os.path.join(d153, "score-B1.json"), "w"))
    r153, _, last153 = kld(d153, ["A1", "B1"], manifest_path=mp, sentinel_paths=[sent_p])
    assert r153["verdict"] == "PASS" and r153["corpus_role"] == "confirm_153", last153

    print("LCTXKLD VERDICT SELFTEST OK")
    return 0


def _cmd_merge(args: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="lctx_verdict.py merge")
    ap.add_argument("--bundle-dir", help="R4 corpus bundle directory containing manifest.json and corpora")
    ap.add_argument("--manifest", help="path to bundle manifest.json")
    ap.add_argument("--screen-corpus", help="path to screen_72 corpus JSON")
    ap.add_argument("--expand-corpus", help="path to expand_81 corpus JSON")
    ap.add_argument("--confirm-corpus", help="path to confirm_153 corpus JSON")
    ap.add_argument("--screen-score", required=True, help="score-*.json from screen_72")
    ap.add_argument("--expand-score", required=True, help="score-*.json from expand_81")
    ap.add_argument("--out", required=True, help="merged 153-row score-*.json output path")
    a = ap.parse_args(args)
    mpath = a.manifest or (os.path.join(a.bundle_dir, "manifest.json") if a.bundle_dir else None)
    if not mpath:
        print("MERGE REFUSED: pass --bundle-dir or --manifest", file=sys.stderr)
        return 2
    try:
        manifest = load_bundle_manifest(mpath)
        files = manifest["files"]
        bdir = a.bundle_dir or os.path.dirname(os.path.abspath(mpath))
        sc_p = a.screen_corpus or os.path.join(bdir, files["screen_72"]["file"])
        ex_p = a.expand_corpus or os.path.join(bdir, files["expand_81"]["file"])
        cf_p = a.confirm_corpus or os.path.join(bdir, files["confirm_153"]["file"])
        merged = merge_expansion_scores(
            json.load(open(a.screen_score, encoding="utf-8")),
            json.load(open(a.expand_score, encoding="utf-8")),
            json.load(open(sc_p, encoding="utf-8")),
            json.load(open(ex_p, encoding="utf-8")),
            json.load(open(cf_p, encoding="utf-8")),
            manifest,
            screen_corpus_sha=sha256_file(sc_p),
            expand_corpus_sha=sha256_file(ex_p),
            confirm_corpus_sha=sha256_file(cf_p),
        )
    except (OSError, ValueError, KeyError) as exc:
        print(f"MERGE REFUSED: {exc}", file=sys.stderr)
        return 2
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(merged, fh, indent=1)
    print(f"LCTXKLD MERGED {merged['arm']} rows {merged['rows']} corpus {merged['corpus_sha256'][:12]} -> {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a[:1] == ["selftest"]:
        return selftest()
    if a[:1] == ["merge"]:
        return _cmd_merge(a[1:])
    if a[:1] == ["compare"] and len(a) == 3:
        res = compare_scores(json.load(open(a[1], encoding="utf-8")), json.load(open(a[2], encoding="utf-8")))
        print(f"LCTXKLD RESCORE {'EQUAL' if res['equal'] else 'DIFFERS'} (rtol {res['rtol']:g}) :: {len(res['diffs'])} diff(s) {res['diffs'][:3]}")
        return 0 if res["equal"] else 1
    if a[:1] == ["sentinel"] and len(a) >= 2:
        expect_rows = SENTINEL_ROWS
        expect_csha = None
        expect_pack = None
        paths: list[str] = []
        i = 1
        while i < len(a):
            if a[i] == "--rows" and i + 1 < len(a):
                expect_rows = int(a[i + 1])
                i += 2
            elif a[i] == "--expect-corpus-sha" and i + 1 < len(a):
                expect_csha = a[i + 1]
                i += 2
            elif a[i] == "--expect-pack" and i + 1 < len(a):
                expect_pack = {"checkpoint": _norm_path(a[i + 1])}
                i += 2
            else:
                paths.append(a[i])
                i += 1
        if len(paths) == 1:
            res = check_sentinel_file(paths[0], expect_rows=expect_rows, expected_corpus_sha=expect_csha, expected_pack=expect_pack)
        elif len(paths) == 2:
            res = check_sentinel_scores(
                json.load(open(paths[0], encoding="utf-8")),
                json.load(open(paths[1], encoding="utf-8")),
                expect_rows=expect_rows,
                expected_corpus_sha=expect_csha,
                expected_pack=expect_pack,
            )
        else:
            print(__doc__)
            return 2
        line = f"LCTXKLD SENTINEL VERDICT {res['verdict']} :: {res['why']}"
        print(line)
        return 0 if res["verdict"] == "PASS" else (1 if res["verdict"] == "FAIL" else 2)
    if a[:1] == ["kld"] and len(a) >= 3:
        outdir, boots_str = a[1], a[2]
        manifest_path: str | None = None
        sentinel_paths: list[str] = []
        expand_rows = EXPANSION_ROWS
        i = 3
        while i < len(a):
            if a[i] == "--manifest" and i + 1 < len(a):
                manifest_path = a[i + 1]
                i += 2
            elif a[i] == "--sentinel":
                i += 1
                while i < len(a) and not a[i].startswith("--"):
                    sentinel_paths.append(a[i])
                    i += 1
            elif a[i] == "--expand-rows" and i + 1 < len(a):
                expand_rows = int(a[i + 1])
                i += 2
            else:
                print(__doc__)
                return 2
        res, lines, last = kld(
            outdir,
            boots_str.split(),
            manifest_path=manifest_path,
            sentinel_paths=sentinel_paths or None,
            expand_rows=expand_rows,
        )
        write(outdir, res, lines, last)
        return 0
    if a[:1] == ["needle"] and len(a) == 3:
        res, lines, last = needle(a[1], a[2].split())
        write(a[1], res, lines, last)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
