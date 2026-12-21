# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""mklctx_corpus.py - deterministic builder of the frozen R4 LCTXKLD corpora.

Builds the pre-registered 72-row screening corpus, the disjoint 81-row expansion delta, their exact
153-row confirmation union, and the 2-row determinism sentinel from the frozen R4 held-out prompt
pool (heldout/prompts.jsonl, 288 prompts, sha256 a012d83b...). The earlier FITQ
pool (ffbac25e...) overlapped the calibration rows and is refused outright.

Key invariants:
- Hash-pinned prompt pool (REQUIRED in --r4-bundle-dir mode): --expect-prompts-sha must be given and
  must match the file; the superseded overlapping pool (REFUSED_PROMPT_SETS) is refused even if the
  caller passes its sha as the expected one.
- Disjoint from calibration rows (REQUIRED): refuses to build without calibration inputs
  (--calib-rows and/or --exclude-sha256). Verifies user_sha256, exact token-ID match, and 8-token
  shingle overlap with stride 1 on the calibration side against each eval prompt's final user turn
  (stripping shared ChatML system/tool-schema/history boilerplate;
  raw sequences without ChatML markers are checked in full). Records every calibration file sha256
  (and rows_sha256 when present) in manifest.json.
- Strict prefix nesting: screen_72 (tails 0..71) and expand_81 (tails 72..152) are strictly disjoint
  and their union is bit-identical to confirm_153 (tails 0..152), using the same 39 non-tail filler
  prompts so no tail ever appears in any filler.
- Prefix-cache isolation: seeded filler offsets guarantee max pairwise LCP <= --max-lcp (default
  2048) across all 459 rows of the 153-row corpus even when 39 filler prompts supply 306 long rows.
- 2-row determinism sentinel: frozen 2-row subset (32k-t000, 131k-t000) covering both gated depths.

Backward compatible with the earlier single-corpus CLI (--out + --tails + --class),
with calibration disjointness enforced in all modes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Iterable, Sequence

DEFAULT_SEED = 20261215
DEFAULT_WINDOW = 1024
DEFAULT_MAX_LCP = 2048
SCREEN_ROWS = 72
CONFIRM_ROWS = 153
SENTINEL_ROWS = 2
SHINGLE_K = 8

# Frozen replacement held-out pool (verified 0 overlaps with the calibration rows).
FROZEN_PROMPTS_SHA256 = "a012d83b4d781e785ea62bd903d31d1c3df2c03d100f8d22c11ee397d4585eb0"
# Prompt pools that must never feed a frozen R4 corpus: the earlier FITQ prompts.jsonl, 64/192 prompts duplicate or
# overlap the calibration rows' final user turns (vanilla a3f71e5a + Huihui 88c77651).
REFUSED_PROMPT_SETS = {
    "ffbac25e88cef6563776a1eed7d4b88854be2b3de153241103703d1d977987b2": "earlier FITQ prompts.jsonl overlaps calibration rows",
}

# Qwen4 ChatML framing tokens (verified against the FITQ prompt pool)
QWEN4_IM_START = 248045
QWEN4_IM_END = 248046
QWEN4_USER_TOK = 846
QWEN4_NL_TOK = 198


class OverlapError(ValueError):
    """Raised when evaluation prompts overlap calibration rows."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def enforce_prompts_pin(actual_sha: str, expect_sha: str | None, *, require_expect: bool = True) -> None:
    """Hash-pin the prompt pool: refuse a missing pin, a mismatch, or a known-overlapping pool."""
    for label, sha in (("prompts", actual_sha), ("expected prompts", expect_sha)):
        if sha in REFUSED_PROMPT_SETS:
            raise SystemExit(f"REFUSED: {label} sha256 {sha} is a superseded pool: {REFUSED_PROMPT_SETS[sha]}")
    if expect_sha is None:
        if require_expect:
            raise SystemExit("REFUSED: --expect-prompts-sha is required (frozen builds must hash-pin the prompt pool)")
        return
    if actual_sha != expect_sha:
        raise SystemExit(f"REFUSED: prompts sha256 {actual_sha} != expected {expect_sha}")


def extract_final_user_turn(
    ids: Sequence[int],
    *,
    im_start: int = QWEN4_IM_START,
    im_end: int = QWEN4_IM_END,
    user_tok: int = QWEN4_USER_TOK,
    nl_tok: int = QWEN4_NL_TOK,
) -> tuple[list[int], bool]:
    """Extract the final user turn between the last <|im_start|>user[\\n] and its <|im_end|>.

    Strips shared system prompts, tool schemas, chat-template framing, and synthetic multi-turn
    history (same rule as the quantisation-pool filter). If no ChatML user turn
    marker is present (e.g. raw or synthetic token sequences), returns (list(ids), False).
    """
    seq = [int(x) for x in ids]
    n = len(seq)
    for i in range(n - 2, -1, -1):
        if seq[i] == im_start and seq[i + 1] == user_tok:
            j = i + 2
            if j < n and seq[j] == nl_tok:
                j += 1
            e = j
            while e < n and seq[e] != im_end:
                e += 1
            return seq[j:e], True
    return seq, False


def _shingles(ids: Sequence[int], k: int = SHINGLE_K, *, stride: int = 1) -> set[tuple[int, ...]]:
    n = len(ids)
    if n < k:
        return set()
    step = max(1, int(stride))
    t = tuple(int(x) for x in ids)
    return {t[i : i + k] for i in range(0, n - k + 1, step)}


def _extract_calib_rows_and_shas(obj) -> tuple[list[list[int]], set[str], str | None]:
    rows: list[list[int]] = []
    shas: set[str] = set()
    rows_sha: str | None = None
    if isinstance(obj, dict) and "rows" in obj:
        if isinstance(obj.get("rows_sha256"), str) and obj["rows_sha256"]:
            rows_sha = obj["rows_sha256"]
        items = obj["rows"]
    else:
        items = obj
    if not isinstance(items, list):
        raise ValueError("calibration file must contain a list or {'rows': [...]}")
    for item in items:
        if isinstance(item, dict):
            if item.get("user_sha256"):
                shas.add(str(item["user_sha256"]))
            if item.get("ids"):
                rows.append([int(x) for x in item["ids"]])
        elif isinstance(item, list):
            rows.append([int(x) for x in item])
    return rows, shas, rows_sha


def load_calib_file_with_meta(path: str | Path) -> tuple[list[list[int]], set[str], dict]:
    p = Path(path)
    raw_bytes = p.read_bytes()
    file_sha = sha256_bytes(raw_bytes)
    stripped = raw_bytes.decode("utf-8").strip()
    if not stripped:
        meta = {"path": str(p), "file_sha256": file_sha, "rows_sha256": None, "rows": 0, "shas": 0}
        return [], set(), meta
    rows: list[list[int]]
    shas: set[str]
    rows_sha: str | None = None
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            rows, shas, rows_sha = _extract_calib_rows_and_shas(json.loads(stripped))
        except json.JSONDecodeError:
            items = [json.loads(line) for line in stripped.splitlines() if line.strip()]
            rows, shas, rows_sha = _extract_calib_rows_and_shas(items)
    else:
        items = [json.loads(line) for line in stripped.splitlines() if line.strip()]
        rows, shas, rows_sha = _extract_calib_rows_and_shas(items)
    meta = {
        "path": str(p),
        "file_sha256": file_sha,
        "rows_sha256": rows_sha,
        "rows": len(rows),
        "shas": len(shas),
    }
    return rows, shas, meta


def load_calib_file(path: str | Path) -> tuple[list[list[int]], set[str]]:
    rows, shas, _ = load_calib_file_with_meta(path)
    return rows, shas


def load_sha_list(path: str | Path) -> set[str]:
    out: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.add(s.split()[0])
    return out


def check_disjoint_from_calibration(
    pool: Sequence[dict],
    calib_rows: Sequence[Sequence[int]] = (),
    calib_shas: Iterable[str] = (),
    *,
    shingle_k: int = SHINGLE_K,
    max_shingle_jaccard: float = 0.05,
    strip_chat_template: bool = True,
) -> dict:
    """Assert zero overlap between held-out prompt pool and calibration rows.

    Refuses empty calibration inputs. Calibration-side shingles use stride 1 so an embedded copy at
    any token offset (including non-zero mod k) is caught. On the eval side, ChatML prompts are
    judged on their final user turn (stripping shared system/tool/history text).
    """
    bad_shas = set(calib_shas)
    calib_exact = {tuple(int(x) for x in r) for r in calib_rows if r}
    if not calib_exact and not bad_shas:
        raise ValueError("calibration inputs required: pass non-empty calib_rows and/or calib_shas")

    all_calib_shingles: set[tuple[int, ...]] = set()
    for r in calib_rows:
        if len(r) >= shingle_k:
            all_calib_shingles.update(_shingles(r, shingle_k, stride=1))

    sha_hits: list[str] = []
    exact_hits: list[str] = []
    shingle_hits: list[tuple[str, float]] = []
    stripped_count = 0
    max_overlap = 0.0
    for idx, row in enumerate(pool):
        pid = str(row.get("pid", row.get("key", idx)))
        usha = row.get("user_sha256")
        if usha and usha in bad_shas:
            sha_hits.append(pid)
        ids_t = tuple(int(x) for x in row["ids"])
        if ids_t in calib_exact:
            exact_hits.append(pid)
        if strip_chat_template:
            target_ids, stripped = extract_final_user_turn(ids_t)
        else:
            target_ids, stripped = list(ids_t), False
        if stripped:
            stripped_count += 1
        target_t = tuple(target_ids)
        if target_t and target_t != ids_t and target_t in calib_exact:
            exact_hits.append(pid)
        if all_calib_shingles and len(target_t) >= shingle_k:
            ps = _shingles(target_t, shingle_k, stride=1)
            if ps:
                overlap = len(ps & all_calib_shingles) / len(ps)
                if overlap > max_overlap:
                    max_overlap = overlap
                if overlap > max_shingle_jaccard:
                    shingle_hits.append((pid, round(overlap, 4)))

    if sha_hits or exact_hits or shingle_hits:
        shingle_hits.sort(key=lambda kv: -kv[1])
        parts = []
        if sha_hits:
            parts.append(f"{len(sha_hits)} user_sha256 match(es) (e.g. {sha_hits[:3]})")
        if exact_hits:
            parts.append(f"{len(exact_hits)} exact token-id match(es) (e.g. {exact_hits[:3]})")
        if shingle_hits:
            parts.append(
                f"{len(shingle_hits)}/{len(pool)} prompt(s) exceed {max_shingle_jaccard} "
                f"{shingle_k}-token shingle bar (max {max_overlap:.4f}, e.g. {shingle_hits[:5]})"
            )
        raise OverlapError("eval prompt pool overlaps calibration rows: " + "; ".join(parts))
    return {
        "checked_pool": len(pool),
        "calib_rows": len(calib_exact),
        "calib_shas": len(bad_shas),
        "shingle_k": shingle_k,
        "calib_stride": 1,
        "eval_scope": "final_user_turn" if strip_chat_template else "full_ids",
        "final_user_turn_extracted": stripped_count,
        "max_shingle_overlap": round(max_overlap, 6),
        "max_shingle_bar": max_shingle_jaccard,
        "exceeding_bar": 0,
        "overlaps": 0,
    }


def lcp(x: Sequence[int], y: Sequence[int], limit: int) -> int:
    n = min(len(x), len(y), limit)
    i = 0
    while i < n and x[i] == y[i]:
        i += 1
    return i


def select_stratified_tails(pool: Sequence[dict], n_tails: int, seed: int) -> list[int]:
    if n_tails > len(pool):
        raise ValueError(f"requested {n_tails} tails > pool size {len(pool)}")
    rng = random.Random(seed)
    bycat: dict[str, list[int]] = {}
    for i, r in enumerate(pool):
        bycat.setdefault(str(r.get("cat", "default")), []).append(i)
    for c in bycat:
        rng.shuffle(bycat[c])
    cats = sorted(bycat)
    tails: list[int] = []
    while len(tails) < n_tails:
        progressed = False
        for c in cats:
            if bycat[c] and len(tails) < n_tails:
                tails.append(bycat[c].pop())
                progressed = True
        if not progressed:
            break
    return tails


def build_corpus(
    pool: Sequence[dict],
    *,
    source_sha256: str,
    seed: int = DEFAULT_SEED,
    window: int = DEFAULT_WINDOW,
    n_tails: int = CONFIRM_ROWS,
    classes: Sequence[tuple[str, int, int]] = (("32k", 32768, CONFIRM_ROWS), ("131k", 131072, CONFIRM_ROWS)),
    max_lcp: int = DEFAULT_MAX_LCP,
    title: str = "LCTXKLD long-context corpus",
) -> dict:
    """Build a deterministic teacher-forced long-context corpus with prefix-cache isolation."""
    tails = select_stratified_tails(pool, n_tails, seed)
    tail_set = set(tails)
    filler_idx = [i for i in range(len(pool)) if i not in tail_set]
    if not filler_idx:
        raise ValueError(f"no filler prompts left after reserving {n_tails} tails from {len(pool)} pool rows")
    for t in tails:
        if len(pool[t]["ids"]) <= window + 16:
            raise ValueError(f"tail {t} length {len(pool[t]['ids'])} too short for window {window}")

    width = 3 if n_tails >= 100 else 2
    rows: list[dict] = []

    def add(cls: str, pid: str, ids: list[int], tail_pos: int, t_idx: int) -> None:
        rows.append({
            "i": len(rows),
            "pid": pid,
            "cat": cls,
            "think": "na",
            "tail": tail_pos,
            "tail_pool_index": t_idx,
            "tail_cat": pool[t_idx].get("cat", "default"),
            "tail_src": pool[t_idx].get("src", "unknown"),
            "tail_key": pool[t_idx].get("key", str(t_idx)),
            "n": len(ids),
            "score_from": len(ids) - window,
            "ids": ids,
        })

    for k, t in enumerate(tails):
        add("ctrl", f"ctrl-t{k:0{width}d}", list(pool[t]["ids"]), k, t)

    for name, total_len, n_rows in classes:
        if n_rows > len(tails):
            raise ValueError(f"class {name} wants {n_rows} rows > {len(tails)} tails")
        for k in range(n_rows):
            t = tails[k]
            tail_ids = list(pool[t]["ids"])
            need = total_len - len(tail_ids)
            if need <= 0:
                raise ValueError(f"class {name} total_len {total_len} <= tail {t} length {len(tail_ids)}")
            chosen: list[int] | None = None
            for salt in range(400):
                r2 = random.Random(f"{seed}|{name}|{k}|{salt}")
                order = list(filler_idx)
                r2.shuffle(order)
                first_len = len(pool[order[0]]["ids"])
                # Non-zero deterministic slice offset into the first filler prompt avoids
                # Pigeonhole prefix collisions when n_rows > len(filler_idx).
                start_off = r2.randrange(0, max(1, first_len - 32))
                fill: list[int] = []
                j = 0
                while len(fill) < need + start_off:
                    fill.extend(pool[order[j % len(order)]]["ids"])
                    j += 1
                ids = fill[start_off : start_off + need] + tail_ids
                if all(lcp(ids, r["ids"], max_lcp + 1) <= max_lcp for r in rows):
                    chosen = ids
                    break
            if chosen is None:
                raise RuntimeError(f"no filler shuffle of {name} row {k} avoids shared prefix > {max_lcp}")
            assert len(chosen) == total_len
            add(name, f"{name}-t{k:0{width}d}", chosen, k, t)

    worst = 0
    for x in range(len(rows)):
        for y in range(x + 1, len(rows)):
            c = lcp(rows[x]["ids"], rows[y]["ids"], max_lcp + 1)
            if c > worst:
                worst = c
            if c > max_lcp:
                raise RuntimeError(f"rows {rows[x]['pid']} / {rows[y]['pid']} share a {c}-token prefix > {max_lcp}")

    return {
        "title": title,
        "schema": "lctx-corpus/2",
        "seed": seed,
        "window": window,
        "source_prompts_sha256": source_sha256,
        "tails_pool_index": tails,
        "filler_pool_index": filler_idx,
        "max_pairwise_lcp": worst,
        "classes": {c: sum(1 for r in rows if r["cat"] == c) for c in dict.fromkeys(r["cat"] for r in rows)},
        "rows": rows,
    }


def _slice_corpus(parent: dict, parent_sha: str, keep_rows: list[dict], *, title: str, role: str) -> dict:
    reindexed = [dict(r, i=idx) for idx, r in enumerate(keep_rows)]
    tails_used = sorted({int(r["tail_pool_index"]) for r in reindexed if "tail_pool_index" in r})
    return {
        "title": title,
        "schema": "lctx-corpus/2",
        "role": role,
        "parent_153_sha256": parent_sha,
        "seed": parent["seed"],
        "window": parent["window"],
        "source_prompts_sha256": parent["source_prompts_sha256"],
        "tails_pool_index": tails_used,
        "filler_pool_index": list(parent["filler_pool_index"]),
        "max_pairwise_lcp": parent["max_pairwise_lcp"],
        "classes": {c: sum(1 for r in reindexed if r["cat"] == c) for c in dict.fromkeys(r["cat"] for r in reindexed)},
        "rows": reindexed,
    }


def serialize_corpus(doc: dict) -> bytes:
    return (json.dumps(doc, separators=(",", ":")) + "\n").encode("utf-8")


def build_r4_bundle(
    pool: Sequence[dict],
    *,
    source_sha256: str,
    seed: int = DEFAULT_SEED,
    window: int = DEFAULT_WINDOW,
    len_32k: int = 32768,
    len_131k: int = 131072,
    screen_rows: int = SCREEN_ROWS,
    confirm_rows: int = CONFIRM_ROWS,
    max_lcp: int = DEFAULT_MAX_LCP,
) -> dict[str, tuple[dict, str]]:
    """Build frozen R4 corpora: confirm_153, screen_72 (prefix), expand_81 (disjoint delta), sentinel_2."""
    if not (2 <= screen_rows < confirm_rows):
        raise ValueError(f"need 2 <= screen_rows < confirm_rows, got {screen_rows}, {confirm_rows}")
    c153 = build_corpus(
        pool,
        source_sha256=source_sha256,
        seed=seed,
        window=window,
        n_tails=confirm_rows,
        classes=(("32k", len_32k, confirm_rows), ("131k", len_131k, confirm_rows)),
        max_lcp=max_lcp,
        title=f"LCTXKLD R4 confirm corpus ({confirm_rows} rows/class)",
    )
    c153_sha = sha256_bytes(serialize_corpus(c153))

    r72 = [r for r in c153["rows"] if int(r["tail"]) < screen_rows]
    r81 = [r for r in c153["rows"] if int(r["tail"]) >= screen_rows]
    c72 = _slice_corpus(
        c153, c153_sha, r72,
        title=f"LCTXKLD R4 screen corpus ({screen_rows} rows/class, prefix of {confirm_rows})",
        role="screen",
    )
    c81 = _slice_corpus(
        c153, c153_sha, r81,
        title=f"LCTXKLD R4 expansion delta ({confirm_rows - screen_rows} rows/class, disjoint from screen)",
        role="expand_delta",
    )
    sentinel_rows = [
        next(r for r in c72["rows"] if r["cat"] == "32k" and int(r["tail"]) == 0),
        next(r for r in c72["rows"] if r["cat"] == "131k" and int(r["tail"]) == 0),
    ]
    csent = _slice_corpus(
        c153, c153_sha, sentinel_rows,
        title="LCTXKLD R4 determinism sentinel (2 rows: 32k-t000 + 131k-t000, exact)",
        role="sentinel",
    )
    return {
        "confirm_153": (c153, c153_sha),
        "screen_72": (c72, sha256_bytes(serialize_corpus(c72))),
        "expand_81": (c81, sha256_bytes(serialize_corpus(c81))),
        "sentinel_2": (csent, sha256_bytes(serialize_corpus(csent))),
    }


def bundle_manifest(
    bundle: dict[str, tuple[dict, str]],
    names: dict[str, str],
    *,
    source_sha256: str,
    pool_rows: int,
    seed: int,
    window: int,
    max_lcp: int,
    calibration_inputs: dict,
    disjoint_check: dict,
) -> dict:
    """manifest.json for a frozen R4 bundle (the verdict reads it; see lctx_verdict.load_bundle_manifest).

    Records the prompt-pool size and the filler count: the 131k rows are built from the non-tail pool
    prompts only, so a small filler set makes those rows less independent than the row-cluster
    bootstrap assumes (39 fillers on the old pool, 135 on the 288-prompt pool).
    """
    c153 = bundle["confirm_153"][0]
    manifest = {
        "schema": "lctx-corpus-bundle/1",
        "source_prompts_sha256": source_sha256,
        "source_prompts_rows": int(pool_rows),
        "filler_prompts": len(c153["filler_pool_index"]),
        "seed": seed,
        "window": window,
        "max_lcp": max_lcp,
        "calibration_inputs": calibration_inputs,
        "disjoint_check": disjoint_check,
        "files": {},
    }
    for key, (doc, digest) in bundle.items():
        manifest["files"][key] = {
            "file": names[key],
            "sha256": digest,
            "rows": len(doc["rows"]),
            "classes": doc["classes"],
            "max_pairwise_lcp": doc["max_pairwise_lcp"],
        }
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", help="single-corpus output JSON (legacy mode)")
    ap.add_argument("--r4-bundle-dir", help="write frozen 72/81/153/sentinel2 corpora + manifest.json into DIR")
    ap.add_argument("--expect-prompts-sha", help="refuse if prompts.jsonl sha256 does not match")
    ap.add_argument("--calib-rows", action="append", default=[], help="calibration rows.json/jsonl to assert disjointness (required)")
    ap.add_argument("--exclude-sha256", action="append", default=[], help="calibration user_sha256 list to assert disjointness")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--tails", type=int, default=SCREEN_ROWS)
    ap.add_argument("--screen-rows", type=int, default=SCREEN_ROWS)
    ap.add_argument("--confirm-rows", type=int, default=CONFIRM_ROWS)
    ap.add_argument("--class", dest="classes", action="append", default=[], help="name:total_len:n_rows (legacy mode)")
    ap.add_argument("--max-lcp", type=int, default=DEFAULT_MAX_LCP)
    a = ap.parse_args(argv)

    if not a.calib_rows and not a.exclude_sha256:
        raise SystemExit(
            "REFUSED: calibration inputs required (--calib-rows and/or --exclude-sha256); "
            "refusing to build an unchecked corpus"
        )

    raw = Path(a.prompts).read_bytes()
    psha = sha256_bytes(raw)
    enforce_prompts_pin(psha, a.expect_prompts_sha, require_expect=bool(a.r4_bundle_dir))
    pool = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]

    calib_rows: list[list[int]] = []
    calib_shas: set[str] = set()
    calib_rows_meta: list[dict] = []
    exclude_sha_meta: list[dict] = []
    for p in a.calib_rows:
        r, s, meta = load_calib_file_with_meta(p)
        calib_rows.extend(r)
        calib_shas.update(s)
        calib_rows_meta.append(meta)
    for p in a.exclude_sha256:
        s = load_sha_list(p)
        calib_shas.update(s)
        exclude_sha_meta.append({
            "path": str(p),
            "file_sha256": sha256_bytes(Path(p).read_bytes()),
            "shas": len(s),
        })
    if not calib_rows and not calib_shas:
        raise SystemExit("REFUSED: calibration inputs yielded 0 rows and 0 hashes")

    disjoint_info = check_disjoint_from_calibration(pool, calib_rows, calib_shas)
    calib_inputs_manifest = {
        "calib_rows_files": calib_rows_meta,
        "exclude_sha256_files": exclude_sha_meta,
    }

    if a.r4_bundle_dir:
        out_dir = Path(a.r4_bundle_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        bundle = build_r4_bundle(
            pool,
            source_sha256=psha,
            seed=a.seed,
            window=a.window,
            screen_rows=a.screen_rows,
            confirm_rows=a.confirm_rows,
            max_lcp=a.max_lcp,
        )
        names = {
            "screen_72": f"lctx-corpus-{a.screen_rows}.json",
            "expand_81": f"lctx-corpus-expand{a.confirm_rows - a.screen_rows}.json",
            "confirm_153": f"lctx-corpus-{a.confirm_rows}.json",
            "sentinel_2": "lctx-corpus-sentinel2.json",
        }
        manifest = bundle_manifest(
            bundle,
            names,
            source_sha256=psha,
            pool_rows=len(pool),
            seed=a.seed,
            window=a.window,
            max_lcp=a.max_lcp,
            calibration_inputs=calib_inputs_manifest,
            disjoint_check=disjoint_info,
        )
        for key, (doc, _digest) in bundle.items():
            (out_dir / names[key]).write_bytes(serialize_corpus(doc))
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(
            f"R4 CORPUS BUNDLE written to {out_dir} "
            f"(153 sha {bundle['confirm_153'][1][:12]}, 72 sha {bundle['screen_72'][1][:12]}, "
            f"calib_files {len(calib_rows_meta) + len(exclude_sha_meta)}, "
            f"max_shingle_overlap {disjoint_info['max_shingle_overlap']:.4f}, exceeding 0)"
        )
        return 0

    if not a.out:
        ap.error("pass either --r4-bundle-dir or --out")
    cls_specs = []
    for spec in a.classes:
        name, L, n = spec.split(":")
        cls_specs.append((name, int(L), int(n)))
    doc = build_corpus(
        pool,
        source_sha256=psha,
        seed=a.seed,
        window=a.window,
        n_tails=a.tails,
        classes=cls_specs,
        max_lcp=a.max_lcp,
    )
    data = serialize_corpus(doc)
    Path(a.out).write_bytes(data)
    print(
        f"LCTX CORPUS rows {len(doc['rows'])} classes {doc['classes']} window {a.window} "
        f"scored positions {a.window * len(doc['rows'])} max pairwise lcp {doc['max_pairwise_lcp']} "
        f"sha256 {sha256_bytes(data)[:12]} out {a.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
