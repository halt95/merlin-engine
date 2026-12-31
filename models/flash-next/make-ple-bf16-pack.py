#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Repack Qwen3.8-Flash-Next's own BF16 PLE table into the Flash-Next family's BF16 PLE pack.

The table is 128 tensors ``<prefix>.shard_N.weight`` BF16 [rows,160] (102,400,491,520 data bytes = 95.37 GiB) in the
base checkpoint's shards. It becomes ``--files`` pack shards ``model-plebf16-0000I-of-0000M.safetensors`` (table shards in
order, the same number per file), the manifest ``ple-bf16-pack.json`` and the checksum list ``ple-bf16-pack.sha256``
(commit it as models/flash-next/ple-bf16-pack.sha256). Tensor bytes are copied unchanged, so nothing is lost and the same
table gives byte-identical files on any host.

DRY RUN IS THE DEFAULT: headers are read and checked, the plan is printed, nothing is written. ``--build`` writes. Every
file is written as ``<name>.partial`` and renamed when complete. CPU only; 64 MiB blocks.

Checks (all must pass, else exit 1 before anything is written):
  1. the source holds each of the 128 shards exactly once, BF16 [rows,160], with valid, non-overlapping data offsets;
  2. with ``--base DIR`` (an FP8 Flash-Next family checkpoint): every shard has the rows of the base's FP8 shard;
  3. with ``--prove-fp8 N`` (needs --base and numpy): in N evenly spaced blocks of 4,096 rows per shard (0 = every row), each
     FP8 value of the base is a nearest FP8 value of the source's BF16 one under the base's global scale. So the pack is
     the table that FP8 one was rounded from; a table of another model, a wrong scale or a changed row fails here.

    make-ple-bf16-pack.py --src FILE|DIR [--base DIR [--prove-fp8 N]] [--build --out DIR] [--files M]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import struct
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("make_ple_int6_pack", Path(__file__).resolve().parent / "make-ple-int6-pack.py")
I6 = importlib.util.module_from_spec(_spec)  # the INT6 maker: safetensors header, source check and copy loop
_spec.loader.exec_module(I6)
P = I6.P
SPEC = P.PACKS["bf16"]
SUMS = Path(SPEC.list_path).name
ROW = P.NGRAM_WIDTH * 2
BLOCK_ROWS = 4096


def base_shards(base: Path, prefix: str, recs: list[dict]) -> tuple[dict[int, tuple[Path, int]], float | None, list[str]]:
    """({shard: (file, absolute offset of its FP8 rows)}, the global scale, the failures) of the base's FP8 table."""
    idx = json.loads((base / P.INDEX).read_text(encoding="utf-8"))["weight_map"]
    heads: dict[str, tuple[int, dict]] = {}
    at, fails = {}, []

    def entry(k: str) -> tuple[Path, int, dict] | None:
        f = idx.get(k)
        if f is None or not f.startswith(P.FP8_SHARD_PREFIX):
            fails.append(f"the base maps {k} to {f}, expected a {P.FP8_SHARD_PREFIX}* shard")
            return None
        if f not in heads:
            heads[f] = I6.header(base / f)
        start, h = heads[f]
        if k not in h:
            fails.append(f"{base / f} has no {k}, which the base index names")
            return None
        return base / f, start + h[k]["data_offsets"][0], h[k]

    for r in recs:
        got = entry(f"{prefix}.shard_{r['n']}.weight")
        if got is None:
            continue
        if got[2]["dtype"] != "F8_E4M3" or got[2]["shape"] != [r["rows"], P.NGRAM_WIDTH]:
            fails.append(f"shard {r['n']}: the base has {got[2]['dtype']}{got[2]['shape']}, the BF16 table {r['rows']} rows")
            continue
        at[r["n"]] = got[:2]
    keys = [k for k, f in idx.items() if f.startswith(P.FP8_SHARD_PREFIX) and k.endswith("weight_scale")]
    if len(keys) != 1:
        fails.append(f"the base has {len(keys)} PLE weight_scale tensors, expected 1")
        return at, None, fails
    got = entry(keys[0])
    if got is None:
        return at, None, fails
    path, off, h = got
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(4)
    if h["dtype"] == "F32":
        scale = struct.unpack("<f", raw[:4])[0]
    elif h["dtype"] == "BF16":
        scale = struct.unpack("<f", b"\0\0" + raw[:2])[0]
    else:
        fails.append(f"{keys[0]} is {h['dtype']}, expected F32 or BF16")
        return at, None, fails
    if not 0 < scale < float("inf"):
        fails.append(f"{keys[0]} is {scale}, not a usable scale")
        return at, None, fails
    return at, scale, fails


def prove_fp8(recs: list[dict], at: dict[int, tuple[Path, int]], scale: float, blocks: int) -> tuple[int, list[str]]:
    """(rows compared, the failures): each FP8 value is a nearest E4M3 value of the BF16 one divided by ``scale``. The
    slack (2^-7 of the value) covers a quotient that was itself rounded to BF16 before the cast."""
    import numpy as np

    code = np.arange(256)
    exp, man = (code >> 3) & 15, code & 7
    lut = np.where(exp == 0, man * 2.0**-9, (8 + man) * 2.0 ** (exp - 10.0)).astype(np.float32)
    lut[(code & 127) == 127] = np.nan
    grid = lut[:127].copy()  # the non-negative values, ascending
    lut = np.where(code & 128, -lut, lut).astype(np.float32)
    seen, fails = 0, []
    for r in recs:
        rows = r["rows"]
        n = -(-rows // BLOCK_ROWS)
        picks = range(n) if blocks == 0 or blocks >= n else sorted({i * (n - 1) // max(1, blocks - 1) for i in range(blocks)})
        path, off = at[r["n"]]
        with open(r["path"], "rb") as fb, open(path, "rb") as f8:
            for p in picks:
                r0 = p * BLOCK_ROWS
                k = min(BLOCK_ROWS, rows - r0)
                fb.seek(r["start"] + r["bf16"][0] + r0 * ROW)
                f8.seek(off + r0 * P.NGRAM_WIDTH)
                raw, got = fb.read(k * ROW), f8.read(k * P.NGRAM_WIDTH)
                if len(raw) != k * ROW or len(got) != k * P.NGRAM_WIDTH:
                    return seen, [*fails, f"shard {r['n']}: short read at row {r0}"]
                x = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32) / np.float32(scale)
                q = lut[np.frombuffer(got, np.uint8)]
                a = np.abs(x)
                hi = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
                best = np.minimum(np.abs(a - grid[hi - 1]), np.abs(grid[hi] - a))
                # finite on both sides: an infinite x would compare inf <= inf
                ok = np.isfinite(x) & np.isfinite(q) & (np.abs(q - x) <= best + a * 2.0**-7)
                seen += k
                if not ok.all():
                    bad = int(np.flatnonzero(~ok)[0])
                    fails.append(f"shard {r['n']} row {r0 + bad // P.NGRAM_WIDTH}: BF16 / scale {x[bad]:.6g}, the base's FP8 value is "
                                 f"{q[bad]:.6g} ({int((~ok).sum())} of {ok.size} values in this block): not the table the base was made from")
                    break
        if len(fails) >= 3:
            break
    return seen, fails


def file_header(group: list[dict], prefix: str) -> tuple[bytes, list[tuple[dict, str, int, int]]]:
    """The safetensors header (fixed key order, the data on a 64-byte boundary) and the copy plan for I6.write_file."""
    meta: dict = {"__metadata__": {"format": "pt", "merlin_ple_pack": SPEC.dtype}}
    copies, off = [], 0
    for r in group:
        a, b = r["bf16"]
        meta[f"{prefix}.shard_{r['n']}.weight"] = {"dtype": "BF16", "shape": [r["rows"], P.NGRAM_WIDTH], "data_offsets": [off, off + b - a]}
        copies.append(({"path": r["path"], "start": r["start"]}, "weight", a, b))  # no "bf16" key: copied, not quantised
        off += b - a
    raw = json.dumps(meta, separators=(",", ":")).encode()
    raw += b" " * (-(8 + len(raw)) % 64)  # 320-byte rows on cache lines when the file is mapped (--ple-store disk)
    return struct.pack("<Q", len(raw)) + raw, copies


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="the BF16 table: a safetensors file, or a folder of them (the base checkpoint)")
    ap.add_argument("--base", help="an FP8 Flash-Next family checkpoint to check the rows against (recommended)")
    ap.add_argument("--prove-fp8", type=int, metavar="N", help="compare N blocks of 4,096 rows per shard with the base's FP8 values (0 = all)")
    ap.add_argument("--build", action="store_true", help="write the pack (default: dry run, nothing written)")
    ap.add_argument("--out", help="the pack folder to create (must be missing or empty); required with --build")
    ap.add_argument("--files", type=int, default=16, help="pack shard files (default 16: 8 table shards, ~6 GiB each)")
    ap.add_argument("--prefix", default=P.NGRAM_PREFIX, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.files < 1:
        ap.error("--files takes a whole number >= 1")
    if args.prove_fp8 is not None and (args.prove_fp8 < 0 or not args.base):
        ap.error("--prove-fp8 takes a whole number >= 0 and needs --base")
    if args.build and not args.out:
        ap.error("--build needs --out DIR")
    prefix = args.prefix
    recs, fails = I6.check_bf16(Path(args.src), prefix, P.NGRAM_SHARDS)
    proved = 0
    if args.base and not fails:
        at, scale, fails = base_shards(Path(args.base), prefix, recs)
        if args.prove_fp8 is not None and not fails:
            proved, fails = prove_fp8(recs, at, scale, args.prove_fp8)
    groups = I6.plan_files(recs, args.files) if not fails else []
    names = [SPEC.shard_prefix + f"{i + 1:05d}-of-{len(groups):05d}.safetensors" for i in range(len(groups))]
    data = sum(r["rows"] * ROW for r in recs)
    report = {"src": args.src, "shards": len(recs), "data_bytes": data, "data_gib": round(data / (1 << 30), 2),
              "fp8_rows_proved": proved, "files": {n: [g[0]["n"], g[-1]["n"]] for n, g in zip(names, groups)}, "fails": fails,
              "dry_run": not args.build}
    if fails or not args.build:
        print(json.dumps(report, indent=1))
        return 1 if fails else 0
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"make-ple-bf16-pack: {out} is not empty; nothing written", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    sums, weight_map = {}, {}
    for name, group in zip(names, groups):
        head, copies = file_header(group, prefix)
        print(f"writing {name}: table shards {group[0]['n']}..{group[-1]['n']}", flush=True)
        sums[name] = I6.write_file(out / name, head, copies)
        weight_map.update({f"{prefix}.shard_{r['n']}.weight": name for r in group})
    manifest = {"format": P.PACK_FORMAT, "ple_embedding_dtype": SPEC.dtype, "prefix": prefix, "shards": len(recs),
                "rows": [r["rows"] for r in recs], "replaces": P.FP8_SHARD_PREFIX + "*",
                "source": "the BF16 PLE table of Qwen3.8-Flash-Next, copied unchanged", "weight_map": dict(sorted(weight_map.items()))}
    (out / SPEC.manifest).write_bytes((json.dumps(manifest, indent=1) + "\n").encode())
    sums[SPEC.manifest] = P.sha256_file(out / SPEC.manifest)
    lines = [f"# SHA-256 of the {len(sums)} files of the Flash-Next family BF16 PLE pack ({data} table bytes);",
             "# built by models/flash-next/make-ple-bf16-pack.py; run 'sha256sum -c' inside the pack folder."]
    lines += [f"{h}  {n}" for n, h in sorted(sums.items())]
    (out / SUMS).write_bytes(("\n".join(lines) + "\n").encode())
    total = sum((out / n).stat().st_size for n in sums)
    report.update(out=str(out), written_bytes=total, list=str(out / SUMS))
    print(json.dumps(report, indent=1))
    print(f"commit {out / SUMS} as {SPEC.list_path} and set ple_packs.bf16 files/bytes = {len(sums)}/{total} in "
          "release/download-sizes.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
