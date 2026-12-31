# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""Every written profile against the calculation (gpu_plan.py), one line per difference.

    python tools/merlin/gpu_plan_compare.py            # all differences and a count per group
    python tools/merlin/gpu_plan_compare.py --check    # only what must never be: a calculated pool above one that was read

The pool is compared in the profile's own layout, split and number of requests."""

from __future__ import annotations

import argparse
from collections import Counter

import gpu_facts as F
import gpu_plan as G
import muse_rows as M
import nemochonk_gpus as NG
import registry as R

# Profiles whose pool ran on such cards though they aren't marked tested: by users, or by us on cards limited to that size.
READ_ELSEWHERE = {"fn-qwen4-35b-2x20g-sm86", "hy4flash-octo-3090", "nemochonk-sm86-24g-x8-tp4pp2", "nemochonk-sm86-24g-x8-tp2pp4",
                  "nemochonk-sm86-20g-x4-tp2pp2", "nemochonk-sm86-20g-x4-tp2pp2-nop2p", "nemochonk-sm86-24g-x3-tp1pp3", "27b-tp2-sm86-20g",
                  "27b-tp4-sm86-20g", "fn-quad-24g-sm89-pp4", "fn-qwen4-35b-sm80-24g-x2-tp2"}
# Profiles that differ from the plain ones by something the facts don't hold.
SPECIAL = {"fn-quad-20g": "keeps rarely used experts in host RAM", "hy4flash-quad-3090-1m": "a second KV pool for 1M",
           "hy4.1flash-quad-3090-1m": "a second KV pool for 1M",
           "inkling2-mini-tp1-spec-3090": "one request, small chunk", "inkling2-mini-tp1-262k": "one request, no drafter"}


def family(model: str, p: dict) -> str:
    return "qwen4-35b-a3b" if model == "flash-next" and "qwen4-35b" in p["id"] else model


def was_read(p: dict) -> bool:
    return p["status"] in ("tested", "testing") or p["id"] in READ_ELSEWHERE


def card_gib(p: dict) -> float:
    if NG.is_row(p):
        return NG.sized_for_mib(p) / 1024
    gib = p["serve"].get("pin_vram_gib") or p["match"]["vram_gib"]
    return 39.5 if gib == 40 and p["id"].startswith("fn-") else gib  # what those profiles count for an A100 40 GB


def differences(model: str, p: dict) -> list[tuple[str, str]]:
    """(group, text) of one profile."""
    m, lay, pin = p["match"], p.get("layout") or {}, p["serve"]["kv_cache_memory"]
    tp, pp = lay.get("tp") or p["serve"]["tensor_parallel"], lay.get("pp") or 1
    if model == "muse-glimmer":
        plain = M.size(m["vram_gib"], tp, tuple(lay["partition"]) or (M.LAYERS,))
        got = plain[1] - (M.muse_speed.graph_mib(p["serve"].get("speed_switches") or {}) << 20) if plain else 0
        return _pool(p, got, max(M.block_bytes(tuple(lay["partition"]) or (M.LAYERS,), tp)))
    name, gib, cls = family(model, p), card_gib(p), m["vram_gib"]
    f, out = F.FACTS[name], []
    split = tuple(lay.get("partition") or (int(x) for x in (p["serve"].get("pp_partition") or "").split(",") if x)) or None
    if split is None and pp > 1:
        split = {2: (21, 19)}.get(pp) if model == "nemochonk" else None
    seats = p["serve"].get("max_num_seqs") or f.seats
    few = f.few is not None and "tight-memory settings" in p["title"]
    fit = G.pool(f, gib, tp, pp, split or (f.layers,), seats, few, cls)
    out += _pool(p, fit[0] if fit else 0, max(*f.block(tp, split or (f.layers,)), 8 << 20))
    best = G.plan(name, m["cards"], gib, m["p2p"] != "off", cls=cls)
    if best is None:
        out.append(("doesn't fit by the calculation", "refused, the profile starts"))
        return out
    if (best.tp, best.pp) != (tp, pp):
        out.append(("other layout", f"TP{tp} x PP{pp}, calculated TP{best.tp} x PP{best.pp}"))
    elif split and best.split != split and pp > 1:
        out.append(("other split", f"{split}, calculated {best.split}"))
    if best.seats != seats:
        out.append(("other number of requests", f"{seats}, calculated {best.seats}"))
    context = p["serve"].get("max_model_len")
    if context and context != best.context:
        out.append(("other context", f"{context:,}, calculated {best.context:,}"))
    return out


def _pool(p: dict, got: int, block: int) -> list[tuple[str, str]]:
    pin = p["serve"]["kv_cache_memory"]
    text = f"{pin / F.GIB:.2f} GiB, calculated {got / F.GIB:.2f} ({(got - pin) / F.GIB:+.2f})"
    why = next((w for k, w in SPECIAL.items() if p["id"].startswith(k)), None)
    if got > pin and was_read(p):
        return [("POOL ABOVE A READING", text)]
    if why and abs(got - pin) > block:
        return [("special case", f"{text}: {why}")]
    if got - pin > block:
        return [("pool larger than the profile's, nothing read there", text)]
    if pin - got > block:
        return [("pool smaller than one that was read" if was_read(p) else "pool smaller than the profile's, nothing read there", text)]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Every written GPU profile against the calculation")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    count, same, total, lines = Counter(), 0, 0, []
    for model in ("flash-next", "27b", "svl", "ornith", "hy4flash", "inkling2-mini", "nemochonk", "muse-glimmer"):
        for p in R.load_registry(model)["profiles"]:
            found = differences(model, p)
            total, same = total + 1, same + (not found)
            for group, text in found:
                count[group] += 1
                lines.append((group, f"{p['id']:44} {'read' if was_read(p) else 'calc'}  {group}: {text}"))
    bad = [text for group, text in lines if group == "POOL ABOVE A READING"]
    print("\n".join(bad if a.check else [text for _, text in lines]))
    print(f"{total} profiles, {same} without a difference, {len(bad)} calculated pools above a reading")
    if not a.check:
        print("\n".join(f"{n:5}  {group}" for group, n in count.most_common()))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
