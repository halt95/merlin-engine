#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 halt95 (Merlin modifications)
"""The NemoChonk table in docs/merlin/hardware-profiles.md, rendered from profiles/nemochonk.json.

``python tools/merlin/nemochonk_matrix.py`` prints it; ``--write`` replaces the block in the document.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "tools/merlin/profiles/nemochonk.json"
DOC = ROOT / "docs/merlin/hardware-profiles.md"
BEGIN = "<!-- BEGIN nemochonk (generated: tools/merlin/nemochonk_matrix.py --write) -->\n"
END = "<!-- END nemochonk -->"
CONTEXT = {1048576: "1M", 524288: "512K", 262144: "262K", 131072: "131K", 65536: "64K", 32768: "32K"}
NOTE_PREFIX = "Table note: "  # a row note that starts with this is shown in the table's Note column (tests/merlin_cpu/nemochonk_rows_gen.py writes them)
LAYOUT = {(1, 1): "TP1", (2, 1): "TP2", (1, 3): "TP1 x PP3", (1, 4): "TP1 x PP4", (2, 2): "TP2 x PP2 + EP", (2, 4): "TP2 x PP4 + EP", (4, 2): "TP4 x PP2 + EP"}


def _pool(p):
    if p is None:
        return "no row"
    s = p["serve"]
    return f"~{p['capacity']['pool_tokens'] / 1e6:.2f}M, {CONTEXT[s['max_model_len']]}"


def _status(p):
    return p["status"]  # the registry's own field: nothing here marks a row tested


def _note(rows):
    notes = []
    for p in rows:
        for n in p.get("notes", []):
            if n.startswith(NOTE_PREFIX) and n[len(NOTE_PREFIX):] not in notes:
                notes.append(n[len(NOTE_PREFIX):])
    return " ".join(notes)


def render(reg):
    by_id = {p["id"]: p for p in reg["profiles"]}
    groups = {}
    for p in reg["profiles"]:
        if "kv_blocks" not in p["serve"]:
            continue  # the two rows written by hand: the document's own lines describe them
        m, lay = p["match"], p["layout"]
        key = (m["cards"], m["vram_gib"], m["arch"][0], lay["tp"], lay["pp"])
        groups.setdefault(key, {})[m["p2p"]] = p
    out = ["| Cards | Layout | Requests at once | Status | Pool (tokens) and context, P2P on | P2P off | Profile | Note |", "|---|---|---|---|---|---|---|---|"]
    for (cards, gb, arch, tp, pp), rows in sorted(groups.items()):
        first = rows.get("on") or rows.get("any") or rows["off"]
        found = re.search(r"sm_\d+ \((.*?)\), TP\d", first["title"])
        named = re.sub(r" \([\d,]+ MiB.*$", "", found[1]).replace(" (the measured card)", "") if found else "RTX 3090"
        off = "one card, not needed" if "any" in rows else _pool(rows.get("off"))
        hand = len(rows) == 1 and "off" in rows  # the P2P-on row is the hand-written default row
        on = _pool(rows.get("on") or rows.get("any")) if not hand else "see the 4 x RTX 3090 row"
        seats = first["serve"]["max_num_seqs"]
        modes = {"on": rows.get("on") or rows.get("any")} if not hand else {"on": by_id["nemochonk-pp2tp2-3090"]}
        if "off" in rows:
            modes["off"] = rows["off"]
        states = {k: _status(v) for k, v in modes.items() if v}
        status = next(iter(states.values())) if len(set(states.values())) == 1 else ", ".join(f"P2P {k}: {v}" for k, v in states.items())
        note = _note([v for v in modes.values() if v])
        out.append(f"| {cards} x {gb} GB {arch} ({named}) | {LAYOUT[tp, pp]} | {seats} | {status} | {on} | {off} | `{first['id']}` | {note} |")
    return "\n".join(out) + "\n"


def main(write):
    text = render(json.loads(PROFILES.read_text(encoding="utf-8")))
    if not write:
        sys.stdout.write(text)
        return
    doc = DOC.read_text(encoding="utf-8")
    head, rest = doc.split(BEGIN, 1)
    with open(DOC, "w", encoding="utf-8", newline="\n") as f:
        f.write(head + BEGIN + text + END + rest.split(END, 1)[1])


if __name__ == "__main__":
    main("--write" in sys.argv)
