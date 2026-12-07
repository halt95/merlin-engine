#!/usr/bin/env python3
"""Writes docs/images/prefill.svg (the README cold-prefill chart) in the house style of docs/images/decode.svg: the same
canvas, header text, order (Qwen4 first), rows and three bars per row; only the bars, scale and title differ.

    python benchmarks/2026-12-06/charts/gen_decode_svg.py [repo root]    # first: prefill.svg takes its layout from decode.svg
    python benchmarks/2026-12-06/charts/gen_prefill_svg.py [repo root]

Bars: cold prefill tok/s at 32K, ~130K and 262K (261,888 tokens). A missing measurement is simply no bar.
Source (the same rule as the decode chart: each model's newest bench card, the row the decode chart reads):
  32K and ~130K = prompt tokens / TTFT of the single-stream decode ladder row (every send a cold prefill; thinking on);
  262K = the card's cold-prefill row (261,888 tokens / cold TTFT).
Qwen4-35B-A3B (3.0.2.5 card): 32K = section 4 cold 32K prompt; 262K = section 4 (261,888 / 35.13 s two cards, 18.23 s four
cards). Its ladder TTFT at 32K and 128K is a warm-prefix send, so the ~130K cold read is not measured: no bar.
Older cards measured the ladder at 4K, 32K (some), ~130K and 262K, so a model without a 32K ladder row has no 32K bar."""
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
SRC = ROOT / "docs/images/decode.svg"
OUT = ROOT / "docs/images/prefill.svg"
X0, XEND, VMAX = 428.0, 1160.0, 16000.0
SC = (XEND - X0) / VMAX
COLS = ["#3f4fa8", "#6f7fe8", "#b9a4ff"]
TICKS = [0, 4000, 8000, 12000, 16000]

# (model, gpus) -> [32K, ~130K, 262K]; a number = tok/s as printed on the card, (tokens, TTFT s) = tokens / TTFT, None = no bar
DATA = {
    ("Qwen4-35B-A3B", "2"): [9004, None, 7455],                        # 3.0.2.5 card s.4
    ("Qwen4-35B-A3B", "4"): [15040, None, 14366],
    ("Flash-Next", "4"): [None, (130386, 18.48), 6818],                # 3.0.2.3 card
    ("Swift1.5", "4"): [(32566, 4.66), (130386, 18.75), 6793],         # 3.0.2.1 card
    ("Swift1.5-Huihui", "4"): [(32566, 4.59), (130386, 18.51), 6893],  # 3.0.2.1 card
    ("Qwen3.8-27B", "1"): [(32566, 28.57), (130386, 159.68), 587],     # 3.0.2.1 card
    ("Qwen3.8-27B", "2"): [None, (130386, 84.30), 1117],               # 3.0.2.1 card
    ("Qwen3.8-27B", "4"): [None, (130386, 46.19), 2118],               # 3.0.2.2 card
    ("ThinkingCap", "2"): [(32566, 15.09), (130386, 84.61), 1116],     # 3.0.2.1 card
    ("ThinkingCap", "4"): [(32566, 8.78), (130386, 46.35), 2118],      # 3.0.2.2 card
    ("Nemotron 3.5 Super VL", "4"): [(34147, 6.30), (136625, 27.88), 4193],   # 3.0.2.1 card
    ("Ornith 1.5", "4"): [(32566, 5.36), (130386, 36.16), 2302],       # 3.0.2.2 card
    ("Hy4 Flash", "4"): [None, (130175, 75.52), 1478],                 # 3.0.2.3 card
    ("Inkling 2 Mini", "1"): [None, (136515, 81.72), None],            # 3.0.2.3 cards (shipped-pin tables for 2x, 4x)
    ("Inkling 2 Mini", "2"): [None, (136515, 40.21), 2442],
    ("Inkling 2 Mini", "4"): [None, (136515, 27.33), 3599],
}


def val(v):
    if v is None:
        return None
    return float(v) if not isinstance(v, tuple) else v[0] / v[1]


def fmt(v):
    return f"{round(v):,}"


def bar(y, v, k):
    e = X0 + v * SC
    lab = fmt(v)
    t = (f'<text x="{e + 10:.1f}" y="{y + 17:.1f}" font-size="21" font-weight="700" fill="#ffffff">{lab}</text>\n' if k == 2 else
         f'<text x="{e + 10:.1f}" y="{y + 17:.1f}" font-size="19" font-weight="500" fill="#9aa4bf">{lab}</text>\n')
    return (f'<path d="M428.0,{y:.1f} H{e - 5:.1f} Q{e:.1f},{y:.1f} {e:.1f},{y + 5:.1f} V{y + 15:.1f} Q{e:.1f},{y + 20:.1f} '
            f'{e - 5:.1f},{y + 20:.1f} H428.0 Z" fill="{COLS[k]}"/>\n' + t)


lines = SRC.read_bytes().decode("utf-8").split("\n")
assert not any("\r" in ln for ln in lines)
H = int(re.search(r'viewBox="0 0 1280 (\d+)"', lines[0]).group(1))
out, used, rows_seen = [], set(), 0
i = 0
while i < len(lines):
    ln = lines[i]
    m = re.match(r'<text x="56" y="([\d.]+)" font-size="23"', ln)
    if m:                                                    # a row label: keep it, then its bars
        name = re.search(r'>([^<]+)<tspan', ln).group(1)
        gpus = re.search(r'dx="10">(\d)', ln).group(1)
        top = float(m.group(1)) - 43
        out.append(ln)
        vals = [val(v) for v in DATA[(name, gpus)]]
        used.add((name, gpus))
        for k, v in enumerate(vals):
            if v is not None:
                out.append(bar(top + 25 * k, v, k).rstrip("\n"))
        rows_seen += 1
        i += 1
        continue
    if re.match(r'<path d="M428\.0,', ln) or re.match(r'<text x="[\d.]+" y="[\d.]+" font-size="(19|21)" font-weight="(500|700)"', ln):
        i += 1                                               # the decode bars and their labels
        continue
    out.append(ln)
    i += 1
assert used == set(DATA), set(DATA) - used
s = "\n".join(out)

s = s.replace("Decode speed at 4K, 130K and the full 262K context", "Cold prefill speed at 32K, 130K and the full 262K context")
s = s.replace("One stream, thinking on. RTX 3090s at 220 W; each model's newest bench card.",
              "Cold prompt, tokens per second to the first token. RTX 3090s at 220 W; each model's newest bench card.")
s = s.replace(">4K prompt<", ">32K prompt<")
s = re.sub(r'<desc id="dsc">.*?</desc>', lambda _m: '<desc id="dsc">' + "Cold prefill tok/s at 32K, 130K and the full 262K context (261,888 tokens), in that order; no bar where a model's card has no cold read at that depth. " +
           "; ".join(f"{n} {g}× 3090: " + ", ".join("no figure" if v is None else fmt(val(v)) for v in vs) for (n, g), vs in DATA.items()) + "</desc>", s, flags=re.S)

# grid and ticks: replace the decode scale (0..400 tok/s) by the prefill scale
a = s.index('<line x1="428.0" y1="216"')
b = s.index("tok/s</text>\n", a) + len("tok/s</text>\n")
grid = []
for t in TICKS:
    x = X0 + t * SC
    grid.append(f'<line x1="{x:.1f}" y1="216" x2="{x:.1f}" y2="{H - 86}" stroke="#ffffff" stroke-opacity="{0.16 if t == 0 else 0.06}"/>')
    grid.append(f'<text x="{x:.1f}" y="{H - 56}" font-size="18" fill="#7f88a6" text-anchor="middle">{t:,}</text>')
grid.append(f'<text x="1160.0" y="{H - 28}" font-size="18" fill="#7f88a6" text-anchor="end">tok/s</text>')
s = s[:a] + "\n".join(grid) + "\n" + s[b:]
OUT.write_bytes(s.encode("utf-8"))
print("ok", rows_seen, "rows, height", H)
