#!/usr/bin/env python3
"""Writes docs/images/performance.svg (the README speed chart): one image, one set of row labels, two panels.
Left panel = single-stream decode (tok/s) at 4K / ~130K / 262K / 1M; right panel = cold prefill (tok/s) at 10K (Qwen4 32K) / ~100K / 262K / 1M.
Each panel has its own scale. A missing measurement is simply no bar.

    python benchmarks/2026-12-24/charts/gen_performance_svg.py [repo root]

Source: the bench cards named below. Muse Glimmer 1.5 and Hy4.1 Flash come from POINTS in this folder's build_data.py, Qwen4-35B-A3B from the 2026-12-14 one: decode 4K / 130K / 262K,
prefill = section 4 cold 32K, cold 131K and cold 262K (the prefill depths are 130,681 and 258,655 tokens; the decode ladder's prompts are 130,398, 259,569 and 1,033,799 tokens). Older models: decode = the single-stream ladder rows;
prefill = the card's cold-prefill table cells at 10K / 100K / 262K (Inkling: the release-build rows)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_data import POINTS  # noqa: E402  (3.0.3.2 card: Muse Glimmer 1.5; 3.0.3.3 card: Hy4.1 Flash)
import importlib.util as _ilu  # noqa: E402
_sp = _ilu.spec_from_file_location("bd3030", Path(__file__).resolve().parents[2] / "2026-12-14" / "charts" / "build_data.py")
_bd = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_bd)
POINTS_3030 = _bd.POINTS  # Qwen4-35B-A3B is a carried lane: its 3.0.3.0 card figures, as in the 3.0.3.0 chart

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/images/performance.svg"
W = 1280
COLS = ["#3f4fa8", "#6f7fe8", "#b9a4ff", "#ead9ff"]
DX0, DX1, DMAX, DTICKS = 392.0, 750.0, 400.0, [0, 100, 200, 300, 400]            # decode panel
PX0, PX1, PMAX, PTICKS = 880.0, 1150.0, 20000.0, [0, 5000, 10000, 15000, 20000]  # prefill panel
ROW, BAR, GAP = 108, 20, 5


def q4(did):
    d, p = POINTS_3030[did]["decode_tok_s"], POINTS_3030[did]["prefill_tok_s"]
    return [d[4096][0], d[130398][0], d[259569][0], d[1033799][0]], [p[32382][0], p[130681][0], p[258655][0], p[1039786][0]]


def muse(did):
    d, p = POINTS[did]["decode_tok_s"], POINTS[did]["prefill_tok_s"]
    return [d[k][0] for k in (4096, 130448, 259640, 1033869)], [p[k][0] for k in (32506, 130448, 259640, 1033869)]


# the layout of the default Qwen4 rows, named under the row label (the card count alone does not say TP2 x PP2)
LAYOUT = {("Qwen4-35B-A3B", "2"): "TP2 + EP", ("Qwen4-35B-A3B", "4"): "TP2 × PP2 + EP",
          ("ThinkingCap-Qwen4", "2"): "TP2 + EP", ("ThinkingCap-Qwen4", "4"): "TP2 × PP2 + EP",
          ("Qwen4-abliterated", "2"): "TP2 + EP", ("Qwen4-abliterated", "4"): "TP2 × PP2 + EP",
          ("Muse Glimmer 1.5", "2"): "TP2", ("Muse Glimmer 1.5", "4"): "TP2 × PP2",
          ("Hy4.1 Flash", "4"): "TP2 × PP2 + EP"}


def hy41():
    d, p = POINTS["hy4.1-flash-quad"]["decode_tok_s"], POINTS["hy4.1-flash-quad"]["prefill_tok_s"]
    return [d[3839][0], d[130175][0], d[261888][0], None], [p[32357][0], p[130175][0], p[261888][0], None]


Q2D, Q2P = q4("qwen4-2x")
Q4D, Q4P = q4("qwen4-quad")
# groups of rows: (name, gpus, decode [4K, ~130K, 262K, 1M], prefill [32K, ~130K, 262K, 1M]); a number = tok/s, (tokens, TTFT s) = tokens / TTFT
GROUPS = [
    [("Qwen4-35B-A3B", "2", Q2D, Q2P), ("Qwen4-35B-A3B", "4", Q4D, Q4P)],                     # 3.0.3.0 card (carried)
    [("Qwen4-abliterated", "2", [274.2, 307.9, 252.6, 253.6], [9093, 8547, 8121, 6745]),   # 3.0.3.0 abliterated card (carried)
     ("Qwen4-abliterated", "4", [268.1, 285.2, 273.3, 240.9], [15750, 16154, 15454, 13023])],
    [("ThinkingCap-Qwen4", "2", [241.7, 283.1, 249.9, 273.9], [10309, 9647, 9148, 7321]),  # 3.0.3.1 card, release build
     ("ThinkingCap-Qwen4", "4", [253.4, 270.3, 295.9, 284.9], [15920, 16300, 15700, 13000])],
    [("Muse Glimmer 1.5", "2", *muse("muse-glimmer-2x")), ("Muse Glimmer 1.5", "4", *muse("muse-glimmer-quad"))],  # 3.0.3.2 card
    [("Hy4.1 Flash", "4", *hy41())],                                                             # 3.0.3.3 card
    [("Flash-Next", "4", [178, 196, 204, None], [6605, 7013, 6818, None]),                       # 3.0.2.3 card
     ("Swift1.5", "4", [180, 185, 182, None], [6604, 6964, 6793, None]),                # 3.0.2.1 card
     ("Swift1.5-Huihui", "4", [178, 190, 203, None], [6720, 7076, 6893, None])],        # 3.0.2.1 card
    [("Hy4 Flash", "4", [112, 103, 109, None], [1816, 1749, 1478, None])],                       # 3.0.2.3 card
    [("Inkling 2 Mini", "1", [198, 144, None, None], [2866, 1877, None, None]),                  # 3.0.2.3 cards
     ("Inkling 2 Mini", "2", [294, 205, 137, None], [5484, 3729, 2442, None]),
     ("Inkling 2 Mini", "4", [367, 283, 193, None], [7673, 5426, 3599, None])],
    [("Qwen3.8-27B", "1", [131, 102, 75, None], [1234, 891, 587, None]),             # 3.0.2.1 card
     ("Qwen3.8-27B", "2", [248, 197, 160, None], [2345, 1687, 1117, None]),                      # 3.0.2.1 card
     ("Qwen3.8-27B", "4", [315.5, 296, 267, None], [3903, 3023, 2118, None]),                      # 3.0.2.2 card
     ("ThinkingCap", "2", [244, 179, 163, None], [2332, 1679, 1116, None]),            # 3.0.2.1 card
     ("ThinkingCap", "4", [287, 277, 274, None], [3900, 3025, 2118, None])],            # 3.0.2.2 card
    [("Nemotron 3.5 Super VL", "4", [105, 102, 101, None], [4874, 5082, 4193, None])],  # 3.0.2.1 card
    [("Ornith 1.5", "4", [152, 106, 106, None], [6484, 4101, 2302, None])],             # 3.0.2.2 card
    [("NemoChonk Nano", "4", [170.0, 166.3, 161.9, 127.5], [8700, 9020, 7925, 4072])],  # 3.0.3.1 card, release build
]


def val(v):
    return None if v is None else (float(v) if not isinstance(v, tuple) else v[0] / v[1])


def fmt(v):
    return f"{int(v + 0.5):,}"


def bar(x0, sc, y, v, k):
    e = x0 + v * sc
    f, w = (21, 700) if k >= 2 else (19, 500)
    c = "#ffffff" if k >= 2 else "#9aa4bf"
    return (f'<path d="M{x0:.1f},{y:.1f} H{e - 5:.1f} Q{e:.1f},{y:.1f} {e:.1f},{y + 5:.1f} V{y + 15:.1f} Q{e:.1f},{y + 20:.1f} '
            f'{e - 5:.1f},{y + 20:.1f} H{x0:.1f} Z" fill="{COLS[k]}"/>\n'
            f'<text x="{e + 10:.1f}" y="{y + 17:.1f}" font-size="{f}" font-weight="{w}" fill="{c}">{fmt(v)}</text>\n')


Y0 = 214.0
out, tops = [], []
y = Y0
for gi, g in enumerate(GROUPS):
    if gi:
        y += 18
        out.append(f'<line x1="56" y1="{y - 22:.0f}" x2="1224" y2="{y - 22:.0f}" stroke="#ffffff" stroke-opacity="0.08"/>\n')
    for name, gpus, dec, pre in g:
        out.append(f'<text x="56" y="{y + 43:.0f}" font-size="21" font-weight="600" fill="#eef1fb">{name}'
                   f'<tspan font-weight="400" fill="#7f88a6" dx="7">{gpus}× 3090</tspan></text>\n')
        if (name, gpus) in LAYOUT:
            out.append(f'<text x="56" y="{y + 66:.0f}" font-size="17" fill="#7f88a6">{LAYOUT[(name, gpus)]}</text>\n')
        for k, v in enumerate(dec):
            if v is not None:
                out.append(bar(DX0, (DX1 - DX0) / DMAX, y + (BAR + GAP) * k, float(v), k))
        for k, v in enumerate(pre):
            if v is not None:
                out.append(bar(PX0, (PX1 - PX0) / PMAX, y + (BAR + GAP) * k, val(v), k))
        tops.append(y)
        y += ROW
gb = tops[-1] + (BAR + GAP) * 4 + 14  # bottom of the grid (room for a four-bar last row)
H = int(gb + 96)

grid = []
for x0, x1, vmax, ticks in ((DX0, DX1, DMAX, DTICKS), (PX0, PX1, PMAX, PTICKS)):
    for t in ticks:
        x = x0 + t * (x1 - x0) / vmax
        grid.append(f'<line x1="{x:.1f}" y1="{Y0 - 14:.0f}" x2="{x:.1f}" y2="{gb:.0f}" stroke="#ffffff" stroke-opacity="{0.16 if t == 0 else 0.06}"/>\n'
                    f'<text x="{x:.1f}" y="{gb + 26:.0f}" font-size="18" fill="#7f88a6" text-anchor="middle">{t:,}</text>\n')

legend, lx = [], 56
for col, lab in zip(COLS, ["Short prompt", "~100-130K prompt", "262K prompt", "1M prompt"]):
    legend.append(f'<rect x="{lx}" y="134" width="20" height="20" rx="5" fill="{col}"/>\n'
                  f'<text x="{lx + 30}" y="151" font-size="20" fill="#c9d1e6">{lab}</text>\n')
    lx += 30 + int(len(lab) * 9.4) + 40

desc = ("Decode tok/s at 4K, 130K, 262K and 1M, then cold prefill tok/s at 10K, 100K, 262K and 1M (Qwen4, Qwen4-abliterated, ThinkingCap-Qwen4, Muse Glimmer 1.5 and NemoChonk: 32K, 130K, 262K, 1M; Hy4.1 Flash: 32K, 130K, 262K; 1M only where measured), per model and GPU count, from the bench cards. "
        + "; ".join(f"{n} {g}× 3090{' (' + LAYOUT[(n, g)] + ')' if (n, g) in LAYOUT else ''}: decode " + ", ".join("no figure" if v is None else fmt(val(v)) for v in d)
                    + "; prefill " + ", ".join("no figure" if v is None else fmt(val(v)) for v in p) for grp in GROUPS for n, g, d, p in grp) + ".")

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="ttl dsc">
<title id="ttl">Decode and cold prefill speed from 4K to 262K context, and 1M where measured</title>
<desc id="dsc">{desc}</desc>
<defs>
<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a0f24"/><stop offset="0.55" stop-color="#121638"/><stop offset="1" stop-color="#1d1145"/></linearGradient>
<radialGradient id="glow" cx="0.9" cy="0.05" r="0.5"><stop offset="0" stop-color="#5b6cff" stop-opacity="0.22"/><stop offset="1" stop-color="#5b6cff" stop-opacity="0"/></radialGradient>
<clipPath id="card"><rect width="{W}" height="{H}" rx="18"/></clipPath>
</defs>
<style>text{{font-family:-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif;font-variant-numeric:tabular-nums}}</style>
<g clip-path="url(#card)">
<rect width="{W}" height="{H}" fill="url(#bg)"/>
<rect width="{W}" height="{H}" fill="url(#glow)"/>
<text x="56" y="76" font-size="36" font-weight="700" fill="#ffffff">Decode and cold prefill speed, 4K to 262K and 1M</text>
{"".join(legend)}<text x="{DX0:.0f}" y="196" font-size="22" font-weight="700" fill="#eef1fb">Decode, one stream (tok/s)</text>
<text x="{PX0:.0f}" y="196" font-size="22" font-weight="700" fill="#eef1fb">Cold prefill (tok/s)</text>
{"".join(grid)}{"".join(out)}<text x="56" y="{H - 22}" font-size="16" fill="#9aa4bf">Decode at 4K / 130K / 262K / 1M; prefill at 10K / 100K / 262K / 1M (Qwen4 lanes, Muse Glimmer, Hy4.1, NemoChonk: 32K / 130K / 262K / 1M). Thinking on, 220 W.</text>
</g>
</svg>
'''
OUT.write_bytes(svg.encode("utf-8"))
print("ok, height", H)
