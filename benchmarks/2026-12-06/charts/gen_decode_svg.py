#!/usr/bin/env python3
"""Rewrites the Qwen4-35B-A3B, Hy4 Flash and Inkling 2 Mini sections of docs/images/decode.svg (the README decode chart)
in the house style of the older models: a header (name + size, nothing else), one row per GPU count, the same three bars
(4K, 130K, 262K) in the legend order, no tags, subtitles or per-bar notes. A missing measurement is simply no bar.

    python benchmarks/2026-12-06/charts/gen_decode_svg.py [repo root]

Qwen4-35B-A3B: the 3.0.2.5 shipped defaults (DFlash2) from POINTS in build_data.py: 4K, 130K and the cold 262K read
(261,888-token prompt, the same prompt as the other models' 262K bar; 2x 251.5, 4x 355.2).
Hy4 Flash and Inkling 2 Mini: the 3.0.2.3 cards (4K, a 130K / 136K prompt, 262K).
Order (matches the README Models table): Qwen4-35B-A3B first, then the older models (Flash-Next ... Ornith, kept as they
are in the file and only shifted down), then Hy4 Flash and Inkling 2 Mini.
Idempotent: the Qwen4 section is regenerated at the top, the older block is moved below it, everything from the Hy4 Flash
separator to the end of the group is replaced, and the canvas is resized."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_data import POINTS  # noqa: E402

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]
P = ROOT / "docs/images/decode.svg"
X0, XEND, VMAX = 428.0, 1160.0, 400.0
SC = (XEND - X0) / VMAX
COLS = ["#3f4fa8", "#6f7fe8", "#b9a4ff"]
FIRST_HDR = 236           # y of the first section header; every later y follows from it


def q4(did):
    d = POINTS[did]["decode_tok_s"]
    return [d[4096][0], d[131072][0], d[262144][0]]


# (header, [(gpus, name, [4K, ~130K, 262K])]); None = no bar
SECTIONS = [
    ("QWEN4-35B-A3B  \u00b7  MOE", [("2\u00d7 3090", "Qwen4-35B-A3B", q4("qwen4-2x")),
                                   ("4\u00d7 3090", "Qwen4-35B-A3B", q4("qwen4-quad"))]),
    "LEGACY",   # the older models: Flash-Next family ... Ornith 1.5, already in the file
    ("HY4 FLASH  ·  220B-A12B MOE", [("4× 3090", "Hy4 Flash", [112, 103, 109])]),
    ("INKLING 2 MINI  ·  MOE", [("1× 3090", "Inkling 2 Mini", [198, 144, None]),
                                ("2× 3090", "Inkling 2 Mini", [294, 205, 137]),
                                ("4× 3090", "Inkling 2 Mini", [367, 283, 193])]),
]


def bar(y, v, k):
    e = X0 + v * SC
    lab = int(v + 0.5)  # round half up, as the card and the context chart do
    t = (f'<text x="{e + 10:.1f}" y="{y + 17:.1f}" font-size="21" font-weight="700" fill="#ffffff">{lab}</text>\n' if k == 2 else
         f'<text x="{e + 10:.1f}" y="{y + 17:.1f}" font-size="19" font-weight="500" fill="#9aa4bf">{lab}</text>\n')
    return (f'<path d="M428.0,{y:.1f} H{e - 5:.1f} Q{e:.1f},{y:.1f} {e:.1f},{y + 5:.1f} V{y + 15:.1f} Q{e:.1f},{y + 20:.1f} '
            f'{e - 5:.1f},{y + 20:.1f} H428.0 Z" fill="{COLS[k]}"/>\n' + t)


s = P.read_bytes().decode("utf-8")
assert "\r" not in s


def num(v, like):
    return f"{v:.1f}" if "." in like else str(int(round(v)))


def shift(block, dy):
    """Moves a block of SVG lines down by dy: y / y1 / y2 attributes and the y values in path data."""
    block = re.sub(r'\b(y|y1|y2)="([\d.]+)"', lambda m: f'{m.group(1)}="{num(float(m.group(2)) + dy, m.group(2))}"', block)

    def path(m):
        d = m.group(1)
        d = re.sub(r"([MQ])([\d.]+),([\d.]+)(?: ([\d.]+),([\d.]+))?",
                   lambda t: f"{t.group(1)}{t.group(2)},{num(float(t.group(3)) + dy, t.group(3))}"
                             + (f" {t.group(4)},{num(float(t.group(5)) + dy, t.group(5))}" if t.group(4) else ""), d)
        d = re.sub(r"V([\d.]+)", lambda t: f"V{num(float(t.group(1)) + dy, t.group(1))}", d)
        return f'<path d="{d}"'
    return re.sub(r'<path d="([^"]*)"', path, block)


def hdr_y(title):
    return round(float(re.search(rf'<text x="56" y="([\d.]+)" font-size="16"[^>]*>{title}', s).group(1)))


# the older block: from its first header to the separator before the Hy4 Flash header; moved, not regenerated
L0 = s.rindex("\n", 0, s.index(">FLASH-NEXT FAMILY")) + 1
L1 = s.rindex('<line x1="56"', 0, s.index(">HY4 FLASH"))
legacy = s[L0:L1]
legacy_y, span = hdr_y("FLASH-NEXT FAMILY"), hdr_y("HY4 FLASH") - hdr_y("FLASH-NEXT FAMILY")
G = s.index("tok/s</text>\n", s.index('<text x="1160.0"')) + len("tok/s</text>\n")   # end of the grid and ticks
j = s.index('</g>\n</svg>')
out, hy = [], FIRST_HDR
bottom = None
for n, sec in enumerate(SECTIONS):
    if n:
        out.append(f'<line x1="56" y1="{hy - 36}" x2="1224" y2="{hy - 36}" stroke="#ffffff" stroke-opacity="0.08"/>\n')
    if sec == "LEGACY":
        out.append(shift(legacy, hy - legacy_y))
        hy += span
        continue
    hdr, rows = sec
    out.append(f'<text x="56" y="{hy}" font-size="16" font-weight="700" fill="#7f88a6" letter-spacing="1.2">{hdr}</text>\n')
    for r, (gpus, name, vals) in enumerate(rows):
        top = hy + 24 + 98 * r
        out.append(f'<text x="56" y="{top + 43}" font-size="23" font-weight="600" fill="#eef1fb">{name}'
                   f'<tspan font-weight="400" fill="#7f88a6" dx="10">{gpus}</tspan></text>\n')
        for k, v in enumerate(vals):
            if v is not None:
                out.append(bar(top + 25 * k, v, k))
        bottom = top + 70
    hy = top + 124   # last row's top + 88 = separator, + 36 = next header
H = bottom + 104
s = s[:G] + "".join(out) + s[j:]

# canvas, grid, ticks, legend, subtitle
s = re.sub(r'(height=")\d+(" viewBox="0 0 1280 )\d+', rf"\g<1>{H}\g<2>{H}", s, count=1)
s = re.sub(r'(<(?:clipPath id="card"><rect|rect) width="1280" height=")\d+', rf"\g<1>{H}", s)
s = re.sub(r'(y2=")\d+(" stroke="#ffffff" stroke-opacity="0\.(?:16|06)")', rf"\g<1>{H - 86}\2", s)
s = re.sub(r'<text x="([\d.]+)" y="\d+" font-size="18" fill="#7f88a6" text-anchor="middle">',
           lambda m: f'<text x="{m.group(1)}" y="{H - 56}" font-size="18" fill="#7f88a6" text-anchor="middle">', s)
s = re.sub(r'<text x="1160.0" y="\d+" font-size="18" fill="#7f88a6" text-anchor="end">tok/s',
           f'<text x="1160.0" y="{H - 28}" font-size="18" fill="#7f88a6" text-anchor="end">tok/s', s)
s = s.replace(">131K prompt<", ">130K prompt<").replace("at 4K, 131K and the full", "at 4K, 130K and the full")
s = re.sub(r'(<text x="56" y="114" font-size="22" fill="#9aa4bf">)[^<]*', r"\1One stream, thinking on. RTX 3090s at 220 W; each model's newest bench card.", s)

# description
a = s.find("Measured on Merlin")
if a < 0:
    a = s.index("Prompts of 4K")
b = s.index("(tok/s).</desc>")


def fmt(v):
    return "no figure" if v is None else str(int(v + 0.5))


LEGACY_DESC = ("Flash-Next 4× 3090: 178 at 4K, 196 at 130K, 204 at 262K; Swift1.5 4× 3090: 180, 185, 182; Swift1.5-Huihui 4× 3090: 178, 190, 203; "
               "Qwen3.8-27B 1× 3090: 131, 102, 75; 2×: 248, 197, 160; 4×: 315, 296, 267; ThinkingCap 2× 3090: 244, 179, 163; 4×: 287, 277, 274; "
               "Nemotron 3.5 Super VL 4× 3090: 105, 102, 101; Ornith 1.5 4× 3090: 152, 106, 106")
parts = []
for sec in SECTIONS:
    if sec == "LEGACY":
        parts.append(LEGACY_DESC)
        continue
    for gpus, name, v in sec[1]:
        parts.append(f"{name} {gpus}: " + ", ".join(fmt(x) for x in v))
desc = ("Prompts of 4K, 130K and the full 262K context, in that order. " + "; ".join(parts) + " ")
s = s[:a] + desc + s[b:]
P.write_bytes(s.encode("utf-8"))
print("ok, height", H)
