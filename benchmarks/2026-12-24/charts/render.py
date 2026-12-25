"""Renders the context charts (cold prefill and single-stream decode, one shared x-axis) of Muse Glimmer 1.5 30B (3.0.3.2) and Hy4.1 Flash (3.0.3.3).
    python benchmarks/2026-12-24/charts/build_data.py && python benchmarks/2026-12-24/charts/render.py
Needs matplotlib and Pillow. Style: the release charts (common.py). Writes PROVENANCE.tsv for every plotted point."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import load_dir  # noqa: E402
from ctx_chart import render  # noqa: E402

NOTE = "Prefill = prompt tokens / time to first token, cold cache; no point where the card has no cold read."
SPECS = [
    (HERE.parent / "muse-glimmer-1.5-30b-merlin-3.0.3.2-ctx-pp-tg-itl.png", {
        "title": "Muse Glimmer 1.5 30B · Merlin 3.0.3.2",
        "subtitle": "RTX 3090, 220 W, thinking on, DFlash2",
        "note": NOTE + "\nDecode: median of 3 sends; 130K and deeper: decode ladder",
        "series": [{"data": "muse-glimmer-2x", "label": "2× TP2", "color": "teal"},
                   {"data": "muse-glimmer-quad", "label": "4× TP2×PP2", "color": "orange"}]}),
    (HERE.parent / "hy4.1-flash-merlin-3.0.3.3-ctx-pp-tg-itl.png", {
        "title": "Hy4.1 Flash · Merlin 3.0.3.3", "depths": 4,
        "subtitle": "4× RTX 3090 (TP2×PP2), 220 W, DFly2.1",
        "note": NOTE + "\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out",
        "series": [{"data": "hy4.1-flash-quad", "label": "thinking on", "color": "teal"},
                   {"data": "hy4.1-flash-quad-off", "label": "thinking off (decode only)", "color": "orange"}]}),
]
data = load_dir(HERE / "data")
lines = []
for out, spec in SPECS:
    used = render(spec, data, out)
    lines += used
    print("wrote", out.name, len(used), "points")
(HERE / "PROVENANCE.tsv").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF on every OS
