"""Renders the 3.0.3.1 context charts (cold prefill and single-stream decode, one shared x-axis): NemoChonk Nano 95B-A7B and ThinkingCap-Qwen4-35B-A3B.
    python benchmarks/2026-12-21/charts/build_data.py && python benchmarks/2026-12-21/charts/render.py
Needs matplotlib and Pillow. Style: the release charts (common.py). Writes PROVENANCE.tsv for every plotted point."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import load_dir  # noqa: E402
from ctx_chart import render  # noqa: E402

NOTE = "Prefill = prompt tokens / time to first token, cold cache; no point where the card has no cold read."
SPECS = [
    (HERE.parent / "nemochonk-nano-95b-a7b-merlin-3.0.3.1-ctx-pp-tg-itl.png", {
        "title": "NemoChonk Nano 95B-A7B · Merlin 3.0.3.1",
        "subtitle": "RTX 3090, 220 W, thinking on, MTP K=3",
        "note": NOTE + "\nDecode: median of 16 prompts at 4K, median of 3 sends deeper (1M: one send)",
        "series": [{"data": "nemochonk-quad", "label": "4× TP2×PP2+EP", "color": "orange"}]}),
    (HERE.parent / "thinkingcap-qwen4-35b-a3b-merlin-3.0.3.1-ctx-pp-tg-itl.png", {
        "title": "ThinkingCap-Qwen4-35B-A3B · Merlin 3.0.3.1",
        "subtitle": "RTX 3090, 220 W, thinking on, DFlash2",
        "note": NOTE + "\nDecode: median of 3 sends; 130K and deeper: decode ladder",
        "series": [{"data": "thinkingcap-2x", "label": "2× TP2+EP", "color": "teal"},
                   {"data": "thinkingcap-quad", "label": "4× TP2×PP2+EP", "color": "orange"}]}),
]
data = load_dir(HERE / "data")
lines = []
for out, spec in SPECS:
    used = render(spec, data, out)
    lines += used
    print("wrote", out.name, len(used), "points")
(HERE / "PROVENANCE.tsv").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF on every OS
