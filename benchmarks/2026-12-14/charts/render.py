"""Renders the Qwen4-35B-A3B 3.0.3.0 context chart (cold prefill and single-stream decode, one shared x-axis).
    python benchmarks/2026-12-14/charts/build_data.py && python benchmarks/2026-12-14/charts/render.py
Needs matplotlib and Pillow. Style: the release charts (common.py)."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import load_dir  # noqa: E402
from ctx_chart import render  # noqa: E402

OUT = HERE.parent / "qwen4-35b-a3b-merlin-3.0.3.0-ctx-pp-tg-itl.png"
SPEC = {
    "title": "Qwen4-35B-A3B · Merlin 3.0.3.0",
    "subtitle": "RTX 3090, 220 W, thinking on",
    "note": "Prefill = prompt tokens / time to first token, cold cache; no point where the card has no cold read.\nDecode at 130K and deeper: standard ladder, 3 sends, natural stop",
    "series": [{"data": "qwen4-2x", "label": "2× TP2+EP", "color": "teal"},
               {"data": "qwen4-quad", "label": "4× TP2×PP2+EP", "color": "orange"}],
}
data = load_dir(HERE / "data")
used = render(SPEC, data, OUT)
(HERE / "PROVENANCE.tsv").write_bytes(("\n".join(used) + "\n").encode("utf-8"))  # LF on every OS; write_text writes CRLF on Windows
print("wrote", OUT, len(used), "points")
