"""Renders the Qwen4-35B-A3B 3.0.2.5 context chart (cold prefill, single-stream decode, decode step time).
    python benchmarks/2026-12-06/charts/build_data.py && python benchmarks/2026-12-06/charts/render.py
Needs matplotlib and Pillow. Style: the 3.0.2.3 release charts (ctx_chart.py, common.py)."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import load_dir  # noqa: E402
import ctx_chart  # noqa: E402
from ctx_chart import render  # noqa: E402

ctx_chart.PANELS[2] = ("Decode step time", "ms", "itl_ms", "{:.1f}")

OUT = HERE.parent / "qwen4-35b-a3b-merlin-3.0.2.5-ctx-pp-tg-itl.png"
SPEC = {
    "title": "Qwen4-35B-A3B · Merlin 3.0.2.5 over context depth",
    "subtitle": "Merlin 3.0.2.5 (vLLM 0.33.0) · RTX 3090, 220 W · FP8 KV · DFlash2 · thinking on, effort high",
    "note": ("Prefill: cold prompt, prompt tokens / time to first token (the 1M point is the needle prompt).\n"
             "Decode: median of the card's sends. Step time = 1000 / (decode tok/s / tokens per step), 4K to 130K."),
    "depths": [4096, 32768, 131072, 262144],
    "series": [{"data": "qwen4-2x", "label": "2 × RTX 3090", "color": "teal"},
               {"data": "qwen4-quad", "label": "4 × RTX 3090", "color": "orange"}],
}
data = load_dir(HERE / "data")
used = render(SPEC, data, OUT)
(HERE / "PROVENANCE.tsv").write_bytes(("\n".join(used) + "\n").encode("utf-8"))  # LF on every OS; write_text writes CRLF on Windows
print("wrote", OUT, len(used), "points")
