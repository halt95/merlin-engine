"""Renders the context charts (cold prefill and single-stream decode, one shared x-axis) of the 3.0.3.4 cards: Hy4.1 Flash, NemoChonk Nano 95B-A7B, Qwen3.8-Flash-Next, Muse Glimmer 1.5 30B, Ornith 1.5, Nemotron 3.5 Super VL, Qwen4-35B-A3B, Qwen3.8-27B, Swift1.5, Swift1.5-Huihui, Qwen4-35B-A3B-abliterated, ThinkingCap-Qwen4-35B-A3B, ThinkingCap.
    python benchmarks/2026-12-30/charts/build_data.py && python benchmarks/2026-12-30/charts/render.py
Needs matplotlib and Pillow. Style: the release charts (common.py). Writes PROVENANCE.tsv for every plotted point."""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from common import load_dir  # noqa: E402
from ctx_chart import render  # noqa: E402

NOTE = "Prefill = prompt tokens / time to first token, cold cache; no point where the card has no cold read."
SPECS = [
    (HERE.parent / 'hy4.1-flash-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Hy4.1 Flash · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2), 220 W, DFly2.1',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'hy4.1-flash-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'hy4.1-flash-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'nemochonk-nano-95b-a7b-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'NemoChonk Nano 95B-A7B · Merlin 3.0.3.4', "depths": 5,
        "subtitle": 'RTX 3090, 220 W, thinking on, MTP K=3',
        "note": NOTE + '\nDecode: median of 16 prompts at 4K, median of 3 sends deeper',
        "series": [{'data': 'nemochonk-quad', 'label': '4× TP2×PP2+EP', 'color': 'orange'}]}),
    (HERE.parent / 'flash-next-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Qwen3.8-Flash-Next · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2+EP), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'flash-next-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'flash-next-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'muse-glimmer-1.5-30b-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Muse Glimmer 1.5 30B · Merlin 3.0.3.4', "depths": 5,
        "subtitle": 'RTX 3090, 220 W, thinking on, DFlash2',
        "note": NOTE + '\nDecode: median of 3 sends, at 1M of 9; 130K and deeper: decode ladder',
        "series": [{'data': 'muse-glimmer-2x', 'label': '2× TP2', 'color': 'teal'}, {'data': 'muse-glimmer-quad', 'label': '4× TP2×PP2', 'color': 'orange'}]}),
    (HERE.parent / 'ornith-1.5-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Ornith 1.5 · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2+EP), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'ornith-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'ornith-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'super-vl-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Nemotron 3.5 Super VL · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2+EP), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'super-vl-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'super-vl-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'qwen4-35b-a3b-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Qwen4-35B-A3B · Merlin 3.0.3.4', "depths": 5,
        "subtitle": 'RTX 3090, 220 W, thinking on, DFlash2',
        "note": NOTE + '\nDecode: median of 12 sends at 4K and 12 at 32K, 3 deeper; 130K and deeper: decode ladder',
        "series": [{'data': 'qwen4-2x', 'label': '2× TP2+EP', 'color': 'teal'}, {'data': 'qwen4-quad', 'label': '4× TP2×PP2+EP', 'color': 'orange'}]}),
    (HERE.parent / 'qwen38-27b-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Qwen3.8-27B · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '2× and 4× RTX 3090 with P2P (TP2, TP4), 220 W, thinking on, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'qwen38-27b-2x', 'label': '2 cards', 'color': 'teal'}, {'data': 'qwen38-27b-quad', 'label': '4 cards', 'color': 'orange'}]}),
    (HERE.parent / 'swift1.5-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Swift1.5 · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2+EP), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'swift15-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'swift15-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'swift1.5-huihui-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Swift1.5-Huihui · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '4× RTX 3090 (TP2×PP2+EP), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'swift15-huihui-quad', 'label': 'thinking on', 'color': 'teal'}, {'data': 'swift15-huihui-quad-off', 'label': 'thinking off (decode only)', 'color': 'orange'}]}),
    (HERE.parent / 'qwen4-35b-a3b-abliterated-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'Qwen4-35B-A3B-abliterated · Merlin 3.0.3.4', "depths": 5,
        "subtitle": 'RTX 3090, 220 W, thinking on, DFlash2',
        "note": NOTE + '\nDecode: median of 12 sends at 4K and 12 at 32K, 3 deeper; 130K and deeper: decode ladder',
        "series": [{'data': 'qwen4-abl-2x', 'label': '2× TP2+EP', 'color': 'teal'}, {'data': 'qwen4-abl-quad', 'label': '4× TP2×PP2+EP', 'color': 'orange'}]}),
    (HERE.parent / 'thinkingcap-qwen4-35b-a3b-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'ThinkingCap-Qwen4-35B-A3B · Merlin 3.0.3.4', "depths": 5,
        "subtitle": 'RTX 3090, 220 W, thinking on, DFlash2',
        "note": NOTE + '\nDecode: median of 12 sends at 4K and 12 at 32K, 3 deeper; 130K and deeper: decode ladder',
        "series": [{'data': 'qwen4-tc-2x', 'label': '2× TP2+EP', 'color': 'teal'}, {'data': 'qwen4-tc-quad', 'label': '4× TP2×PP2+EP', 'color': 'orange'}]}),
    (HERE.parent / 'thinkingcap-merlin-3.0.3.4-ctx-pp-tg-itl.png', {
        "title": 'ThinkingCap · Merlin 3.0.3.4', "depths": 4,
        "subtitle": '2× and 4× RTX 3090 with P2P (TP2, TP4), 220 W, MTP',
        "note": NOTE + '\nDecode: median of 3 sends, decode ladder; 262K: exactly 261,888 tokens, 128 out',
        "series": [{'data': 'thinkingcap-27b-2x', 'label': '2 cards', 'color': 'teal'}, {'data': 'thinkingcap-27b-quad', 'label': '4 cards', 'color': 'orange'}]}),
]
data = load_dir(HERE / "data")
lines = []
for out, spec in SPECS:
    used = render(spec, data, out)
    lines += used
    print("wrote", out.name, len(used), "points")
(HERE / "PROVENANCE.tsv").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))  # LF on every OS
