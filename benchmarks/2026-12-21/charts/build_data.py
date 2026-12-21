"""Writes data/<series>.json for the 3.0.3.1 bench cards: NemoChonk Nano 95B-A7B (4x) and ThinkingCap-Qwen4-35B-A3B (2x, 4x).
Qwen4-35B-A3B and the abliterated pack are carried lanes in 3.0.3.1 and keep their 3.0.3.0 charts (benchmarks/2026-12-14).
Edit POINTS when a run lands, then run render.py. Every number carries a source; a value of None has no figure yet and marks the chart as a draft."""
import json
from pathlib import Path

HERE = Path(__file__).parent
NCK_CARD = "benchmarks/2026-12-21/NemoChonk-Nano-95B-A7B-BENCH-CARD.md"
TC_CARD = "benchmarks/2026-12-21/ThinkingCap-Qwen4-35B-A3B-BENCH-CARD.md"
NCKPRE = "pre-release, 4x TP2xPP2+EP, MTP K=3"
TC2X = "pre-release, 2026-12-20 (2x, DFlash2)"
TC4X = "pre-release, 2026-12-20 (4x, DFlash2)"
DD = "decode ladder, thinking on, up to 256 out, natural stop"
REL = "release build, no figure yet"

# metric -> {depth key (prompt tokens): (value, source[, label text])}; prefill keys are the cold prompt tokens
POINTS = {
    "nemochonk-quad": {
        "label": "4 × RTX 3090", "card": NCK_CARD,
        "decode_tok_s": {4096: (170.0, "release build, 2026-12-21, 4x TP2xPP2+EP, MTP K=3, served effort, c1 4K median of 16 prompts"),
                         32789: (212.4, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, decode after a cold 32K prompt, median of 3 sends"),
                         131128: (166.3, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, decode after a cold 131K prompt, median of 3 sends"),
                         262239: (161.9, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, decode after a cold 262K prompt, median of 3 sends"),
                         1040110: (127.5, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, decode after a cold 1M prompt, one send")},
        "prefill_tok_s": {32789: (8700, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, cold 32K, first token 3.765 s"),
                          131128: (9020, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, cold 131K, first token 14.525 s"),
                          262239: (7925, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, cold 262K, first token 33.06 s"),
                          1040110: (4072, "release tree t22e92fa02e, 2026-12-21, row A, 4x TP2xPP2+EP, MTP K=3, served effort, cold 1M, first token 255.46 s, one send")},
    },
    "thinkingcap-2x": {
        "label": "2 × RTX 3090", "card": TC_CARD,
        "decode_tok_s": {4096: (241.7, "release build, 2026-12-21 (2x, DFlash2) c1 d4k, 3 sends"), 32768: (201.0, "release tree t22e92fa02e, 2026-12-21 (2x, DFlash2) c1 d32k, 3 sends"), 130398: (283.1, TC2X + " " + DD + ", cold 130K, range 258.9 to 284.8"), 259569: (249.9, TC2X + " " + DD + ", cold 262K, range 232.8 to 250.0"), 1033799: (273.9, TC2X + " " + DD + ", cold 1M, range 249.0 to 277.5")},
        "prefill_tok_s": {32380: (10309, "release tree t22e92fa02e, 2026-12-21 (2x, DFlash2) cold 32K, first token 3.141 s, 2 sends"),
                          258655: (9148, "release tree t22e92fa02e, 2026-12-21 (2x, DFlash2) cold 262K, 258,655 tokens, first token 28.27 s, one send"), 130681: (9647, TC2X + " cold 131K, first token 13.547 s"), 1033799: (7321, TC2X + " decode ladder, cold prompt on every send: 1,033,799 tokens / median first token 141.2 s")},
    },
    "thinkingcap-quad": {
        "label": "4 × RTX 3090", "card": TC_CARD,
        "decode_tok_s": {4096: (253.4, "release tree t22e92fa02e, 2026-12-21 (4x, DFlash2) c1 d4k, 3 sends"), 32768: (243.2, "release tree t22e92fa02e, 2026-12-21 (4x, DFlash2) c1 d32k, 3 sends"),
                         130398: (270.3, "release tree, 2026-12-21 (4x, DFlash2) " + DD + ", cold 130K, 3 sends, range 265.2 to 273.9"),
                         259569: (295.9, "release tree, 2026-12-21 (4x, DFlash2) " + DD + ", cold 262K, 3 sends, range 266.5 to 302.9"),
                         1033799: (284.9, "release tree, 2026-12-21 (4x, DFlash2) " + DD + ", cold 1M, 3 sends, range 229.5 to 291.7")},
        "prefill_tok_s": {32380: (15920, "release tree t22e92fa02e, 2026-12-21 (4x, DFlash2) cold 32K, first token 2.034 s, 2 sends"),
                          130398: (16300, "release build, 2026-12-21 (4x, DFlash2) decode ladder, cold 130K, 130,398 tokens, first token 8.0 s"),
                          259569: (15700, "release build, 2026-12-21 (4x, DFlash2) decode ladder, cold 262K, 259,569 tokens, first token 16.5 s"),
                          1033799: (13000, "release build, 2026-12-21 (4x, DFlash2) decode ladder, cold 1M, 1,033,799 tokens, first token 79.5 s")},
    },
}


def main():
    for did, d in POINTS.items():
        ms = ("decode_tok_s", "prefill_tok_s")
        missing = [f"{m}:{k}" for m in ms for k, t in d[m].items() if t[0] is None]
        pts = {m: {str(k): {"v": t[0], "src": t[1], **({"text": t[2]} if len(t) > 2 else {})} for k, t in d[m].items()} for m in ms}
        out = {"id": did, "label": d["label"], "status": "draft" if missing else "final", "engine": "Merlin 3.0.3.1 (vLLM 0.35.0)",
               "run_label": "bench card, 2026-12-21", "card": d["card"], "points": pts}
        (HERE / "data").mkdir(exist_ok=True)
        (HERE / "data" / f"{did}.json").write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        print(did, out["status"], "missing:", ", ".join(missing) or "none")


if __name__ == "__main__":
    main()
