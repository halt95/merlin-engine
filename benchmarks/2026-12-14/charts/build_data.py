"""Writes data/qwen4-2x.json and data/qwen4-quad.json from the 3.0.3.0 Qwen4-35B-A3B bench card figures.
Edit POINTS when a run lands, then run render.py. Every number carries a source."""
import json
from pathlib import Path

HERE = Path(__file__).parent
CARD = "benchmarks/2026-12-14/Qwen4-35B-A3B-BENCH-CARD.md"
BENCH2X = "release bench, 2026-12-15 re-run (2x, DFlash2, rotated pack)"
BENCH4X = "release bench, 2026-12-15 re-run (4x, DFlash2, rotated pack)"
DEEP2X = "release bench, 2026-12-15 (2x, DFlash2, rotated pack)"
DEEP4X = "release bench, 2026-12-15 (4x, DFlash2, rotated pack)"
DD = "standard decode ladder, thinking on, up to 256 out, natural stop"

# metric -> {depth key (tokens): (value, source[, label text])}; prefill keys are the cold prompt tokens
POINTS = {
    "qwen4-2x": {
        "label": "2 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (271.3, BENCH2X + " c1 d4k, n=12"), 32768: (263.1, BENCH2X + " c1 d32k, n=12, 4 boots"),
                         130398: (217.2, DEEP2X + " " + DD + ", 3 sends, cold 130K, range 215.1 to 237.0"),
                         259569: (242.8, DEEP2X + " " + DD + ", 3 sends, cold 262K, range 236.0 to 280.4"),
                         1033799: (249.6, DEEP2X + " " + DD + ", 3 sends, cold 1M, range 245.2 to 250.5")},
        "prefill_tok_s": {32382: (9394, BENCH2X + " cold 32K, first token 3.447 s"),
                          130681: (8799, BENCH2X + " cold 131K, first token 14.853 s"),
                          258655: (8399, DEEP2X + " cold 262K, first token 30.794 s"),
                          1039786: (6957, DEEP2X + " cold 1M (separate fixed-length 1M decode run, median of 3), first token 149.454 s")},
    },
    "qwen4-quad": {
        "label": "4 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (284.2, BENCH4X + " c1 d4k, n=6"), 32768: (302.2, BENCH4X + " c1 d32k, n=6"),
                         130398: (257.2, DEEP4X + " " + DD + ", 3 sends, cold 130K, range 236.8 to 259.5"),
                         259569: (272.6, DEEP4X + " " + DD + ", 3 sends, cold 262K, range 270.0 to 287.2"),
                         1033799: (239.2, DEEP4X + " " + DD + ", 3 sends, cold 1M, range 230.4 to 271.0")},
        "prefill_tok_s": {32382: (15748, BENCH4X + " cold 32K, first token 2.056 s"),
                          130681: (16190, BENCH4X + " cold 131K, first token 8.072 s"),
                          258655: (15585, DEEP4X + " cold 262K, first token 16.597 s"),
                          1039786: (13037, DEEP4X + " cold 1M (separate fixed-length 1M decode run, median of 3), first token 79.759 s")},
    },
}


def main():
    for did, d in POINTS.items():
        pts = {m: {str(k): {"v": t[0], "src": t[1], **({"text": t[2]} if len(t) > 2 else {})} for k, t in d[m].items()}
               for m in ("decode_tok_s", "prefill_tok_s")}
        out = {"id": did, "label": d["label"], "status": d["status"], "engine": "Merlin 3.0.3.0 (vLLM 0.35.0), 2026-12-14",
               "run_label": "bench card, 2026-12-14", "card": CARD, "points": pts}
        (HERE / "data").mkdir(exist_ok=True)
        (HERE / "data" / f"{did}.json").write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print("wrote", ", ".join(POINTS))


if __name__ == "__main__":
    main()
