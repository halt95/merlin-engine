"""Writes data/qwen4-2x.json and data/qwen4-quad.json from the 3.0.2.5 Qwen4-35B-A3B bench card figures.
Edit POINTS when a run lands, then run render.py. Every number carries a source."""
import json
from pathlib import Path

HERE = Path(__file__).parent
CARD = "benchmarks/2026-12-06/Qwen4-35B-A3B-BENCH-CARD.md"
FULL4RUN = "same-session run, 2026-12-06 (4x)"
FULL2X = "final 3.0.2.5 head, 2026-12-07 (2x)"
LIM2X = "final 3.0.2.5 head, 2026-12-07 long-context run (2x)"
FINAL2X = "final-confirm run, 2026-12-06 (2x)"
CK4 = "shipped-default run, 2026-12-06 (4x)"
LIM4 = "long-context run, 2026-12-06 (4x)"
CHAT = "chat endpoint, thinking on, natural replies, cold, release build, 2026-12-07"

# metric -> {depth key (tokens): (value, source[, label text])}; prefill keys are the cold prompt tokens
POINTS = {
    "qwen4-2x": {
        "label": "2 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (274.8, FULL2X + " c1 d4k"), 32768: (256.8, FULL2X + " c1 d32k"),
                         131072: (247.9, FULL2X + " c1 d131k"), 262144: (229, CHAT + " (2x) 262K decode, median ~229, range 214 to 244", "~229"),
                         1048576: (270, "card section 1: 1M c1, ~270, range 248 to 284", "~270")},
        "prefill_tok_s": {32382: (9004, FINAL2X + " cold prefill 32K, mean of two runs"),
                          129983: (7920, CHAT + " (2x) 129,983 tokens, first token 16.4 s", "~7,920"),
                          261888: (7455, LIM2X + " 261,888 tokens / ttft 35.13 s, median of two boots"),
                          1048304: (5300, "card section 4: 1M needle, first token 196 to 201 s, 5,209 to 5,342 tok/s; plotted at ~5,300", "~5,300")},
    },
    "qwen4-quad": {
        "label": "4 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (280.5, FULL4RUN + " c1 d4k"), 32768: (273.6, FULL4RUN + " c1 d32k"),
                         131072: (263.8, FULL4RUN + " c1 d131k"),
                         262144: (248, CHAT + " (4x) 262K decode, median ~248, range 231 to 264", "~248"),
                         1048576: (272, "card section 1: 1M c1, ~272, range 271 to 274", "~272")},
        "prefill_tok_s": {32382: (15040, CK4 + " cold prefill 32K"),
                          129986: (14600, CHAT + " (4x) 129,986 tokens, first token 8.8 to 9.0 s", "~14,600"),
                          261888: (14366, LIM4 + " 261,888 tokens / ttft 18.23 s"),
                          1048304: (10067, "card section 4: 1M needle, first token 104 s, 10,067 tok/s")},
    },
}
# 3.0.2.4 release as shipped (MTP), for the README decode chart: 4K and 130K, tok/s (the card's 3.0.2.4 columns)
OLD = {"qwen4-2x": (173.2, 185.4), "qwen4-quad": (191.4, 199.0)}

def main():
    for did, d in POINTS.items():
        pts = {m: {str(k): {"v": t[0], "src": t[1], **({"text": t[2]} if len(t) > 2 else {})} for k, t in d[m].items()}
               for m in ("decode_tok_s", "prefill_tok_s")}
        out = {"id": did, "label": d["label"], "status": d["status"], "engine": "Merlin 3.0.2.5 (vLLM 0.33.0), 2026-12-06 and 12-07",
               "run_label": "bench card, 2026-12-06 and 12-07", "card": CARD, "points": pts}
        (HERE / "data").mkdir(exist_ok=True)
        (HERE / "data" / f"{did}.json").write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print("wrote", ", ".join(POINTS))


if __name__ == "__main__":
    main()
