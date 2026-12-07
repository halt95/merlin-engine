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

# metric -> {depth key (tokens): (value, source)}; prefill keys are the cold prompt tokens
POINTS = {
    "qwen4-2x": {
        "label": "2 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (274.8, FULL2X + " c1 d4k"), 32768: (256.8, FULL2X + " c1 d32k"),
                         131072: (247.9, FULL2X + " c1 d131k"), 262144: (251.5, LIM2X + " c1 d261888 median of two boots")},
        "itl_ms": {},
        "prefill_tok_s": {32382: (9004, FINAL2X + " cold prefill 32K, mean of two runs"),
                          261888: (7455, LIM2X + " 261,888 tokens / ttft 35.13 s, median of two boots"),
                          1048304: (5521, LIM2X + " 1M needle prefill_tok_s")},
    },
    "qwen4-quad": {
        "label": "4 × RTX 3090", "status": "final",
        "decode_tok_s": {4096: (280.5, FULL4RUN + " c1 d4k"), 32768: (273.6, FULL4RUN + " c1 d32k"),
                         131072: (263.8, FULL4RUN + " c1 d131k"),
                         262144: (355.2, LIM4 + " c1 d261888 median of two boots")},
        "itl_ms": {},
        "prefill_tok_s": {32382: (15040, CK4 + " cold prefill 32K"),
                          261888: (14366, LIM4 + " 261,888 tokens / ttft 18.23 s"),
                          1048304: (10507, LIM4 + " 1M needle prefill_tok_s")},
    },
}
# Derived step time at 4K to 130K: ms/step = 1000 / (decode tok/s / (accepted per draft step + 1)), with the accepted per
# draft step of the same cell (the full card's per-cell accept files, two boots pooled: accepted / drafts). A depth with no
# accept file gets no point (262K has none, so it is not in the step-time series).
ACC = {"qwen4-2x": {4096: (522 + 522) / (249 + 249), 32768: (523 + 513) / (248 + 264), 131072: (337 + 343) / (177 + 168)},
       "qwen4-quad": {4096: (532 + 532) / (236 + 236), 32768: (529 + 542) / (242 + 236), 131072: (345 + 345) / (172 + 172)}}
for did, accs in ACC.items():
    for k, acc in accs.items():
        v = POINTS[did]["decode_tok_s"][k][0]
        POINTS[did]["itl_ms"][k] = (round(1000 / (v / (acc + 1)), 2), f"derived: 1000 / (decode {v} / ({acc:.3f} + 1)), same-cell accept")

# 3.0.2.4 release as shipped (MTP), for the README decode chart: 4K and 130K, tok/s (the card's 3.0.2.4 columns)
OLD = {"qwen4-2x": (173.2, 185.4), "qwen4-quad": (191.4, 199.0)}

def main():
    for did, d in POINTS.items():
        pts = {m: {str(k): {"v": v, "src": src} for k, (v, src) in d[m].items()} for m in ("decode_tok_s", "itl_ms", "prefill_tok_s")}
        out = {"id": did, "label": d["label"], "status": d["status"], "engine": "Merlin 3.0.2.5 (vLLM 0.33.0), 2026-12-06 and 12-07",
               "run_label": "bench card, 2026-12-06 and 12-07", "card": CARD, "points": pts}
        (HERE / "data" / f"{did}.json").write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    print("wrote", ", ".join(POINTS))


if __name__ == "__main__":
    main()
