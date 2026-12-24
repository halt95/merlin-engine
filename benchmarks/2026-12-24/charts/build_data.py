"""Writes data/<series>.json for the 3.0.3.2 bench card of Muse Glimmer 1.5 30B (2x, 4x). Every number carries a source."""
import json
from pathlib import Path

HERE = Path(__file__).parent
CARD = "benchmarks/2026-12-24/Muse-Glimmer-1.5-30B-BENCH-CARD.md"

# metric -> {depth key (prompt tokens): (value, source)}; prefill keys are the cold prompt tokens
POINTS = {
    'muse-glimmer-2x': {
        "label": "2 × RTX 3090", "card": CARD,
        'decode_tok_s': {4096: (303.3, 'release build, 2026-12-23 (2x, DFlash2) 3 sends, range 277.9 to 321.0, up to 256 out'),
                          32768: (254.5, 'release build, 2026-12-24 (2x, DFlash2) 3 sends, range 222.2 to 265.1, up to 256 out'),
                          130448: (348.5, 'release build, 2026-12-24 (2x, DFlash2) 3 sends, range 290.9 to 349.2, decode ladder, thinking on, up to 256 out, natural stop, cold'),
                          259640: (247.1, 'last build before the release, 2026-12-23 (2x, DFlash2) 3 sends, range 246.7 to 338.2, decode ladder, thinking on, up to 256 out, natural stop, cold'),
                          1033869: (246.2, 'last build before the release, 2026-12-23 (2x, DFlash2) 3 sends, range 214.9 to 262.5, decode ladder, thinking on, up to 256 out, natural stop, cold')},
        'prefill_tok_s': {32506: (3535, 'last build before the release, 2026-12-23 (2x, DFlash2) cold 32K, first token 9.195 s, 2 sends'),
                          130448: (2841, 'last build before the release, 2026-12-23 (2x, DFlash2) decode ladder, cold 131K, 130,448 tokens, first token 45.92 s, median of 3 sends'),
                          259640: (2260, 'last build before the release, 2026-12-23 (2x, DFlash2) decode ladder, cold 262K, 259,640 tokens, first token 114.9 s, median of 3 sends'),
                          1033869: (1018, 'last build before the release, 2026-12-23 (2x, DFlash2) decode ladder, cold 1M, 1,033,869 tokens, first token 1016.0 s, median of 3 sends')},
    },
    'muse-glimmer-quad': {
        "label": "4 × RTX 3090", "card": CARD,
        'decode_tok_s': {4096: (314.4, 'release build, 2026-12-23 (4x, DFlash2) 3 sends, range 307.4 to 331.1, up to 256 out'),
                          32768: (254.7, 'release build, 2026-12-23 (4x, DFlash2) 3 sends, range 247.8 to 289.2, up to 256 out'),
                          130448: (363.2, 'release build, 2026-12-23 (4x, DFlash2) 3 sends, range 363.0 to 374.3, decode ladder, thinking on, up to 256 out, natural stop, cold'),
                          259640: (318.5, 'release build, 2026-12-23 (4x, DFlash2) 3 sends, range 309.0 to 321.0, decode ladder, thinking on, up to 256 out, natural stop, cold'),
                          1033869: (283.7, 'release build, 2026-12-23 (4x, DFlash2) 3 sends, range 223.5 to 312.5, decode ladder, thinking on, up to 256 out, natural stop, cold')},
        'prefill_tok_s': {32506: (6101, 'release build, 2026-12-23 (4x, DFlash2) cold 32K, first token 5.328 s, 2 sends'),
                          130448: (5070, 'release build, 2026-12-23 (4x, DFlash2) decode ladder, cold 131K, 130,448 tokens, first token 25.73 s, median of 3 sends'),
                          259640: (4058, 'release build, 2026-12-23 (4x, DFlash2) decode ladder, cold 262K, 259,640 tokens, first token 63.98 s, median of 3 sends'),
                          1033869: (1852, 'release build, 2026-12-23 (4x, DFlash2) decode ladder, cold 1M, 1,033,869 tokens, first token 558.1 s, median of 3 sends')},
    },
}


def main():
    for did, d in POINTS.items():
        ms = ("decode_tok_s", "prefill_tok_s")
        missing = [f"{m}:{k}" for m in ms for k, t in d[m].items() if t[0] is None]
        pts = {m: {str(k): {"v": t[0], "src": t[1], **({"text": t[2]} if len(t) > 2 else {})} for k, t in d[m].items()} for m in ms}
        out = {"id": did, "label": d["label"], "status": "draft" if missing else "final", "engine": "Merlin 3.0.3.2 (vLLM 0.35.0)",
               "run_label": "bench card, 2026-12-23", "card": d["card"], "points": pts}
        (HERE / "data").mkdir(exist_ok=True)
        (HERE / "data" / f"{did}.json").write_bytes((json.dumps(out, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
        print(did, out["status"], "missing:", ", ".join(missing) or "none")


if __name__ == "__main__":
    main()
