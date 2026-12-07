"""Shared style, data loading and output hygiene for the Merlin release charts: teal / orange / indigo on white,
DejaVu Sans in matplotlib, Segoe UI in the HTML cards."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

FG, MUTE, LINE = "#1f2933", "#6b7785", "#e4e7eb"
TEAL, ORANGE, IND = "#0f766e", "#c2410c", "#4c51bf"
BLUE, AMBER = "#2a6fdb", "#d97706"            # huihui-decode chart pair (as shipped)
TEAL_BG, ORANGE_BG, IND_BG, GREY_BG = "#e6f2f1", "#fbeee8", "#ecedf9", "#f5f6f8"
COLORS = {"teal": TEAL, "orange": ORANGE, "indigo": IND, "blue": BLUE, "amber": AMBER}
DRAFT_TEXT = "DRAFT — pending release bench"


def fmtnum(spec: str, v) -> str:
    """Format like spec ("{:,.0f}", "{:.1f}") but round half up, as the bench cards and README do."""
    import re as _re
    from decimal import ROUND_HALF_UP, Decimal
    m = _re.search(r"\.(\d+)f", spec)
    nd = int(m.group(1)) if m else 0
    q = Decimal(repr(float(v))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    return spec.format(q)

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": FG, "axes.edgecolor": FG,
                     "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG})

DEPTH_LABEL = {4096: "4K", 32768: "32K", 131072: "130K", 136515: "136K", 261120: "255K", 262144: "262K"}
METRICS = ("itl_ms", "decode_tok_s", "prefill_tok_s", "conc_agg_tok_s")


class Data:
    """One checkpoint's data file. Every number is {"v": value, "src": "record path / run dir"}."""

    def __init__(self, path: Path):
        self.path = path
        self.raw = json.loads(path.read_text(encoding="utf-8"))
        self.id = self.raw["id"]
        self.label = self.raw.get("label", self.id)
        self.status = self.raw.get("status", "draft")
        for m, pts in self.raw.get("points", {}).items():
            for k, p in pts.items():
                if not isinstance(p, dict) or "v" not in p or not p.get("src"):
                    raise SystemExit(f"{path.name}: points.{m}.{k} needs {{'v':..,'src':..}} (every number carries a source)")
        for k, p in self.raw.get("facts", {}).items():
            if not isinstance(p, dict) or "v" not in p or not p.get("src"):
                raise SystemExit(f"{path.name}: facts.{k} needs {{'v':..,'src':..}}")

    @property
    def draft(self) -> bool:
        return self.status != "final"

    def pts(self, metric: str) -> dict[int, float]:
        return {int(k): p["v"] for k, p in self.raw.get("points", {}).get(metric, {}).items() if p["v"] is not None}

    def label_v(self, metric: str, key):
        """The value a label prints: the raw value when the data file carries one (rounded once, from raw), else v."""
        p = self.point(metric, key)
        return None if p is None else p.get("raw", p["v"])

    def point(self, metric: str, key) -> dict | None:
        return self.raw.get("points", {}).get(metric, {}).get(str(key))

    def fact(self, key: str) -> dict | None:
        return self.raw.get("facts", {}).get(key)


def load_dir(d: Path) -> dict[str, Data]:
    out = {}
    for p in sorted(d.glob("*.json")):
        x = Data(p)
        out[x.id] = x
    if not out:
        raise SystemExit(f"no data files in {d}")
    return out


def strip_save(fig, path: Path, dpi: int = 110) -> None:
    """Save pixels only: no PNG text chunks (Software, dates)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, facecolor="white")
    plt.close(fig)
    im = Image.open(tmp).convert("RGB")
    clean = Image.new("RGB", im.size)
    clean.paste(im)
    clean.save(path, optimize=True)
    tmp.unlink()


def watermark(fig, text: str = DRAFT_TEXT) -> None:
    fig.text(0.5, 0.5, text, fontsize=34, color="#c2410c", alpha=0.16, rotation=28, ha="center", va="center",
             weight="bold", zorder=100)
    fig.text(0.985, 0.012, text, fontsize=9, color=ORANGE, ha="right", va="bottom", weight="bold", zorder=100)
