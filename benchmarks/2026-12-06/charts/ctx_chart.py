"""Context-depth chart: cold prefill / single-stream decode / decode step time (ITL), the same chart the 27B ships
(qwen38-27b-v1.3.0-ctx-pp-tg-itl.png). One or more series, one data file each."""
from __future__ import annotations

from common import (fmtnum, COLORS, DEPTH_LABEL, FG, LINE, MUTE, plt, strip_save, watermark)

STEP_TITLE = "Decode step time (median ITL)"
PANELS = [("Cold prefill", "tokens / s", "prefill_tok_s", "{:,.0f}"),
          ("Decode, single stream", "tokens / s", "decode_tok_s", "{:.0f}"),
          (STEP_TITLE, "ms", "itl_ms", "{:.1f}")]


def render(spec: dict, data: dict, out) -> list[str]:
    series = [(data[s["data"]], s) for s in spec["series"]]
    depths = sorted({d for dd, _ in series for m in ("decode_tok_s", "itl_ms") for d in dd.pts(m)}
                    | set(spec.get("depths", [4096, 32768, 131072])))
    # prefill is plotted at the depths the bench actually measured (prompt tokens), which differ from the decode ladder
    pdepths = sorted({d for dd, _ in series for d in dd.pts("prefill_tok_s")})
    xmax = max(depths + pdepths)
    draft = any(dd.draft for dd, _ in series)
    fig = plt.figure(figsize=(10.4, 12.6))
    fig.text(0.011, 0.972, spec["title"], fontsize=15.5, weight="bold", color=FG)
    if spec.get("subtitle"):
        fig.text(0.011, 0.953, spec["subtitle"], fontsize=9.3, color=MUTE)
    tops = [0.70, 0.395, 0.09]
    used: list[str] = []
    for (title, unit, metric, fmt), top in zip(PANELS, tops):
        ax = fig.add_axes([0.10, top, 0.895, 0.215])
        ymax = 0.0
        have = False
        for dd, s in series:
            pts = dd.pts(metric)
            if not pts:
                continue
            have = True
            col = COLORS[s.get("color", "teal")]
            xs = sorted(pts)
            ys = [pts[x] for x in xs]
            ymax = max(ymax, max(ys))
            ax.plot(xs, ys, color=col, lw=2.6, marker="o", ms=6.5, zorder=3, label=s["label"])
            for x, y in zip(xs, ys):
                # the lower of two close series at the same x gets its label below the point
                rivals = [d2.pts(metric).get(x) for d2, _ in series if d2 is not dd]
                below = any(v is not None and y < v and (v - y) < 0.12 * max(v, y) for v in rivals)
                ax.annotate(fmtnum(fmt, dd.label_v(metric, x)), (x, y), xytext=(6, -15) if below else (6, 8), textcoords="offset points",
                            fontsize=8.2, color=col)
                used.append(f"{dd.id}\t{metric}\t{x}\t{y}\t{dd.point(metric, x)['src']}")
        pmax = max(pdepths) if metric == "prefill_tok_s" else max(depths)  # each panel scales to its own depths (prefill reaches 1M)
        ax.set_xlim(-0.006 * pmax, pmax * 1.09)
        ax.set_ylim(0, (ymax * 1.18) if have else 1)
        if metric == "prefill_tok_s":
            ax.set_xticks(pdepths)
            ax.set_xticklabels([f"{d:,}" for d in pdepths])
            ax.tick_params(axis="x", labelsize=9, labelcolor=MUTE)
        else:
            ax.set_xticks(depths)
            ax.set_xticklabels([DEPTH_LABEL.get(d, f"{d // 1024}K") for d in depths] if top == tops[-1] else [""] * len(depths))
        ax.set_ylabel(unit, fontsize=10)
        ax.grid(axis="y", color=LINE, lw=1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10)
        if metric == "prefill_tok_s":
            ax.tick_params(axis="x", labelsize=9)
            ax.set_xlabel("prompt tokens of each cold prefill", fontsize=9, color=MUTE)
        ax.text(0, 1.06, title, transform=ax.transAxes, fontsize=12, weight="bold", color=FG)
        if not have:
            ax.text(0.5, 0.5, "pending release bench", transform=ax.transAxes, ha="center", va="center",
                    fontsize=14, color=MUTE)
            ax.set_yticks([])
        if top == tops[0]:
            # above the axes, right of the panel title: never under a data label
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=10, ncol=len(series))
        if top == tops[-1]:
            ax.set_xlabel("prompt depth (tokens)", fontsize=10)
    notes = spec.get("note") or ""
    srcs = sorted({dd.raw.get("run_label", dd.path.name) for dd, _ in series if any(dd.pts(m) for m in ("itl_ms", "decode_tok_s", "prefill_tok_s"))})
    fig.text(0.011, 0.012, (notes + "\n" if notes else "") + "Source: " + "; ".join(srcs), fontsize=7.8, color=MUTE,
             va="bottom", linespacing=1.5)
    if draft:
        watermark(fig)
    strip_save(fig, out)
    return used
