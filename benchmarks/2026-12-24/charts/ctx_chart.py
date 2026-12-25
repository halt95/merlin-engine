"""Context chart: cold prefill and single-stream decode on one shared x-axis (4K to 1M).
One or more series, one data file each. A depth gets a point only where the card has a measured value."""
from __future__ import annotations

from common import FG, LINE, MUTE, COLORS, fmtnum, plt, strip_save, watermark

# nominal depth label -> x position (log-ish spacing); data keys (prompt tokens) snap to the nearest nominal depth
DEPTHS = [("4K", 4096), ("32K", 32768), ("130K", 131072), ("262K", 262144), ("1M", 1048576)]
XPOS = [0.0, 1.0, 2.0, 3.0, 4.15]
PANELS = [("Cold prefill (tok/s)", "prefill_tok_s", "{:,.0f}"),
          ("Decode, single stream (tok/s)", "decode_tok_s", "{:.0f}")]


def xpos(tokens: int) -> float:
    i = min(range(len(DEPTHS)), key=lambda j: abs(DEPTHS[j][1] - tokens))
    return XPOS[i]


def render(spec: dict, data: dict, out) -> list[str]:
    series = [(data[s["data"]], s) for s in spec["series"]]
    draft = any(dd.draft for dd, _ in series)
    n = spec.get("depths", len(DEPTHS))  # how many of the nominal depths the axis shows
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 7.0), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.12, hspace=0.36)
    fig.text(0.011, 0.965, spec["title"], fontsize=15.5, weight="bold", color=FG, va="top")
    if spec.get("subtitle"):
        fig.text(0.011, 0.912, spec["subtitle"], fontsize=9.6, color=MUTE, va="top")
    used: list[str] = []
    for ax, (title, metric, fmt) in zip(axes, PANELS):
        ymax = 0.0
        for dd, s in series:
            pts = dd.pts(metric)
            if not pts:
                continue
            col = COLORS[s.get("color", "teal")]
            xs = [xpos(k) for k in sorted(pts)]
            ys = [pts[k] for k in sorted(pts)]
            ymax = max(ymax, max(ys))
            ax.plot(xs, ys, color=col, lw=2.6, marker="o", ms=6.5, zorder=3, label=s["label"])
            for k, x, y in zip(sorted(pts), xs, ys):
                # the lower of two close series at the same x gets its label below the point
                rivals = [d2.pts(metric).get(k) for d2, _ in series if d2 is not dd]
                below = any(v is not None and y < v and (v - y) < 0.3 * max(v, y) for v in rivals)
                p = dd.point(metric, k)
                ax.annotate(p.get("text") or fmtnum(fmt, dd.label_v(metric, k)), (x, y),
                            xytext=(0, -17) if below else (0, 9), textcoords="offset points", ha="center",
                            fontsize=9, color=col)
                used.append(f"{dd.id}\t{metric}\t{k}\t{y}\t{p['src']}")
        ax.set_xlim(-0.4, XPOS[n - 1] + 0.4)
        ax.set_ylim(0, ymax * 1.2)
        ax.set_xticks(XPOS[:n])
        ax.set_xticklabels([d[0] for d in DEPTHS[:n]])
        ax.tick_params(axis="x", labelbottom=True, labelsize=10.5)
        ax.tick_params(axis="y", labelsize=10)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y", color=LINE, lw=1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_axisbelow(True)
        ax.text(0, 1.07, title, transform=ax.transAxes, fontsize=12, weight="bold", color=FG)
        if ax is axes[-1]:  # the decode panel has every series
            axes[0].legend(*ax.get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False, fontsize=10.5, ncol=len(series))
    axes[1].set_xlabel("context depth (tokens)", fontsize=10)
    if spec.get("note"):
        fig.text(0.011, 0.018, spec["note"], fontsize=8.4, color=MUTE, va="bottom")
    if draft:
        watermark(fig)
    strip_save(fig, out)
    return used
