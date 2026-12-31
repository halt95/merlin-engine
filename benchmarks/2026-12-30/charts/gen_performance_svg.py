#!/usr/bin/env python3
"""Writes docs/images/performance.svg (the compact 3.0.3.4 README speed chart):
12 flagship RTX 3090 rows split into 1M-context and 262K-context sections, showing
1-stream decode (Short vs 262K vs 1M), cold prefill (Short vs 262K vs 1M),
8-stream agent throughput, and VRAM KV pool in ~1280 x 1014 px.

    python benchmarks/2026-12-30/charts/gen_performance_svg.py [repo root] [--out PATH]

Source: the bench cards named below (build_data.py for Qwen4-35B-A3B, Muse Glimmer 1.5,
Hy4.1 Flash; carried bench-card medians for earlier families).
"""
import importlib.util as _ilu
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_points(repo_root: Path):
    """Load POINTS from benchmarks/2026-12-{14,24,30}/charts/build_data.py when present."""
    pts_3030, pts_3033, pts_3034 = {}, {}, {}
    for name, rel, target in [
        ("bd3030", "benchmarks/2026-12-14/charts/build_data.py", pts_3030),
        ("bd3033", "benchmarks/2026-12-24/charts/build_data.py", pts_3033),
        ("bd3034", "benchmarks/2026-12-30/charts/build_data.py", pts_3034),
    ]:
        p = repo_root / rel
        if p.is_file():
            sp = _ilu.spec_from_file_location(name, p)
            mod = _ilu.module_from_spec(sp)
            sp.loader.exec_module(mod)
            target.update(getattr(mod, "POINTS", {}))
    return {**pts_3033, **pts_3034}, {**pts_3030, **pts_3034}


def _hat(root):
    """The hat of the header picture, as it stands there."""
    return re.search(r'href="(data:image/png;base64,[^"]+)"', (root / "docs/images/merlin-hero.svg").read_text(encoding="utf-8"))[1]


def _fmt(v):
    return f"{int(float(v) + 0.5):,}"


def _draw_bars(x0, x1, vmax, yt, vals, is_comma, row_h):
    n = len(vals)
    bh = 13.0 if n == 3 else 14.5
    gap = 4.0 if n == 3 else 4.5
    total_h = n * bh + (n - 1) * gap
    y_start = yt + (row_h - total_h) / 2.0
    out = []
    for k, (v, tag, gid, vcol, tcol, bold) in enumerate(vals):
        by = y_start + k * (bh + gap)
        bw = max(2.0, float(v) * (x1 - x0) / vmax)
        vstr = _fmt(v) if is_comma else f"{int(float(v) + 0.5)}"
        fw = "700" if bold else "500"
        fs = "12.5" if n == 3 else "13"
        out.append(
            f'<rect x="{x0:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="3.5" fill="url(#{gid})"/>\n'
            f'<text x="{x0 + bw + 7:.1f}" y="{by + bh - 1.8:.1f}" font-size="{fs}" '
            f'font-weight="{fw}" fill="{vcol}">{vstr}</text>\n'
        )
    return "".join(out)


def main():
    args = sys.argv[1:]
    out_override = None
    if "--out" in args:
        idx = args.index("--out")
        out_override = Path(args[idx + 1])
        args = args[:idx] + args[idx + 2:]

    root = Path(args[0]).resolve() if args else HERE.parents[2]
    out_path = out_override if out_override is not None else (root / "docs/images/performance.svg")

    points, points_3030 = _load_points(root)

    def q4(did):
        d = points_3030[did]["decode_tok_s"]
        p = points_3030[did]["prefill_tok_s"]
        return (d[4096][0], d[259569][0], d[1033799][0]), tuple(p[k][0] for k in sorted(p) if not 100000 < k < 200000)

    def muse(did):
        d = points[did]["decode_tok_s"]
        p = points[did]["prefill_tok_s"]
        return tuple(d[k][0] for k in (4096, 259640, 1033907)), tuple(p[k][0] for k in (32506, 259640, 1033907))

    def hy41():
        d = points["hy4.1-flash-quad"]["decode_tok_s"]
        p = points["hy4.1-flash-quad"]["prefill_tok_s"]
        return (d[3839][0], d[261888][0], None), (p[32357][0], p[261888][0], None)

    q2d, q2p = q4("qwen4-2x")
    q4d, q4p = q4("qwen4-quad")
    m2d, m2p = muse("muse-glimmer-2x")
    m4d, m4p = muse("muse-glimmer-quad")
    h4d, h4p = hy41()

    # Rows: (name, gpus, subtitle, kv_pool, (d_short, d_262k, d_1m), d_short_tag,
    #        (p_short, p_262k, p_1m), p_short_tag, agents_8x)
    sections = [
        ("1M CONTEXT", "Short vs 262K vs 1M-token prompt", "#a78bfa", [
            ("Qwen4-35B-A3B",      "4×", "TP2×PP2+EP · DFlash2", "5.0M", q4d, "4K", q4p, "32K", 1231),
            ("Qwen4-35B-A3B",      "2×", "TP2+EP · DFlash2",     "1.5M", q2d, "4K", q2p, "32K", 1075),
            ("Muse Glimmer 1.5",   "4×", "TP2×PP2 · DFlash2",    "7.9M", m4d, "4K", m4p, "32K",  990),
            ("Muse Glimmer 1.5",   "2×", "TP2 · DFlash2",        "2.4M", m2d, "4K", m2p, "32K",  873),
            ("NemoChonk Nano 95B", "4×", "TP2×PP2+EP · MTP",     "3.4M", (167.9, 161.6, 142.0), "4K", (9044, 9171, 5813), "32K", 638),
        ]),
        ("262K CONTEXT", "Short vs 262K-token prompt (Inkling and Super VL serve up to 1M)", "#5b6cff", [
            ("Inkling 2 Mini*",       "4×", "TP4 · Spec",           "3.0M", (367,   193, None), "4K", (7673, 3599, None), "10K", 1153),
            ("Qwen3.8-27B",           "4×", "TP4 · MTP",            "2.0M", (313,   238, None), "4K", (3903, 2098, None), "10K",  951),
            ("Qwen3.8-27B",           "2×", "TP2 · MTP",            "818K", (245,   141, None), "4K", (2329, 1123, None), "10K",  723),
            ("Flash-Next 125B",       "4×", "TP2×PP2+EP · MTP",     "980K", (197,   177, None), "4K", (7154, 8644, None), "10K",  712),
            ("Ornith 1.5 122B",       "4×", "TP2×PP2+EP · MTP",     "854K", (171,   119, None), "4K", (6519, 2320, None), "10K",  553),
            ("Hy4.1 Flash 220B",      "4×", "TP2×PP2+EP · DFly2.1", "609K", h4d,                "4K", h4p,                "32K",  439),
            ("Nemotron 3.5 Super VL", "4×", "TP2×PP2+EP · MTP",     "1.9M", (178,   145, None), "4K", (4982, 4260, None), "10K",  603),
        ]),
    ]

    W = 1280
    ROW_3, ROW_2, SEC_H, Y_TOP = 66, 52, 36, 244
    DX0, DX1, DMAX = 320.0, 594.0, 400.0
    PX0, PX1, PMAX = 696.0, 932.0, 18000.0
    AG_X, KV_X = 1138.0, 1242.0

    y = Y_TOP
    for si, (_, _, _, rows) in enumerate(sections):
        if si > 0:
            y += 14
        y += SEC_H
        for r in rows:
            y += ROW_3 if r[4][2] is not None else ROW_2
    Y_END = y + 8
    H = Y_END + 92

    parts = [
        f'<text x="{DX0:.0f}" y="206" font-size="15.5" font-weight="700" fill="#eef1fb">1-STREAM DECODE <tspan font-weight="400" fill="#8a93ad">(tok/s)</tspan></text>\n',
        f'<text x="{PX0:.0f}" y="206" font-size="15.5" font-weight="700" fill="#eef1fb">COLD PREFILL <tspan font-weight="400" fill="#8a93ad">(tok/s)</tspan></text>\n',
        f'<text x="{AG_X:.0f}" y="206" font-size="15.5" font-weight="700" fill="#eef1fb" text-anchor="end">8 AT ONCE</text>\n',
        f'<text x="{KV_X:.0f}" y="206" font-size="15.5" font-weight="700" fill="#eef1fb" text-anchor="end">KV POOL</text>\n',
    ]

    for x0, x1, vmax, ticks, is_k in [
        (DX0, DX1, DMAX, [0, 100, 200, 300, 400], False),
        (PX0, PX1, PMAX, [0, 6000, 12000, 18000], True),
    ]:
        for t in ticks:
            x = x0 + t * (x1 - x0) / vmax
            op = 0.16 if t == 0 else 0.055
            lab = f"{t // 1000}K" if (is_k and t > 0) else f"{t:,}"
            parts.append(
                f'<line x1="{x:.1f}" y1="{Y_TOP - 8}" x2="{x:.1f}" y2="{Y_END}" stroke="#ffffff" stroke-opacity="{op}"/>\n'
                f'<text x="{x:.1f}" y="{Y_TOP - 16}" font-size="12" fill="#8a93ad" text-anchor="middle">{lab}</text>\n'
                f'<text x="{x:.1f}" y="{Y_END + 18}" font-size="12" fill="#8a93ad" text-anchor="middle">{lab}</text>\n'
            )

    y = Y_TOP
    desc_items = []
    for si, (sec_title, sec_desc, tag_col, rows) in enumerate(sections):
        if si > 0:
            y += 14
        pill_w = 96 if "1M" in sec_title else 110
        parts.append(
            f'<rect x="32" y="{y + 3}" width="{W - 64}" height="27" rx="7" '
            f'fill="{tag_col}" fill-opacity="0.10" stroke="{tag_col}" stroke-opacity="0.28"/>\n'
            f'<rect x="40" y="{y + 6.5}" width="{pill_w}" height="20" rx="5" fill="{tag_col}" fill-opacity="0.22"/>\n'
            f'<text x="{40 + pill_w / 2:.1f}" y="{y + 20.5}" font-size="11.5" font-weight="800" '
            f'fill="#ffffff" text-anchor="middle" letter-spacing="0.8">{sec_title}</text>\n'
            f'<text x="{40 + pill_w + 12}" y="{y + 20.5}" font-size="12" fill="#c9d1e6">{sec_desc}</text>\n'
        )
        y += SEC_H

        for i, (name, gpus, sub, kv, dec, dstag, pre, pstag, ag8) in enumerate(rows):
            ds, d262, d1m = dec
            ps, p262, p1m = pre
            rh = ROW_3 if d1m is not None else ROW_2
            yt = y
            yc = yt + rh / 2.0
            if i % 2 == 0:
                parts.append(
                    f'<rect x="32" y="{yt + 2}" width="{W - 64}" height="{rh - 4}" rx="8" '
                    f'fill="#ffffff" fill-opacity="0.025"/>\n'
                )
            gpu_col = "#7cc4ff" if gpus == "4×" else "#a78bfa"
            parts.append(
                f'<text x="46" y="{yc - 3:.1f}" font-size="15.5" font-weight="600" fill="#eef1fb">{name}</text>\n'
                f'<rect x="256" y="{yc - 16:.1f}" width="38" height="19" rx="5" '
                f'fill="{gpu_col}" fill-opacity="0.15" stroke="{gpu_col}" stroke-opacity="0.4"/>\n'
                f'<text x="275" y="{yc - 2.5:.1f}" font-size="11.5" font-weight="700" '
                f'fill="{gpu_col}" text-anchor="middle">{gpus}</text>\n'
                f'<text x="46" y="{yc + 14:.1f}" font-size="12" fill="#8a93ad">{sub}</text>\n'
            )

            d_vals = [
                (ds,   dstag,  "shortGrad",   "#c9d1e6", "#8a93ad", False),
                (d262, "262K", "long262Grad", "#eef1fb" if d1m is not None else "#ffffff", "#9aa6ff", d1m is None),
            ]
            p_vals = [
                (ps,   pstag,  "shortGrad",   "#c9d1e6", "#8a93ad", False),
                (p262, "262K", "long262Grad", "#eef1fb" if p1m is not None else "#ffffff", "#9aa6ff", p1m is None),
            ]
            if d1m is not None:
                d_vals.append((d1m, "1M", "long1mGrad", "#ffffff", "#d9ccff", True))
                p_vals.append((p1m, "1M", "long1mGrad", "#ffffff", "#d9ccff", True))

            parts.append(_draw_bars(DX0, DX1, DMAX, yt, d_vals, False, rh))
            parts.append(_draw_bars(PX0, PX1, PMAX, yt, p_vals, True, rh))
            parts.append(
                f'<text x="{AG_X:.0f}" y="{yc + 5:.1f}" font-size="15.5" font-weight="700" '
                f'fill="#7cc4ff" text-anchor="end">{ag8:,}</text>\n'
                f'<text x="{KV_X:.0f}" y="{yc + 5:.1f}" font-size="14" font-weight="600" '
                f'fill="#eef1fb" text-anchor="end">{kv}</text>\n'
            )
            d_desc = f"{_fmt(ds)}@{dstag}, {_fmt(d262)}@262K" + (f", {_fmt(d1m)}@1M" if d1m is not None else "")
            p_desc = f"{_fmt(ps)}@{pstag}, {_fmt(p262)}@262K" + (f", {_fmt(p1m)}@1M" if p1m is not None else "")
            desc_items.append(f"{name} {gpus} 3090: decode {d_desc}; prefill {p_desc}; 8 at once {ag8:,} tok/s; KV pool {kv}")
            y += rh

    desc = "Flagship RTX 3090 (220 W, P2P, thinking on) decode, cold prefill, 8-agent throughput, and VRAM KV pool. " + "; ".join(desc_items) + "."

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="ttl dsc">
<title id="ttl">Merlin 3.0.3.4 — Decode, Prefill, 8 at Once &amp; KV Pool</title>
<desc id="dsc">{desc}</desc>
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0a0f24"/><stop offset="0.55" stop-color="#121638"/><stop offset="1" stop-color="#1d1145"/></linearGradient>
  <radialGradient id="glowA" cx="0.82" cy="0.18" r="0.55"><stop offset="0" stop-color="#5b6cff" stop-opacity="0.38"/><stop offset="1" stop-color="#5b6cff" stop-opacity="0"/></radialGradient>
  <radialGradient id="glowB" cx="0.08" cy="1.0" r="0.6"><stop offset="0" stop-color="#2fb3ff" stop-opacity="0.16"/><stop offset="1" stop-color="#2fb3ff" stop-opacity="0"/></radialGradient>
  <linearGradient id="shortGrad" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#2fb3ff"/><stop offset="1" stop-color="#7cc4ff"/></linearGradient>
  <linearGradient id="long262Grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#4450d8"/><stop offset="1" stop-color="#5b6cff"/></linearGradient>
  <linearGradient id="long1mGrad" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#a78bfa"/><stop offset="1" stop-color="#d9ccff"/></linearGradient>
  <clipPath id="card"><rect width="{W}" height="{H}" rx="18"/></clipPath>
</defs>
<style>text{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif;font-variant-numeric:tabular-nums}}</style>
<g clip-path="url(#card)">
  <rect width="{W}" height="{H}" fill="url(#bg)"/>
  <rect width="{W}" height="{H}" fill="url(#glowA)"/>
  <rect width="{W}" height="{H}" fill="url(#glowB)"/>
  <path transform="translate(24 -14)" d="M1196.0,54.0 L1198.6,60.4 L1205.5,60.9 L1200.3,65.4 L1201.9,72.1 L1196.0,68.5 L1190.1,72.1 L1191.7,65.4 L1186.5,60.9 L1193.4,60.4 Z" fill="#ffd77a" fill-opacity="0.55"/><path transform="translate(56 -36)" d="M992.0,86.0 L993.6,89.8 L997.7,90.1 L994.6,92.8 L995.5,96.9 L992.0,94.7 L988.5,96.9 L989.4,92.8 L986.3,90.1 L990.4,89.8 Z" fill="#ffffff" fill-opacity="0.4"/><path transform="translate(14 -66)" d="M1214.0,189.0 L1215.9,193.5 L1220.7,193.8 L1217.0,197.0 L1218.1,201.7 L1214.0,199.2 L1209.9,201.7 L1211.0,197.0 L1207.3,193.8 L1212.1,193.5 Z" fill="#ffffff" fill-opacity="0.35"/>
  <!-- The Merlin hat logo is not covered by the Apache License 2.0; see "Merlin hat logo" in NOTICE. -->
  <image x="1084" y="28" width="124" height="93" href="%HAT%"/>
  <text x="44" y="82" font-size="54" font-weight="700" fill="#ffffff" letter-spacing="-1">Merlin</text>
  <rect x="230" y="49" width="118.4" height="30" rx="15" fill="#a78bfa" fill-opacity="0.16" stroke="#a78bfa" stroke-opacity="0.45"/>
  <text x="289.2" y="69" font-size="15" font-weight="600" fill="#d9ccff" text-anchor="middle">engine 3.0.3.4</text>
  <text x="44" y="119" font-size="21" font-weight="600" fill="#eef1fb">Decode, prefill, 8 at once and KV pool</text>
  <text x="44" y="146" font-size="15" fill="#9aa4bf">Flagship RTX 3090 profiles  ·  220 W with P2P  ·  thinking on</text>
  <rect x="826" y="139" width="16" height="14" rx="4" fill="url(#shortGrad)"/><text x="849" y="151" font-size="13.5" fill="#c9d1e6">Short prompt</text>
  <rect x="965" y="139" width="16" height="14" rx="4" fill="url(#long262Grad)"/><text x="988" y="151" font-size="13.5" fill="#c9d1e6">262K context</text>
  <rect x="1105" y="139" width="16" height="14" rx="4" fill="url(#long1mGrad)"/><text x="1128" y="151" font-size="13.5" fill="#c9d1e6">1M context</text>
  <line x1="36" y1="174" x2="{W - 36}" y2="174" stroke="#ffffff" stroke-opacity="0.09"/>
  {"".join(parts)}
  <text x="44" y="{H - 38}" font-size="12.5" fill="#8a93ad">Short prompts: decode at 4K; prefill at 32K in the 1M group and on Hy4.1 Flash, at 10K on the others. KV pool: tokens held in VRAM.</text>
  <text x="44" y="{H - 18}" font-size="12.5" fill="#8a93ad">Fine-tunes (abliterated, ThinkingCap, Swift1.5) and 1× rows are in the bench cards. * Inkling: speeds from 3.0.2.3.</text>
</g>
</svg>
'''
    svg = svg.replace("%HAT%", _hat(root))
    out_path.write_bytes(svg.encode("utf-8"))
    print(f"ok, wrote {out_path} ({W}x{H})")


if __name__ == "__main__":
    main()
