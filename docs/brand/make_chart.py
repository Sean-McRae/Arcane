#!/usr/bin/env python3
"""Create the Arcane production-tuning benchmark chart (dark + light SVG).

Data: neutral bench on Radeon 8060S (gfx1151), Qwen4-35B-A3B production layout,
aggregate tokens/s at 1 / 2 / 4 concurrent streams, before and after the
BF16 MTP draft head + MtpSpans fc_hidden fix (measured 2026-12-04/19).
"""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "img"
DATA = [("1 stream", 69.6, 123.8), ("2 streams", 105.9, 181.8), ("4 streams", 152.8, 223.4)]


def chart(theme):
    dark = theme == "dark"
    bg = "#0b0620" if dark else "#faf8ff"
    border = "#3a2b78" if dark else "#cdc2ee"
    grid = "#231a4d" if dark else "#ebe5fb"
    fg = "#f3eeff" if dark else "#1a1238"
    muted = "#a79dd6" if dark else "#5a4f85"
    old = "#4a3d86" if dark else "#b8acdf"
    new1 = "#38bdf8"
    new2 = "#a78bfa"
    W, H = 760, 350
    x0, x1 = 74, 730
    y_top, y_base = 96, 288
    ymax = 250
    rows = []
    rows.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Grouped bar chart: Arcane production tuning, aggregate decode throughput in tokens per second at 1, 2 and 4 concurrent streams: before 69.6, 105.9, 152.8; after 123.8, 181.8, 223.4. Measured on Radeon 8060S." font-family="-apple-system,BlinkMacSystemFont,\'Segoe UI\',\'Noto Sans\',Helvetica,Arial,sans-serif">')
    rows.append(f'<rect x="0.5" y="0.5" width="{W-1}" height="{H-1}" rx="10" fill="{bg}" stroke="{border}"/>')
    rows.append(f'<text x="22" y="34" font-size="18" font-weight="700" fill="{fg}">Arcane production tuning: aggregate decode throughput</text>')
    rows.append(f'<text x="22" y="56" font-size="13" fill="{muted}">Qwen4-35B-A3B · neutral bench · tokens/s at 1 / 2 / 4 concurrent streams</text>')
    # grid + y labels
    for val in (0, 50, 100, 150, 200, 250):
        y = y_base - (val / ymax) * (y_base - y_top)
        rows.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{grid}" stroke-width="1"/>')
        if val:
            rows.append(f'<text x="{x0-10}" y="{y+4:.1f}" font-size="12" text-anchor="end" fill="{muted}">{val}</text>')
    rows.append(f'<text x="{W-22}" y="34" font-size="12" text-anchor="end" fill="{muted}">tokens/s</text>')
    # legend
    rows.append(f'<rect x="{W-206}" y="46" width="12" height="12" rx="3" fill="{old}"/>')
    rows.append(f'<text x="{W-188}" y="56" font-size="12" fill="{muted}">before</text>')
    rows.append(f'<rect x="{W-128}" y="46" width="12" height="12" rx="3" fill="url(#gnew)"/>')
    rows.append(f'<text x="{W-110}" y="56" font-size="12" fill="{muted}">Arcane stack</text>')
    rows.append(f'<defs><linearGradient id="gnew" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="{new1}"/><stop offset="1" stop-color="{new2}"/></linearGradient></defs>')
    n = len(DATA)
    group_w = (x1 - x0) / n
    bw = 54
    for i, (label, before, after) in enumerate(DATA):
        cx = x0 + group_w * (i + 0.5)
        for j, (val, fill, name) in enumerate(((before, old, "before"), (after, "url(#gnew)", "after"))):
            bx = cx - bw - 4 if j == 0 else cx + 4
            bh = (val / ymax) * (y_base - y_top)
            by = y_base - bh
            rows.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="5" fill="{fill}"/>')
            rows.append(f'<text x="{bx+bw/2:.1f}" y="{by-7:.1f}" font-size="13" font-weight="700" text-anchor="middle" fill="{fg}">{val:.1f}</text>')
        gain = (after / before - 1) * 100
        rows.append(f'<text x="{cx:.1f}" y="{y_base+22}" font-size="13" font-weight="600" text-anchor="middle" fill="{fg}">{label}</text>')
        rows.append(f'<text x="{cx:.1f}" y="{y_base+40}" font-size="12" text-anchor="middle" fill="{new2}">+{gain:.0f}%</text>')
    rows.append(f'<text x="22" y="{H-12}" font-size="11" fill="{muted}">Radeon 8060S (gfx1151) · Qwen4-35B-A3B EXL3 + vision + abliteration · BF16 MTP drafts + MtpSpans fix · 2026-12-04/19</text>')
    rows.append('</svg>')
    return "\n".join(rows)


for theme in ("dark", "light"):
    p = OUT / f"arcane-production-speedup-{theme}.svg"
    p.write_text(chart(theme))
    print("wrote", p)
