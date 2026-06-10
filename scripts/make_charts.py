#!/usr/bin/env python3
"""Generate dark-themed SVG comparison charts for the README (no matplotlib dependency).
All numbers are the verified effective tok/s / speedups from results/*.json + the canonical PLD table."""
import os

BG, PANEL, GRID, TEXT, MUTED = "#0b1020", "#0e1a33", "#22304f", "#f8fafc", "#aab6d3"
GRAY, TEAL, BLUE, PURPLE, ORANGE = "#64748b", "#5eead4", "#7dd3fc", "#a78bfa", "#fca66b"
FONT = "ui-sans-serif,Helvetica,Arial,sans-serif"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------- chart 1: grouped throughput
def throughput_chart():
    W, H = 900, 430
    groups = [
        ("Llama-3.1-8B · cached-doc RAG", [("Base (plain)", 5.72, GRAY), ("+ cache-reuse", 10.20, TEAL), ("+ reuse × PLD", 24.0, PURPLE)]),
        ("Qwen3-4B · cached-doc RAG", [("Base (plain)", 10.59, GRAY), ("+ cache-reuse", 16.24, TEAL), ("+ reuse × PLD", 18.55, PURPLE)]),
    ]
    ml, mr, mt, mb = 64, 30, 86, 78
    pw, ph = W - ml - mr, H - mt - mb
    ymax = 26
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}">']
    s.append(f'<rect width="{W}" height="{H}" rx="16" fill="{BG}"/>')
    s.append(f'<text x="{ml}" y="40" font-size="21" font-weight="800" fill="{TEXT}">Decode throughput vs. the base model</text>')
    s.append(f'<text x="{ml}" y="64" font-size="13.5" fill="{MUTED}">effective tokens/sec (output ÷ total wall incl. prefill) · base M4 Mac mini · batch=1 · temp 0</text>')
    # y gridlines + labels
    for i in range(0, ymax + 1, 5):
        y = mt + ph - (i / ymax) * ph
        s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{ml-10}" y="{y+4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{i}</text>')
    gw = pw / len(groups)
    bw = 86
    for gi, (gname, bars) in enumerate(groups):
        gx = ml + gi * gw
        total = len(bars) * bw + (len(bars) - 1) * 16
        x0 = gx + (gw - total) / 2
        for bi, (lab, val, col) in enumerate(bars):
            bx = x0 + bi * (bw + 16)
            bh = (val / ymax) * ph
            by = mt + ph - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="6" fill="{col}"/>')
            s.append(f'<text x="{bx+bw/2:.1f}" y="{by-8:.1f}" font-size="15" font-weight="800" fill="{TEXT}" text-anchor="middle">{val:.1f}</text>')
            s.append(f'<text x="{bx+bw/2:.1f}" y="{mt+ph+18:.1f}" font-size="11" fill="{MUTED}" text-anchor="middle">{esc(lab)}</text>')
        s.append(f'<text x="{gx+gw/2:.1f}" y="{mt+ph+44:.1f}" font-size="13" font-weight="700" fill="{TEXT}" text-anchor="middle">{esc(gname)}</text>')
    # 4.19x callout arrow on the tall Llama bar
    s.append(f'<g transform="translate({ml+pw*0.0+0},0)">')
    s.append(f'<rect x="{ml+118}" y="{mt+6}" width="92" height="30" rx="15" fill="{PANEL}" stroke="{PURPLE}" stroke-width="1.5"/>')
    s.append(f'<text x="{ml+164}" y="{mt+26}" font-size="15" font-weight="800" fill="{PURPLE}" text-anchor="middle">4.19×</text>')
    s.append('</g>')
    s.append('</svg>')
    open(os.path.join(OUT, "chart_throughput.svg"), "w").write("\n".join(s))
    print("wrote docs/chart_throughput.svg")


# ---------------------------------------------------------------- chart 2: speedup bars
def speedup_chart():
    rows = [
        ("Cached-doc RAG · reuse × PLD (Llama-8B)", 4.19, PURPLE),
        ("Doc-edit · PLD (Qwen3-8B)", 2.94, TEAL),
        ("Prompt-cache reuse / request (Qwen-4B)", 2.13, BLUE),
        ("Doc-edit · PLD (Llama-8B)", 2.02, TEAL),
        ("Code-RAG · cache-reuse (Qwen-4B)", 1.76, BLUE),
        ("Code-edit · PLD (Llama-8B)", 1.45, TEAL),
        ("Generate essay · draft-SD (Llama-8B)", 1.29, ORANGE),
        ("RAG-quote · PLD (Llama-8B)", 1.27, TEAL),
    ]
    W = 900
    rowh, top, ml, mr = 38, 96, 320, 90
    H = top + rowh * len(rows) + 30
    pw = W - ml - mr
    xmax = 4.5
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}">']
    s.append(f'<rect width="{W}" height="{H}" rx="16" fill="{BG}"/>')
    s.append(f'<text x="40" y="42" font-size="21" font-weight="800" fill="{TEXT}">Speedup over plain decode, by scenario</text>')
    s.append(f'<text x="40" y="66" font-size="13.5" fill="{MUTED}">× faster than the base model at <tspan fill="{TEAL}">equal quality</tspan> (argmax-faithful / bit-exact) · base M4 · paired A/B</text>')

    def xs(v):
        return ml + (v / xmax) * pw
    # gridlines at 1,2,3,4
    for g in (1, 2, 3, 4):
        x = xs(g)
        dash = ' stroke-dasharray="4 4"' if g == 1 else ''
        col = "#8b9bc7" if g == 1 else GRID
        s.append(f'<line x1="{x:.1f}" y1="{top-12}" x2="{x:.1f}" y2="{H-30}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{x:.1f}" y="{H-12}" font-size="11" fill="{MUTED}" text-anchor="middle">{g}×</text>')
    s.append(f'<text x="{xs(1):.1f}" y="{top-18}" font-size="11" font-weight="700" fill="#8b9bc7" text-anchor="middle">base = 1×</text>')
    for i, (lab, val, col) in enumerate(rows):
        y = top + i * rowh
        bw = xs(val) - ml
        s.append(f'<text x="{ml-14}" y="{y+rowh/2+4:.1f}" font-size="12.5" fill="{TEXT}" text-anchor="end">{esc(lab)}</text>')
        s.append(f'<rect x="{ml}" y="{y+6:.1f}" width="{bw:.1f}" height="{rowh-14}" rx="5" fill="{col}"/>')
        s.append(f'<text x="{ml+bw+8:.1f}" y="{y+rowh/2+4:.1f}" font-size="13.5" font-weight="800" fill="{col}">{val:.2f}×</text>')
    s.append('</svg>')
    open(os.path.join(OUT, "chart_speedup.svg"), "w").write("\n".join(s))
    print("wrote docs/chart_speedup.svg")


if __name__ == "__main__":
    throughput_chart()
    speedup_chart()
