#!/usr/bin/env python3
"""Generate clean, image-first SVG visual assets for the ClaimRev final presentation.

All numbers match cmsc848n-claims-paper (commit 4894726):
  - tab:main (dev split: 4 tasks, 23 corrections, 172 claims)
  - tab:suites (Suite A: 16 tasks / 568 claims; Suite B: 25 tasks / 710 claims)
  - tab:depth (RQ4 dependency depth without code)
  - tab:rounds / tab:rounds-dsb (RQ5 multi-round corrections)
  - fig_graph.tex (heart-disease dependency graph)
"""

from pathlib import Path

OUT = Path(__file__).parent / "assets"
OUT.mkdir(parents=True, exist_ok=True)

# Paper-consistent palette
BG = "#FFFFFF"
CARD = "#F8FAFC"
BORDER = "#E2E8F0"
INK = "#1E242B"
MUTED = "#64748B"
LIGHT = "#94A3B8"
HIT = "#EB6834"      # paper \definecolor{hit}{HTML}{EB6834} - Update / Impacted
HIT_BG = "#FFF3ED"
REV = "#DC2626"      # Reverse / Broken
REV_BG = "#FEF2F2"
KEEP = "#0D9488"     # Verified / Keep / Re-execution
KEEP_BG = "#F0FDFA"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
MONO = "'SF Mono', Menlo, Monaco, Consolas, monospace"


def svg_wrap(w: int, h: int, body: str, desc: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{desc}">\n'
        f'  <defs>\n'
        f'    <style>\n'
        f'      text {{ font-family: {FONT}; fill: {INK}; }}\n'
        f'      .mono {{ font-family: {MONO}; }}\n'
        f'    </style>\n'
        f'    <marker id="arr-hit" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{HIT}"/>\n'
        f'    </marker>\n'
        f'    <marker id="arr-rev" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{REV}"/>\n'
        f'    </marker>\n'
        f'    <marker id="arr-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">\n'
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{LIGHT}"/>\n'
        f'    </marker>\n'
        f'    <marker id="arr-keep" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{KEEP}"/>\n'
        f'    </marker>\n'
        f'    <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">\n'
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{INK}"/>\n'
        f'    </marker>\n'
        f'  </defs>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def make_slide1_hero() -> str:
    # Minimal hero visual: data table with orange patch delta -> report with 7 stylized claim bars
    rows = [
        ("C1", "UPDATE", HIT, HIT_BG, 210),
        ("C2", "REVERSE", REV, REV_BG, 235),
        ("C3", "UPDATE", HIT, HIT_BG, 195),
        ("C4", "UPDATE", HIT, HIT_BG, 180),
        ("C5", "UPDATE", HIT, HIT_BG, 200),
        ("C6", "UPDATE", HIT, HIT_BG, 170),
        ("C7", "KEEP", KEEP, KEEP_BG, 160),
    ]
    parts = [
        # Left card: Dataset table
        f'<rect x="20" y="95" width="165" height="210" rx="14" fill="{CARD}" stroke="{BORDER}" stroke-width="2"/>',
        f'<text x="102" y="128" text-anchor="middle" font-size="14" font-weight="700" fill="{MUTED}">DATA TABLE</text>',
    ]
    # Table grid cells
    for r in range(5):
        y = 146 + r * 28
        fill = HIT_BG if r == 2 else "#FFFFFF"
        stroke = HIT if r == 2 else BORDER
        sw = 2 if r == 2 else 1
        parts.append(f'<rect x="36" y="{y}" width="133" height="20" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        if r == 2:
            parts.append(f'<text x="102" y="{y+14}" text-anchor="middle" font-size="11.5" font-weight="700" fill="{HIT}">patch δ applied</text>')
        else:
            parts.append(f'<line x1="46" y1="{y+10}" x2="90" y2="{y+10}" stroke="{BORDER}" stroke-width="4" stroke-linecap="round"/>')
            parts.append(f'<line x1="104" y1="{y+10}" x2="156" y2="{y+10}" stroke="{BORDER}" stroke-width="4" stroke-linecap="round"/>')

    # Right card: Report with 7 claim bars
    parts.append(f'<rect x="260" y="25" width="335" height="350" rx="16" fill="#FFFFFF" stroke="{BORDER}" stroke-width="2"/>')
    parts.append(f'<text x="284" y="58" font-size="14" font-weight="700" fill="{MUTED}">AGENT-WRITTEN REPORT</text>')

    for i, (cid, tag, col, bg, bar_w) in enumerate(rows):
        y = 78 + i * 41
        # connecting curve from patch row (169, 212) to each claim
        if tag == "KEEP":
            parts.append(f'<path d="M 185 212 C 222 212, 222 {y+14}, 256 {y+14}" fill="none" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>')
        else:
            arr = "arr-rev" if tag == "REVERSE" else "arr-hit"
            parts.append(f'<path d="M 185 212 C 224 212, 224 {y+14}, 256 {y+14}" fill="none" stroke="{col}" stroke-width="2.2" marker-end="url(#{arr})"/>')
        parts.append(f'<rect x="280" y="{y}" width="295" height="29" rx="7" fill="{bg}" stroke="{col}" stroke-width="1.4"/>')
        parts.append(f'<text x="292" y="{y+19}" font-size="12" font-weight="700" fill="{col}">{cid}</text>')
        parts.append(f'<rect x="322" y="{y+10}" width="{bar_w - 65}" height="9" rx="4.5" fill="{col}" opacity="0.28"/>')
        parts.append(f'<rect x="500" y="{y+5}" width="66" height="19" rx="9.5" fill="{col}"/>')
        parts.append(f'<text x="533" y="{y+18}" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">{tag}</text>')

    return svg_wrap(615, 400, "\n  ".join(parts), "Data patch propagating into report claims: 5 update, 1 reverse, 1 keep")


def make_slide4_many_analysts() -> str:
    # Compact visual for the "Many Analysts" fan-out (1 dataset -> 29 teams -> OR 0.89 to 2.93)
    w, h = 480, 175
    parts = [
        f'<rect x="12" y="54" width="112" height="66" rx="12" fill="{CARD}" stroke="{BORDER}" stroke-width="2"/>',
        f'<text x="68" y="83" text-anchor="middle" font-size="13" font-weight="700">1 Dataset</text>',
        f'<text x="68" y="103" text-anchor="middle" font-size="11" fill="{MUTED}">same question</text>',
    ]
    # Fan-out lines to 7 dots representing 29 teams
    ys = [24, 46, 68, 90, 112, 134, 156]
    ors = ["0.89", "", "1.31", "1.48", "", "2.10", "2.93"]
    for idx, y in enumerate(ys):
        col = HIT if idx in (0, 6) else LIGHT
        sw = 2.0 if idx in (0, 6) else 1.2
        parts.append(f'<path d="M 124 87 C 175 87, 185 {y}, 238 {y}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
        parts.append(f'<circle cx="244" cy="{y}" r="4.5" fill="{col}"/>')
        if ors[idx]:
            parts.append(f'<text x="256" y="{y+4}" font-size="11.5" font-weight="{"700" if idx in (0,6) else "500"}" fill="{HIT if idx in (0,6) else MUTED}">OR = {ors[idx]}</text>')
    # Bracket / callout on right
    parts.append(f'<rect x="332" y="34" width="138" height="108" rx="12" fill="{HIT_BG}" stroke="{HIT}" stroke-width="1.6"/>')
    parts.append(f'<text x="401" y="64" text-anchor="middle" font-size="13" font-weight="700" fill="{HIT}">29 Teams</text>')
    parts.append(f'<text x="401" y="88" text-anchor="middle" font-size="12" fill="{INK}">OR 0.89 → 2.93</text>')
    parts.append(f'<text x="401" y="112" text-anchor="middle" font-size="11" fill="{MUTED}">Analytic choices</text>')
    parts.append(f'<text x="401" y="127" text-anchor="middle" font-size="11" fill="{MUTED}">rewrite untouched text</text>')
    return svg_wrap(w, h, "\n  ".join(parts), "Many Analysts fan-out showing 29 teams obtaining odds ratios from 0.89 to 2.93")


def make_slide5_pipeline() -> str:
    # Clean 4-step horizontal pipeline for ClaimRev
    w, h = 1080, 240
    steps = [
        ("1", "Freeze Analysis", "analysis.py + report", "Bit-for-bit reproducible\n+ stability screen", BLUE, BLUE_BG),
        ("2", "Apply Patch δ", "Null · Numeric · Flip", "Line-level data patch\n+ changelog", HIT, HIT_BG),
        ("3", "Compute Gold", "Re-run frozen script", "Exact Keep / Update /\nReverse before agents run", KEEP, KEEP_BG),
        ("4", "Map Revisers", "4 Evidence Regimes", "No tools · With code\nStale script · No code", INK, CARD),
    ]
    parts = []
    box_w, box_h = 228, 178
    gap = 46
    for i, (num, title, sub, desc, col, bg) in enumerate(steps):
        x = 14 + i * (box_w + gap)
        y = 30
        parts.append(f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="16" fill="{bg}" stroke="{col}" stroke-width="2"/>')
        parts.append(f'<circle cx="{x+30}" cy="{y+32}" r="15" fill="{col}"/>')
        parts.append(f'<text x="{x+30}" y="{y+37}" text-anchor="middle" font-size="14" font-weight="700" fill="#FFFFFF">{num}</text>')
        parts.append(f'<text x="{x+56}" y="{y+37}" font-size="16" font-weight="700" fill="{INK}">{title}</text>')
        parts.append(f'<text x="{x+20}" y="{y+78}" font-size="13.5" font-weight="600" fill="{col}">{sub}</text>')
        for li, line in enumerate(desc.splitlines()):
            parts.append(f'<text x="{x+20}" y="{y+112 + li*21}" font-size="13" fill="{MUTED}">{line}</text>')
        if i < 3:
            ax1 = x + box_w + 6
            ax2 = x + box_w + gap - 8
            parts.append(f'<line x1="{ax1}" y1="{y+box_h//2}" x2="{ax2}" y2="{y+box_h//2}" stroke="{MUTED}" stroke-width="2.5" marker-end="url(#arr-ink)"/>')
    return svg_wrap(w, h, "\n  ".join(parts), "ClaimRev four-step benchmark pipeline")


def make_slide6_bottleneck() -> str:
    # Big, clean horizontal bar chart: No revision vs Self-critique vs Re-execution only
    # Shows Dev split (3 models range / Qwen) and Suites A & B (1,278 claims, Qwen3.8-27B)
    w, h = 1080, 415
    x0 = 285
    bar_max = 620  # 1.00 = 620px

    parts = [f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>']
    # Grid lines 0.0, 0.25, 0.50, 0.75, 1.00
    for val in [0.0, 0.25, 0.50, 0.75, 1.0]:
        gx = x0 + int(val * bar_max)
        parts.append(f'<line x1="{gx}" y1="42" x2="{gx}" y2="345" stroke="{BORDER}" stroke-width="1.3" stroke-dasharray="4 4"/>')
        parts.append(f'<text x="{gx}" y="370" text-anchor="middle" font-size="13" fill="{MUTED}">{val:.2f}</text>')
    parts.append(f'<text x="{x0 + bar_max//2}" y="398" text-anchor="middle" font-size="14" font-weight="600" fill="{MUTED}">Claim Revision Accuracy</text>')

    # Legend at top
    parts.append(f'<rect x="{x0}" y="8" width="14" height="14" rx="3" fill="{MUTED}" opacity="0.45"/>')
    parts.append(f'<text x="{x0+22}" y="20" font-size="13" fill="{MUTED}">Dev split (4 tasks, 172 claims · 3 model families)</text>')
    parts.append(f'<rect x="{x0+355}" y="8" width="14" height="14" rx="3" fill="{INK}"/>')
    parts.append(f'<text x="{x0+377}" y="20" font-size="13" fill="{MUTED}">Suites A &amp; B (41 tasks, 1,278 claims · Qwen3.8-27B)</text>')

    groups = [
        ("B0: Do Nothing", "Leave report unchanged", 0.53, "0.53", 0.42, "0.41–0.43", MUTED, "#94A3B8"),
        ("B2a: Self-Critique", "No tools · guess from changelog", 0.54, "0.53–0.57", 0.38, "0.35–0.41", REV, "#FCA5A5"),
        ("Re-Execution Only", "Same models · given old &amp; new outputs", 0.98, "0.95–0.99", 0.975, "0.97–0.98", KEEP, "#5EEAD4"),
    ]

    for idx, (label, sub, v_dev, t_dev, v_ab, t_ab, col_main, col_light) in enumerate(groups):
        gy = 64 + idx * 96
        parts.append(f'<text x="{x0-18}" y="{gy+22}" text-anchor="end" font-size="17" font-weight="700" fill="{INK}">{label}</text>')
        parts.append(f'<text x="{x0-18}" y="{gy+42}" text-anchor="end" font-size="12.5" fill="{MUTED}">{sub}</text>')

        # Dev bar (top, lighter)
        w1 = int(v_dev * bar_max)
        parts.append(f'<rect x="{x0}" y="{gy}" width="{w1}" height="28" rx="6" fill="{col_light}"/>')
        parts.append(f'<text x="{x0+w1+10}" y="{gy+19}" font-size="14" font-weight="700" fill="{col_main}">{t_dev}</text>')

        # Suites A & B bar (bottom, solid)
        w2 = int(v_ab * bar_max)
        parts.append(f'<rect x="{x0}" y="{gy+34}" width="{w2}" height="28" rx="6" fill="{col_main}"/>')
        parts.append(f'<text x="{x0+w2+10}" y="{gy+53}" font-size="14" font-weight="700" fill="{col_main}">{t_ab}</text>')

    # Callout badge cleanly placed to the right of B2a's label (which ends ~700px)
    parts.append(f'<rect x="742" y="128" width="265" height="96" rx="12" fill="{KEEP_BG}" stroke="{KEEP}" stroke-width="2"/>')
    parts.append(f'<text x="874" y="160" text-anchor="middle" font-size="22" font-weight="800" fill="{KEEP}">+45 to +60 pts</text>')
    parts.append(f'<text x="874" y="185" text-anchor="middle" font-size="13" font-weight="600" fill="{INK}">Same models. Same reasoning.</text>')
    parts.append(f'<text x="874" y="205" text-anchor="middle" font-size="12.5" fill="{MUTED}">Only difference: recomputed outputs.</text>')
    # Arrow down from callout to Re-execution bar
    parts.append(f'<path d="M 874 224 L 874 250" fill="none" stroke="{KEEP}" stroke-width="2.4" marker-end="url(#arr-keep)"/>')

    # Axis line
    parts.append(f'<line x1="{x0}" y1="40" x2="{x0}" y2="345" stroke="{INK}" stroke-width="2"/>')

    return svg_wrap(w, h, "\n  ".join(parts), "Bar chart comparing B0 no revision, B2a self-critique, and re-execution only")


def make_slide7_breakdown() -> str:
    # 3-panel visual dashboard (1100 x 370)
    w, h = 1100, 370
    parts = []
    panel_w = 342
    gap = 24
    panel_h = 340
    py = 16

    # --- Panel A: Provenance Staircase (Suites A & B avg, Qwen3.8-27B) ---
    px = 12
    parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="14" fill="{CARD}" stroke="{BORDER}" stroke-width="1.6"/>')
    parts.append(f'<text x="{px+18}" y="{py+30}" font-size="15" font-weight="700">1. Code Degradation (Suites A &amp; B)</text>')
    parts.append(f'<text x="{px+18}" y="{py+49}" font-size="12" fill="{MUTED}">Qwen3.8-27B across 41 tasks (1,278 claims)</text>')

    bars = [
        ("Clean code", 0.98, "0.97–0.99", KEEP),
        ("Stale script (agent)", 0.935, "0.93–0.94", BLUE),
        ("Stale script (dep. graph)", 0.865, "0.84–0.89", HIT),
        ("No code (agent)", 0.83, "0.82–0.84", HIT),
        ("No code (compiled)", 0.77, "0.77", REV),
    ]
    bx0 = px + 20
    bw_max = 220
    for i, (lbl, val, txt, col) in enumerate(bars):
        by = py + 76 + i * 50
        parts.append(f'<text x="{bx0}" y="{by}" font-size="12.5" font-weight="600" fill="{INK}">{lbl}</text>')
        bw = int(val * bw_max)
        parts.append(f'<rect x="{bx0}" y="{by+7}" width="{bw_max}" height="18" rx="5" fill="#E2E8F0" opacity="0.55"/>')
        parts.append(f'<rect x="{bx0}" y="{by+7}" width="{bw}" height="18" rx="5" fill="{col}"/>')
        parts.append(f'<text x="{bx0+bw_max+8}" y="{by+20}" font-size="12.5" font-weight="700" fill="{col}">{txt}</text>')

    # --- Panel B: Dependency Depth without code (RQ4, dev split) ---
    px = 12 + (panel_w + gap)
    parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="14" fill="{CARD}" stroke="{BORDER}" stroke-width="1.6"/>')
    parts.append(f'<text x="{px+18}" y="{py+30}" font-size="15" font-weight="700">2. Dependency Depth (No Code)</text>')
    parts.append(f'<text x="{px+18}" y="{py+49}" font-size="12" fill="{MUTED}">Dev split mean across 3 model families</text>')

    cx0, cy0 = px + 50, py + 286
    cw, ch = 260, 195
    # Y-axis 0.2 to 1.0
    def map_y_b(v):
        return cy0 - int(((v - 0.2) / 0.8) * ch)

    for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = map_y_b(v)
        parts.append(f'<line x1="{cx0}" y1="{gy}" x2="{cx0+cw}" y2="{gy}" stroke="{BORDER}" stroke-width="1" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{cx0-8}" y="{gy+4}" text-anchor="end" font-size="11" fill="{MUTED}">{v:.1f}</text>')

    xs_b = [cx0 + 25, cx0 + cw // 2, cx0 + cw - 25]
    xlabels_b = ["Depth 1\n(direct)", "Depth 2\n(derived)", "Depth 3\n(models)"]
    for x, xl in zip(xs_b, xlabels_b):
        for li, ln in enumerate(xl.splitlines()):
            parts.append(f'<text x="{x}" y="{cy0+18+li*14}" text-anchor="middle" font-size="11.5" font-weight="{"600" if li==0 else "400"}" fill="{INK if li==0 else MUTED}">{ln}</text>')

    # Exact means from tab:depth (Qwen / Laguna / K2):
    # No-trace agent: D1 (1.00+0.88+0.88)/3=0.92, D2 (0.90+0.76+0.79)/3=0.82, D3 (0.69+0.70+0.57)/3=0.65
    # No-trace depgraph: D1 (1.00+1.00+0.93)/3=0.98, D2 (0.79+0.81+0.79)/3=0.80, D3 (0.57+0.65+0.52)/3=0.58
    # Self-critique: D1 (0.67+0.71+0.73)/3=0.70, D2 (0.54+0.50+0.48)/3=0.51, D3 (0.31+0.61+0.39)/3=0.44
    series_b = [
        ("No-trace agent", [0.92, 0.82, 0.65], BLUE),
        ("Compiled graph", [0.98, 0.80, 0.58], HIT),
        ("Self-critique", [0.70, 0.51, 0.44], REV),
    ]
    for name, vals, col in series_b:
        pts = " ".join(f"{x},{map_y_b(v)}" for x, v in zip(xs_b, vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.8"/>')
        for x, v in zip(xs_b, vals):
            parts.append(f'<circle cx="{x}" cy="{map_y_b(v)}" r="4.5" fill="{col}"/>')
        # Direct end label at Depth 3
        parts.append(f'<text x="{xs_b[-1]+8}" y="{map_y_b(vals[-1])+4}" font-size="11" font-weight="700" fill="{col}">{vals[-1]:.2f}</text>')
    # Compact legend at top of panel B
    parts.append(f'<circle cx="{px+24}" cy="{py+72}" r="4" fill="{BLUE}"/><text x="{px+33}" y="{py+76}" font-size="11" fill="{INK}">Agent</text>')
    parts.append(f'<circle cx="{px+90}" cy="{py+72}" r="4" fill="{HIT}"/><text x="{px+99}" y="{py+76}" font-size="11" fill="{INK}">Compiled</text>')
    parts.append(f'<circle cx="{px+175}" cy="{py+72}" r="4" fill="{REV}"/><text x="{px+184}" y="{py+76}" font-size="11" fill="{INK}">Self-critique</text>')

    # --- Panel C: 3 Repeated Corrections (RQ5, Suite A Qwen3.8-27B) ---
    px = 12 + 2 * (panel_w + gap)
    parts.append(f'<rect x="{px}" y="{py}" width="{panel_w}" height="{panel_h}" rx="14" fill="{CARD}" stroke="{BORDER}" stroke-width="1.6"/>')
    parts.append(f'<text x="{px+18}" y="{py+30}" font-size="15" font-weight="700">3. Repeated Corrections (Suite A)</text>')
    parts.append(f'<text x="{px+18}" y="{py+49}" font-size="12" fill="{MUTED}">State accuracy across 3 sequential rounds</text>')

    cx0, cy0 = px + 50, py + 286
    def map_y_c(v):
        return cy0 - int(((v - 0.1) / 0.9) * ch)

    for v in [0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = map_y_c(v)
        parts.append(f'<line x1="{cx0}" y1="{gy}" x2="{cx0+cw}" y2="{gy}" stroke="{BORDER}" stroke-width="1" stroke-dasharray="3 3"/>')
        parts.append(f'<text x="{cx0-8}" y="{gy+4}" text-anchor="end" font-size="11" fill="{MUTED}">{v:.1f}</text>')

    xs_c = [cx0 + 25, cx0 + cw // 2, cx0 + cw - 25]
    for x, rl in zip(xs_c, ["Round 1", "Round 2", "Round 3"]):
        parts.append(f'<text x="{x}" y="{cy0+20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="{INK}">{rl}</text>')

    # Exact values from tab:rounds-dsb (Suite A, Qwen3.8-27B)
    series_c = [
        ("With code", [0.90, 0.92, 0.92], KEEP, "0.92 (3% res.)"),
        ("No-code agent", [0.73, 0.71, 0.67], HIT, "0.67 (41% ord.)"),
        ("Self-critique", [0.36, 0.24, 0.19], REV, "0.19 (80% ord.)"),
    ]
    for name, vals, col, end_lbl in series_c:
        pts = " ".join(f"{x},{map_y_c(v)}" for x, v in zip(xs_c, vals))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.8"/>')
        for x, v in zip(xs_c, vals):
            parts.append(f'<circle cx="{x}" cy="{map_y_c(v)}" r="4.5" fill="{col}"/>')
        parts.append(f'<text x="{xs_c[-1]-4}" y="{map_y_c(vals[-1])-10}" text-anchor="end" font-size="11" font-weight="700" fill="{col}">{end_lbl}</text>')

    parts.append(f'<circle cx="{px+24}" cy="{py+72}" r="4" fill="{KEEP}"/><text x="{px+33}" y="{py+76}" font-size="11" fill="{INK}">With code</text>')
    parts.append(f'<circle cx="{px+112}" cy="{py+72}" r="4" fill="{HIT}"/><text x="{px+121}" y="{py+76}" font-size="11" fill="{INK}">No-code</text>')
    parts.append(f'<circle cx="{px+190}" cy="{py+72}" r="4" fill="{REV}"/><text x="{px+199}" y="{py+76}" font-size="11" fill="{INK}">Self-critique</text>')

    return svg_wrap(w, h, "\n  ".join(parts), "Three-panel dashboard: code degradation, dependency depth, and multi-round drift")


def make_slide8_depgraph() -> str:
    # Crisp vector adaptation of sections/fig_graph.tex (heart-disease correction)
    w, h = 680, 350
    parts = [
        f'<text x="72" y="26" text-anchor="middle" font-size="12.5" font-weight="700" fill="{MUTED}">INPUT COLUMNS</text>',
        f'<text x="268" y="26" text-anchor="middle" font-size="12.5" font-weight="700" fill="{MUTED}">ANALYSIS OUTPUTS</text>',
        f'<text x="412" y="26" font-size="12.5" font-weight="700" fill="{MUTED}">CLAIMS &amp; DECISIONS</text>',
    ]

    # Left column nodes: (id, y, label, hot)
    inputs = [
        ("age", 82, "age", True),
        ("tha", 156, "thalach", False),
        ("exa", 218, "exang", False),
        ("cp",  280, "cp", False),
    ]
    in_pos = {}
    for nid, y, lbl, hot in inputs:
        in_pos[nid] = (120, y + 16)
        fill = HIT_BG if hot else "#FFFFFF"
        stroke = HIT if hot else BORDER
        sw = 2.0 if hot else 1.4
        if hot:
            parts.append(f'<text x="18" y="{y+21}" font-size="13" font-weight="700" fill="{HIT}">δ:</text>')
        parts.append(f'<rect x="34" y="{y}" width="86" height="32" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(f'<text x="77" y="{y+21}" text-anchor="middle" font-size="13" font-weight="{"700" if hot else "500"}" class="mono" fill="{HIT if hot else INK}">{lbl}</text>')

    # Middle column nodes
    outputs = [
        ("oage", 52, "mean age by outcome", True),
        ("okm",  112, "k-means (scaled)", True),
        ("otha", 168, "thalach, Welch p", False),
        ("oexa", 220, "angina prevalence", False),
        ("ocp",  272, "chest pain prev.", False),
        ("ocnt", 314, "patient counts", False),
    ]
    out_l, out_r = {}, {}
    for nid, y, lbl, hot in outputs:
        h_box = 34 if hot else 30
        out_l[nid] = (182, y + h_box // 2)
        out_r[nid] = (354, y + h_box // 2)
        fill = HIT_BG if hot else "#FFFFFF"
        stroke = HIT if hot else BORDER
        sw = 2.0 if hot else 1.3
        parts.append(f'<rect x="182" y="{y}" width="172" height="{h_box}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        parts.append(f'<text x="268" y="{y + h_box//2 + 5}" text-anchor="middle" font-size="12.5" font-weight="{"700" if hot else "500"}" fill="{INK}">{lbl}</text>')

    # Right column nodes
    claims = [
        ("c1", 44, "C1 REVERSE: check fails;", "diseased no longer older", REV, REV_BG, 50),
        ("c7", 106, "C7 KEEP (re-checked):", "still 3 clusters", HIT, HIT_BG, 46),
        ("c2", 166, "C2, C3 keep", "(not downstream of δ)", MUTED, CARD, 34),
        ("c4", 214, "C4 keep", "", MUTED, CARD, 30),
        ("c5", 260, "C5 keep", "", MUTED, CARD, 30),
        ("c6", 306, "C6 keep", "", MUTED, CARD, 30),
    ]
    cl_l = {}
    for nid, y, l1, l2, col, bg, hb in claims:
        cl_l[nid] = (412, y + hb // 2)
        sw = 2.0 if nid in ("c1", "c7") else 1.2
        stroke = col if nid in ("c1", "c7") else BORDER
        parts.append(f'<rect x="412" y="{y}" width="256" height="{hb}" rx="8" fill="{bg}" stroke="{stroke}" stroke-width="{sw}"/>')
        if l2:
            parts.append(f'<text x="424" y="{y+20}" font-size="12.5" font-weight="700" fill="{col}">{l1}</text>')
            parts.append(f'<text x="424" y="{y+38}" font-size="12" fill="{INK}">{l2}</text>')
        else:
            parts.append(f'<text x="424" y="{y+19}" font-size="12" fill="{MUTED}">{l1}</text>')

    # Edges input -> output
    edges_io = [
        ("age", "oage", True), ("age", "okm", True),
        ("tha", "otha", False), ("tha", "okm", False),
        ("exa", "oexa", False), ("cp", "ocp", False),
    ]
    for a, b, hot in edges_io:
        x1, y1 = in_pos[a]
        x2, y2 = out_l[b]
        col = HIT if hot else LIGHT
        sw = 2.2 if hot else 1.2
        arr = "arr-hit" if hot else "arr-muted"
        parts.append(f'<path d="M {x1} {y1} C {x1+28} {y1}, {x2-28} {y2}, {x2-3} {y2}" fill="none" stroke="{col}" stroke-width="{sw}" marker-end="url(#{arr})"/>')

    # Edges output -> claim
    edges_oc = [
        ("oage", "c1", REV, "arr-rev", True),
        ("okm",  "c7", HIT, "arr-hit", True),
        ("otha", "c2", LIGHT, "arr-muted", False),
        ("oexa", "c4", LIGHT, "arr-muted", False),
        ("ocp",  "c5", LIGHT, "arr-muted", False),
        ("ocnt", "c6", LIGHT, "arr-muted", False),
    ]
    for a, b, col, arr, hot in edges_oc:
        x1, y1 = out_r[a]
        x2, y2 = cl_l[b]
        sw = 2.2 if hot else 1.2
        parts.append(f'<path d="M {x1} {y1} C {x1+25} {y1}, {x2-25} {y2}, {x2-3} {y2}" fill="none" stroke="{col}" stroke-width="{sw}" marker-end="url(#{arr})"/>')

    return svg_wrap(w, h, "\n  ".join(parts), "Heart-disease dependency graph showing correction delta propagating to C1 and C7")


def main():
    files = {
        "slide1_hero.svg": make_slide1_hero(),
        "slide4_many_analysts.svg": make_slide4_many_analysts(),
        "slide5_pipeline.svg": make_slide5_pipeline(),
        "slide6_bottleneck.svg": make_slide6_bottleneck(),
        "slide7_breakdown.svg": make_slide7_breakdown(),
        "slide8_depgraph.svg": make_slide8_depgraph(),
    }
    for name, content in files.items():
        p = OUT / name
        p.write_text(content, encoding="utf-8")
        print(f"Wrote {p} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
