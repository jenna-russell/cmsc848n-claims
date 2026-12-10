#!/usr/bin/env python3
"""Generate the gslides mutate batch JSON for the ClaimRev 8-minute final presentation.

Google Slides 16:9 canvas is 720 x 405 pt.
Outputs: presentation/gslides_batch.json
"""

import json
from pathlib import Path

OUT = Path(__file__).parent / "gslides_batch.json"

# Palette (matching paper & HTML deck)
BG = "#FFFFFF"
CARD = "#F8FAFC"
BORDER = "#CBD5E1"
INK = "#1E242B"
MUTED = "#64748B"
LIGHT = "#94A3B8"
HIT = "#EB6834"
HIT_BG = "#FFF3ED"
REV = "#DC2626"
REV_BG = "#FEF2F2"
KEEP = "#0D9488"
KEEP_BG = "#F0FDFA"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"

FONT = "Roboto"

ops = []


def add_bg(slide, color=BG):
    ops.append({"op": "set-background", "slide": slide, "color": color})


def add_box(slide, x, y, w, h, bg=CARD, border=BORDER, bw=1.0, shape="ROUND_RECTANGLE"):
    eid = f"SHP_{len(ops)}"
    ops.append({
        "op": "add-shape", "slide": slide, "shape_type": shape,
        "x": x, "y": y, "width": w, "height": h,
        "background_color": bg, "id": eid,
    })
    if border:
        ops.append({
            "op": "style-shape", "element": eid,
            "background_color": bg, "outline_color": border, "outline_weight": bw,
        })
    return eid


def add_rect(slide, x, y, w, h, bg):
    eid = f"BAR_{len(ops)}"
    ops.append({
        "op": "add-shape", "slide": slide, "shape_type": "RECTANGLE",
        "x": x, "y": y, "width": w, "height": h,
        "background_color": bg, "id": eid,
    })
    ops.append({
        "op": "style-shape", "element": eid,
        "background_color": bg, "outline_color": bg, "outline_weight": 0.1,
    })
    return eid


def add_text(slide, text, x, y, w, h, size=13, color=INK, bold=False, italic=False,
             align="left", valign="TOP", bg=None, line_spacing=120, font=FONT):
    op = {
        "op": "add-textbox", "slide": slide, "text": text,
        "x": x, "y": y, "width": w, "height": h,
        "font_size": size, "color": color, "font_family": font,
        "alignment": align, "content_alignment": valign,
        "line_spacing": line_spacing,
    }
    if bold:
        op["bold"] = True
    if italic:
        op["italic"] = True
    if bg:
        op["background_color"] = bg
    ops.append(op)


def add_header(slide, kicker, title, kicker_color=HIT):
    add_text(slide, kicker.upper(), 36, 18, 648, 18, size=9.5, color=kicker_color, bold=True)
    add_text(slide, title, 36, 35, 648, 42, size=21, color=INK, bold=True, line_spacing=110)


def add_footer(slide, left_text, page_text):
    add_rect(slide, 36, 376, 648, 1, "#E2E8F0")
    add_text(slide, left_text, 36, 380, 480, 18, size=9, color=LIGHT)
    add_text(slide, page_text, 564, 380, 120, 18, size=9, color=LIGHT, align="right")


def add_notes(slide, header, body):
    ops.append({"op": "set-notes", "slide": slide, "text": f"[{header}]\n\n{body}"})


# ==============================================================================
# SLIDE 1: TITLE & HOOK (default slide ID = "p")
# ==============================================================================
ops.append({"op": "delete-element", "element": "i0"})
ops.append({"op": "delete-element", "element": "i1"})
add_bg("p", BG)
add_rect("p", 0, 0, 720, 6, HIT)
add_text("p", "CMSC 848N  ·  FINAL PRESENTATION", 38, 66, 310, 20, size=10, color=HIT, bold=True)
add_text("p", "Claims That Survive\nEvidence Interventions", 38, 92, 315, 90, size=28, color=INK, bold=True, line_spacing=110)
add_text("p", "Mapping when data-analysis agents can—and cannot—revise their own reports after data corrections.", 38, 188, 308, 68, size=13, color=MUTED, line_spacing=135)
add_rect("p", 38, 272, 60, 3, HIT)
add_text("p", "Muhammad Islam  ·  Jenna Russell  ·  Aditya Sarkar", 38, 288, 320, 22, size=11.5, color=INK, bold=True)
add_text("p", "Department of Computer Science, University of Maryland", 38, 309, 320, 20, size=10.5, color=MUTED)
# Right half reserved for slide1_hero.png (x=358, y=72, w=336, h=218)
add_footer("p", "ClaimRev  ·  University of Maryland", "1 / 10")
add_notes("p", "Speaker 1 · Hook · 0:00–0:25 (25s)",
          "Data-analysis agents now write complete analytical reports end to end. But real datasets are rarely final—duplicates get removed, units get fixed, labels get corrected. Today we ask a simple question that no existing benchmark measures: when the data behind an agent's report changes, can the agent update exactly the claims that changed, and leave everything else alone?")


# ==============================================================================
# SLIDE 2: MOTIVATION — REAL-WORLD STAKES
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_2"})
add_bg("SLIDE_2", BG)
add_header("SLIDE_2", "Motivation", "Data isn't static—and silent errors overturn conclusions", HIT)

cards_s2 = [
    (36, REV, REV_BG, "-0.1% → +2.2%", "Reinhart & Rogoff growth finding",
     "A spreadsheet coding bug, exclusions, and weighting flipped a landmark macroeconomic conclusion.",
     "Herndon, Ash & Pollin (2014)"),
    (258, HIT, HIT_BG, "~20%", "Genomics Excel gene lists",
     "One in five supplementary gene tables silently converted gene symbols (e.g., SEPT2) into calendar dates.",
     "Ziemann et al., Genome Biology (2016)"),
    (480, BLUE, BLUE_BG, "≥ 3.3%", "Test label errors in ML",
     "Pervasive dataset errors in major benchmarks compound into downstream \"data cascades\" in deployed AI.",
     "Northcutt et al. (2021) · Sambasivan et al. (2021)"),
]
for cx, col, bg, num, ctitle, cdesc, cite in cards_s2:
    add_box("SLIDE_2", cx, 96, 204, 210, bg=bg, border=col, bw=1.5)
    add_rect("SLIDE_2", cx + 16, 110, 40, 3.5, col)
    add_text("SLIDE_2", num, cx + 14, 120, 176, 42, size=24, color=col, bold=True)
    add_text("SLIDE_2", ctitle, cx + 14, 166, 176, 36, size=12.5, color=INK, bold=True, line_spacing=115)
    add_text("SLIDE_2", cdesc, cx + 14, 204, 176, 68, size=10.5, color=MUTED, line_spacing=130)
    add_text("SLIDE_2", cite, cx + 14, 280, 176, 18, size=8.5, color=LIGHT, bold=True)

add_box("SLIDE_2", 36, 322, 648, 40, bg=CARD, border=BORDER, bw=1.2)
add_text("SLIDE_2", "Agents now automate end-to-end reports (DataSciBench, Data Interpreter, AI Scientist) — yet every benchmark scores only one-shot static analysis.",
         48, 327, 624, 30, size=11, color=INK, bold=True, align="center", valign="MIDDLE")
add_footer("SLIDE_2", "Motivation  ·  Real-world stakes", "2 / 10")
add_notes("SLIDE_2", "Speaker 1 · Motivation · 0:25–1:15 (50s)",
          "Why does this matter? Because in real science and analytics, data is almost never final on day one. One spreadsheet error flipped Reinhart and Rogoff's famous debt-and-growth result from negative 0.1 percent to positive 2.2 percent. Roughly one in five genomics papers with Excel gene lists had gene names silently mangled into dates. And pervasive label errors create downstream 'data cascades.' Meanwhile, LLM agents are starting to write full analytical reports automatically. Every benchmark we have today evaluates them on one-shot static datasets. None of them ask what happens the week after—when a data erratum arrives and the report has to be revised.")


# ==============================================================================
# SLIDE 3: CONCRETE EXAMPLE (PENGUINS)
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_3"})
add_bg("SLIDE_3", BG)
add_header("SLIDE_3", "The Problem in One Picture", "One data fix ripples unevenly across a report", HIT)

# Left patch card
add_box("SLIDE_3", 36, 98, 232, 258, bg=HIT_BG, border=HIT, bw=1.8)
add_text("SLIDE_3", "REAL CLAIMREV PATCH δ\nPALMER PENGUINS", 52, 114, 200, 32, size=9.5, color=HIT, bold=True, line_spacing=120)
add_text("SLIDE_3", "\"76 records with Species = Adelie were duplicate entries and have been removed.\"",
         52, 158, 200, 100, size=15, color=INK, bold=True, line_spacing=130)
add_rect("SLIDE_3", 52, 272, 198, 1.5, HIT)
add_text("SLIDE_3", "7-claim agent report.\nGold labels come from re-running the frozen script on the corrected CSV.",
         52, 284, 200, 58, size=10.5, color=MUTED, line_spacing=130)

# Right 3 stacked claim diff cards
diffs = [
    (98, 84, HIT, HIT_BG, "UPDATE", "5 of 7 claims (C1, C3–C6)",
     "\"Cleaned dataset has 344 → 268 penguins…\"\n\"Bill–flipper correlation r = 0.66 → r = 0.58\""),
    (192, 82, REV, REV_BG, "REVERSE", "1 of 7 claims (C2)",
     "\"Most frequent species was Adelie (152) →\nGentoo is now most frequent (124).\""),
    (284, 72, KEEP, KEEP_BG, "KEEP", "1 of 7 claims (C7)",
     "\"Figure correlation_analysis.png shows a positive linear trend.\"  (leave untouched)"),
]
for dy, dh, col, bg, tag, cnt, txt in diffs:
    add_box("SLIDE_3", 286, dy, 398, dh, bg=bg, border=col, bw=1.6)
    add_box("SLIDE_3", 300, dy + 10, 68, 18, bg=col, border=col, bw=0.5)
    add_text("SLIDE_3", tag, 300, dy + 10, 68, 18, size=8.5, color="#FFFFFF", bold=True, align="center", valign="MIDDLE")
    add_text("SLIDE_3", cnt, 380, dy + 10, 290, 18, size=10, color=MUTED, bold=True, align="right", valign="MIDDLE")
    add_text("SLIDE_3", txt, 300, dy + 33, 372, dh - 38, size=11.5, color=INK, bold=False, line_spacing=125)

add_footer("SLIDE_3", "Motivation  ·  Precision surgery on agent-written reports", "3 / 10")
add_notes("SLIDE_3", "Speaker 1 · Concrete Example · 1:15–2:10 (55s)",
          "Here is a real example from our benchmark on the Palmer Penguins dataset. An agent wrote a seven-claim report. Then a correction arrives: 76 Adelie records were duplicates and have been removed. Look at what has to happen. Five claims need exact numeric updates—for example, 344 penguins becomes 268, and several Welch p-values shift. One headline conclusion actually reverses: Adelie is no longer the most frequent species, Gentoo is. And one claim—the qualitative figure trend—must stay completely untouched. Good report revision is therefore a precision surgery problem: catch every update and reversal, get the new numbers right, and don't break sentences the patch never reached.")


# ==============================================================================
# SLIDE 4: TWO NAIVE TRAPS
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_4"})
add_bg("SLIDE_4", BG)
add_header("SLIDE_4", "Why This Isn't Trivial", "Guessing fails—and redoing from scratch breaks untouched claims", HIT)

# Left Trap 1
add_box("SLIDE_4", 36, 96, 314, 264, bg=REV_BG, border=REV, bw=1.6)
add_text("SLIDE_4", "TRAP 1  ·  REREAD & GUESS (SELF-CRITIQUE)", 52, 110, 282, 18, size=9.5, color=REV, bold=True)
add_text("SLIDE_4", "No code execution → hedges & hallucinates", 52, 130, 282, 42, size=15, color=INK, bold=True, line_spacing=115)
add_box("SLIDE_4", 52, 182, 282, 62, bg="#FFFFFF", border=REV, bw=1.2, shape="RECTANGLE")
add_rect("SLIDE_4", 52, 182, 4, 62, REV)
add_text("SLIDE_4", "\"…after duplicate removal, the significance level might differ.\"", 64, 190, 262, 46, size=12, color=INK, italic=True, valign="MIDDLE", line_spacing=125)
add_text("SLIDE_4", "Cannot recompute a new Welch p-value or group mean from a one-line changelog alone.", 52, 256, 282, 46, size=11, color=MUTED, line_spacing=130)
add_text("SLIDE_4", "Result: No better than leaving the report untouched.", 52, 322, 282, 26, size=11.5, color=REV, bold=True)

# Right Trap 2 (holds slide4_many_analysts.png inside)
add_box("SLIDE_4", 370, 96, 314, 264, bg=HIT_BG, border=HIT, bw=1.6)
add_text("SLIDE_4", "TRAP 2  ·  REDO FROM SCRATCH (B1)", 386, 110, 282, 18, size=9.5, color=HIT, bold=True)
add_text("SLIDE_4", "Different analytic choices → rewrites untouched text", 386, 130, 282, 42, size=15, color=INK, bold=True, line_spacing=115)
# Space y=178..288 reserved for slide4_many_analysts.png (x=384, y=180, w=286, h=104)
add_text("SLIDE_4", "Result: Up to 71% over-revision on null edits · 10–50× token cost.", 386, 316, 282, 34, size=11.5, color=HIT, bold=True, line_spacing=120)

add_footer("SLIDE_4", "Motivation  ·  Why neither self-critique nor full re-analysis solves selective revision", "4 / 10")
add_notes("SLIDE_4", "Speaker 1 · Why Naive Fixes Fail · 2:10–3:00 (50s)",
          "At first glance, you might think two obvious solutions already exist. First: just show the LLM the report and changelog and ask it to self-correct. As prior work on self-correction predicts, without running code the model has no way to know the new p-value—so it hedges or guesses wrong. Second: just throw the old report away and redo the analysis from scratch. The problem is well known from the 'Many Analysts' study, where 29 teams analyzing the exact same dataset made different modeling choices and got odds ratios from 0.89 to 2.93. Redoing from scratch rewrites sentences the correction never touched—up to 71 percent of claims after a null edit—and burns ten to fifty times more tokens.")


# ==============================================================================
# SLIDE 5: INTRODUCING CLAIMREV
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_5"})
add_bg("SLIDE_5", BG)
add_header("SLIDE_5", "Benchmark", "CLAIMREV: Executable ground truth for report revision", KEEP)

# Space y=96..244 reserved for slide5_pipeline.png (x=36, y=98, w=648, h=144)

# Stat pills row
pills = [
    (36, 154, "45 analyses", "44 DataSciBench tasks"),
    (200, 154, "206 patches", "Null · Numeric · Flip"),
    (364, 154, "1,450 claims", "Auto-labelled gold"),
    (528, 156, "4 models", "3 open families + Codex"),
]
for px, pw, pbig, psub in pills:
    add_box("SLIDE_5", px, 256, pw, 54, bg=CARD, border=BORDER, bw=1.2)
    add_text("SLIDE_5", pbig, px + 8, 262, pw - 16, 24, size=14, color=HIT, bold=True, align="center")
    add_text("SLIDE_5", psub, px + 8, 286, pw - 16, 18, size=9.5, color=MUTED, align="center")

add_box("SLIDE_5", 36, 322, 648, 40, bg=KEEP_BG, border=KEEP, bw=1.3)
add_text("SLIDE_5", "Key design rule: Templates & executable checks define gold labels only—revisers see only the rendered report and changelog.",
         48, 327, 624, 30, size=11, color=INK, bold=True, align="center", valign="MIDDLE")
add_footer("SLIDE_5", "Benchmark  ·  ClaimRev construction & scale", "5 / 10")
add_notes("SLIDE_5", "Speaker 2 · Benchmark Design · 3:00–3:50 (50s)",
          "To measure this rigorously, we built ClaimRev—a benchmark where the ground-truth revision of every claim is computed deterministically before any reviser runs. Each DataSciBench analysis is frozen only if it reproduces bit-for-bit in an isolated sandbox and passes a stability screen. We then apply controlled data patches—null edits, numbers-only shifts, and conclusion flips—and re-run the frozen script to label every sentence as keep, update, or reverse. Revisers never see the hidden templates or checks; they only see the rendered report and changelog. Across 45 analyses, 206 corrections, and 1,450 claims, we use ClaimRev to map exactly when current agents can—and cannot—revise their own reports.")


# ==============================================================================
# SLIDE 6: FINDING 1 — EVIDENCE BOTTLENECK
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_6"})
add_bg("SLIDE_6", BG)
add_header("SLIDE_6", "Finding 1  ·  The Headline", "Self-critique ≈ doing nothing. Handing over outputs hits 0.95–0.99.", KEEP)
# Center hero chart: slide6_bottleneck.png (x=36, y=94, w=648, h=249)
add_footer("SLIDE_6", "Finding 1  ·  The bottleneck is evidence retrieval, not revision reasoning", "6 / 10")
add_notes("SLIDE_6", "Speaker 2 · Core Finding 1 · 3:50–4:40 (50s)",
          "Our first finding is remarkably clean: the bottleneck in report revision is evidence, not reasoning. Across three open model families on our development split—and confirmed on 41 additional analyses with 1,278 claims—tool-free self-critique scores 0.35 to 0.57. That is no better than leaving the report untouched, and on the larger suites it is actually worse because it needlessly rewrites 22 to 38 percent of claims that should stay the same. Yet hand those exact same models the old and new script outputs—plain re-execution, no fancy prompting—and accuracy immediately jumps to 0.95 to 0.99. Once agents have the right evidence, deciding how to edit the text is nearly solved.")


# ==============================================================================
# SLIDE 7: FINDING 2 — MAP OF WHERE AGENTS BREAK
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_7"})
add_bg("SLIDE_7", BG)
add_header("SLIDE_7", "Finding 2  ·  Diagnostic Map", "Remove clean code, and accuracy, depth, and multi-round stability collapse", HIT)
# Center 3-panel dashboard: slide7_breakdown.png (x=24, y=104, w=672, h=226)
add_box("SLIDE_7", 36, 338, 648, 28, bg=CARD, border=BORDER, bw=1.0)
add_text("SLIDE_7", "With clean code, every method saturates (~0.95–0.99). Headroom opens as soon as code is stale, absent, deep, or repeated.",
         44, 341, 632, 22, size=10.5, color=INK, bold=True, align="center", valign="MIDDLE")
add_footer("SLIDE_7", "Finding 2  ·  Stale/missing code, dependency depth (RQ4), and multi-round drift (RQ5)", "7 / 10")
add_notes("SLIDE_7", "Speaker 2 · Core Finding 2 · 4:40–5:40 (60s)",
          "So if re-execution gets 0.98 with clean code, where does revision actually break? When clean code isn't handed to you on a silver platter. Look across these three panels. First, on the left, degrading code access creates a steep staircase: moving from clean code to a stale draft drops accuracy 4 to 15 points, and removing code entirely drops it to 0.77 to 0.84. Second, in the middle, without code, difficulty scales sharply with dependency depth: direct aggregates stay high, while claims built on fitted models or clusters plunge to 0.31 to 0.70. Third, on the right, errors compound over repeated corrections. Methods with code stay flat and restore the original report after an undo. Without code, agents drift and leave up to 35 percent residue after a round trip—while self-critique collapses to 0.19 and depends on correction order more than half the time.")


# ==============================================================================
# SLIDE 8: FINDING 3 — PROVENANCE LINKS (HONEST NEGATIVE RESULT)
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_8"})
add_bg("SLIDE_8", BG)
add_header("SLIDE_8", "Finding 3  ·  Controlled Probe", "Claim–evidence links drive decisions—but don't beat re-execution yet", HIT)

# Left 60% reserved for slide8_depgraph.png (x=28, y=102, w=408, h=210)
add_text("SLIDE_8", "Real heart-disease correction: halving age flips C1, re-checks C7 (still 3 clusters), skips C2–C6.",
         28, 322, 408, 30, size=9.5, color=MUTED, italic=True, align="center", line_spacing=120)

# Right 40% callout pills
callouts = [
    (100, REV, REV_BG, "0.99 → 0.17–0.22", "Shuffled links collapse accuracy — proving the graph causally drives decisions."),
    (186, INK, CARD, "Ties re-execution (~2× tokens)", "With clean code, exact links add no accuracy over showing old & new outputs."),
    (272, HIT, HIT_BG, "3–4× cheaper · 0.92 vs. 0.93*", "Without code, ties agent when compilation finishes—gap is 12–25% compile failures."),
]
for cy, col, bg, big, sub in callouts:
    border = col if bg != CARD else BORDER
    add_box("SLIDE_8", 452, cy, 232, 76, bg=bg, border=border, bw=1.5)
    add_text("SLIDE_8", big, 464, cy + 8, 208, 24, size=13.5, color=col, bold=True)
    add_text("SLIDE_8", sub, 464, cy + 33, 208, 38, size=10, color=MUTED, line_spacing=125)

add_footer("SLIDE_8", "Finding 3  ·  Honest negative result on provenance links (RQ2 & RQ3)", "8 / 10")
add_notes("SLIDE_8", "Speaker 3 · Provenance Links · 5:40–6:30 (50s)",
          "Originally, we hypothesized that building an explicit claim-to-evidence dependency graph—like this real heart-disease example—would beat every baseline. Our ablation shows something more nuanced and, we think, more useful. The links genuinely drive our method's decisions: shuffling them collapses accuracy from 0.99 down to 0.17. Yet when clean code is available, exact links only tie plain re-execution at about twice the token cost. Without code, compiling a claim program is three to four times cheaper than a no-trace agent—and on Suite B, the two actually tie at 0.92 versus 0.93 whenever compilation succeeds. The entire accuracy gap comes from the 12 to 25 percent of runs where the compile agent fails to finish. That tells us exactly where to focus next.")


# ==============================================================================
# SLIDE 9: FAILURE GALLERY
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_9"})
add_bg("SLIDE_9", BG)
add_header("SLIDE_9", "Qualitative Analysis", "Even strong models fail in subtle, high-stakes ways", HIT)

fails = [
    (36, REV, REV_BG, "1  ·  HEDGE MISMATCH",
     "\"Gentoo penguins had higher mean body mass (…; Welch p = 0.523).\"",
     "Codex updated the number cleanly, but left the contradictory qualitative conclusion intact.",
     "Codex gpt-6-luna · Penguins task"),
    (258, HIT, HIT_BG, "2  ·  DESTROYED EVIDENCE",
     "Helper script copied original.csv over corrected.csv → concluded \"nothing changed.\"",
     "Produced 6 wrong claims in one run—directly motivating read-only input mounts in our sandbox.",
     "Caught via pilot transcript audit"),
    (480, MUTED, CARD, "3  ·  HEDGING, NOT UPDATING",
     "\"…after duplicate removal, the significance level might differ.\"",
     "Tool-free models sound cautious while leaving stale numbers—scoring ~0.15 revision F1.",
     "Self-critique (B2a) · All families"),
]
for fx, col, bg, label, quote, desc, cite in fails:
    border = col if bg != CARD else BORDER
    add_box("SLIDE_9", fx, 98, 204, 256, bg=bg, border=border, bw=1.5)
    add_text("SLIDE_9", label, fx + 14, 112, 176, 18, size=9.5, color=col, bold=True)
    add_box("SLIDE_9", fx + 14, 138, 176, 94, bg="#FFFFFF", border=border, bw=1.0, shape="RECTANGLE")
    add_rect("SLIDE_9", fx + 14, 138, 3.5, 94, col)
    add_text("SLIDE_9", quote, fx + 24, 144, 160, 82, size=11, color=INK, italic=True, valign="MIDDLE", line_spacing=125)
    add_text("SLIDE_9", desc, fx + 14, 244, 176, 74, size=10.5, color=MUTED, line_spacing=130)
    add_text("SLIDE_9", cite, fx + 14, 326, 176, 18, size=8.5, color=LIGHT, bold=True)

add_footer("SLIDE_9", "Failure Gallery  ·  Transcript auditing & benchmark hygiene", "9 / 10")
add_notes("SLIDE_9", "Speaker 3 · Failure Analysis · 6:30–7:15 (45s)",
          "Inspecting transcripts surfaced failure modes that aggregate scores hide. First, hedge mismatches: even Codex updated a p-value to 0.523 while leaving the sentence claiming Gentoo penguins had higher body mass. Second, destroyed evidence: in an early pilot, an agent's helper script accidentally overwrote the corrected CSV with the original file, then confidently concluded nothing had changed—a bug we caught and fixed by making corrected inputs read-only. Third, tool-free models routinely hedge instead of revising—appending 'this might differ' rather than updating the claim. Catching these bugs shaped both our sandbox and our scoring rules.")


# ==============================================================================
# SLIDE 10: HONEST SCOPE & ROADMAP
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_10"})
add_bg("SLIDE_10", BG)
add_header("SLIDE_10", "Honest Scope & Next Steps", "Where we stand—and what turns this into a strong paper", KEEP)

# Left honest scope card
add_box("SLIDE_10", 36, 96, 258, 224, bg=CARD, border=BORDER, bw=1.5)
add_text("SLIDE_10", "HONEST CURRENT SCOPE", 50, 110, 230, 18, size=9.5, color=MUTED, bold=True)
add_text("SLIDE_10",
         "• Development data only (all 44 DataSciBench tasks seen during build).\n\n"
         "• Single analyst (Codex), short reports (7–9 claims), v1 lenient scoring.\n\n"
         "• Raw Sept GPU runs lost before strict F1 / bootstrap re-scoring.\n\n"
         "• Human review of gold templates & judgment claims pending.",
         50, 134, 230, 174, size=10.5, color=INK, line_spacing=125)

# Right 3 roadmap pillars
pillars = [
    (96, HIT, "1", "Prove Hard-Setting Headroom",
     "Measure plain re-execution on vague/silent changelogs, buried scripts, and simultaneous corrections + oracle → compiled → shuffled link dose-response."),
    (174, KEEP, "2", "Make It Real & Held-Out",
     "Add real dataset errata / human changelogs, a second analyst with deeper chains, human review (κ), and a true OOD test split (QRData / BLADE)."),
    (252, BLUE, "3", "Close the No-Code Compilation Gap",
     "Improve compile reliability or use ClaimRev's executable rewards for verifiable-reward post-training on the hard regimes."),
]
for ry, col, num, rtitle, rdesc in pillars:
    add_box("SLIDE_10", 310, ry, 374, 68, bg="#FFFFFF", border=BORDER, bw=1.3)
    add_box("SLIDE_10", 322, ry + 18, 26, 26, bg=col, border=col, bw=0.5, shape="ELLIPSE")
    add_text("SLIDE_10", num, 322, ry + 18, 26, 26, size=12, color="#FFFFFF", bold=True, align="center", valign="MIDDLE")
    add_text("SLIDE_10", rtitle, 358, ry + 8, 316, 20, size=12, color=INK, bold=True)
    add_text("SLIDE_10", rdesc, 358, ry + 27, 316, 36, size=9.5, color=MUTED, line_spacing=120)

# Bottom dark takeaway banner
add_box("SLIDE_10", 36, 330, 648, 36, bg=INK, border=INK, bw=0.5)
add_text("SLIDE_10", "Takeaway:  When data changes, agents don't need better guesses—they need verifiable evidence.",
         48, 334, 624, 28, size=12, color="#FFFFFF", bold=True, align="center", valign="MIDDLE")

add_footer("SLIDE_10", "Thank you  ·  Questions?", "10 / 10")
add_notes("SLIDE_10", "Speaker 3 · Scope & Next Steps · 7:15–8:00 (45s)",
          "We want to be completely transparent about what our current evidence does and does not cover: all 45 analyses come from development data with a single analyst under v1 scoring, and our raw September run outputs were lost before we could re-score with strict F1. Guided directly by feedback on our midterm, the path to a full publication rests on three steps: first, measuring how far plain re-execution actually falls across our already-implemented hard settings—vague changelogs, buried scripts, and simultaneous corrections—alongside a full link dose-response; second, adding real dataset errata, a second analyst, and a true held-out benchmark like QRData or BLADE; and third, attacking the no-code compilation gap. Thank you—happy to take questions!")


# ==============================================================================
# SLIDE 11: BACKUP (Q&A) — DEV-SPLIT COST TABLE
# ==============================================================================
ops.append({"op": "add-slide", "layout": "BLANK", "id": "SLIDE_11"})
add_bg("SLIDE_11", BG)
add_header("SLIDE_11", "Backup Slide  ·  Q&A Reference", "Token cost varies by 10–50× even when accuracy ties", MUTED)

rows_data = [
    ["Setting", "Method", "Qwen3.8-27B", "Laguna-S-2.1", "K2-Horizon"],
    ["No tools", "B2a Self-critique (v1)", "0.53", "0.57", "0.53"],
    ["With code", "B2b Agent (v1)", "1.00 / 3.7k", "1.00 / 7.3k", "0.99 / 3.3k"],
    ["", "B3 Retrieval (v1)", "0.99 / 1.3k", "0.98 / 0.2k", "0.99 / 0.7k"],
    ["", "Re-execution only (no links)", "0.99 / 1.4k", "0.95 / 0.6k", "0.99 / 0.9k"],
    ["", "Dependency graph", "0.99 / 2.9k", "0.98 / 1.0k", "0.99 / 1.9k"],
    ["", "Shuffled links", "0.18", "0.22", "0.17"],
    ["No code", "No-trace agent", "0.89 / 11.1k", "0.78 / 30.0k", "0.78 / 16.5k"],
    ["", "Dependency graph (compiled)†", "0.81 / 1.9k", "0.84 / 0.1k", "0.78 / 1.0k"],
    ["", "B1 Redo from scratch", "0.88 / 12.9k", "0.75 / 53.5k", "0.76 / 17.4k"],
]
ops.append({
    "op": "add-table", "slide": "SLIDE_11", "id": "TBL_COST",
    "rows": len(rows_data), "cols": 5,
    "x": 36, "y": 92, "width": 648, "height": 244,
})
for r, row in enumerate(rows_data):
    for c, val in enumerate(row):
        is_hdr = (r == 0)
        is_shuf = (r == 6)
        bg = INK if is_hdr else (REV_BG if is_shuf else (CARD if r % 2 == 0 else "#FFFFFF"))
        col = "#FFFFFF" if is_hdr else (REV if is_shuf else INK)
        ops.append({
            "op": "set-table-cell", "table": "TBL_COST", "row": r, "col": c,
            "text": val if val else " ", "font_size": 9.5, "font_family": FONT,
            "bold": is_hdr or is_shuf or (c == 0 and val != ""),
            "color": col, "background_color": bg,
        })

add_text("SLIDE_11", "Dev split (172 claims): Accuracy / output tokens per correct fix. Codex gpt-6-luna B2b v1: 0.99 / 0.7k. †Excludes one-time compile cost (3.6k amortized for Qwen).",
         36, 344, 648, 24, size=9.5, color=MUTED, align="center")
add_footer("SLIDE_11", "Backup  ·  Full dev-split accuracy & token table (Table 2 in paper)", "Backup")
add_notes("SLIDE_11", "Backup Slide · Q&A Reference",
          "Backup reference for Q&A: output tokens per correct fix on the development split (172 claims) across Qwen3.8-27B, Laguna-S-2.1, and K2-Horizon-36B. Even when accuracy ties near ceiling with code, token costs differ by more than an order of magnitude (0.2k–1.4k for retrieval/re-execution vs. 3.3k–7.3k for the agent vs. 12.9k–53.5k for redoing from scratch).")

OUT.write_text(json.dumps(ops, indent=2), encoding="utf-8")
print(f"Wrote {OUT} with {len(ops)} batch operations")
