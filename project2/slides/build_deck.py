"""Build the first draft of the Project 2 slides from the result files.

    python project2/slides/build_deck.py          # writes project2/slides/SWA_Project2_generated.pptx
    python project2/slides/build_deck.py --pdf    # also SWA_Project2_generated.pdf (needs PowerPoint or LibreOffice)

Title slide, 10 content slides (2 on the concept, 4 on the changes to RAPID-LLM and their
assumptions, 4 on results), a Q&A slide, then backup slides. Every number on a slide is read
from project2/results/, and every figure is one of project2/results/figures/, so rerunning
`python reproduce.py` and this script keeps the draft in step with the code. The diagrams are
native PowerPoint shapes and can be edited. Speaker notes are attached to every slide.

The deck we presented, project2/slides/SWA_Project2.pptx|pdf, is this draft edited by hand
(text trimmed, the Q&A and backup slides removed). This script never writes that file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deckkit import (BLUE, DARK_BLUE, GOLD, GRAY, INK, LEFT, LIGHT_BLUE, MONO, MUTED, NAVY, PALE_BLUE,  # noqa: E402
                     PALE_GOLD, PALEST_BLUE, PANEL, RIGHT, RULE, WHITE, WIDTH, badge, box, closing_slide,
                     content_slide, group, line, new_presentation, notes, opener_slide, picture, polyline, table,
                     text)

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
FIG = RES / "figures"
OUT = HERE / "SWA_Project2_generated.pptx"  # the draft; SWA_Project2.pptx is the presented deck, edited by hand
SPAN = RIGHT - LEFT
NEW_TESTS, BRANCH_TESTS = 34, 36  # tests/test_sliding_window.py, and the tests that came with the branch
RUN_MINUTES = 65  # python reproduce.py, measured on 8 processes (README.md)
LAYERS, INTERVAL = 34, 6  # Gemma 3 4B: every 6th layer is global
CONTENT_SLIDES = 10  # the limit set for the talk; the slides are numbered "n / 10"


# ----------------------------------------------------------------------------- data
def load():
    required = json.loads((RES / "required_eval.json").read_text(encoding="utf-8"))
    data = {
        "req": {(row["variant"], row["output"]): row for row in required},
        "breakdown": json.loads((RES / "breakdown.json").read_text(encoding="utf-8")),
        "flash_fit": json.loads((RES / "flash_fit.json").read_text(encoding="utf-8")),
        "diff": json.loads((RES / "diff_stat.json").read_text(encoding="utf-8")),
    }
    for name in ("memory", "prompt", "window", "batch", "hardware", "models", "common", "grid", "design", "msa",
                 "chunk", "chunk_size"):
        data[name] = pd.read_csv(RES / f"cs_{name}.csv")
    data["validation"] = pd.read_csv(RES / "validation_3070.csv")
    data["published"] = pd.read_csv(RES / "validation_published.csv")
    data["prefill_fit"] = pd.read_csv(RES / "prefill_fitted_utilization.csv")
    return data


def pick(frame, **conditions):
    selected = frame
    for key, value in conditions.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise ValueError(f"expected one row for {conditions}, found {len(selected)}")
    return selected.iloc[0]


def is_global(layer: int) -> bool:
    return (layer + 1) % INTERVAL == 0


# ----------------------------------------------------------------------------- drawing blocks
def layer_strip(slide, x, y, w, h, *, gap=0.04, name="Layer stack"):
    """The 34 layers as a row of boxes: blue = local, gold = global. Returns the x of each box and its width."""
    width = (w - gap * (LAYERS - 1)) / LAYERS
    holder = group(slide, name)
    lefts = []
    for layer in range(LAYERS):
        left = x + layer * (width + gap)
        lefts.append(left)
        box(holder, left, y, width, h, fill=GOLD if is_global(layer) else BLUE, shape="round", radius=0.05)
    return lefts, width


def legend(slide, x, y, entries, *, size=12.5, gap=0.3):
    """Colour chips with labels in a row, starting at x. entries: (colour, label, label width)."""
    for color, label, width in entries:
        box(slide, x, y + 0.045, 0.2, 0.2, fill=color, shape="round", radius=0.04)
        text(slide, x + 0.28, y - 0.03, width, 0.34, label, size=size, color=GRAY, anchor="m")
        x += 0.28 + width + gap
    return x


def mask_grid(slide, x, y, n, cell, pitch, color, window=None, name="Attention mask"):
    """n x n cells: row = query token, column = key token. A cell is filled when the query may attend to the
    key: every earlier key (window=None) or the last `window` ones."""
    holder = group(slide, name)
    for row in range(n):
        for column in range(n):
            seen = column <= row and (window is None or row - column < window)
            box(holder, x + column * pitch, y + row * pitch, cell, cell, fill=color if seen else PANEL, shape="round",
                radius=0.03)


def mini_strip(slide, x, y, cell, pitch, height, interval, name="Pattern"):
    """The 34 layers in small: gold where the layer is global when every `interval`-th layer is (0: none)."""
    holder = group(slide, name)
    for layer in range(LAYERS):
        global_layer = bool(interval) and (layer + 1) % interval == 0
        box(holder, x + layer * pitch, y, cell, height, fill=GOLD if global_layer else BLUE)


def tile_grid(slide, x, y, n, cell, pitch, band, name="Tiles"):
    """n x n FlashAttention tiles of one head: row = query tile, column = key tile. Blue: tiles that touch the
    band, which a local layer computes. Pale gold: the rest of the causal triangle, which only a global layer
    computes. Grey: keys after the query, never computed. Returns the side of the grid."""
    holder = group(slide, name)
    for row in range(n):
        for column in range(n):
            left, top = x + column * pitch, y + row * pitch
            if column > row:
                box(holder, left, top, cell, cell, fill=PANEL, shape="round", radius=0.03)
            elif row - column < band:
                box(holder, left, top, cell, cell, fill=BLUE, shape="round", radius=0.03)
            else:
                box(holder, left, top, cell, cell, fill=PALE_GOLD, line=GOLD, line_width=0.6, shape="round",
                    radius=0.03)
    return (n - 1) * pitch + cell


def card(slide, x, y, w, h, title, body, *, fill=PANEL, edge=None, title_color=NAVY, size=13, title_size=14,
         dash=None, pad=0.14):
    box(slide, x, y, w, h, fill=fill, line=edge, shape="round", radius=0.09, dash=dash)
    top = y + pad - 0.02
    if title:
        text(slide, x + pad, top, w - 2 * pad, 0.32, [(title, {"bold": True, "color": title_color})], size=title_size)
        top += 0.36
    if body:
        text(slide, x + pad, top, w - 2 * pad, y + h - top - 0.06, body, size=size, color=INK, spacing=4)


def stat(slide, x, y, w, h, big, small, label, *, fill=PALEST_BLUE, size=26):
    """A number tile: a small label, the number, one line under it."""
    box(slide, x, y, w, h, fill=fill, shape="round", radius=0.09)
    text(slide, x, y + 0.07, w, 0.26, label, size=11.5, color=GRAY, align="c", anchor="m")
    text(slide, x, y + 0.33, w, h - 0.7, [(big, {"bold": True, "color": NAVY})], size=size, align="c", anchor="m")
    text(slide, x, y + h - 0.37, w, 0.28, small, size=12.5, color=INK, align="c", anchor="m")


def figure(slide, name, x, y, w, h, alt, align="c"):
    return picture(slide, FIG / name, x, y, w, h, alt=alt, align=align)


def bullets(slide, x, y, w, h, items, *, size=14, space=6):
    return text(slide, x, y, w, h, [{"runs": item, "bullet": True, "space": space} for item in items], size=size,
                color=INK)


# ----------------------------------------------------------------------------- the deck
def build() -> Path:
    prs = new_presentation()
    d = load()
    req = d["req"]
    dense, swa = req[("dense", 128)], req[("swa", 128)]
    dense256, swa256 = req[("dense", 256)], req[("swa", 256)]
    bd, diff = d["breakdown"], d["diff"]
    dec, pre = bd["decode_step"], bd["prefill"]
    ck, cs = d["chunk"], d["chunk_size"]
    limits = {(row.variant, int(row.prompt)): row for row in ck[ck.what == "limits"].itertuples()}
    lim8 = {variant: limits[(variant, 8192)] for variant in ("dense", "swa")}
    by_chunk = {(row.variant, int(row.chunk)): row for row in cs.itertuples()}
    pub = {row.quantity: row for row in d["published"].itertuples()}
    pr = d["prompt"]
    p1 = {(row.variant, int(row.prompt)): row for row in pr[pr.batch == 1].itertuples()}
    p16 = {(row.variant, int(row.prompt)): row for row in pr[pr.batch == 16].itertuples()}
    tiles_full, tiles_band = 2080, 540
    token_layer_gib = 16 * 4096 / 2 ** 30  # batch 16: 2 x 4 KV heads x 256 x 2 bytes per token and layer
    kv_dense, kv_swa = 34 * 8192 * token_layer_gib, (5 * 8192 + 29 * 1024) * token_layer_gib
    fit = d["flash_fit"]
    pf = {(int(row.prompt), row.utilization): row for row in d["prefill_fit"].itertuples()}
    number = [0]

    def chunk_cost(variant, size):  # prefill time against the single pass (a chunk of 8192 covers the prompt)
        return by_chunk[(variant, size)].prefill_s / by_chunk[(variant, 8192)].prefill_s - 1.0

    def new(title, section, **options):
        number[0] += 1
        return content_slide(prs, title, section=section, number=f"{number[0]} / {CONTENT_SLIDES}", **options)

    # ------------------------------------------------------------------ title
    s = opener_slide(prs, "Sliding-Window Attention in RAPID-LLM",
                     "Pricing Gemma 3's local layers in decode, prefill and memory")
    layer_strip(s, 0.62, 4.5, WIDTH - 1.24, 0.46)
    legend(s, 0.62, 5.08, [(BLUE, "29 local layers attend to the last 1,024 tokens", 4.3),
                           (GOLD, "5 global layers attend to the whole context", 4.0)], size=13)
    text(s, 0.62, 5.95, 8.0, 0.45, [("Chenxing Wang    Yuyao Li", {"bold": True})], size=20, color=GRAY)
    text(s, 0.62, 6.42, 8.0, 0.35, "ECE 201C  ·  Project 2", size=15, color=MUTED)
    notes(s, "Project 2: add sliding-window attention to RAPID-LLM, on the course branch. The strip is Gemma 3 4B: "
             "34 layers, every sixth one global. We run the required evaluation against dense attention, then ask "
             "where the feature helps, where it stops, and why. Three parts: the concept, what we changed in the "
             "simulator and what we assume, and results.")

    # ------------------------------------------------------------------ 1 concept: what the window is
    s = new("Sliding-window attention: a layer sees only the last w tokens", "Concept")

    # left: the two masks, each with the KV cache it implies, and the one fact that follows
    tokens = ["The", "cat", "sat", "on", "the", "mat", "and", "ran"]
    n, cell, pitch, shown = len(tokens), 0.26, 0.29, 3
    side = (n - 1) * pitch + cell
    panel_w, gutter, gy, strip_y = 3.16, 0.62, 2.5, 4.98
    text(s, LEFT, 1.22, 5.9, 0.34, [("What a layer attends to, and what it keeps", {"bold": True, "color": NAVY})],
         size=16)
    for px, color, ink, head, sub, window, caption in (
            (LEFT, GOLD, NAVY, "Global layer", "every earlier token", None, "KV cache: every token stays"),
            (LEFT + panel_w, BLUE, WHITE, "Local layer", "only the last w = 3", shown,
             "KV cache: a rolling buffer of w slots")):
        gx = px + gutter
        box(s, px, 1.64, 1.3, 0.32, fill=color, shape="round", radius=0.09, label=(head, {"bold": True}), size=12.5,
            color=ink)
        text(s, px + 1.38, 1.64, panel_w - 1.45, 0.32, sub, size=11.5, color=GRAY, anchor="m")
        text(s, gx, gy - 0.5, 1.4, 0.22, [("key  →", {"bold": True})], size=10.5, color=GRAY)
        axis = text(s, px - 0.42, gy + side / 2 - 0.11, 1.1, 0.22, [("←  query", {"bold": True})], size=10.5,
                    color=GRAY, align="c")
        axis.rotation = 270
        for index, token in enumerate(tokens):
            newest = index == n - 1
            text(s, gx + index * pitch - 0.1, gy - 0.26, cell + 0.2, 0.22, token, size=10, color=MUTED, align="c")
            text(s, px + 0.2, gy + index * pitch, gutter - 0.26, cell,
                 [(token, {"bold": newest, "color": NAVY if newest else MUTED})], size=10, align="r", anchor="m")
        mask_grid(s, gx, gy, n, cell, pitch, color, window)
        last = gy + (n - 1) * pitch  # the newest token: what it reads is what the cache has to hold
        box(s, gx - 0.045, last - 0.04, side + 0.09, cell + 0.08, line=NAVY, line_width=1.25, shape="round",
            radius=0.06, name="Newest token")
        polyline(s, [(gx + side + 0.06, last + cell / 2), (gx + side + 0.22, last + cell / 2),
                     (gx + side + 0.22, strip_y + cell / 2), (gx + side + 0.07, strip_y + cell / 2)], color=NAVY,
                 width=1.25, arrow=True, name="Kept for the next token")
        text(s, px + 0.1, strip_y, gutter - 0.16, cell, "cache", size=10, color=MUTED, align="r", anchor="m")
        holder = group(s, "KV cache")
        for index in range(n):
            kept = window is None or index >= n - window
            box(holder, gx + index * pitch, strip_y, cell, cell, fill=color if kept else None,
                line=None if kept else "AAB1BA", line_width=0.9, dash=None if kept else "sysdash", shape="round",
                radius=0.03)
        text(s, px + 0.15, strip_y + cell + 0.04, panel_w - 0.2, 0.26, caption, size=11.5)
    text(s, LEFT, 5.6, 2 * panel_w - 0.15, 0.54, [[
        ("One fact drives the whole project: ", {"bold": True, "color": NAVY}),
        ("a local layer never needs a token older than w.", {"bold": True})]], size=14, anchor="m")

    # right: RAPID-LLM in one picture, with the two things a local layer changes
    rx = LEFT + 2 * panel_w + 0.3
    rw = RIGHT - rx
    text(s, rx, 1.22, rw, 0.34, [("Where it lands in RAPID-LLM", {"bold": True, "color": NAVY})], size=16)
    half = (rw - 0.2) / 2
    box(s, rx, 1.64, half, 0.6, fill=PALEST_BLUE, line=LIGHT_BLUE, shape="round", radius=0.08)
    text(s, rx + 0.12, 1.64, half - 0.24, 0.6, [
        [("Model description", {"bold": True, "color": NAVY, "size": 12.5})],
        [("layers, heads, ", {}), ("attention window", {"bold": True, "color": BLUE})],
    ], size=11.5, anchor="m", spacing=1)
    box(s, rx + half + 0.2, 1.64, half, 0.6, fill=PANEL, line=RULE, shape="round", radius=0.08)
    text(s, rx + half + 0.32, 1.64, half - 0.24, 0.6, [
        [("Hardware description", {"bold": True, "color": NAVY, "size": 12.5})],
        "compute rate, memory bandwidth",
    ], size=11.5, anchor="m", spacing=1)
    top, height = 2.4, 1.62
    for x in (rx + half / 2, rx + half + 0.2 + half / 2):
        line(s, x, 2.24, x, top, color=GRAY, arrow=True)
    box(s, rx, top, rw, height, line=GRAY, line_width=1.0, shape="round", radius=0.1, name="RAPID-LLM")
    text(s, rx + 0.15, top + 0.05, rw - 0.3, 0.3, [[
        ("RAPID-LLM", {"bold": True, "color": NAVY}),
        ("    an analytical model: operations are priced, not run", {"color": GRAY, "size": 11.5})]], size=13.5,
        anchor="m")
    ops = [("QKV projection", 1.25, False), ("Attention", 1.05, True), ("Output projection", 1.42, False),
           ("Feed-forward", 1.15, False)]
    gap = (rw - 0.3 - sum(width for _, width, _ in ops)) / (len(ops) - 1)
    x, op_y, op_h, attention_x = rx + 0.15, top + 0.42, 0.42, 0.0
    for index, (name, width, changed) in enumerate(ops):
        box(s, x, op_y, width, op_h, fill=BLUE if changed else PANEL, line=None if changed else RULE, shape="round",
            radius=0.07, label=(name, {"bold": changed}), size=11.5, color=WHITE if changed else INK)
        if changed:
            attention_x = x + width / 2
        if index < len(ops) - 1:
            line(s, x + width + 0.03, op_y + op_h / 2, x + width + gap - 0.03, op_y + op_h / 2, color=GRAY,
                 arrow=True)
        x += width + gap
    kv_w, kv_y = 1.05, top + 1.06
    box(s, attention_x - kv_w / 2, kv_y, kv_w, 0.38, fill=PALE_BLUE, line=BLUE, line_width=1.25, shape="round",
        radius=0.07, label=("KV cache", {"bold": True}), size=12, color=NAVY)
    line(s, attention_x, kv_y, attention_x, op_y + op_h, color=BLUE, width=1.25, both=True)
    text(s, rx + 0.15, kv_y, attention_x - kv_w / 2 - 0.1 - rx - 0.15, 0.38, "one layer of 34", size=11.5, color=GRAY,
         anchor="m")
    note_x = attention_x + kv_w / 2 + 0.2
    text(s, note_x, top + 0.9, rx + rw - 0.15 - note_x, 0.68, [[
        ("A local layer changes only these two: ", {"bold": True, "color": BLUE}),
        ("it attends to the last w tokens and keeps only their K and V.", {})]], size=11.5, anchor="m")
    out_y = top + height + 0.16
    third = (rw - 0.4) / 3
    for index, name in enumerate(("Prefill time", "Time per token", "Peak memory")):
        x = rx + index * (third + 0.2)
        line(s, x + third / 2, top + height, x + third / 2, out_y, color=GRAY, arrow=True)
        box(s, x, out_y, third, 0.38, fill=NAVY, shape="round", radius=0.09, label=(name, {"bold": True}), size=12.5,
            color=WHITE)

    # what the two changes cost, per layer
    table_w = [2.45, 0.9, 1.05]
    table(s, rx, out_y + 0.56, table_w, [
        ["Per layer and sequence", "Global", "Local"],
        ["KV cache kept", "S", "min(S, w)"],
        ["Decode: read per step", "S", "min(S, w)"],
        ["Prefill: attention work", "S² / 2", "≈ S · w"],
    ], row_height=0.315, size=12.5, header_size=12, name="Cost table")
    text(s, rx + sum(table_w) + 0.15, out_y + 0.56, rw - sum(table_w) - 0.15, 1.26, [
        {"runs": "in tokens", "space": 4},
        {"runs": "S: context length", "space": 4},
        {"runs": "w: window size"},
    ], size=10.5, color=MUTED, anchor="m")

    box(s, LEFT, 6.22, SPAN, 0.54, fill=PALEST_BLUE, shape="round", radius=0.09)
    text(s, LEFT + 0.18, 6.22, SPAN - 0.36, 0.54, [[
        ("Used by  ", {"bold": True, "color": NAVY}),
        ("Longformer (2020)   ·   Mistral 7B: w = 4,096 on every layer, with a rolling buffer cache   ·   "
         "Gemma 3: 5 local layers per global layer", {})]], size=12.5, anchor="m")
    notes(s, "A global layer lets every token attend to all earlier tokens: the gold triangle. Rows are queries, "
             "columns are keys. A local layer only looks back w tokens: the blue band. Look at the last row, the "
             "newest token: the keys it reads are the ones the layer has to keep. So a global layer's cache grows "
             "with the context, and a local layer needs only a rolling buffer of w slots, as in Mistral 7B. On the "
             "right, where this lands. RAPID-LLM turns a model and a hardware description into the operations of "
             "each layer, prices every one, and adds them up into prefill time, time per token and peak memory. A "
             "local layer changes one operation, attention, and the cache it reads. The table is what that costs "
             "per layer: the cache and the decode read go from S tokens to at most w, and prefill attention from "
             "about S squared over two to S times w. Everything in this project follows from one fact: a local "
             "layer never needs a token older than w.")

    # ------------------------------------------------------------------ 2 concept: Gemma 3's layout
    s = new("Gemma 3 4B: 29 of 34 layers are local, so the KV cache shrinks 4×", "Concept")
    text(s, LEFT, 1.22, 6.4, 0.34, [("34 decoder layers: 5 local, then 1 global, repeating",
                                     {"bold": True, "color": NAVY})], size=16)
    legend(s, 7.35, 1.25, [(BLUE, "local: last w = 1,024 tokens", 2.45), (GOLD, "global: whole context", 1.95)])
    lefts, width = layer_strip(s, LEFT, 1.68, SPAN, 0.4)
    for layer in range(LAYERS):
        if is_global(layer) or layer in (0, LAYERS - 1):
            text(s, lefts[layer] - 0.2, 2.09, width + 0.4, 0.22, str(layer), size=10, color=MUTED, align="c")

    # why this ratio: what each pattern keeps of the saving, and how many global layers it leaves
    win = d["window"]
    kv_all_global = pick(win, variant="dense").kv_gib
    at_w = {row.pattern: row for row in win[win.window_size == 1024].itertuples()}
    kv_all_local = at_w["all local"].kv_gib

    def captured(pattern):
        return (kv_all_global - at_w[pattern].kv_gib) / (kv_all_global - kv_all_local)

    split = 8.0
    text(s, LEFT, 2.5, split - LEFT, 0.34, [("Why 5 local : 1 global?", {"bold": True, "color": NAVY})], size=16)
    name_x, strip_x, count_x, bar_x, bar_w = LEFT + 0.12, 1.9, 5.5, 6.5, 0.95
    heads_y = 2.93
    text(s, name_x, heads_y, 1.3, 0.24, "local : global", size=10.5, color=MUTED)
    text(s, strip_x, heads_y, 3.4, 0.24, "which of the 34 layers stay global", size=10.5, color=MUTED)
    text(s, count_x - 0.55, heads_y, 1.1, 0.24, "global layers", size=10.5, color=MUTED, align="c")
    text(s, bar_x, heads_y, 1.5, 0.24, "KV saving kept", size=10.5, color=MUTED)
    row_y, row_h = 3.2, 0.43
    for index, (label, pattern, interval) in enumerate((("1 : 1", "1:1", 2), ("2 : 1", "2:1", 3), ("5 : 1", "5:1", 6),
                                                        ("11 : 1", "11:1", 12), ("all local", "all local", 0))):
        y = row_y + index * row_h
        chosen = pattern == "5:1"
        if chosen:
            box(s, LEFT, y, split - LEFT - 0.12, row_h, fill=PALE_BLUE, shape="round", radius=0.07)
        runs = [(label, {"bold": chosen})]
        if chosen:
            runs.append(("   Gemma 3", {"bold": True, "color": BLUE, "size": 11}))
        text(s, name_x, y, 1.7, row_h, [runs], size=14, anchor="m")
        mini_strip(s, strip_x, y + (row_h - 0.2) / 2, 0.082, 0.1, 0.2, interval)
        text(s, count_x - 0.55, y, 1.1, row_h, [(str(LAYERS - int(at_w[pattern].local_layers)), {"bold": chosen})],
             size=14, align="c", anchor="m")
        share = captured(pattern)
        box(s, bar_x, y + (row_h - 0.18) / 2, bar_w * share, 0.18, fill=BLUE if chosen else LIGHT_BLUE)
        text(s, bar_x + bar_w * share + 0.07, y, 0.7, row_h, [(f"{share:.0%}", {"bold": chosen})], size=13, anchor="m")
    text(s, LEFT, 5.5, split - LEFT - 0.2, 1.3, [
        {"runs": [("Saving. ", {"bold": True, "color": NAVY}),
                  (f"Every local layer saves the same amount, so 5 : 1 already keeps 29 / 34 = {captured('5:1'):.0%} "
                   f"of what all-local would save. Going to 11 : 1 adds "
                   f"{100 * (captured('11:1') - captured('5:1')):.0f} points and leaves 2 global layers.", {})],
         "space": 6},
        {"runs": [("Balance. ", {"bold": True, "color": NAVY}),
                  ("5 : 1 keeps most of the saving and still has 5 global layers that see the whole context. "
                   "Gemma 3's ablation finds perplexity flat from 1 : 1 up to 7 : 1.", {})]},
    ], size=13)

    # what the chosen ratio saves
    rx = split + 0.3
    text(s, rx, 2.5, RIGHT - rx, 0.34, [("What 5 : 1 saves: KV cache per sequence", {"bold": True, "color": NAVY})],
         size=16)
    bar0, bar_max = rx + 1.12, 2.3
    for index, prompt in enumerate((8192, 32768, 131072)):
        y = 3.1 + index * 0.76
        a, b = p1[("dense", prompt)].kv_gib, p1[("swa", prompt)].kv_gib
        text(s, rx, y, 1.1, 0.49, f"prompt {prompt // 1024}K", size=13, anchor="m")
        box(s, bar0, y, bar_max, 0.22, fill=GOLD, label=f"dense  {a:.1f} GiB" if a >= 10 else f"dense  {a:.2f} GiB",
            size=11, color=NAVY, align="r", margins=(0.05, 0.0, 0.08, 0.0))
        box(s, bar0, y + 0.27, bar_max * b / a, 0.22, fill=BLUE)
        text(s, bar0 + bar_max * b / a + 0.07, y + 0.27, 1.6, 0.22, f"window  {b:.2f} GiB", size=11, anchor="m")
        text(s, bar0 + bar_max + 0.05, y, RIGHT - bar0 - bar_max - 0.05, 0.49,
             [(f"{a / b:.1f}×", {"bold": True, "color": NAVY})], size=22, align="r", anchor="m")
    card(s, rx, 5.45, RIGHT - rx, 1.3, "", [
        {"runs": "A local layer keeps 1,024 tokens, a global layer the whole context. K and V cost 4 KiB per token "
                 "and layer (4 KV heads × 256 × 2, 16-bit).", "space": 4},
        {"runs": "17.0 → 2.6 GiB at 128K is the number on the class slide.", "color": GRAY},
    ], fill=PALEST_BLUE, size=12.5)
    notes(s, f"Gemma 3 4B has 34 layers: five local layers with a window of 1,024, then one global layer, repeating. "
             f"So 29 are local and 5 are global. Why five to one? Every local layer saves the same amount, so the "
             f"saving follows the share of local layers. One to one, as in Gemma 2, keeps half of what an all-local "
             f"model would save; five to one keeps {captured('5:1'):.0%}; eleven to one adds only "
             f"{100 * (captured('11:1') - captured('5:1')):.0f} points and leaves two global layers. And Gemma 3's "
             f"own ablation finds perplexity flat from one-to-one up to seven-to-one. On the right, what five to "
             f"one saves: the KV cache per sequence is 4 times smaller at 8K and 6.5 times at 128K, the 17.0 to "
             f"2.6 GiB of the class slide.")

    # ------------------------------------------------------------------ 3 model: where it enters RAPID-LLM
    s = new("RAPID-LLM refused this model; we price a local layer in three places", "Model")
    box(s, LEFT, 1.25, 7.55, 0.78, fill=PALEST_BLUE, line=LIGHT_BLUE, shape="round", radius=0.08)
    text(s, LEFT + 0.14, 1.28, 7.3, 0.74, [
        [("Model YAML", {"bold": True, "color": NAVY}), ("   every setting of the project lives here", {"color": GRAY})],
        [("attention.window: {window_size: 1024, local_global_interval: 6}", {"font": MONO, "size": 12})],
    ], size=13, anchor="m", spacing=2)
    box(s, 8.2, 1.25, RIGHT - 8.2, 0.78, fill=PANEL, line=RULE, shape="round", radius=0.08)
    text(s, 8.34, 1.28, RIGHT - 8.48, 0.74, [
        [("Hardware YAML", {"bold": True, "color": NAVY}), ("   shared, not edited", {"color": GRAY})],
        "A100: 312 TFLOP/s  ·  1,986 GB/s  ·  80 GB",
    ], size=13, anchor="m", spacing=2)
    for x in (4.2, 10.5):
        line(s, x, 2.03, x, 2.27, color=GRAY, arrow=True)
    box(s, LEFT, 2.27, SPAN, 0.56, fill=PANEL, line=RULE, shape="round", radius=0.08)
    text(s, LEFT + 0.14, 2.27, 3.3, 0.56, [[("config.py", {"bold": True, "color": NAVY}),
                                            ("   validate_model_config", {"font": MONO, "size": 12})]], size=13,
         anchor="m")
    badge(s, 4.08, 2.55, "1")
    text(s, 4.34, 2.27, 8.4, 0.56, [[
        ("accepts the window for inference; layer i is global when (i + 1) mod 6 = 0.", {}),
        ("   Before: ValueError.", {"color": GRAY})]], size=13, anchor="m")
    lane_w, lane_gap = 4.0, (SPAN - 3 * 4.0) / 2
    lanes = [
        ("Prefill", "calc_time",
         "GEMM shapes of a layer → roofline time of every kernel → layer graph",
         [("2", [("A second block template, “local”:", {"bold": True}),
                 (" the FlashAttention kernel prices only the tiles inside the band.", {})])],
         "Prefill time"),
        ("Decode", "calc_decode_time",
         "First and last step priced and joined by a line; one block template × 34 layers",
         [("3", [("Local block", {"bold": True}), (" = the decode block at a context of min(context, w); each layer "
                                                    "names its kind.", {})]),
          ("4", [("The step where the context reaches w is priced too.", {})])],
         "Time per output token"),
        ("Memory", "build_memory_data",
         "Weights + KV cache + activations, replayed over the layer graph for the peak",
         [("5", [("KV bytes per layer:", {"bold": True}), (" min(context, w) tokens for a local layer, the whole "
                                                            "context for a global one.", {})])],
         "Peak memory → largest batch"),
    ]
    for index, (name, entry, stock, changes, output) in enumerate(lanes):
        x = LEFT + index * (lane_w + lane_gap)
        line(s, x + lane_w / 2, 2.83, x + lane_w / 2, 3.07, color=GRAY, arrow=True)
        box(s, x, 3.07, lane_w, 2.6, line=RULE, shape="round", radius=0.1)
        text(s, x + 0.14, 3.12, lane_w - 0.28, 0.34, [[(name.upper(), {"bold": True, "color": NAVY}),
                                                       (f"   {entry}", {"font": MONO, "size": 11.5, "color": GRAY})]],
             size=14, anchor="m")
        box(s, x + 0.12, 3.5, lane_w - 0.24, 0.68, fill=PANEL, shape="round", radius=0.07)
        text(s, x + 0.22, 3.5, lane_w - 0.44, 0.68, [[("RAPID-LLM  ", {"bold": True, "color": GRAY}), (stock, {})]],
             size=11.5, color=GRAY, anchor="m")
        box(s, x + 0.12, 4.26, lane_w - 0.24, 1.3, fill=PALE_BLUE, line=BLUE, shape="round", radius=0.07)
        slot = 1.3 / len(changes)
        for position, (label, runs) in enumerate(changes):
            top = 4.26 + position * slot
            badge(s, x + 0.4, top + slot / 2, label)
            text(s, x + 0.68, top, lane_w - 0.9, slot, [runs], size=12.5, anchor="m")
        line(s, x + lane_w / 2, 5.67, x + lane_w / 2, 5.9, color=GRAY, arrow=True)
        box(s, x + 0.45, 5.9, lane_w - 0.9, 0.42, fill=NAVY, shape="round", radius=0.09,
            label=(output, {"bold": True}), size=13.5, color=WHITE)
    text(s, LEFT, 6.42, SPAN, 0.38, [[
        (f"{diff['files']} simulator files", {"bold": True}), (f", +{diff['added']} / −{diff['removed']} lines   ·   ", {}),
        (f"{NEW_TESTS} new tests", {"bold": True}), (f", {NEW_TESTS + BRANCH_TESTS} pass   ·   ", {}),
        ("window off or not binding:", {"bold": True}),
        (" every number equals the unmodified branch", {})]], size=13, color=INK, align="c", anchor="m")
    notes(s, "The same simulator, now with what we changed. The course branch refused "
             "a model with a window, because it prices one block and multiplies by the number of layers. We changed "
             "five things, through the helpers the course provides. One: the config accepts the window. Two: in "
             "prefill, a second block template whose attention kernel counts only the tiles in the band. Three: in "
             "decode, a local block priced at a context of min(context, w), and each layer names its kind. Four: "
             "the decode step where the context reaches w is priced as well. Five: memory counts KV per layer. "
             "Eight simulator files, 647 lines added. With no window, or a window that covers the context, the new "
             "code does not run and every number is the one the unmodified branch prints.")

    # ------------------------------------------------------------------ 4 model: decode and memory
    s = new("Decode and memory: a local layer reads and keeps min(context, w)", "Model")
    text(s, LEFT, 1.25, 6.2, 0.34, [("One block template became two, one kind per layer",
                                     {"bold": True, "color": NAVY})], size=16)
    text(s, LEFT, 1.74, 1.1, 0.5, [("Before", {"bold": True})], size=13.5, color=GRAY, anchor="m")
    box(s, 1.5, 1.74, 2.55, 0.5, fill=GOLD, shape="round", radius=0.07, label="block at the context", size=13)
    text(s, 4.12, 1.74, 2.3, 0.5, "× 34 layers", size=14, anchor="m")
    text(s, LEFT, 2.5, 1.1, 0.5, [("With the window", {"bold": True})], size=13.5, color=GRAY, anchor="m")
    box(s, 1.5, 2.5, 2.55, 0.5, fill=GOLD, shape="round", radius=0.07, label="block at the context", size=13)
    text(s, 4.12, 2.5, 2.3, 0.5, "× 5 global layers", size=14, anchor="m")
    box(s, 1.5, 3.12, 2.55, 0.5, fill=BLUE, shape="round", radius=0.07, label="block at min(context, w)", size=13,
        color=WHITE)
    text(s, 4.12, 3.12, 2.3, 0.5, "× 29 local layers", size=14, anchor="m")
    polyline(s, [(1.5, 2.75), (1.28, 2.75), (1.28, 3.96)], color=GRAY, width=1.1)
    polyline(s, [(1.5, 3.37), (1.28, 3.37)], color=GRAY, width=1.1)
    line(s, 1.28, 3.96, 1.5, 3.96, color=GRAY, width=1.1, arrow=True)
    layer_strip(s, 1.5, 3.82, 4.9, 0.28, gap=0.025, name="Kind of each layer")
    text(s, 1.5, 4.12, 4.9, 0.26, "layer_block_kinds: one kind name per layer (helper H4)", size=11.5, color=GRAY)
    box(s, LEFT, 4.62, 6.15, 2.13, fill=PALEST_BLUE, shape="round", radius=0.09)
    sub = {"sub": True}
    text(s, LEFT + 0.18, 4.72, 5.8, 1.95, [
        {"runs": [("Decode step", {"bold": True, "color": NAVY})], "size": 13, "space": 2},
        {"runs": [("t", {}), ("step", sub), ("  =  t", {}), ("other", sub), ("  +  5 · t", {}), ("attn", sub),
                  ("(context)  +  29 · t", {}), ("attn", sub), ("(min(context, w))", {})], "space": 3},
        {"runs": "Attention reads K and V from memory, so its time follows the tokens read.", "size": 12,
         "color": GRAY, "space": 9},
        {"runs": [("KV cache", {"bold": True, "color": NAVY})], "size": 13, "space": 2},
        {"runs": "bytes  =  batch · 4 KiB · ( 5 · context  +  29 · min(context, w) )", "space": 3},
        {"runs": "A per-layer list replaces bytes per layer × layers (helper H3).", "size": 12, "color": GRAY},
    ], size=14.5)

    rx = 6.95
    text(s, rx, 1.25, RIGHT - rx, 0.34, [("One layer at batch 16 and a context of 8,192",
                                          {"bold": True, "color": NAVY})], size=16)
    table(s, rx, 1.72, [2.75, 1.55, 1.63], [
        ["", "Global layer", "Local layer"],
        ["Tokens kept and read", "8,192", "1,024"],
        ["KV cache", f"{8192 * token_layer_gib:.2f} GiB", f"{1024 * token_layer_gib:.2f} GiB"],
        ["Decode attention, per step", f"{1e3 * dec['attention_per_global_layer']:.2f} ms",
         f"{1e3 * dec['attention_per_local_layer']:.2f} ms"],
        ["Prefill attention", f"{1e3 * pre['attention_per_global_layer']:.0f} ms",
         f"{1e3 * pre['attention_per_local_layer']:.0f} ms"],
    ], row_height=0.42, size=13.5, name="One layer")
    text(s, rx, 3.9, RIGHT - rx, 0.3,
         f"All 34 layers: KV cache {kv_dense:.1f} → {kv_swa:.1f} GiB; decode attention "
         f"{1e3 * dec['dense']['attention']:.1f} → {1e3 * dec['swa']['attention']:.1f} ms", size=12.5,
         color=GRAY)
    # decode sampling: step time against context bends where the context reaches w
    box(s, rx, 4.62, RIGHT - rx, 2.13, fill=PANEL, shape="round", radius=0.09)
    ox, oy, pw, ph = rx + 0.42, 6.38, 2.25, 1.38
    line(s, ox, oy, ox + pw, oy, color=GRAY, width=1.0, arrow=True)
    line(s, ox, oy, ox, oy - ph, color=GRAY, width=1.0, arrow=True)
    kink_x, kink_y = ox + pw * 0.55, oy - ph * 0.72
    polyline(s, [(ox + 0.1, oy - 0.2), (kink_x, kink_y), (ox + pw - 0.15, kink_y - ph * 0.105)], color=BLUE, width=2.25)
    line(s, kink_x, oy, kink_x, kink_y, color=MUTED, width=0.9, dash="sysdash")
    for px, py in ((ox + 0.1, oy - 0.2), (kink_x, kink_y), (ox + pw - 0.15, kink_y - ph * 0.105)):
        box(s, px - 0.06, py - 0.06, 0.12, 0.12, fill=WHITE if (px, py) != (kink_x, kink_y) else BLUE, line=BLUE,
            line_width=1.5, shape="oval")
    text(s, kink_x - 0.7, oy + 0.02, 1.4, 0.24, "context = w", size=10.5, color=GRAY, align="c")
    text(s, ox + pw - 1.0, oy + 0.02, 1.0, 0.24, "context", size=10.5, color=MUTED, align="r")
    text(s, ox - 0.1, oy - ph - 0.27, 1.6, 0.24, "step time", size=10.5, color=MUTED)
    text(s, rx + 2.95, 4.72, RIGHT - rx - 3.1, 1.95, [
        {"runs": [("Decode sampling", {"bold": True, "color": NAVY})], "size": 13, "space": 3},
        {"runs": "RAPID-LLM prices the first and last decode step and joins them with a line.", "space": 5},
        {"runs": [("Up to w all 34 layers grow; beyond it only the 5 global ones. The slope drops "
                   "34/5 = 6.8×, so we price that step too.", {})]},
    ], size=12.5)
    notes(s, "RAPID-LLM builds one transformer block, prices it at the current context, and multiplies by the number "
             "of layers. Helper H4 lets each layer name its kind, so we add a second template: the same decode block, "
             "priced at a context of min(context, w). Decode attention is a read of the layer's keys and values from "
             "memory, so its time follows the tokens read: 0.30 milliseconds for a global layer at 8K and batch 16, "
             "0.07 for a local one. Memory follows the same rule: a per-layer list of KV bytes, through helper H3. "
             "One detail: RAPID-LLM prices the first and last decode step and joins them with a line. If the "
             "context crosses w during decode the step time bends, so we price that step as well.")

    # ------------------------------------------------------------------ 5 model: prefill
    s = new("Prefill: count only the FlashAttention tiles inside the band", "Model")
    text(s, LEFT, 1.25, 7.0, 0.34, [("FlashAttention works tile by tile: 128 queries × 128 keys",
                                     {"bold": True, "color": NAVY})], size=16)
    n, cell, pitch, band = 16, 0.205, 0.225, 3
    gx, gy = 0.85, 2.2
    text(s, gx, gy - 0.27, 2.0, 0.24, "key tiles  →", size=10.5, color=MUTED)
    side = tile_grid(s, gx, gy, n, cell, pitch, band)
    label = text(s, gx - 0.82, gy + side / 2 - 0.12, 1.2, 0.24, "←  query tiles", size=10.5, color=MUTED, align="c")
    label.rotation = 270
    line(s, gx, gy, gx + side, gy + side, color=NAVY, width=1.25, name="Band edge")
    line(s, gx, gy + (band - 1) * pitch, gx + side - (band - 1) * pitch, gy + side, color=NAVY, width=1.25,
         name="Band edge")
    mx, mw = gx + side + 0.4, 2.5
    entries = [(BLUE, None, "a local layer computes these"),
               (PALE_GOLD, GOLD, "only a global layer does"),
               (PANEL, "AAB1BA", "future keys: not computed")]
    for index, (fill, edge, label_text) in enumerate(entries):
        y = gy + index * 0.47
        box(s, mx, y + 0.1, 0.2, 0.2, fill=fill, line=edge, line_width=0.6, shape="round", radius=0.03)
        text(s, mx + 0.3, y, mw - 0.3, 0.4, label_text, size=12, anchor="m")
    y = gy + 3 * 0.47
    line(s, mx, y + 0.12, mx + 0.2, y + 0.28, color=NAVY, width=1.25)
    text(s, mx + 0.3, y, mw - 0.3, 0.4, "edges of the band (width w)", size=12, anchor="m")
    y = gy + 4 * 0.47 + 0.2
    text(s, mx, y, mw, 0.26, "Tiles per head, prompt 8,192", size=11.5, color=GRAY)
    box(s, mx, y + 0.3, mw, 0.3, fill=GOLD, label=(f"{tiles_full:,}  global layer", {"bold": True}), size=12,
        color=NAVY, align="l", margins=(0.08, 0.0, 0.05, 0.0))
    box(s, mx, y + 0.66, mw * tiles_band / tiles_full, 0.3, fill=BLUE)
    text(s, mx + mw * tiles_band / tiles_full + 0.08, y + 0.66, 1.75, 0.3,
         [[(f"{tiles_band}  local layer", {"bold": True}), (f"  ({tiles_band / tiles_full:.0%})", {})]], size=12,
         anchor="m")
    text(s, mx, y + 1.08, mw, 0.6, [
        {"runs": "Past w: 9 key tiles per query row", "space": 2},
        {"runs": [("36 + 56 × 9 = 540", {"bold": True})]},
    ], size=12)
    text(s, gx, gy + side + 0.12, mx + mw - gx, 0.5, [
        "Drawn at 1/4 scale: 16 × 16 tiles, band 2 tiles wide. A tile cut by an edge counts in full, like a tile "
        "cut by the diagonal."], size=11.5, color=GRAY)
    rx = 7.55
    w3 = RIGHT - rx
    card(s, rx, 1.25, w3, 1.62, "What we changed", [
        [("flash_attention_kernel_forward", {"font": MONO, "size": 12}),
         (" takes the window and loops over the band's tiles only. Each tile is priced as before: QKᵀ, softmax "
          "and AV on the roofline, at RAPID-LLM's fixed 25% utilization.", {})]], fill=PALE_BLUE, size=13)
    card(s, rx, 3.0, w3, 1.5, "At the required point (batch 16, prompt 8,192)", [
        {"runs": [("Attention per layer:  ", {}),
                  (f"{1e3 * pre['attention_per_global_layer']:.0f} → "
                   f"{1e3 * pre['attention_per_local_layer']:.0f} ms", {"bold": True})], "space": 3},
        {"runs": [("All of prefill attention:  ", {}),
                  (f"{pre['dense']['attention']:.2f} → {pre['swa']['attention']:.2f} s", {"bold": True})],
         "space": 3},
        {"runs": [(f"Projections, FFN and output head ("
                   f"{pre['dense']['other_layer_work'] + pre['dense']['head']:.2f} s) do not change.", {})]},
    ], fill=PANEL, size=13)
    box(s, rx, 4.63, w3, 2.12, line=BLUE, line_width=1.1, dash="dash", shape="round", radius=0.09)
    text(s, rx + 0.14, 4.7, w3 - 0.28, 0.32, [[("Case-study switch, off by default:", {"bold": True, "color": NAVY}),
                                               ("  prefill in chunks", {"bold": True, "color": NAVY})]], size=14)
    chunk_w = (w3 - 0.28 - 7 * 0.05) / 8
    holder = group(s, "Prefill passes")
    for index in range(8):
        fill = LIGHT_BLUE if index < 2 else BLUE if index == 2 else None
        box(holder, rx + 0.14 + index * (chunk_w + 0.05), 5.12, chunk_w, 0.3, fill=fill, line=None if fill else RULE,
            dash=None if fill else "sysdash", shape="round", radius=0.04)
    text(s, rx + 0.14, 5.44, 2 * chunk_w + 0.05, 0.24, "cached", size=10.5, color=GRAY, align="c")
    text(s, rx + 0.14 + 2 * (chunk_w + 0.05) - 0.3, 5.44, chunk_w + 0.6, 0.24, "this pass", size=10.5, color=GRAY,
         align="c")
    text(s, rx + 0.14 + 3 * (chunk_w + 0.05), 5.44, 5 * chunk_w + 0.2, 0.24, "prompt tokens still to come", size=10.5,
         color=MUTED, align="c")
    text(s, rx + 0.14, 5.74, w3 - 0.28, 0.95, [
        "A pass is RAPID-LLM's own prefill of one chunk, started behind the cached tokens: the tiles of its rows, "
        "one more read of the cached K and V, one chunk of activations in memory (Mistral 7B, “pre-fill and "
        "chunking”)."], size=12.5)
    notes(s, "RAPID-LLM models FlashAttention as a loop over tiles of 128 queries by 128 keys. The grid is one head, "
             "at a quarter of the real size. A global layer computes every tile on or below the diagonal: 2,080 per "
             "head at a prompt of 8,192. A local layer needs only the tiles that touch the band between the two "
             "lines, the blue ones: 540, a quarter. The time per tile is unchanged, including RAPID-LLM's fixed 25 "
             "percent utilization; we come back to that on the next slide. So a local layer's prefill attention "
             "takes 15 milliseconds instead of 57, and everything else in prefill is untouched. The dashed box is a "
             "switch that is off in the required evaluation: prefill in chunks, as in Mistral 7B. It matters for "
             "memory, in the results.")

    # ------------------------------------------------------------------ 6 model: assumptions and checks
    s = new("Assumptions, and how far the numbers can be trusted", "Model")
    lw = 5.55
    card(s, LEFT, 1.25, lw, 1.92, "Kept from RAPID-LLM, so dense stays as shipped", [
        {"runs": "The whole batch is prefilled in one pass, and the output head runs on every prompt token.",
         "bullet": True, "space": 3},
        {"runs": "FlashAttention tiles run at 25% utilization.", "bullet": True, "space": 3},
        {"runs": "Decode joins the priced steps with straight lines.", "bullet": True},
    ], fill=PANEL, size=13)
    card(s, LEFT, 3.3, lw, 1.92, "Added for the window", [
        {"runs": "A local layer holds exactly min(context, w) tokens: an ideal rolling buffer.", "bullet": True,
         "space": 3},
        {"runs": "The window includes the query token, as in the Hugging Face Gemma 3 mask.", "bullet": True,
         "space": 3},
        {"runs": "Timing and memory only: the cost in long-range quality is not modeled.", "bullet": True},
    ], fill=PALE_BLUE, size=13)
    box(s, LEFT, 5.35, lw, 1.4, line=BLUE, line_width=1.1, dash="dash", shape="round", radius=0.09)
    text(s, LEFT + 0.14, 5.42, lw - 0.28, 1.28, [
        {"runs": [("Four switches in the model YAML, all off by default", {"bold": True, "color": NAVY})],
         "size": 14, "space": 4},
        {"runs": [("prefill_logits: last", {"font": MONO, "size": 11.5}), ("    ", {}),
                  ("prefill_chunk: 1024", {"font": MONO, "size": 11.5})], "space": 1},
        {"runs": [("flash_utilization: 0.74", {"font": MONO, "size": 11.5}), ("    ", {}),
                  ("msa: {block_size, top_k}", {"font": MONO, "size": 11.5})], "space": 4},
        {"runs": "Case studies only; the required evaluation sets none.", "color": GRAY},
    ], size=12.5)
    fx = 6.2
    figure(s, "fig_checks.png", fx, 1.2, RIGHT - fx, 4.75,
           "Dot plot of model over published or measured values for nine checks, grouped into memory, decode and "
           "prefill attention.")
    stock8, fitted8 = pf[(8192, "25% utilization")], pf[(8192, "fitted utilization")]
    box(s, fx, 6.0, RIGHT - fx, 0.75, fill=PALEST_BLUE, shape="round", radius=0.09)
    text(s, fx + 0.16, 6.0, RIGHT - fx - 0.32, 0.75, [[
        ("Memory matches every source; decode is mostly within 10%.", {"bold": True, "color": NAVY}),
        (f" Prefill attention is about 3× slow in RAPID-LLM itself. With the utilization fitted "
         f"({fit['flash_utilization']:.2f} triangle, {fit['flash_utilization_band']:.2f} band) prefill is "
         f"{fitted8.ratio:.2f}× of dense, not {stock8.ratio:.2f}×.", {})]], size=12.5, anchor="m")
    notes(s, f"Three assumptions are RAPID-LLM's own, and we kept them so that the dense baseline is exactly the "
             f"unmodified branch: one prefill pass with the output head on every prompt token, FlashAttention at 25 "
             f"percent utilization, and straight lines between decode samples. Three are ours: a local layer holds "
             f"exactly w tokens, the window includes the query token, and we model time and memory, not quality. On "
             f"the right is every published or measured number we compared with, as model over reference. Memory "
             f"matches the handout, the Gemma 3 report and Mistral 7B. Decode is mostly within ten percent, against "
             f"vLLM on an A100 and against our own RTX 3070. Prefill attention is the outlier: RAPID-LLM's kernel is "
             f"about three times slower than measured FlashMask kernels, for dense too. With the utilization fitted, "
             f"the prefill gain at the required point is {fitted8.ratio:.2f} instead of {stock8.ratio:.2f}. So the "
             f"prefill number depends on that one assumption; decode and memory do not.")

    # ------------------------------------------------------------------ 7 results: required evaluation
    s = new("Required evaluation: faster, and only the window fits at batch 16", "Results")
    text(s, LEFT, 1.16, SPAN, 0.3, "Gemma 3 4B on one A100 80 GB  ·  batch 16  ·  prompt 8,192  ·  "
                                   "output 128  ·  dense = the same model with every layer global", size=12.5,
         color=GRAY)
    figure(s, "fig_required.png", LEFT, 1.48, SPAN, 3.1,
           "Four bar charts of dense against sliding window: time per output token 18.2 and 11.6 ms, prefill 5.81 "
           "and 4.58 s, peak memory 88.2 and 75.6 GiB against the 80 GiB card, largest batch 14 and 17.")
    line(s, LEFT, 4.66, RIGHT, 4.66, color=RULE, width=0.75)
    text(s, LEFT, 4.72, 7.9, 0.3, [("Why: attention is the only part that changes", {"bold": True, "color": NAVY})],
         size=14.5)
    figure(s, "fig_breakdown.png", LEFT, 5.02, 6.35, 1.8,
           "Stacked bars: a dense decode step is 10.1 ms of attention and 8.1 ms of everything else; with the window "
           "3.6 and 8.1. Dense prefill is 1.95 s of attention and 3.86 s of everything else; with the window 0.72 "
           "and 3.86.", align="l")
    c14 = {row.variant: row for row in d["common"][d["common"].output == 128].itertuples()}
    bullets(s, 7.0, 4.78, RIGHT - 7.0, 2.05, [
        [(f"Attention is {dec['dense']['attention'] / dec['dense']['total']:.0%} of a dense decode step and "
          f"{pre['dense']['attention'] / pre['dense']['total']:.0%} of dense prefill; the window removes about two "
          f"thirds of it.", {})],
        [("Output 256: ", {"bold": True}),
         (f"{dense256['tpot_ms']:.2f} → {swa256['tpot_ms']:.2f} ms per token; prefill and peak are set by the "
          f"prompt.", {})],
        [("Batch 14, where both fit: ", {"bold": True}),
         (f"{c14['dense'].tpot_ms:.2f} → {c14['swa'].tpot_ms:.2f} ms, "
          f"{c14['dense'].prefill_s:.2f} → {c14['swa'].prefill_s:.2f} s.", {})],
    ], size=13, space=5)
    notes(s, f"The required point: batch 16, prompt 8,192, output 128. Time per output token goes from "
             f"{dense['tpot_ms']:.1f} to {swa['tpot_ms']:.1f} milliseconds, 0.64 of dense. Prefill from "
             f"{dense['prefill_s']:.2f} to {swa['prefill_s']:.2f} seconds, 0.79. Peak memory from "
             f"{dense['peak_gib']:.1f} to {swa['peak_gib']:.1f} GiB: dense is over the 80 GiB card, so at batch 16 "
             f"only the window fits. The largest batch is {dense['max_batch']} against {swa['max_batch']}. Output 256 "
             f"gives the same picture. Why these ratios: attention is a bit more than half of a dense decode step and "
             f"a third of dense prefill. The window removes about two thirds of the attention; the rest, mostly "
             f"reading the weights once per step, is the floor. The surprise is the batch: the KV cache is four times "
             f"smaller, and yet only three more sequences fit. That is the next slide.")

    # ------------------------------------------------------------------ 8 results: what limits the batch
    s = new("Ablation: prefill buffers, not the KV cache, limit the batch", "Results")
    figure(s, "fig_memory.png", LEFT, 1.16, 7.45, 4.55,
           "Stacked bars of peak memory at batch 16 under four ways of running prefill, with the largest batch of "
           "each: 14 and 17, 51 and 117, 65 and 232, 67 and 267 for dense and window.", align="l")
    figure(s, "fig_batch.png", 8.05, 1.16, RIGHT - 8.05, 4.55,
           "Decode throughput against batch size. Dense approaches a ceiling of 1,721 tokens per second and stops "
           "at batch 65 with 1,393; the window approaches 5,874 and reaches 4,481 at batch 232.", align="r")
    cards = [
        ("As RAPID-LLM runs prefill",
         f"Logits for all 16 × 8,192 prompt tokens take 64 GiB: {int(lim8['dense'].max_batch_stock)} → "
         f"{int(lim8['swa'].max_batch_stock)}. This is the required evaluation."),
        ("Two switches remove the buffers",
         f"Last-token logits, then chunks of 1,024: {int(lim8['dense'].max_batch_chunk)} → "
         f"{int(lim8['swa'].max_batch_chunk)}, for {chunk_cost('swa', 1024):+.1%} prefill time."),
        ("More batch stops paying",
         f"Dense is at {lim8['dense'].tokens_per_s_chunk / lim8['dense'].ceiling_tokens_per_s:.0%} of its ceiling at "
         f"batch {int(lim8['dense'].max_batch_chunk)}. At batch {int(lim8['swa'].max_batch_chunk)} a step takes "
         f"{lim8['swa'].tpot_ms_at_chunk_limit:.0f} ms: the price is latency."),
    ]
    cw = (SPAN - 2 * 0.18) / 3
    for index, (title, body) in enumerate(cards):
        card(s, LEFT + index * (cw + 0.18), 5.8, cw, 1.0, title, body, fill=PALEST_BLUE, size=12, title_size=13,
             pad=0.11)
    notes(s, f"Why only 14 to 17. The left figure is peak memory at batch 16 under four ways of running prefill. In "
             f"RAPID-LLM's prefill the output head runs on every prompt token: 64 GiB of logits. That buffer sets the "
             f"peak for both, so the four-times-smaller cache barely shows. Two switches, off by default, remove the "
             f"buffers one at a time. Logits for the last token only: {int(lim8['dense'].max_batch_last)} against "
             f"{int(lim8['swa'].max_batch_last)}. Then prefill in chunks of 1,024, so only one chunk of activations "
             f"is alive: {int(lim8['dense'].max_batch_chunk)} against {int(lim8['swa'].max_batch_chunk)}, close to "
             f"the decode-phase bound, for {chunk_cost('swa', 1024):.1%} more prefill time. On the right, what the "
             f"batch buys. A decode step is a fixed part, mostly reading the weights, plus a KV read per sequence, so "
             f"throughput has a ceiling. Dense is at four fifths of its ceiling at batch "
             f"{int(lim8['dense'].max_batch_chunk)}: more batch has stopped paying. The window reaches "
             f"{lim8['swa'].tokens_per_s_chunk:,.0f} tokens per second at batch {int(lim8['swa'].max_batch_chunk)}, "
             f"{lim8['swa'].tokens_per_s_chunk / lim8['dense'].tokens_per_s_chunk:.1f} times dense. The price is "
             f"latency: {lim8['swa'].tpot_ms_at_chunk_limit:.0f} milliseconds per step and "
             f"{lim8['swa'].prefill_s_at_chunk_limit:.0f} seconds to prefill that batch.")

    # ------------------------------------------------------------------ 9 results: sweeps
    s = new("Sweeps: the gain starts at w, and the global layers set the floor", "Results")
    half = (SPAN - 0.25) / 2
    figure(s, "fig_prompt.png", LEFT, 1.18, half, 4.55,
           "Sliding window over dense against prompt length from 256 to 128K: KV cache falls to 0.15, prefill time "
           "to 0.26, time per token to 0.58 at batch 1 and to 0.64 at batch 16 and 8K.")
    figure(s, "fig_window.png", LEFT + half + 0.25, 1.18, half, 4.55,
           "Time per output token against window size from 128 to 8,192 for local to global patterns 1:1, 2:1, 5:1, "
           "11:1 and all local, between the dense line at 18.2 ms and the floor at 8.1 ms.")
    win = d["window"]
    w51 = {int(row.window_size): row for row in win[win.pattern == "5:1"].itertuples()}
    at1024 = {row.pattern: row for row in win[win.window_size == 1024].itertuples()}
    d128, s128 = limits[("dense", 131072)], limits[("swa", 131072)]

    def ratio(table_, prompt, key):
        return getattr(table_[("swa", prompt)], key) / getattr(table_[("dense", prompt)], key)

    card(s, LEFT, 5.8, half, 1.0, "Prompt length", [[
        (f"Nothing changes up to w. Prefill gains most because attention grows with S²: "
         f"{ratio(p1, 8192, 'prefill_s'):.2f}× at 8K, {ratio(p1, 131072, 'prefill_s'):.2f}× at 128K. "
         f"Sequences that fit at 128K: {int(d128.max_batch_chunk)} → {int(s128.max_batch_chunk)}.", {})]],
         fill=PALEST_BLUE, size=12, title_size=13, pad=0.11)
    card(s, LEFT + half + 0.25, 5.8, half, 1.0, "Window size and pattern", [[
        (f"From w = 1,024 to 128 the step only moves {w51[1024].tpot_ms:.1f} → {w51[128].tpot_ms:.1f} ms. The "
         f"pattern matters more: {at1024['1:1'].tpot_ms:.1f} (1:1), {at1024['5:1'].tpot_ms:.1f} (5:1), "
         f"{at1024['all local'].tpot_ms:.1f} ms (all local).", {})]],
         fill=PALEST_BLUE, size=12, title_size=13, pad=0.11)
    notes(s, f"Two sweeps around the required point. Left: sliding window over dense against the prompt length, at "
             f"batch 1. Below the window size nothing changes, because every layer already sees the whole context. "
             f"Past it, the KV cache falls fastest, down to 0.15 at 128K. Prefill follows, 0.79 at 8K and 0.26 at "
             f"128K, because attention grows with the square of the prompt. Time per token at batch 1 moves least, "
             f"since one sequence's step is mostly the weight read; at batch 16 the KV read dominates sooner, which "
             f"is the dashed line. Right: window size and layer pattern at the required point. Shrinking the window "
             f"from 1,024 to 128 only moves the step from {w51[1024].tpot_ms:.1f} to {w51[128].tpot_ms:.1f} "
             f"milliseconds, because the five global layers still read the whole context and the weights are read "
             f"every step: that is the floor at 8.1. The pattern matters more than the window. At a window equal to "
             f"the prompt every curve meets the dense line, which is the handout's sanity check.")

    # ------------------------------------------------------------------ 10 results: comparisons and take-aways
    s = new("Faster memory narrows the gain; MSA cuts reads, not memory", "Results")
    text(s, LEFT, 1.2, half, 0.3, [("Hardware: one A100 resource changed at a time", {"bold": True, "color": NAVY})],
         size=14.5)
    text(s, LEFT + half + 0.25, 1.2, half, 0.3, [("MiniMax Sparse Attention at a prompt of 128K, batch 1",
                                                  {"bold": True, "color": NAVY})], size=14.5)
    figure(s, "fig_design.png", LEFT, 1.52, half, 3.5,
           "Left: time per token of the window over dense rises from 0.57 at half the A100's memory bandwidth to "
           "0.82 at four times; the H100 is at 0.70. Right: largest batch in the decode phase against memory size, "
           "61 against 15 at 24 GB and 267 against 67 at 80 GB.")
    figure(s, "fig_msa.png", LEFT + half + 0.25, 1.52, half, 3.5,
           "Bars for dense, sliding window, MSA on every layer and window plus MSA: time per token 17.7, 10.3, 9.9, "
           "9.2 ms; prefill 34.5, 8.8, 8.7, 5.0 s; KV cache plus index 17.0, 2.6, 18.1, 2.8 GiB; largest batch 4, "
           "27, 4, 26.")
    dz = d["design"]
    m24 = pick(dz, hardware="a100_mem24GB", variant="swa")
    base_d = pick(dz, hardware="A100 80GB", variant="dense")
    text(s, LEFT, 5.02, half, 0.5,
         f"Compute rate, 0.5× to 4×: the decode step does not move. With the window a 24 GB card holds "
         f"{int(m24.max_batch_decode)} sequences, about what dense holds on 80 GB ({int(base_d.max_batch_decode)}).",
         size=11.5, color=GRAY)
    text(s, LEFT + half + 0.25, 5.02, half, 0.5,
         "MSA reads 16 blocks of 128 tokens per query, picked with a small index, and keeps the whole KV cache. "
         "On the window model's 5 global layers the two add up.", size=11.5, color=GRAY)
    box(s, LEFT, 5.62, SPAN, 1.16, fill=NAVY, shape="round", radius=0.09)
    takeaways = [
        ("Cost follows min(context, w)",
         f"{swa['tpot_ms'] / dense['tpot_ms']:.2f}× time per token and 4× less KV cache at the required point."),
        ("Prefill buffers hide the gain",
         f"Largest batch {int(lim8['dense'].max_batch_stock)} → {int(lim8['swa'].max_batch_stock)} as shipped, "
         f"{int(lim8['dense'].max_batch_chunk)} → {int(lim8['swa'].max_batch_chunk)} once they are removed."),
        ("It pays on long prompts",
         "Less with faster memory; the global layers set the floor."),
    ]
    tw = SPAN / 3
    for index, (head, body) in enumerate(takeaways):
        x = LEFT + index * tw
        badge(s, x + 0.38, 6.2, str(index + 1), fill=GOLD, color=NAVY, diameter=0.38, size=14)
        text(s, x + 0.68, 5.68, tw - 0.82, 1.04, [
            {"runs": [(head, {"bold": True, "color": WHITE})], "space": 2},
            {"runs": [(body, {"color": PALE_BLUE})]},
        ], size=13, anchor="m")
        if index:
            line(s, x, 5.82, x, 6.58, color=DARK_BLUE, width=1.0)
    hw = d["hardware"]
    h16 = {(row.hardware, row.variant): row for row in hw[hw.batch == 16].itertuples()}
    ms = d["msa"]
    long_ctx = {row.variant: row for row in ms[ms.prompt == 131072].itertuples()}
    notes(s, f"Two comparisons. Hardware first: the course A100 file with one line changed at a time. Decode is "
             f"bound by memory bandwidth, so faster memory makes the read that the window removes cheaper: the ratio "
             f"goes from 0.64 on the A100 to 0.82 at four times the bandwidth, and the course H100 sits at "
             f"{h16[('H100 SXM5 80GB', 'swa')].tpot_ms / h16[('H100 SXM5 80GB', 'dense')].tpot_ms:.2f}. Compute rate "
             f"does not move the decode step. Capacity is where the window pays: a 24 GB card holds "
             f"{int(m24.max_batch_decode)} sequences, about what dense holds on 80. Then MiniMax Sparse Attention, "
             f"at 128K. MSA is as fast as the window, {long_ctx['msa'].tpot_ms:.1f} against "
             f"{long_ctx['swa'].tpot_ms:.1f} milliseconds, but it keeps the whole cache and adds an index, so its "
             f"largest batch stays at dense's. Put MSA on the window model's five global layers and the two add up: "
             f"{long_ctx['swa+msa'].tpot_ms:.1f} milliseconds. Three take-aways: cost follows min of context and w; "
             f"the memory gain is hidden by prefill buffers until they are removed; and the feature pays on long "
             f"prompts, less with faster memory, down to the floor the global layers set.")

    # ------------------------------------------------------------------ Q&A
    s = closing_slide(prs, "Q&A")
    tiles = [
        ("Time per output token", f"{swa['tpot_ms'] / dense['tpot_ms']:.2f}×",
         f"{dense['tpot_ms']:.1f} → {swa['tpot_ms']:.1f} ms"),
        ("Prefill time", f"{swa['prefill_s'] / dense['prefill_s']:.2f}×",
         f"{dense['prefill_s']:.2f} → {swa['prefill_s']:.2f} s"),
        ("KV cache", f"{kv_dense / kv_swa:.0f}× less", f"{kv_dense:.1f} → {kv_swa:.1f} GiB"),
        ("Largest batch", f"{dense['max_batch']} → {swa['max_batch']}",
         f"{int(lim8['dense'].max_batch_chunk)} → {int(lim8['swa'].max_batch_chunk)} without prefill buffers"),
    ]
    tile_w, tile_gap = 2.85, 0.22
    x0 = (WIDTH - 4 * tile_w - 3 * tile_gap) / 2
    for index, (label, big, small) in enumerate(tiles):
        stat(s, x0 + index * (tile_w + tile_gap), 2.85, tile_w, 1.45, big, small, label, size=30)
    text(s, 1.0, 4.42, WIDTH - 2.0, 0.3, "Gemma 3 4B on one A100 80 GB, batch 16, prompt 8,192: sliding window "
                                        "against dense", size=12.5, color=MUTED, align="c")
    text(s, 1.0, 5.05, WIDTH - 2.0, 0.9, [
        {"runs": [("Code: our fork of gkarfakis19/Rapid-LLM, branch course", {})], "align": "c", "space": 4},
        {"runs": [("Everything on these slides:  ", {}), ("python reproduce.py", {"font": MONO, "bold": True})],
         "align": "c"},
    ], size=16, color=GRAY)
    text(s, 1.0, 6.2, WIDTH - 2.0, 0.4, "Chenxing Wang  ·  Yuyao Li  ·  ECE 201C Project 2", size=15,
         color=MUTED, align="c")
    notes(s, "Questions. Backup slides follow: the full table of published numbers, the check on our own GPU, the "
             "chunk-size study, the handout sweep, the H100, bigger models, the file-by-file change list and the "
             "references.")

    # ================================================================== backup slides
    if number[0] != CONTENT_SLIDES:
        raise ValueError(f"the talk has {number[0]} content slides, not {CONTENT_SLIDES}")
    number[0] = 0

    def backup(title):
        number[0] += 1
        return content_slide(prs, title, section="Backup", number=f"B{number[0]}")

    # A1 published numbers ------------------------------------------------------------------------
    s = backup("Backup: every published number the model was checked against")

    def kernel(tokens, label, kind):
        return pub[f"Attention kernel, {tokens}K tokens, {label}, {kind}"]

    lengths = ((8, 512), (32, 2048), (128, 8192))
    causal = [kernel(t, "causal", "25% utilization") for t, _ in lengths]
    banded = [kernel(t, f"sliding window (w = {w})", "25% utilization") for t, w in lengths]
    unseen = [kernel(t, label, "fitted utilization") for t in (8, 128)
              for label in ("causal", f"sliding window (w = {dict(lengths)[t]})")]
    vicuna = [pub[f"Vicuna-7B dense decode throughput, {c}K context, batch {b}"] for c, b in ((4, 30), (8, 15), (16, 8))]
    kv_d = pub["KV cache per request at 128K, dense"]
    kv_s = pub["KV cache per request at 128K, sliding window 5:1, w = 1024"]
    fit_d = pub["Batch that fits in 65 GiB of KV at 128K, dense"]
    fit_s = pub["Batch that fits in 65 GiB of KV at 128K, sliding window 5:1, w = 1024"]
    table3 = pub["KV cache at 32K, Gemma 3 4B, every layer full length"]
    table3_window = pub["KV cache at 32K, Gemma 3 4B, sliding window 5:1, w = 1024"]
    fig5 = pub["KV cache of 1 global in 4 layers, w = 1024, over global only at 32K (26 layers)"]
    rolling = pub["Rolling buffer cache at 32K tokens, W = 4096: cache reduction"]
    speed_stock = pub["Attention speedup of the window at 16K tokens, W = 4096, 25% utilization"]
    speed_fitted = pub["Attention speedup of the window at 16K tokens, W = 4096, fitted utilization"]
    msa_decode = pub["MSA decode attention speedup at 1M tokens"]
    msa_prefill = pub["MSA prefill attention speedup at 1M tokens (paper: measured time)"]
    rows = [
        ["Source", "Quantity", "Published", "RAPID-LLM", "Difference"],
        ["Class handout", "KV per request at 128K, dense / window; batch in 65 GiB",
         f"{kv_d.reference:.1f} / {kv_s.reference:.2f} GiB; {fit_d.reference:.0f} / {fit_s.reference:.0f}",
         f"{kv_d.model:.1f} / {kv_s.model:.2f} GiB; {fit_d.model:.0f} / {fit_s.model:.0f}", "same"],
        ["Gemma 3 report, Table 3", "KV cache at 32K, 4B model, every layer at full length",
         f"{table3.reference:.1f} GB", f"{table3.model:.2f} GB", f"{table3.error_pct:+.0f}%"],
        ["Gemma 3 report, Fig. 5", "KV at 32K: 1 global layer in 4 (w = 1024) over global only",
         f"below {fig5.reference:.2f}", f"{fig5.model:.3f}", "at the bound"],
        ["Mistral 7B", "Rolling buffer cache at 32K, W = 4096: how much less cache",
         f"{rolling.reference:.0f}×", f"{rolling.model:.1f}×", "same"],
        ["Mistral 7B", "Attention speedup of the window at 16K, W = 4096",
         f"{speed_stock.reference:.0f}×", f"{speed_stock.model:.1f}× at 25%, {speed_fitted.model:.1f}× fitted",
         "brackets it"],
        ["MoA paper (vLLM, A100)", "Vicuna-7B dense decode tokens/s at 4K / 8K / 16K",
         " / ".join(f"{v.reference:.0f}" for v in vicuna), " / ".join(f"{v.model:.0f}" for v in vicuna),
         " / ".join(f"{v.error_pct:+.0f}%" for v in vicuna)],
        ["FlashMask (A100)", "Causal attention kernel at 8K / 32K / 128K tokens",
         " / ".join(f"{v.reference:.0f}" for v in causal) + " ms", " / ".join(f"{v.model:.0f}" for v in causal) + " ms",
         f"{sum(v.model / v.reference for v in causal) / 3:.1f}× slower"],
        ["FlashMask (A100)", "Sliding-window kernel, same lengths",
         " / ".join(f"{v.reference:.1f}" for v in banded) + " ms", " / ".join(f"{v.model:.0f}" for v in banded) + " ms",
         f"{sum(v.model / v.reference for v in banded) / 3:.1f}× slower"],
        ["FlashMask (A100)", "Same kernels, utilization fitted on the 32K pair only", "8K and 128K pairs",
         "not used in the fit", "within " + f"{max(abs(v.error_pct) for v in unseen):.0f}%"],
        ["MSA paper", "Decode attention speedup at 1M tokens", f"{msa_decode.reference:.1f}×",
         f"{msa_decode.model:.1f}×", f"{msa_decode.error_pct:+.0f}%"],
    ]
    table(s, LEFT, 1.22, [2.2, 4.63, 2.0, 2.05, 1.55], rows, row_height=0.4, size=11.5,
          aligns=["l", "l", "c", "c", "c"], name="Published numbers")
    stock128, fitted128 = pf[(131072, "25% utilization")], pf[(131072, "fitted utilization")]
    bullets(s, LEFT, 5.72, SPAN, 1.1, [
        f"With the fitted utilization prefill at the required point is {fitted8.ratio:.2f}× of dense instead of "
        f"{stock8.ratio:.2f}× (128K: {fitted128.ratio:.2f}× instead of {stock128.ratio:.2f}×). Decode "
        f"and memory do not use FlashAttention. MSA prefill: {msa_prefill.model:.0f}× modeled matches the paper's "
        f"FLOP count (28.4×); its measured time gains {msa_prefill.reference:.1f}×.",
        f"Gemma 3's Table 3 counts a full-length cache on every layer: with the window the 4B model would hold "
        f"{table3_window.model:.2f} GB at 32K, not {table3.reference:.1f}. Whether the saving is real depends on the "
        f"inference engine.",
    ], size=12, space=4)
    notes(s, "Sources: the class handout's own slide, the two suggested readings (Gemma 3 technical report, Mistral "
             "7B), the MoA paper's vLLM measurements, the FlashMask kernel benchmark and the MSA paper. The window "
             "sizes of the FlashMask sliding-window runs are inferred from the reported sparsity. The Gemma 3 Fig. 5 "
             "ablation uses a 2B model whose depth the report does not give; 26 layers are assumed and only the ratio "
             "of the two caches is compared.")

    # A2 our own GPU ------------------------------------------------------------------------------
    s = backup("Backup: decode steps measured on our RTX 3070 Laptop GPU")
    val = d["validation"]
    err = {mode: val[val["mode"] == mode].error_pct.abs().mean() for mode in ("dense", "swa")}
    worst = val.loc[val.error_pct.abs().idxmax()]
    both = val.pivot_table(index=["batch", "context"], columns="mode", values=["measured_ms", "model_ms"]).dropna()
    saved_measured = both[("measured_ms", "dense")] - both[("measured_ms", "swa")]
    saved_model = both[("model_ms", "dense")] - both[("model_ms", "swa")]
    b1 = [(context, saved_measured[(1, context)], saved_model[(1, context)]) for context in (8192, 16384, 32768)]
    figure(s, "fig_validation.png", LEFT, 1.2, SPAN, 4.2,
           "Measured and modeled decode step time on an RTX 3070 Laptop GPU against context length at batch 1 and "
           "against batch size at a context of 8,192, dense and sliding window.")
    bullets(s, LEFT, 5.5, SPAN, 1.3, [
        f"Gemma-3-1B-shaped decoder (26 layers, w = 512, 5 : 1), random bf16 weights, one step in a CUDA graph. "
        f"{len(val)} points: mean error {err['dense']:.0f}% dense and {err['swa']:.0f}% with the window; the model is "
        f"low by a roughly constant amount. Worst point {worst.error_pct:+.0f}% at batch {int(worst.batch)}.",
        "Time the window saves at batch 1, measured against modeled: "
        + "; ".join(f"{m:.2f} vs {p:.2f} ms at {c // 1024}K" for c, m, p in b1) + ".",
        "The hardware file was fitted to three micro-benchmarks only; no decode measurement enters the model.",
    ], size=12.5, space=4)
    notes(s, "Our own hardware file, used for this check only. Decode is what the window changes most and the part "
             "we could measure cleanly. Prefill is not validated here.")

    # A3 chunk size -------------------------------------------------------------------------------
    s = backup("Backup: what the prefill chunk size costs and buys")
    pre_rows = ck[ck.what == "prefill"]
    long_one = {row.variant: row for row in pre_rows[(pre_rows.prompt == 131072) & (pre_rows.passes == "one")].itertuples()}
    long_chunks = {row.variant: row for row in pre_rows[(pre_rows.prompt == 131072)
                                                         & (pre_rows.passes == "chunks")].itertuples()}
    figure(s, "fig_chunk.png", LEFT, 1.2, SPAN, 4.2,
           "Prefill time and largest batch against the prefill chunk size from 128 tokens to one pass, dense and "
           "sliding window.")
    bullets(s, LEFT, 5.5, SPAN, 1.3, [
        f"Batch 16, prompt 8,192, last-token logits. Every pass pays the kernel launches and the weight read again "
        f"and re-reads the cached K and V: {chunk_cost('swa', 1024):+.1%} prefill time at 1,024 tokens per pass, "
        f"{chunk_cost('swa', 128):+.0%} at 128.",
        f"At batch 1 and a prompt of 128K, chunks of 1,024 cost "
        f"{long_chunks['swa'].prefill_s / long_one['swa'].prefill_s - 1:+.0%} with the window and "
        f"{long_chunks['dense'].prefill_s / long_one['dense'].prefill_s - 1:+.0%} dense.",
        f"Dense gains little ({int(by_chunk[('dense', 8192)].max_batch)} → "
        f"{int(by_chunk[('dense', 1024)].max_batch)}) because its cache is the bill either way. A local layer is "
        f"assumed to hold exactly w tokens once a pass is done.",
    ], size=12.5, space=4)
    notes(s, "project_param.prefill_chunk, off by default. Chunks that are whole tiles compute exactly the tiles of "
             "the single pass; the tests check this against a brute-force count.")

    # A4 handout sweep ----------------------------------------------------------------------------
    s = backup("Backup: the class-slide sweep, prompt × window × pattern")
    grid = d["grid"]

    def grid_row(prompt, pattern, window_size):
        return pick(grid, prompt=prompt, pattern=pattern, window_size=window_size)

    figure(s, "fig_grid.png", LEFT, 1.12, 7.3, 2.75,
           "Decode throughput at the largest batch of the decode phase against window size for prompts of 8K, 32K "
           "and 128K and patterns 1:1, 5:1 and all local.", align="l")
    local512, one4096 = grid_row(8192, "all local", 512), grid_row(8192, "1:1", 4096)
    bullets(s, 7.95, 1.25, RIGHT - 7.95, 2.5, [
        "Each column of the table holds one transient less than the one before it.",
        f"The class slide expects 3 → 24 sequences at 128K with 65 GiB for KV; our KV sizes give exactly that.",
        f"At 8K in the decode phase: 1:1 with w = 4,096 holds {int(one4096.max_batch_decode)}; all layers local with "
        f"w = 512 holds {int(local512.max_batch_decode):,} at any prompt length.",
    ], size=12.5, space=5)
    rows = [["Prompt", "Attention", "KV per sequence", "RAPID-LLM's prefill", "Last-token logits", "+ chunks of 1,024",
             "Decode phase", "Tokens/s"]]
    for prompt in (8192, 32768, 131072):
        for label, variant, pattern, window_size in (("Dense", "dense", "dense", 0),
                                                     ("5:1, w = 1,024", "swa", "5:1", 1024)):
            g, m = grid_row(prompt, pattern, window_size), limits[(variant, prompt)]
            rows.append([f"{prompt // 1024}K", label, f"{g.kv_gib_per_sequence:.2f} GiB", f"{int(m.max_batch_stock)}",
                         f"{int(m.max_batch_last)}", f"{int(m.max_batch_chunk)}", f"{int(m.max_batch_decode)}",
                         f"{m.tokens_per_s_chunk:,.0f}"])
    table(s, LEFT, 3.95, [0.95, 1.9, 1.75, 1.85, 1.65, 1.6, 1.33, 1.4], rows, row_height=0.36, size=12,
          header_size=11, aligns=["l", "l", "c", "c", "c", "c", "c", "c"], name="Sweep")
    text(s, LEFT, 6.52, SPAN, 0.28, "Columns 4 to 7: largest batch that fits on the A100 80 GB under each way of "
                                    "running prefill. Tokens/s at the batch of column 6. Output 128.", size=11,
         color=MUTED)
    notes(s, "The preliminary class slide asked for prompts of 8K, 32K and 128K, windows of 512, 1K and 4K, patterns "
             "1:1, 5:1 and all local, and batch up to the largest that fits. The full grid is in cs_grid.csv and "
             "cs_grid_batch.csv.")

    # A5 H100 -------------------------------------------------------------------------------------
    s = backup("Backup: on the H100 the speed gain narrows, capacity does not move")
    a_d, a_s = h16[("A100 80GB", "dense")], h16[("A100 80GB", "swa")]
    h_d, h_s = h16[("H100 SXM5 80GB", "dense")], h16[("H100 SXM5 80GB", "swa")]
    figure(s, "fig_hardware.png", LEFT, 1.2, SPAN, 4.2,
           "Time per output token, prefill time and peak memory on the A100 and the H100, dense and sliding window.")
    bullets(s, LEFT, 5.5, SPAN, 1.3, [
        f"Decode: the H100 reads memory 1.7× faster, so the KV read the window removes is worth less: "
        f"{a_s.tpot_ms / a_d.tpot_ms:.2f}× of dense on the A100, {h_s.tpot_ms / h_d.tpot_ms:.2f}× on the "
        f"H100. Prefill: {a_s.prefill_s / a_d.prefill_s:.2f}× against {h_s.prefill_s / h_d.prefill_s:.2f}×.",
        f"Memory is the same 80 GiB on both, so the batch limits ({int(a_d.max_batch)} and {int(a_s.max_batch)}) do "
        f"not move. A faster card does not make dense fit.",
    ], size=12.5, space=4)
    notes(s, "The course H100 config: 989 TFLOP/s and 3,350 GB/s against the A100's 312 and 1,986.")

    # A6 models -----------------------------------------------------------------------------------
    s = backup("Backup: bigger models need the memory saving more")
    md = d["models"]
    m4 = {(row.model, row.variant): row for row in md[md.batch == 4].itertuples()}
    names = ["Gemma 3 4B", "Gemma 3 12B", "Gemma 3 27B", "Llama-3.1-8B + window"]
    figure(s, "fig_models.png", LEFT, 1.2, SPAN, 4.2,
           "Time per output token, peak memory and largest batch for Gemma 3 4B, 12B and 27B and for Llama-3.1-8B "
           "given the same window, dense and sliding window, at batch 4 and a prompt of 8,192.")
    ratios = ", ".join(
        f"{m4[(name, 'swa')].tpot_ms / m4[(name, 'dense')].tpot_ms:.2f}× "
        f"({name.replace(' + window', '').replace('Gemma 3 ', '')})" for name in names)
    g27_d, g27_s = m4[("Gemma 3 27B", "dense")], m4[("Gemma 3 27B", "swa")]
    fits = ", ".join(f"{int(m4[(name, 'dense')].max_batch)} → {int(m4[(name, 'swa')].max_batch)} "
                     f"({name.split(' ')[-1]})" for name in names[:3])
    bullets(s, LEFT, 5.5, SPAN, 1.3, [
        f"Batch 4, prompt 8,192. Time per token against dense: {ratios}.",
        f"Largest batch: {fits}. The 27B model at batch 4 needs {g27_d.peak_gib:.0f} GiB dense (over) and "
        f"{g27_s.peak_gib:.0f} GiB with the window.",
        "Llama-3.1-8B has no local layers; its group shows what Gemma's pattern would be worth there.",
    ], size=12.5, space=4)
    notes(s, "Shapes of the 12B and 27B text backbones are the text_config values of the Hugging Face gemma-3-12b-it "
             "and gemma-3-27b-it configs. Same window and pattern as the 4B model.")

    # A7 file by file -----------------------------------------------------------------------------
    s = backup("Backup: what changed in the simulator, file by file")
    per = diff["per_file"]

    def lines_of(name):
        return f"+{per[name]['added']} / −{per[name]['removed']}"

    rows = [
        ["File", "Lines", "Change"],
        ["config.py", lines_of("config.py"),
         "Layer rule (is_global_layer, local_layer_mask); the refusal now applies only to training, MLA and "
         "non-analytical backends"],
        ["inference_timing.py", lines_of("inference_timing.py"),
         "Local block for decode and for prefill (helper H4), tokens of KV per layer; case studies: prefill in "
         "chunks, last-token logits, MSA"],
        ["train_timing.py", lines_of("train_timing.py"),
         "flash_attention_kernel_forward counts the tiles of the band; an offset for a pass behind cached tokens"],
        ["memory_estimation.py", lines_of("memory_estimation.py"),
         "kv_cache_bytes_by_layer (helper H3): min(context, w) tokens for a local layer"],
        ["simulate_inference_graph.py", lines_of("simulate_inference_graph.py"),
         "The decode step where the context reaches w is sampled"],
        ["llm_util.py", lines_of("llm_util.py"),
         "Without FlashAttention a local layer's GEMMs cover prompt × w keys; memory-only path for chunks"],
        ["extended_timing.py, base_timing.py",
         f"+{per['extended_timing.py']['added'] + per['base_timing.py']['added']} / "
         f"−{per['extended_timing.py']['removed'] + per['base_timing.py']['removed']}",
         "Kernel choice memoised (no number changes); optional utilization for FlashAttention tiles"],
    ]
    table(s, LEFT, 1.22, [3.05, 1.15, 8.23], rows, row_height=0.5, size=12, aligns=["l", "c", "l"],
          bold_first_column=True, name="Files")
    bullets(s, LEFT, 5.4, SPAN, 1.4, [
        f"{diff['files']} files, +{diff['added']} / −{diff['removed']} lines against commit {diff.get('base', 'ce9bfe7')} "
        f"of the course branch; about 350 of them are the sliding window itself, the rest the four switches.",
        f"Added beside the simulator: tests/test_sliding_window.py ({NEW_TESTS} tests), project2/ (runner, required "
        f"evaluation, case studies, checks, figures, slides), reproduce.py, and configs under configs/*/project2/.",
        "The shared hardware configs are not edited; our hardware variants are separate files.",
    ], size=12.5, space=4)
    notes(s, "python project2/diff_stat.py recomputes these counts with git against the course commit.")

    # A8 reproduce and references -----------------------------------------------------------------
    s = backup("Backup: how to reproduce, and references")
    card(s, LEFT, 1.25, 5.9, 2.62, "One command", [
        {"runs": [("pip install -r requirements.txt \\", {"font": MONO, "size": 11})], "space": 0},
        {"runs": [("    -r project2/requirements.txt pytest", {"font": MONO, "size": 11})], "space": 3},
        {"runs": [("python reproduce.py", {"font": MONO, "bold": True, "size": 13.5})], "space": 8},
        {"runs": f"Runs the tests, the required evaluation, every case study, the checks, the figures and this deck: "
                 f"about {RUN_MINUTES} minutes on 8 processes.", "space": 5},
        {"runs": "Numbers in project2/results/, figures in project2/results/figures/.", "color": GRAY, "size": 12.5},
    ], fill=PALEST_BLUE, size=14)
    card(s, LEFT, 4.02, 5.9, 2.73, "Which result file is on which slide", [
        {"runs": [("6", {"bold": True}), ("   validation_published.csv, validation_3070.csv", {})], "space": 3},
        {"runs": [("7", {"bold": True}), ("   required_eval.json, breakdown.json, cs_common.csv", {})], "space": 3},
        {"runs": [("8", {"bold": True}), ("   cs_memory.csv, cs_chunk.csv, cs_chunk_size.csv, cs_batch.csv", {})],
         "space": 3},
        {"runs": [("9", {"bold": True}), ("   cs_prompt.csv, cs_window.csv", {})], "space": 3},
        {"runs": [("10", {"bold": True}), ("  cs_design.csv, cs_hardware.csv, cs_msa.csv", {})], "space": 5},
        {"runs": "README.md maps every slide, the backup ones too.", "color": GRAY},
    ], fill=PANEL, size=13.5)
    text(s, 6.65, 1.25, RIGHT - 6.65, 0.34, [("References", {"bold": True, "color": NAVY})], size=16)
    references = [
        "Gemma Team. Gemma 3 Technical Report. arXiv:2503.19786, 2025.",
        "A. Jiang et al. Mistral 7B. arXiv:2310.06825, 2023.",
        "I. Beltagy, M. Peters, A. Cohan. Longformer: The Long-Document Transformer. arXiv:2004.05150, 2020.",
        "T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. "
        "arXiv:2307.08691, 2023.",
        "G. Wang et al. FlashMask: Efficient and Rich Mask Extension of FlashAttention. ICLR 2025.",
        "RAPID-LLM: github.com/gkarfakis19/Rapid-LLM, branch course (COURSE_README.md, PROJECTS.md).",
        "T. Fu et al. MoA: Mixture of Sparse Attention for Automatic Large Language Model Compression. "
        "arXiv:2406.14909, 2024 (vLLM decode measurements of Vicuna-7B on an A100).",
        "MiniMax Sparse Attention. arXiv:2606.13392, 2026.",
        "W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.",
        "Every published number and its source: project2/measurements/published_points.csv.",
    ]
    bullets(s, 6.65, 1.7, RIGHT - 6.65, 5.0, references, size=12, space=6)
    notes(s, "The fork's README has the setup, the exact commands, the expected run time and the map from every "
             "slide to its output files.")

    prs.save(OUT)
    return OUT


def export_pdf(deck: Path) -> Path | None:
    """PDF next to the deck: PowerPoint on Windows, LibreOffice elsewhere. None if neither is there."""
    target = deck.with_suffix(".pdf")
    if sys.platform == "win32":
        script = ("$app = New-Object -ComObject PowerPoint.Application; "
                  f"$deck = $app.Presentations.Open('{deck}', $true, $false, $false); "
                  f"$deck.SaveAs('{target}', 32); $deck.Close(); $app.Quit()")
        done = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True)
        if done.returncode == 0 and target.exists():
            return target
    office = shutil.which("soffice") or shutil.which("libreoffice")
    if office:
        subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(deck.parent), str(deck)],
                       check=False, capture_output=True)
        if target.exists():
            return target
    return None


def main() -> None:
    deck = build()
    print("wrote", deck.relative_to(HERE.parents[1]).as_posix())
    if "--pdf" in sys.argv[1:]:
        pdf = export_pdf(deck)
        print("wrote " + pdf.relative_to(HERE.parents[1]).as_posix() if pdf
              else "no PDF: neither PowerPoint nor LibreOffice was found")


if __name__ == "__main__":
    main()
