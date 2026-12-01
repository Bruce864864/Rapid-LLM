"""Figures of the Project 2 slides, drawn from project2/results/*.csv|json.

    python project2/plots.py            # writes project2/results/figures/*.png
    python project2/plots.py batch msa  # only the named ones

Every figure is drawn at the size it has on its slide (project2/slides/build_deck.py), so a
point of text here is a point of text there.

Colour is fixed by what it stands for, in every figure and every diagram of the deck:
blue = sliding window / local layers, gold = dense / global layers, grey = work the window
does not touch. Shades of blue order the local:global patterns from few local layers
(light) to all local (dark). Teal and purple appear only in the MSA comparison. The pairs
were checked for colour-vision deficiency; the gold is light against white, so every gold
mark carries its value as a label.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
FIGURES = RESULTS / "figures"

SURFACE = "#ffffff"
INK = "#2b2c2e"
INK_2 = "#58595b"
MUTED = "#898989"
GRID = "#e6e8ec"
AXIS = "#b9bdc3"
SWA = "#2774ae"  # UCLA blue: sliding window, local layers
DENSE = "#eba900"  # UCLA gold, one step darker so that it holds on white: dense, global layers
REST = "#c5cad3"  # work the window does not touch
WEIGHTS = "#7b8089"
BAND = "#dae6f4"
PATTERN_RAMP = ["#a9cbee", "#6ea6dc", "#2774ae", "#005587", "#003b5c"]  # one hue, light -> dark
MSA_ONLY, SWA_MSA = "#00a39a", "#8237ff"
SERIES = {"dense": DENSE, "swa": SWA, "msa": MSA_ONLY, "swa+msa": SWA_MSA}
NAMES = {"dense": "Dense (every layer global)", "swa": "Sliding window (5 local : 1 global, w = 1024)"}

_available = {font.name for font in font_manager.fontManager.ttflist}
FONT = next((name for name in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if name in _available),
            "DejaVu Sans")

plt.rcParams.update({
    "font.family": [FONT],
    "font.size": 12,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK_2,
    "axes.labelsize": 11.5,
    "axes.titlecolor": INK,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.minor.size": 0,
    "ytick.minor.size": 0,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "legend.frameon": False,
    "legend.fontsize": 11,
    "lines.linewidth": 2.2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "hatch.linewidth": 0.7,
})


def read_csv(name: str):
    with open(RESULTS / name, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            if value in ("", None):
                row[key] = None
                continue
            try:
                number = float(value)
            except ValueError:
                continue
            row[key] = int(number) if number.is_integer() and "." not in value else number
    return rows


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=250)
    plt.close(fig)
    print("wrote", (FIGURES / name).relative_to(RESULTS.parents[1]).as_posix())


def tokens_label(value: float, _pos=None) -> str:
    value = int(round(value))
    return f"{value // 1024}K" if value >= 1024 and value % 1024 == 0 else f"{value}"


def columns(ax, positions, heights, colors, *, width_px: float = 30.0, radius_px: float = 5.0) -> None:
    """Thin columns, square on the baseline, rounded at the data end. Call after the
    axis limits are final: the corner radius is set in pixels."""
    fig = ax.figure
    fig.canvas.draw()
    origin = ax.transData.transform((0.0, 0.0))
    unit = ax.transData.transform((1.0, 1.0)) - origin
    px_x, px_y = abs(unit[0]), abs(unit[1])
    width = width_px / px_x
    rounding = radius_px / px_x
    for x, height, color in zip(positions, heights, colors):
        if not height or height <= 0:
            continue
        bottom = -4.0 * radius_px / px_y  # the rounded lower end sits below the baseline and is clipped
        patch = FancyBboxPatch(
            (x - width / 2.0, bottom), width, height - bottom,
            boxstyle=f"round,pad=0,rounding_size={rounding}", mutation_aspect=px_x / px_y,
            facecolor=color, edgecolor="none", clip_on=True, zorder=3,
        )
        ax.add_patch(patch)


def end_dot(ax, x, y, color, size: float = 8.0) -> None:
    ax.plot([x], [y], marker="o", markersize=size, markerfacecolor=color, markeredgecolor=SURFACE,
            markeredgewidth=2.0, linestyle="none", zorder=5, clip_on=False)


def series_legend(fig, entries, *, y: float = 0.985, x: float = 0.012, fontsize: float = 11.0) -> None:
    handles = [plt.Line2D([0], [0], color=color, linewidth=6, solid_capstyle="round") for _, color in entries]
    fig.legend(handles, [label for label, _ in entries], loc="upper left", bbox_to_anchor=(x, y),
               ncol=len(entries), handlelength=1.0, columnspacing=1.8, handletextpad=0.6, labelcolor=INK_2,
               fontsize=fontsize)


# ---------------------------------------------------------------- required evaluation


def fig_required() -> None:
    """The four required metrics at batch 16, prompt 8192, output 128."""
    rows = json.loads((RESULTS / "required_eval.json").read_text(encoding="utf-8"))
    point = {row["variant"]: row for row in rows if row["output"] == 128}
    panels = [
        ("Time per output token (ms)", "tpot_ms", "{:.1f}"),
        ("Prefill time (s)", "prefill_s", "{:.2f}"),
        ("Peak memory (GiB)", "peak_gib", "{:.1f}"),
        ("Largest batch that fits", "max_batch", "{:d}"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12.43, 3.15))
    fig.subplots_adjust(left=0.03, right=0.995, top=0.74, bottom=0.11, wspace=0.16)
    for ax, (title, key, fmt) in zip(axes, panels):
        values = [point["dense"][key], point["swa"][key]]
        top = 108 if key == "peak_gib" else max(values) * 1.24
        ax.set_xlim(-0.62, 2.95)
        ax.set_ylim(0, top)
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Dense", "Window"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4, integer=(key == "max_batch")))
        columns(ax, [0, 1], values, [DENSE, SWA], width_px=58)
        inside = key == "peak_gib"  # keep the numbers clear of the capacity line
        for x, value in enumerate(values):
            ax.text(x, value - top * 0.035 if inside else value + top * 0.02, fmt.format(value), ha="center",
                    va="top" if inside else "bottom", color=("#ffffff" if x else INK) if inside else INK,
                    fontsize=13.5, fontweight="bold", zorder=6)
        if key == "peak_gib":
            ax.axhline(80, color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
            ax.text(2.93, 80 + top * 0.02, "A100: 80 GiB", ha="right", va="bottom", color=INK_2, fontsize=10.5)
            hero, sub = "fits", "dense is over"
        elif key == "max_batch":
            hero, sub = f"+{values[1] - values[0]}", "sequences"
        else:
            hero, sub = f"{values[1] / values[0]:.2f}×", "of dense"
        ax.text(2.22, top * 0.36, hero, ha="center", va="bottom", color=INK, fontsize=21, fontweight="bold")
        ax.text(2.22, top * 0.32, sub, ha="center", va="top", color=INK_2, fontsize=11)
    series_legend(fig, [(NAMES["dense"], DENSE), (NAMES["swa"], SWA)], x=0.004)
    save(fig, "fig_required.png")


def fig_breakdown() -> None:
    """Where the time goes at the required point: attention against everything else."""
    data = json.loads((RESULTS / "breakdown.json").read_text(encoding="utf-8"))
    panels = [("One decode step (ms)", "decode_step", 1e3, "{:.1f}"), ("Prefill (s)", "prefill", 1.0, "{:.2f}")]
    fig = plt.figure(figsize=(6.35, 1.8))
    for (title, phase, scale, fmt), bottom in zip(panels, (0.47, 0.02)):
        ax = fig.add_axes([0.12, bottom, 0.865, 0.27])
        total_dense = data[phase]["dense"]["total"] * scale
        ax.set_xlim(0, total_dense * 1.12)
        ax.set_ylim(0, 2.0)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(True)
        ax.text(0.0, 2.12, title, color=INK, fontsize=11.5, fontweight="bold", ha="left", va="bottom")
        for y, variant in ((1.5, "dense"), (0.5, "swa")):
            parts = data[phase][variant]
            attention = parts["attention"] * scale
            rest = (parts["other_layer_work"] + parts["head"]) * scale
            ax.add_patch(Rectangle((0, y - 0.38), attention, 0.76, facecolor=SERIES[variant], edgecolor=SURFACE,
                                   linewidth=2.0, zorder=3))
            ax.add_patch(Rectangle((attention, y - 0.38), rest, 0.76, facecolor=REST, edgecolor=SURFACE,
                                   linewidth=2.0, zorder=3))
            ax.text(attention / 2, y, fmt.format(attention), ha="center", va="center", fontsize=11,
                    fontweight="bold", color=INK if variant == "dense" else "#ffffff", zorder=4)
            ax.text(attention + rest / 2, y, fmt.format(rest), ha="center", va="center", color=INK, fontsize=11,
                    zorder=4)
            ax.text(attention + rest + total_dense * 0.012, y, fmt.format(parts["total"] * scale), ha="left",
                    va="center", color=INK, fontsize=11.5, fontweight="bold")
        ax.set_yticks([1.5, 0.5], ["Dense", "Window"])
        ax.tick_params(axis="y", labelsize=11)
    handles = [Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="none") for color in (DENSE, SWA, REST)]
    fig.legend(handles, ["Attention, dense", "Attention, window", "Everything else (weights, FFN, norms, head)"],
               loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=3, handlelength=1.0, handleheight=1.0,
               columnspacing=1.1, handletextpad=0.5, labelcolor=INK_2, fontsize=10)
    save(fig, "fig_breakdown.png")


# ---------------------------------------------------------------- memory bill and batch


def fig_memory() -> None:
    """What fills the card at batch 16, prompt 8192, under four ways of running prefill. Each
    one removes a transient of the one before; what is left at the end is weights and KV."""
    rows = [row for row in read_csv("cs_memory.csv") if row["prompt"] == 8192]
    chunk_rows = [row for row in read_csv("cs_chunk_size.csv") if row["chunk"] == 1024]
    limits = {row["variant"]: row for row in read_csv("cs_chunk.csv")
              if row["what"] == "limits" and row["prompt"] == 8192}
    batch = 16
    kv = {"dense": batch * 4096 * 34 * 8192 / 2 ** 30, "swa": batch * 4096 * (5 * 8192 + 29 * 1024) / 2 ** 30}
    groups = (
        ("all", "RAPID-LLM's prefill: one pass, logits for every prompt token"),
        ("last", "Logits for the last prompt token only"),
        ("chunk", "Last-token logits, and prefill in chunks of 1024 tokens"),
        ("decode", "Decode phase alone: weights and KV cache"),
    )
    bars = []
    for key, label in groups:
        for variant in ("dense", "swa"):
            weights = rows[0]["fixed_gib"]
            if key == "decode":
                total = weights + batch * limits[variant]["per_sequence_gib_decode"]
                largest = limits[variant]["max_batch_decode"]
            else:
                source = chunk_rows if key == "chunk" else [r for r in rows if r["prefill_logits"] == key]
                row = next(r for r in source if r["variant"] == variant)
                total, largest = row["fixed_gib"] + batch * row["per_sequence_gib"], row["max_batch"]
            bars.append({"variant": variant, "weights": weights, "kv": kv[variant],
                         "buffer": max(0.0, total - weights - kv[variant]), "total": total, "max_batch": largest})
    fig, ax = plt.subplots(figsize=(7.45, 4.75))
    fig.subplots_adjust(left=0.105, right=0.995, top=0.895, bottom=0.105)
    ys = [7.32, 6.68, 5.32, 4.68, 3.32, 2.68, 1.32, 0.68]
    label_ys = [7.86, 5.86, 3.86, 1.86]
    ax.set_xlim(0, 139)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0.25, 8.2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    for y, bar in zip(ys, bars):
        left = 0.0
        for key in ("weights", "kv", "buffer"):
            width = bar[key]
            if width <= 0.05:
                continue
            style = {"weights": {"facecolor": WEIGHTS}, "kv": {"facecolor": SERIES[bar["variant"]]},
                     "buffer": {"facecolor": "#eef0f3", "hatch": "////"}}[key]
            ax.add_patch(Rectangle((left, y - 0.23), width, 0.46, edgecolor=SURFACE, linewidth=2.0, zorder=3, **style))
            if key == "buffer":  # the hatch takes its colour from the edge: draw the outline separately
                ax.add_patch(Rectangle((left + 0.25, y - 0.215), width - 0.5, 0.43, facecolor="none",
                                       edgecolor="#9aa0a8", linewidth=0.0, hatch="////", zorder=3.1))
                ax.add_patch(Rectangle((left + 0.25, y - 0.215), width - 0.5, 0.43, facecolor="none",
                                       edgecolor="#9aa0a8", linewidth=0.8, zorder=3.2))
            if key == "buffer" and width >= 4.0:
                ax.text(left + width / 2, y, f"{width:.1f}", ha="center", va="center", fontsize=11, color=INK,
                        zorder=4, bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 1.2})
            elif key == "buffer" and width >= 0.3:
                ax.text(left + width + 1.2, y, f"{width:.1f}", ha="left", va="center", fontsize=10.5, color=INK_2)
            left += width
        ax.text(104.0, y, f"{bar['total']:.1f}", ha="left", va="center", color=INK, fontsize=11.5)
        ax.text(137.5, y, f"{bar['max_batch']}", ha="right", va="center", color=INK, fontsize=14, fontweight="bold")
    ax.set_yticks(ys, ["Dense", "Window"] * 4)
    for y, (_, label) in zip(label_ys, groups):
        ax.text(0.9, y, label, color=INK, fontsize=11, ha="left", va="center", fontweight="bold", zorder=4,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
    ax.axvline(80, color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    ax.text(80.0, 8.33, "A100: 80 GiB", color=INK_2, fontsize=10.5, ha="center", va="bottom", clip_on=False)
    ax.text(104.0, 8.33, "Peak", color=INK_2, fontsize=10.5, ha="left", va="bottom", clip_on=False)
    ax.text(137.5, 8.33, "Largest batch", color=INK_2, fontsize=10.5, ha="right", va="bottom", clip_on=False)
    ax.set_xlabel("Peak memory at batch 16, prompt 8192 (GiB)", x=0.36)
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=WEIGHTS, edgecolor="none"),
        Rectangle((0, 0), 1, 1, facecolor=DENSE, edgecolor="none"),
        Rectangle((0, 0), 1, 1, facecolor=SWA, edgecolor="none"),
        Rectangle((0, 0), 1, 1, facecolor="#eef0f3", edgecolor="#9aa0a8", hatch="////", linewidth=0.8),
    ]
    fig.legend(handles, [f"Weights {bars[0]['weights']:.1f}", f"KV cache, dense {kv['dense']:.1f}",
                         f"KV cache, window {kv['swa']:.1f}", "Prefill buffers (logits, activations)"],
               loc="upper left", bbox_to_anchor=(0.0, 1.005), ncol=4, handlelength=1.0, handleheight=1.0,
               columnspacing=1.0, handletextpad=0.5, labelcolor=INK_2, fontsize=10.5)
    save(fig, "fig_memory.png")


def fig_batch() -> None:
    """Decode throughput against batch. Each line stops at the largest batch that fits when
    prefill runs in chunks; the first dot is the largest batch under RAPID-LLM's own prefill."""
    rows = read_csv("cs_batch.csv")
    limits = {row["variant"]: row for row in read_csv("cs_chunk.csv")
              if row["what"] == "limits" and row["prompt"] == 8192}
    fig, ax = plt.subplots(figsize=(4.85, 4.75))
    fig.subplots_adjust(left=0.165, right=0.975, top=0.895, bottom=0.125)
    ax.set_title("Decode throughput (tokens/s)", pad=14)
    regular = {1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96}  # plus the two marked limits of each line
    for variant in ("dense", "swa"):
        limit = limits[variant]
        fit_limit = limit["max_batch_chunk"]
        stock, stock_value = limit["max_batch_stock"], limit["tokens_per_s_stock"]
        series = dict((row["batch"], row["tokens_per_s"]) for row in rows
                      if row["variant"] == variant and row["batch"] in regular and row["batch"] <= fit_limit)
        series[stock] = stock_value
        series[fit_limit] = limit["tokens_per_s_chunk"]
        xs, values = zip(*sorted(series.items()))
        ax.plot(xs, values, color=SERIES[variant], zorder=4)
        end_dot(ax, xs[-1], values[-1], SERIES[variant])
        end_dot(ax, stock, stock_value, SERIES[variant])
        ceiling = limit["ceiling_tokens_per_s"]
        ax.axhline(ceiling, color=SERIES[variant], linewidth=1.3, linestyle=(0, (4, 3)), zorder=2)
        ax.text(268, ceiling + 90, f"ceiling {ceiling:,.0f}", ha="right", va="bottom", color=INK, fontsize=11)
        if variant == "swa":
            ax.annotate(f"batch {xs[-1]}\n{values[-1]:,.0f}", (xs[-1], values[-1]), xytext=(0, -12),
                        textcoords="offset points", ha="center", va="top", color=INK, fontsize=11.5,
                        fontweight="bold", linespacing=1.25)
            ax.annotate(f"batch {stock}: {stock_value:,.0f}", (stock, stock_value), xytext=(92, 2380),
                        textcoords="data", ha="left", va="center", color=INK_2, fontsize=10.5,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8, "shrinkA": 2,
                                    "shrinkB": 6})
        else:
            ax.annotate(f"batch {xs[-1]}: {values[-1]:,.0f}", (xs[-1], values[-1]), xytext=(9, -1),
                        textcoords="offset points", ha="left", va="center", color=INK, fontsize=11.5,
                        fontweight="bold")
            ax.annotate(f"batch {stock}: {stock_value:,.0f}", (stock, stock_value), xytext=(11, -12),
                        textcoords="offset points", ha="left", va="center", color=INK_2, fontsize=10.5)
    ax.set_xlim(0, 270)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_ylim(0, 6700)
    ax.set_xlabel("Batch size (sequences decoded together)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
    series_legend(fig, [("Dense", DENSE), ("Sliding window", SWA)], x=0.0, y=0.925)
    save(fig, "fig_batch.png")


def fig_chunk() -> None:
    """What the prefill chunk size costs and buys at the required point (last-token logits)."""
    rows = read_csv("cs_chunk_size.csv")
    bounds = {row["variant"]: row["max_batch_decode"] for row in read_csv("cs_chunk.csv")
              if row["what"] == "limits" and row["prompt"] == 8192}
    panels = [("Prefill time at batch 16 (s)", "prefill_s", "{:.2f}"), ("Largest batch that fits", "max_batch", "{:d}")]
    fig, axes = plt.subplots(1, 2, figsize=(12.43, 4.2))
    fig.subplots_adjust(left=0.045, right=0.955, top=0.78, bottom=0.15, wspace=0.22)
    for ax, (title, key, fmt) in zip(axes, panels):
        ax.set_title(title)
        ax.set_xscale("log", base=2)
        top = 0.0
        for variant in ("dense", "swa"):
            series = sorted((row["chunk"], row[key]) for row in rows if row["variant"] == variant)
            xs, values = zip(*series)
            ax.plot(xs, values, color=SERIES[variant], zorder=4)
            for x, value in series:
                end_dot(ax, x, value, SERIES[variant])
            labelled = (128, 1024, 8192) if key == "prefill_s" else (128, 1024, 2048, 8192)
            for x, value in series:
                if x in labelled:
                    above = variant == "dense" if key == "prefill_s" else variant == "swa"
                    ax.annotate(fmt.format(value), (x, value), xytext=(0, 9 if above else -10),
                                textcoords="offset points", ha="center", va="bottom" if above else "top",
                                color=INK, fontsize=11)
            top = max(top, max(values))
            if key == "max_batch":
                ax.axhline(bounds[variant], color=SERIES[variant], linewidth=1.3, linestyle=(0, (4, 3)), zorder=2)
                ax.text(8192 * 1.25, bounds[variant] + top * 0.012, f"decode phase alone: {bounds[variant]}",
                        ha="right", va="bottom", color=INK_2, fontsize=11)
                top = max(top, bounds[variant])
        ax.set_ylim(0, top * 1.18)
        ax.set_xlim(128 / 1.35, 8192 * 1.35)
        ax.set_xticks([128, 256, 512, 1024, 2048, 4096, 8192])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "one pass" if v == 8192 else tokens_label(v)))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("Prefill chunk (prompt tokens per pass), prompt 8192")
    series_legend(fig, [(NAMES["dense"], DENSE), (NAMES["swa"], SWA)])
    save(fig, "fig_chunk.png")


# ---------------------------------------------------------------- prompt length, window, pattern


def fig_prompt() -> None:
    """Sliding window over dense as the prompt grows: where the gain starts and how far it goes."""
    rows = read_csv("cs_prompt.csv")

    def ratio(batch, key):
        table = {(row["variant"], row["prompt"]): row[key] for row in rows if row["batch"] == batch}
        prompts = sorted({prompt for _, prompt in table})
        return prompts, [table[("swa", prompt)] / table[("dense", prompt)] for prompt in prompts]

    lines = [
        ("Time per token,\nbatch 1", 1, "tpot_ms", PATTERN_RAMP[1], "-"),
        ("Time per token,\nbatch 16", 16, "tpot_ms", SWA, (0, (5, 2.5))),
        ("Prefill time", 1, "prefill_s", SWA, "-"),
        ("KV cache", 1, "kv_gib", PATTERN_RAMP[4], "-"),
    ]
    fig, ax = plt.subplots(figsize=(6.1, 4.55))
    fig.subplots_adjust(left=0.105, right=0.735, top=0.885, bottom=0.135)
    ax.set_title("Sliding window ÷ dense, against prompt length", pad=12)
    ax.set_xscale("log", base=2)
    ax.axhline(1.0, color=DENSE, linewidth=2.2, zorder=3)
    ax.text(270, 1.025, "dense = 1", color=INK, fontsize=11, ha="left", va="bottom")
    ax.axvline(1024, color=AXIS, linewidth=1.0, zorder=1)
    ax.text(1024 * 1.12, 0.03, "w = 1024", color=INK_2, fontsize=10.5, ha="left", va="bottom")
    ends = []
    for label, batch, key, color, style in lines:
        xs, values = ratio(batch, key)
        ax.plot(xs, values, color=color, linestyle=style, zorder=4,
                solid_capstyle="round", dash_capstyle="butt")
        end_dot(ax, xs[-1], values[-1], color)
        ends.append((values[-1], xs[-1], f"{label}: {values[-1]:.2f}×"))
    # labels sit right of the plot, in the order of the line ends, pushed apart where they would touch
    spots, gap = [], 0.125
    for value, _x, _text in sorted(ends, reverse=True):
        spots.append(min(value, spots[-1] - gap) if spots else min(value, 0.93))
    for spot, (value, x, text) in zip(spots, sorted(ends, reverse=True)):
        ax.annotate(text, (x, value), xytext=(131072 * 1.5, spot), textcoords="data", ha="left", va="center",
                    color=INK, fontsize=10.5, annotation_clip=False, linespacing=1.15,
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7, "shrinkA": 1, "shrinkB": 5})
    ax.set_xlim(256 / 1.15, 131072 * 1.2)
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([256, 1024, 4096, 16384, 65536])
    ax.xaxis.set_major_formatter(FuncFormatter(tokens_label))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Prompt length (tokens)")
    save(fig, "fig_prompt.png")


def fig_window() -> None:
    """Time per output token against window size, for five local:global patterns."""
    rows = read_csv("cs_window.csv")
    breakdown = json.loads((RESULTS / "breakdown.json").read_text(encoding="utf-8"))["decode_step"]["swa"]
    floor = 1e3 * (breakdown["other_layer_work"] + breakdown["head"])
    dense = next(row for row in rows if row["variant"] == "dense")
    patterns = ["1:1", "2:1", "5:1", "11:1", "all local"]
    fig, ax = plt.subplots(figsize=(6.1, 4.55))
    fig.subplots_adjust(left=0.165, right=0.975, top=0.885, bottom=0.135)
    ax.set_title("Time per output token (ms), against window size", pad=12)
    ax.set_xscale("log", base=2)
    ax.axhline(dense["tpot_ms"], color=DENSE, linewidth=2.2, zorder=3)
    ax.text(40, dense["tpot_ms"] + 0.18, f"dense: {dense['tpot_ms']:.1f}", color=INK, fontsize=11, ha="left",
            va="bottom")
    ax.axhline(floor, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
    ax.text(8192, floor - 0.2, f"everything but attention: {floor:.1f}", color=INK_2, fontsize=10.5, ha="right",
            va="top")
    for pattern, color in zip(patterns, PATTERN_RAMP):
        series = sorted((row["window_size"], row["tpot_ms"]) for row in rows if row.get("pattern") == pattern)
        xs, values = zip(*series)
        ax.plot(xs, values, color=color, zorder=4)
        ax.annotate(pattern, (xs[0], values[0]), xytext=(-8, 0), textcoords="offset points", ha="right",
                    va="center", color=INK, fontsize=10.5, annotation_clip=False)
        if pattern == "1:1":
            ax.annotate("local : global", (xs[0], values[0]), xytext=(-8, 15), textcoords="offset points",
                        ha="right", va="center", color=INK_2, fontsize=10.5, annotation_clip=False)
    gemma = next(row for row in rows if row.get("pattern") == "5:1" and row["window_size"] == 1024)
    end_dot(ax, 1024, gemma["tpot_ms"], SWA, size=9.5)
    ax.annotate(f"Gemma 3 (5:1, w = 1024)\n{gemma['tpot_ms']:.1f} ms", (1024, gemma["tpot_ms"]),
                xytext=(0.60, 0.185), textcoords="axes fraction", ha="left", va="center", color=INK, fontsize=11,
                fontweight="bold", linespacing=1.2,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8, "shrinkA": 2, "shrinkB": 7,
                            "relpos": (0.0, 0.5)})
    ax.set_xlim(36, 8192 * 1.1)
    ax.set_ylim(7.0, 19.6)
    ax.set_yticks([8, 10, 12, 14, 16, 18])
    ax.set_xticks([128, 256, 512, 1024, 2048, 4096, 8192])
    ax.xaxis.set_major_formatter(FuncFormatter(tokens_label))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Window size w (tokens); batch 16, prompt 8192")
    save(fig, "fig_window.png")


# ---------------------------------------------------------------- hardware and models


def grouped(ax, groups, dense_values, swa_values, fmt, *, top=None, width_px=30, inside=False, fontsize=11.0):
    """Dense and sliding-window columns side by side for each group. inside=True prints
    the values inside the column tops (for panels with a capacity line above them)."""
    positions_dense = [i - 0.19 for i in range(len(groups))]
    positions_swa = [i + 0.19 for i in range(len(groups))]
    top = top or max(max(dense_values), max(swa_values)) * 1.2
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, top)
    ax.set_xticks(range(len(groups)), groups)
    columns(ax, positions_dense, dense_values, [DENSE] * len(groups), width_px=width_px)
    columns(ax, positions_swa, swa_values, [SWA] * len(groups), width_px=width_px)
    marks = [(x, value, INK) for x, value in zip(positions_dense, dense_values)]
    marks += [(x, value, "#ffffff") for x, value in zip(positions_swa, swa_values)]
    for x, value, inner in marks:
        if inside and value > top * 0.12:
            ax.text(x, value - top * 0.025, fmt.format(value), ha="center", va="top", color=inner,
                    fontsize=fontsize, zorder=6)
        else:
            ax.text(x, value + top * 0.015, fmt.format(value), ha="center", va="bottom", color=INK,
                    fontsize=fontsize)
    return top


def fig_hardware() -> None:
    rows = [row for row in read_csv("cs_hardware.csv") if row["batch"] == 16]
    names = ["A100 80GB", "H100 SXM5 80GB"]
    panels = [("Time per output token (ms)", "tpot_ms", "{:.1f}"), ("Prefill time (s)", "prefill_s", "{:.2f}"),
              ("Peak memory (GiB)", "peak_gib", "{:.1f}")]
    fig, axes = plt.subplots(1, 3, figsize=(12.43, 4.2))
    fig.subplots_adjust(left=0.04, right=0.99, top=0.77, bottom=0.21, wspace=0.22)
    for ax, (title, key, fmt) in zip(axes, panels):
        def value(name, variant):
            return next(row[key] for row in rows if row["hardware"] == name and row["variant"] == variant)

        dense_values = [value(name, "dense") for name in names]
        swa_values = [value(name, "swa") for name in names]
        ax.set_title(title)
        memory = key == "peak_gib"
        grouped(ax, names, dense_values, swa_values, fmt, width_px=44, inside=memory, top=105 if memory else None,
                fontsize=11.5)
        if memory:
            ax.axhline(80, color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
            ax.text(1.58, 81.5, "80 GiB", ha="right", va="bottom", color=INK_2, fontsize=11)
        for i, (d, s) in enumerate(zip(dense_values, swa_values)):
            ax.text(i, -0.21, f"{s / d:.2f}× of dense", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    color=INK_2, fontsize=11.5)
    series_legend(fig, [(NAMES["dense"], DENSE), (NAMES["swa"], SWA)])
    save(fig, "fig_hardware.png")


def fig_models() -> None:
    rows = [row for row in read_csv("cs_models.csv") if row["batch"] == 4]
    names = ["Gemma 3 4B", "Gemma 3 12B", "Gemma 3 27B", "Llama-3.1-8B + window"]
    short = ["Gemma 3\n4B", "Gemma 3\n12B", "Gemma 3\n27B", "Llama 3.1\n8B"]
    panels = [("Time per output token (ms)", "tpot_ms", "{:.1f}"), ("Peak memory at batch 4 (GiB)", "peak_gib", "{:.0f}"),
              ("Largest batch that fits", "max_batch", "{:d}")]
    fig, axes = plt.subplots(1, 3, figsize=(12.43, 4.2))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.76, bottom=0.17, wspace=0.24)
    for ax, (title, key, fmt) in zip(axes, panels):
        def value(name, variant):
            return next(row[key] for row in rows if row["model"] == name and row["variant"] == variant)

        dense_values = [value(name, "dense") for name in names]
        swa_values = [value(name, "swa") for name in names]
        ax.set_title(title)
        memory = key == "peak_gib"
        grouped(ax, short, dense_values, swa_values, fmt, width_px=30, inside=False,
                top=max(max(dense_values), 80) * 1.25 if memory else None, fontsize=10.5)
        ax.tick_params(axis="x", labelsize=11)
        if memory:
            ax.axhline(80, color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
            ax.text(-0.55, 81.5, "80 GiB", ha="left", va="bottom", color=INK_2, fontsize=11)
    series_legend(fig, [("Dense", DENSE), ("Sliding window (5 local : 1 global, w = 1024)", SWA)])
    save(fig, "fig_models.png")


def fig_design() -> None:
    """One hardware resource changed at a time: memory bandwidth and memory size."""
    rows = read_csv("cs_design.csv")
    baseline = {row["variant"]: row for row in rows if row["resource"] == "baseline"}
    hardware = {(row["hardware"], row["variant"]): row for row in read_csv("cs_hardware.csv") if row["batch"] == 16}

    def series(resource, key, variant):
        points = [(row["factor"], row[key]) for row in rows if row["resource"] == resource
                  and row["variant"] == variant]
        return sorted(points + [(1.0, baseline[variant][key])])

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.5))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.73, bottom=0.155, wspace=0.27)

    ax = axes[0]
    ax.set_title("Time per token:\nwindow ÷ dense", pad=8, fontsize=12.5)
    ax.set_xscale("log", base=2)
    dense_points, swa_points = series("bandwidth", "tpot_ms", "dense"), series("bandwidth", "tpot_ms", "swa")
    xs = [x for x, _ in dense_points]
    ratios = [s / d for (_, d), (_, s) in zip(dense_points, swa_points)]
    ax.plot(xs, ratios, color=SWA, zorder=4)
    for x, value in zip(xs, ratios):
        end_dot(ax, x, value, SWA)
        ax.annotate(f"{value:.2f}", (x, value), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                    color=INK, fontsize=11, fontweight="bold" if x == 1 else "normal")
    h100 = hardware[("H100 SXM5 80GB", "swa")]["tpot_ms"] / hardware[("H100 SXM5 80GB", "dense")]["tpot_ms"]
    ax.plot([3350 / 1986], [h100], marker="D", markersize=7.5, markerfacecolor=SURFACE, markeredgecolor=PATTERN_RAMP[4],
            markeredgewidth=1.8, linestyle="none", zorder=6)
    ax.annotate(f"H100: {h100:.2f}", (3350 / 1986, h100), xytext=(4, -15), textcoords="offset points", ha="center",
                va="top", color=INK, fontsize=10.5)
    ax.axhline(1.0, color=DENSE, linewidth=2.0, zorder=3)
    ax.text(0.43, 1.02, "dense = 1", color=INK, fontsize=10.5, ha="left", va="bottom")
    ax.set_ylim(0, 1.16)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks([0.5, 1, 2, 4])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0.4, 5.0)
    ax.set_xlabel("Memory bandwidth (A100 = 1×)")

    ax = axes[1]
    ax.set_title("Largest batch,\ndecode phase (log scale)", pad=8, fontsize=12.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    for variant in ("dense", "swa"):
        points = series("memory", "max_batch_decode", variant)
        xs = [80 * x for x, _ in points]
        values = [y for _, y in points]
        ax.plot(xs, values, color=SERIES[variant], zorder=4)
        for x, value in zip(xs, values):
            end_dot(ax, x, value, SERIES[variant])
            above = variant == "swa"
            ax.annotate(f"{value:.0f}", (x, value), xytext=(0, 9 if above else -10), textcoords="offset points",
                        ha="center", va="bottom" if above else "top", color=INK, fontsize=11)
    ax.set_xticks([24, 40, 80, 160])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(24 / 1.3, 160 * 1.3)
    ax.set_ylim(7, 1400)
    ax.set_yticks([16, 64, 256, 1024])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Memory size (GB)")
    series_legend(fig, [("Dense", DENSE), ("Sliding window", SWA)], x=0.0, y=1.0)
    save(fig, "fig_design.png")


# ---------------------------------------------------------------- checks


def fig_checks() -> None:
    """Every published or measured number the model was compared with, as model / reference."""
    published = {row["quantity"]: row for row in read_csv("validation_published.csv")}
    measured = read_csv("validation_3070.csv")

    def pub(name):
        row = published[name]
        return row["model"] / row["reference"]

    def kernels(label_of, kind, lengths):
        return [pub(f"Attention kernel, {tokens}K tokens, {label_of(tokens)}, {kind}") for tokens in lengths]

    widths = {8: 512, 32: 2048, 128: 8192}
    causal = lambda _tokens: "causal"  # noqa: E731
    banded = lambda tokens: f"sliding window (w = {widths[tokens]})"  # noqa: E731
    # label, values of the model as shipped, values with the fitted FlashAttention utilization
    groups = [
        ("Memory", [
            ("KV cache at 128K (class handout)",
             [pub("KV cache per request at 128K, dense"),
              pub("KV cache per request at 128K, sliding window 5:1, w = 1024")], []),
            ("KV cache at 32K, 4B (Gemma 3 report)", [pub("KV cache at 32K, Gemma 3 4B, every layer full length")], []),
            ("Cache saved by the window (Mistral 7B)",
             [pub("Rolling buffer cache at 32K tokens, W = 4096: cache reduction")], []),
        ]),
        ("Decode", [
            ("Tokens/s, Vicuna-7B (vLLM on an A100)",
             [pub(f"Vicuna-7B dense decode throughput, {c}K context, batch {b}") for c, b in ((4, 30), (8, 15), (16, 8))],
             []),
            ("Decode step, 32 points (our RTX 3070)", [row["model_ms"] / row["measured_ms"] for row in measured], []),
            ("MSA speedup at 1M tokens (MSA paper)", [pub("MSA decode attention speedup at 1M tokens")], []),
        ]),
        ("Prefill attention", [
            ("Window speedup at 16K (Mistral 7B)",
             [pub("Attention speedup of the window at 16K tokens, W = 4096, 25% utilization")],
             [pub("Attention speedup of the window at 16K tokens, W = 4096, fitted utilization")]),
            ("Causal kernel time (FlashMask, A100)", kernels(causal, "25% utilization", (8, 32, 128)),
             kernels(causal, "fitted utilization", (8, 128))),
            ("Band kernel time (FlashMask, A100)", kernels(banded, "25% utilization", (8, 32, 128)),
             kernels(banded, "fitted utilization", (8, 128))),
        ]),
    ]
    fig, ax = plt.subplots(figsize=(6.9, 4.9))
    fig.subplots_adjust(left=0.50, right=0.975, top=0.835, bottom=0.115)
    ax.set_xscale("log")
    ax.axvspan(0.9, 1.1, color=BAND, zorder=1, linewidth=0)
    ax.axvline(1.0, color=INK_2, linewidth=1.0, zorder=2)
    y, ticks, labels = 0.0, [], []
    for name, checks in groups:
        ax.text(-0.985, y, name, transform=ax.get_yaxis_transform(), color=INK, fontsize=11.5, fontweight="bold",
                ha="left", va="center")
        y -= 1.0
        for label, shipped, fitted in checks:
            ax.plot([0.55, 3.6], [y, y], color=GRID, linewidth=0.8, zorder=1.5)
            small = len(shipped) > 6
            ax.plot(shipped, [y] * len(shipped), linestyle="none", marker="o", markersize=5.5 if small else 8.5,
                    markerfacecolor=SWA, markeredgecolor=SURFACE, markeredgewidth=0.9 if small else 1.6, zorder=5,
                    alpha=0.85 if small else 1.0)
            ax.plot(fitted, [y] * len(fitted), linestyle="none", marker="o", markersize=8.0,
                    markerfacecolor=SURFACE, markeredgecolor=SWA, markeredgewidth=1.9, zorder=6)
            ticks.append(y)
            labels.append(label)
            y -= 1.0
        y -= 0.35
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", labelsize=10.5, pad=4)
    ax.set_ylim(y + 0.75, 0.6)
    ax.set_xlim(0.55, 3.6)
    ax.set_xticks([0.6, 0.8, 1, 1.5, 2, 3])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}×"))
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.grid(axis="y", visible=False)
    ax.spines["bottom"].set_visible(True)
    ax.set_xlabel("Model ÷ published or measured (log scale)")
    ax.text(1.0, 1.012, "±10%", transform=ax.get_xaxis_transform(), color=INK_2, fontsize=10.5, ha="center",
            va="bottom")
    handles = [
        plt.Line2D([0], [0], linestyle="none", marker="o", markersize=8.5, markerfacecolor=SWA, markeredgecolor=SURFACE,
                   markeredgewidth=1.6),
        plt.Line2D([0], [0], linestyle="none", marker="o", markersize=8.0, markerfacecolor=SURFACE,
                   markeredgecolor=SWA, markeredgewidth=1.9),
    ]
    fig.legend(handles, ["RAPID-LLM as shipped (FlashAttention tiles at 25% utilization)",
                         "With the utilization fitted on one FlashMask pair (points not used in the fit)"],
               loc="upper left", bbox_to_anchor=(0.0, 1.005), ncol=1, handletextpad=0.4, labelcolor=INK_2,
               fontsize=10.5, labelspacing=0.35)
    save(fig, "fig_checks.png")


def fig_validation() -> None:
    rows = read_csv("validation_3070.csv")
    panels = [
        ("Batch 1: one decode step (ms)", [row for row in rows if row["batch"] == 1], "context",
         "Context length (tokens)", True),
        ("Context 8192: one decode step (ms)", [row for row in rows if row["context"] == 8192], "batch",
         "Batch size", False),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.43, 4.2))
    fig.subplots_adjust(left=0.045, right=0.985, top=0.78, bottom=0.15, wspace=0.16)
    for ax, (title, selected, key, xlabel, log_x) in zip(axes, panels):
        ax.set_title(title)
        if log_x:
            ax.set_xscale("log", base=2)
        top = 0.0
        for mode in ("dense", "swa"):
            series = sorted((row[key], row["model_ms"], row["measured_ms"]) for row in selected if row["mode"] == mode)
            xs = [item[0] for item in series]
            ax.plot(xs, [item[1] for item in series], color=SERIES[mode], zorder=3)
            ax.plot(xs, [item[2] for item in series], linestyle="none", marker="o", markersize=8.5,
                    markerfacecolor=SERIES[mode], markeredgecolor=SURFACE, markeredgewidth=1.8, zorder=5)
            top = max(top, max(max(item[1], item[2]) for item in series))
        ax.set_ylim(0, top * 1.12)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
        ax.set_xlabel(xlabel)
        if log_x:
            ax.set_xticks([2048, 4096, 8192, 16384, 32768])
            ax.xaxis.set_major_formatter(FuncFormatter(tokens_label))
            ax.xaxis.set_minor_locator(plt.NullLocator())
    handles = [
        plt.Line2D([0], [0], color=DENSE, linewidth=6, solid_capstyle="round"),
        plt.Line2D([0], [0], color=SWA, linewidth=6, solid_capstyle="round"),
        plt.Line2D([0], [0], linestyle="none", marker="o", markersize=8.5, markerfacecolor=MUTED,
                   markeredgecolor=SURFACE, markeredgewidth=1.8),
        plt.Line2D([0], [0], color=MUTED, linewidth=2.2),
    ]
    fig.legend(handles, ["Dense", "Sliding window (5 local : 1 global, w = 512)", "Measured, RTX 3070 Laptop",
                         "RAPID-LLM"], loc="upper left", bbox_to_anchor=(0.012, 0.985), ncol=4,
               handlelength=1.3, columnspacing=2.0, handletextpad=0.6, labelcolor=INK_2)
    save(fig, "fig_validation.png")


# ---------------------------------------------------------------- handout sweep and MSA


def fig_grid() -> None:
    rows = read_csv("cs_grid.csv")
    patterns = [("1:1", PATTERN_RAMP[0]), ("5:1", PATTERN_RAMP[2]), ("all local", PATTERN_RAMP[4])]
    prompts = [8192, 32768, 131072]
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.75), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.68, bottom=0.165, wspace=0.08)
    for ax, prompt in zip(axes, prompts):
        selected = [row for row in rows if row["prompt"] == prompt]
        dense = next(row for row in selected if row["variant"] == "dense")
        ax.set_title(f"Prompt {prompt // 1024}K", fontsize=11.5, pad=5)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.axhline(dense["tokens_per_s_decode"], color=DENSE, linewidth=2.2, zorder=3)
        for pattern, color in patterns:
            series = sorted((row["window_size"], row["tokens_per_s_decode"]) for row in selected
                            if row["pattern"] == pattern)
            xs, values = zip(*series)
            ax.plot(xs, values, color=color, zorder=4)
            for x, value in series:
                end_dot(ax, x, value, color, size=6.5)
            ax.annotate(f"{values[0]:,.0f}", (xs[0], values[0]), xytext=(-7, 0), textcoords="offset points",
                        ha="right", va="center", color=INK, fontsize=10)
        ax.annotate(f"dense {dense['tokens_per_s_decode']:,.0f}", (2600, dense["tokens_per_s_decode"]),
                    xytext=(0, -5), textcoords="offset points", ha="center", va="top", color=INK, fontsize=10)
        ax.set_xlim(150, 5300)
        ax.set_ylim(40, 30000)
        ax.set_xticks([512, 1024, 4096])
        ax.xaxis.set_major_formatter(FuncFormatter(tokens_label))
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Window size w (tokens)", fontsize=10.5)
    fig.text(0.008, 0.845, "Decode throughput at the largest batch of the decode phase (tokens/s, log scale)",
             color=INK_2, fontsize=10.5, ha="left", va="center")
    series_legend(fig, [("Dense", DENSE)] + [
        (f"{pattern} local : global" if ":" in pattern else "All layers local", color) for pattern, color in patterns],
        x=0.0, y=1.01, fontsize=10.5)
    save(fig, "fig_grid.png")


def fig_msa() -> None:
    """MiniMax Sparse Attention against the window at a prompt of 128K, batch 1."""
    rows = {row["variant"]: row for row in read_csv("cs_msa.csv") if row["prompt"] == 131072}
    variants = [("dense", "Dense"), ("swa", "Sliding window"), ("msa", "MSA, every layer"),
                ("swa+msa", "Window + MSA on\nits global layers")]
    panels = [("Time per\ntoken (ms)", "tpot_ms", "{:.1f}"), ("Prefill\ntime (s)", "prefill_s", "{:.1f}"),
              ("KV cache +\nindex (GiB)", "kv_gib", "{:.1f}"), ("Largest\nbatch", "max_batch_decode", "{:d}")]
    fig, axes = plt.subplots(1, 4, figsize=(6.1, 3.5), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.80, bottom=0.04, wspace=0.16)
    ys = [3, 2, 1, 0]
    for ax, (title, key, fmt) in zip(axes, panels):
        values = [rows[variant][key] for variant, _ in variants]
        top = max(values)
        ax.set_title(title, fontsize=11.5, pad=7, linespacing=1.1)
        ax.set_xlim(0, top * 1.62)
        ax.set_ylim(-0.6, 3.6)
        ax.grid(False)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(True)
        for y, value, (variant, _label) in zip(ys, values, variants):
            ax.add_patch(Rectangle((0, y - 0.27), value, 0.54, facecolor=SERIES[variant], edgecolor="none", zorder=3))
            ax.text(value + top * 0.06, y, fmt.format(value), ha="left", va="center", color=INK, fontsize=11.5,
                    fontweight="bold" if variant in ("swa", "swa+msa") else "normal")
    axes[0].set_yticks(ys, [label for _, label in variants])
    axes[0].tick_params(axis="y", labelsize=11, pad=5)
    save(fig, "fig_msa.png")


FIGURES_BY_NAME = {
    "required": fig_required,
    "breakdown": fig_breakdown,
    "memory": fig_memory,
    "batch": fig_batch,
    "prompt": fig_prompt,
    "window": fig_window,
    "design": fig_design,
    "msa": fig_msa,
    "checks": fig_checks,
    "chunk": fig_chunk,
    "validation": fig_validation,
    "grid": fig_grid,
    "hardware": fig_hardware,
    "models": fig_models,
}


def main() -> None:
    names = sys.argv[1:] or list(FIGURES_BY_NAME)
    unknown = [name for name in names if name not in FIGURES_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown figure(s): {', '.join(unknown)}; choose from {', '.join(FIGURES_BY_NAME)}")
    if len(names) == len(FIGURES_BY_NAME):  # a full run leaves no figure of an older version behind
        for stale in FIGURES.glob("fig_*.png"):
            stale.unlink()
    for name in names:
        FIGURES_BY_NAME[name]()


if __name__ == "__main__":
    main()
