#!/usr/bin/env python3
"""§5.5 continuation-quality figure with the new GitHub data.

Models: Qwen3-1.7B-Base baseline, full, Sfull, F0, F1.
(a) Skywork reward mean with 95% CI;
(b) Distinct-2 (higher better) and repeated 4-grams (lower better);
(c) MAUVE over buckets 8/16/32 (higher better).
Reads ../data/v3_generation_all.csv and writes ../figs_en/data_v3_generation.{pdf,png}.
"""
from pathlib import Path
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text as MplText

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE.parent / "figs_en"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.4,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.color": "#24323F",
    "axes.labelcolor": "#24323F",
    "xtick.color": "#43536A",
    "ytick.color": "#43536A",
    "axes.edgecolor": "#AEBBCB",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})
BLUE, RED, PURPLE, TEAL = "#2F6FA8", "#C7544B", "#6B4C9A", "#2E8B84"
V3_COLOR = "#D9822B"
GREEN = "#5B8C5A"
GRAY = "#7A8796"
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"

ORDER = ["Qwen", "full", "Sfull", "F0", "F1"]
LABELS = ["Qwen\nbaseline", "full", "Sfull", "F0", "F1"]
COLORS = [GRAY, TEAL, PURPLE, "#C9894A", GREEN]
MARKERS = ["o", "s", "o", "D", "^"]

with open(DATA / "v3_generation_all.csv", newline="", encoding="utf-8") as f:
    rows = {r["model"]: r for r in csv.DictReader(f)}
assert list(rows) == ORDER
D = {}
for m in ORDER:
    r = rows[m]
    D[m] = {k: float(r[k]) for k in (
        "skywork_mean", "skywork_ci95_low", "skywork_ci95_high",
        "distinct2", "rep4", "mauve_8", "mauve_16", "mauve_32")}


def panel(ax, tag, title, ylabel=None, ygrid=True, title_size=8.4,
          pad=5):
    ax.set_title(f"{tag}  {title}", loc="left", fontsize=title_size,
                 fontweight="bold", color=INK, pad=pad)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.6)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def add_note(fig, text, width=128, bottom=0.145, fontsize=5.9):
    import textwrap
    fig.text(0.012, 0.012, textwrap.fill(text, width=width),
             fontsize=fontsize, color=MUTED, ha="left", va="bottom",
             linespacing=1.3)
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    out = []
    for t in fig.findobj(MplText):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5:
            out.append((t.get_text().replace("\n", " ")[:40], bb.x0, bb.x1))
    if out:
        raise RuntimeError(f"text outside canvas: {out}")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def main():
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(6.8, 2.75), layout="constrained",
        gridspec_kw=dict(width_ratios=[1.18, 1.12, 1.0]),
    )
    x = np.arange(len(ORDER))

    # (a) Skywork reward mean +- 95% CI
    means = [D[m]["skywork_mean"] for m in ORDER]
    los = [D[m]["skywork_mean"] - D[m]["skywork_ci95_low"] for m in ORDER]
    his = [D[m]["skywork_ci95_high"] - D[m]["skywork_mean"] for m in ORDER]
    for i, m in enumerate(ORDER):
        a.errorbar([i], [means[i]], yerr=[[los[i]], [his[i]]], fmt=MARKERS[i],
                   color=COLORS[i], ecolor=COLORS[i], ms=6.2, elinewidth=1.4,
                   capsize=3.2, zorder=3, markeredgecolor="white",
                   markeredgewidth=0.8)
        a.text(i + 0.16, means[i], f"{means[i]:.3f}", ha="left", va="center",
               fontsize=5.6, color=COLORS[i] if m != "Qwen" else INK)
    a.set_xticks(x, LABELS, fontsize=6.4)
    a.set_xlim(-0.55, 4.85)
    a.set_ylim(-8.35, -7.35)
    a.set_yticks([-8.2, -8.0, -7.8, -7.6, -7.4])
    a.set_ylabel("Skywork reward (higher better)", fontsize=7.2)
    panel(a, "(a)", "Skywork reward (95% CI)", title_size=8.0)

    # (b) Distinct-2 and rep-4
    w = 0.36
    d2 = [D[m]["distinct2"] for m in ORDER]
    r4 = [D[m]["rep4"] for m in ORDER]
    b.bar(x - w / 2, d2, width=w, color=BLUE, alpha=0.90, zorder=2,
          label="Distinct-2 (higher better)")
    b.bar(x + w / 2, r4, width=w, color=PURPLE, alpha=0.90, zorder=2,
          label="Rep-4 (lower better)")
    for i in range(len(ORDER)):
        b.text(x[i] - w / 2, d2[i] + 0.012, f"{d2[i]:.3f}", ha="center",
               va="bottom", fontsize=5.2, color=INK, rotation=90)
        b.text(x[i] + w / 2, r4[i] + 0.012, f"{r4[i]:.3f}", ha="center",
               va="bottom", fontsize=5.2, color=INK, rotation=90)
    b.set_xticks(x, ["Qwen", "full", "Sfull", "F0", "F1"], fontsize=6.4)
    b.set_ylim(0, 0.92)
    b.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    b.set_ylabel("Metric value", fontsize=7.2)
    b.legend(loc="upper left", fontsize=5.4, handlelength=1.0,
             handletextpad=0.3, borderaxespad=0.15, labelspacing=0.25)
    panel(b, "(b)", "Diversity / repetition", title_size=8.0)

    # (c) MAUVE over buckets 8/16/32
    bx = np.arange(3)
    for i, m in enumerate(ORDER):
        ys = [D[m]["mauve_8"], D[m]["mauve_16"], D[m]["mauve_32"]]
        c.plot(bx, ys, color=COLORS[i], marker=MARKERS[i], ms=4.2, lw=1.35,
               ls=(0, (4, 2)) if m == "Qwen" else "-", label=m,
               zorder=3, markeredgecolor="white", markeredgewidth=0.6)
    c.set_xticks(bx, ["8", "16", "32"], fontsize=7.0)
    c.set_xlim(-0.25, 2.25)
    c.set_ylim(0.06, 0.30)
    c.set_yticks([0.1, 0.15, 0.2, 0.25])
    c.set_xlabel("MAUVE bucket", fontsize=7.2)
    c.set_ylabel("MAUVE (higher better)", fontsize=7.2)
    c.legend(loc="upper right", fontsize=5.4, handlelength=1.2,
             handletextpad=0.3, borderaxespad=0.15, labelspacing=0.2)
    panel(c, "(c)", "MAUVE", title_size=8.0)

    add_note(fig,
             "Note: greedy continuation, 505 test prefixes, up to 128 tokens, "
             "seed 42; Qwen = unmodified Qwen3-1.7B-Base baseline. Skywork "
             "reward, Distinct-2 and MAUVE: higher is better; rep-4 (repeated "
             "4-grams): lower is better. MAUVE = mean over 5 random seeds for "
             "buckets 8/16/32.",
             width=118, bottom=0.14, fontsize=5.8)
    save(fig, "data_v3_generation")


if __name__ == "__main__":
    main()
