#!/usr/bin/env python3
"""Draw the §5.4 histogram: full pinyin accuracy of the 30 frozen-Qwen readout
positions, with the post-training V3 F1-42 pinyin probe retest point added.

Self-contained: reads only ../data/v3_frozen_probes.csv and
../data/v3_probe_summary.json relative to this script, and writes vector PDF +
300 dpi PNG into ../figs_en/.

All visible text is English. Style follows scripts_en/plots_data_en.py:
DejaVu Sans, white background, purple/blue/orange palette, no top/right spines,
muted gridlines, Type 42 embedded fonts.
"""
from pathlib import Path
import csv
import json
import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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

BLUE, PURPLE = "#2F6FA8", "#6B4C9A"
V3_COLOR = "#D9822B"
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


rows = sorted(read_csv("v3_frozen_probes.csv"),
              key=lambda r: int(r["layer_index"]))
assert len(rows) == 30
P_PINYIN = [float(r["pinyin_full_acc"]) for r in rows]
assert abs(P_PINYIN[0] - 93.73) < 1e-9
assert abs(P_PINYIN[29] - 60.04) < 1e-9
FINAL_LN = P_PINYIN[29]

pm = read_json("v3_probe_summary.json")
retest = pm["v3_final_model_F1-42_retest"]
V3_PROBE = float(retest["pinyin_probe_acc"])
V3_POS = int(retest["n_positions"])
assert abs(V3_PROBE - 53.46) < 1e-9
assert V3_POS == 71397


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    outside = []
    for t in fig.findobj(MplText):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(renderer)
        if (bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5
                or bb.y1 > H + 0.5):
            outside.append((t.get_text().replace("\n", " ")[:50],
                            round(bb.x0, 1), round(bb.y0, 1),
                            round(bb.x1, 1), round(bb.y1, 1)))
    if outside:
        raise RuntimeError(f"text outside canvas in {name}: {outside}")
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


fig, a = plt.subplots(figsize=(6.4, 3.05), layout="constrained")
bins = np.arange(35, 101, 5)
a.hist(P_PINYIN, bins=bins, color=PURPLE, alpha=0.86, edgecolor="white",
       linewidth=0.8, zorder=2)

Y_MARK = 9.7
# Frozen final normalization layer (60.04%) and post-training V3 F1-42 (53.46%)
a.vlines(FINAL_LN, 0, Y_MARK, color=BLUE, lw=1.3, ls=(0, (3.2, 2.2)),
         zorder=3)
a.scatter([FINAL_LN], [Y_MARK], marker="o", s=38, color=BLUE,
          edgecolor="white", lw=0.9, zorder=6)
a.vlines(V3_PROBE, 0, Y_MARK, color=V3_COLOR, lw=2.1, zorder=4)
a.scatter([V3_PROBE], [Y_MARK], marker="D", s=56, color=V3_COLOR,
          edgecolor="white", lw=1.0, zorder=7)

# Drop between the frozen final LN and V3 F1-42
a.annotate("", xy=(V3_PROBE + 0.7, 9.15), xytext=(FINAL_LN - 0.6, 9.15),
           arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9,
                           shrinkA=0, shrinkB=0), zorder=5)
a.text((FINAL_LN + V3_PROBE) / 2, 8.45,
       f"$\\Delta$ = {V3_PROBE - FINAL_LN:+.2f}",
       ha="center", va="bottom", fontsize=6.8, color=MUTED, zorder=6)

# Labels above the two markers
a.text(V3_PROBE - 0.9, 11.05,
       f"V3 F1-42 after training\n(final layer) {V3_PROBE:.2f}%",
       ha="right", va="center", fontsize=7.2, color=V3_COLOR,
       linespacing=1.25, zorder=8)
a.text(FINAL_LN + 1.1, 11.05,
       f"Frozen final LN\n{FINAL_LN:.2f}%",
       ha="left", va="center", fontsize=7.2, color=BLUE,
       linespacing=1.25, zorder=8)

handles = [
    Patch(facecolor=PURPLE, alpha=0.86, edgecolor="white",
          label="Frozen Qwen (30 readout positions)"),
    Line2D([0], [0], color=BLUE, lw=1.3, ls=(0, (3.2, 2.2)), marker="o",
           ms=4.2, mec="white", mew=0.8,
           label=f"Frozen final LN ({FINAL_LN:.2f}%)"),
    Line2D([0], [0], color=V3_COLOR, lw=2.1, marker="D", ms=5.0, mec="white",
           mew=0.8, label=f"V3 F1-42 after training ({V3_PROBE:.2f}%)"),
]
a.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.997, 0.72),
         fontsize=6.7, handlelength=1.8, handletextpad=0.55,
         borderaxespad=0.2, labelspacing=0.35)

a.set_xlim(32, 101)
a.set_xticks([40, 50, 60, 70, 80, 90, 100])
a.set_ylim(0, 12.3)
a.set_yticks([0, 2, 4, 6, 8])
a.set_xlabel("Full pinyin accuracy (%)", fontsize=8.2)
a.set_ylabel("Number of frozen-Qwen readout positions", fontsize=8.2)
a.grid(axis="y", color=GRID, lw=0.8)
a.set_axisbelow(True)
a.set_title("Full pinyin probe: frozen Qwen 30 readout positions vs V3 F1-42 "
            "after training", loc="left", fontsize=9.2, fontweight="bold",
            color=INK, pad=7)

note = textwrap.fill(
    "Note: purple bars show the 30 frozen-Qwen readout positions (input "
    "embedding, layers 1–28, final LN; 5-point bins). Blue dashed line: "
    f"frozen final LN {FINAL_LN:.2f}%. Orange solid line and diamond: V3 "
    f"F1-42 pinyin probe after V3 pretraining + F1 local-pinyin fine-tuning, "
    f"{V3_PROBE:.2f}% ({V3_POS:,} test positions; seed 42/43/44 mean). V3 has "
    "only a final-layer retest point; no layer-wise V3 distribution is "
    "available.", width=122)
fig.text(0.012, 0.012, note, fontsize=6.2, color=MUTED, ha="left", va="bottom",
         linespacing=1.3)
fig.get_layout_engine().set(rect=(0, 0.165, 1, 0.835))

save(fig, "data_v3_hist")
print("wrote", OUT / "data_v3_hist.pdf", "and .png")
