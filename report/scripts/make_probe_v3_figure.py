#!/usr/bin/env python3
"""Draw the §5.4 retest comparison figure (2×2): frozen Qwen per-layer probes
vs V3 F1-42 final-layer retest points, the pinyin-probe histogram including
the post-training V3 point, and matched direct-prompting bars.

Self-contained: reads only ../data/v3_frozen_probes.csv and
../data/v3_probe_summary.json relative to this script, and writes vector PDF +
300 dpi PNG into ../figs_en/.

All visible text is English. Style follows scripts_en/plots_data_en.py:
DejaVu Sans, white background, blue/red/teal/purple palette, V3 in orange
(#D9822B), no top/right spines, muted gridlines, Type 42 embedded fonts.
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

BLUE, RED, PURPLE, TEAL = "#2F6FA8", "#C7544B", "#6B4C9A", "#2E8B84"
V3_COLOR = "#D9822B"
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- data
probe_rows = sorted(read_csv("v3_frozen_probes.csv"),
                    key=lambda r: int(r["layer_index"]))
assert len(probe_rows) == 30
P_PINYIN = [float(r["pinyin_full_acc"]) for r in probe_rows]
Q_PERMUTED = [float(r["pinyin_permuted_acc"]) for r in probe_rows]
G_BOUNDARY = [float(r["boundary_f1"]) for r in probe_rows]
assert abs(P_PINYIN[1] - 93.78) < 1e-9
assert abs(Q_PERMUTED[1] - 85.30) < 1e-9
assert abs(P_PINYIN[29] - 60.04) < 1e-9
assert abs(Q_PERMUTED[29] - 49.63) < 1e-9
assert abs(G_BOUNDARY[2] - 50.77) < 1e-9
assert abs(G_BOUNDARY[29] - 63.85) < 1e-9

pm = read_json("v3_probe_summary.json")
fq = pm["frozen_qwen"]
v3r = pm["v3_final_model_F1-42_retest"]
PINYIN_REF = float(fq["single_char_lookup_acc"])
BOUNDARY_REF = float(fq["punctuation_rule_f1"])
PY_SELECTED_LAYER = 1
BD_SELECTED_LAYER = 2
FROZEN_FINAL_LN = P_PINYIN[29]
V3_PROBE = float(v3r["pinyin_probe_acc"])
V3_BOUNDARY = float(v3r["boundary_probe_f1"])
V3_PROBE_POS = int(v3r["n_positions"])
V3_BND_POS = int(v3r["boundary_probe_positions"])
assert abs(PINYIN_REF - 99.38) < 1e-9
assert abs(BOUNDARY_REF - 70.05) < 1e-9
assert abs(V3_PROBE - 53.46) < 1e-9
assert abs(V3_BOUNDARY - 64.00) < 1e-9
assert V3_PROBE_POS == 71397 and V3_BND_POS == 73038

# Partial V3 F1-42 direct-prompt retest (results/retest_gen_F1-42.json)
V3_PY_2SHOT = 21.97      # 2455 / 11176
V3_PY_2SHOT_VALID = 11176
V3_BD_0SHOT_ACC = 12.18  # 1418 / 11639
V3_BD_0SHOT_F1 = 21.32   # 0.21319
V3_BD_0SHOT_VALID = 11639
assert abs(round(2455 / V3_PY_2SHOT_VALID * 100, 2) - V3_PY_2SHOT) < 0.01
assert abs(round(1418 / V3_BD_0SHOT_VALID * 100, 2) - V3_BD_0SHOT_ACC) < 0.01
assert abs(round(0.21319407111588973 * 100, 2) - V3_BD_0SHOT_F1) < 0.01
FROZEN_PY_2SHOT = float(fq["direct_question_two_shot_acc"])
FROZEN_BD_0SHOT_F1 = float(fq["direct_question_zero_shot_boundary_f1"])
assert abs(FROZEN_PY_2SHOT - 25.05) < 1e-9
assert abs(FROZEN_BD_0SHOT_F1 - 19.96) < 1e-9


def panel(ax, tag, title, ylabel=None, title_size=8.4):
    ax.set_title(f"{tag}  {title}", loc="left", fontsize=title_size,
                 fontweight="bold", color=INK, pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7.6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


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


fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8), layout="constrained")
a, b = axes[0]
c, d = axes[1]
x = np.arange(30)
xt = [0, 7, 14, 21, 29]
xl = ["Embed", "7", "14", "21", "Final LN"]

# ---------------------------------------------------------------- (a) pinyin
a.plot(x, P_PINYIN, color=BLUE, lw=1.45, zorder=2, label="Real pinyin")
a.scatter(x, P_PINYIN, s=8, color=BLUE, zorder=3)
a.plot(x, Q_PERMUTED, color=TEAL, lw=1.35, ls=(0, (4, 2)), zorder=2,
       label="Permuted pinyin")
a.scatter(x, Q_PERMUTED, s=5.5, color=TEAL, zorder=3)
a.axhline(PINYIN_REF, color=PURPLE, lw=1.1, ls=(0, (5, 3)), zorder=1)
a.text(29.6, PINYIN_REF + 1.4, f"Single-char lookup {PINYIN_REF:.2f}",
       ha="right", va="bottom", fontsize=6.8, color=PURPLE)

a.scatter([PY_SELECTED_LAYER], [P_PINYIN[PY_SELECTED_LAYER]], s=50,
          color=BLUE, edgecolor="white", lw=1.2, zorder=5)
a.annotate(f"Layer 1: {P_PINYIN[PY_SELECTED_LAYER]:.2f}",
           xy=(PY_SELECTED_LAYER, P_PINYIN[PY_SELECTED_LAYER]),
           xytext=(4.8, 93.0), fontsize=6.9, color=BLUE,
           arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkB=3))

a.scatter([29], [V3_PROBE], s=46, color=V3_COLOR, marker="D",
          edgecolor="white", lw=1.0, zorder=6)
a.annotate(f"V3 F1-42 {V3_PROBE:.2f}\n(final layer)",
           xy=(29, V3_PROBE), xytext=(27.9, 81.0),
           fontsize=6.6, color=V3_COLOR, ha="right", va="center", zorder=8,
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                     alpha=0.85),
           arrowprops=dict(arrowstyle="-", color=V3_COLOR, lw=0.75,
                           shrinkA=2, shrinkB=4))

panel(a, "(a)", "Per-layer full pinyin accuracy (%)")
a.set_xticks(xt, xl, fontsize=7.2)
a.set_xlim(-1.3, 30.3)
a.set_ylim(30, 108)
a.set_yticks([40, 60, 80, 100])
a.tick_params(axis="y", labelsize=7.2)
a.legend(loc="lower left", fontsize=6.5, handlelength=1.8,
         borderaxespad=0.3, labelspacing=0.3)

# ---------------------------------------------------------------- (b) boundary
b.plot(x, G_BOUNDARY, color=RED, lw=1.45, zorder=2)
b.scatter(x, G_BOUNDARY, s=8, color=RED, zorder=3)
b.axhline(BOUNDARY_REF, color=PURPLE, lw=1.1, ls=(0, (5, 3)), zorder=1)
b.text(0.3, BOUNDARY_REF + 1.3, f"Punctuation rule {BOUNDARY_REF:.2f}",
       ha="left", va="bottom", fontsize=6.8, color=PURPLE)
b.scatter([BD_SELECTED_LAYER], [G_BOUNDARY[BD_SELECTED_LAYER]], s=50,
          color=RED, edgecolor="white", lw=1.2, zorder=5)
b.annotate(f"Layer 2: {G_BOUNDARY[BD_SELECTED_LAYER]:.2f}",
           xy=(BD_SELECTED_LAYER, G_BOUNDARY[BD_SELECTED_LAYER]),
           xytext=(4.8, 42.5), fontsize=6.9, color=RED,
           arrowprops=dict(arrowstyle="-", color=RED, lw=0.7, shrinkB=3))

# x-offset from the frozen final LN (63.85) so both markers stay visible
b.scatter([30.4], [V3_BOUNDARY], s=46, color=V3_COLOR, marker="D",
          edgecolor="white", lw=1.0, zorder=6)
b.annotate(f"V3 F1-42 {V3_BOUNDARY:.2f}\n(final layer)",
           xy=(30.4, V3_BOUNDARY), xytext=(30.9, 78.0),
           fontsize=6.6, color=V3_COLOR, ha="right", va="center", zorder=8,
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                     alpha=0.85),
           arrowprops=dict(arrowstyle="-", color=V3_COLOR, lw=0.75,
                           shrinkA=2, shrinkB=4))

panel(b, "(b)", "Per-layer strong-boundary F1 (%)")
b.set_xticks(xt, xl, fontsize=7.2)
b.set_xlim(-1.3, 31.6)
b.set_ylim(27, 84)
b.set_yticks([30, 40, 50, 60, 70, 80])
b.tick_params(axis="y", labelsize=7.2)

# ---------------------------------------------------------------- (c) histogram
bins = np.arange(35, 101, 5)
c.hist(P_PINYIN, bins=bins, color=PURPLE, alpha=0.86, edgecolor="white",
       linewidth=0.8, zorder=2)
Y_MARK = 9.6
c.vlines(FROZEN_FINAL_LN, 0, Y_MARK, color=BLUE, lw=1.2,
         ls=(0, (3.2, 2.2)), zorder=3)
c.scatter([FROZEN_FINAL_LN], [Y_MARK], marker="o", s=30, color=BLUE,
          edgecolor="white", lw=0.8, zorder=6)
c.vlines(V3_PROBE, 0, Y_MARK, color=V3_COLOR, lw=2.0, zorder=4)
c.scatter([V3_PROBE], [Y_MARK], marker="D", s=44, color=V3_COLOR,
          edgecolor="white", lw=0.95, zorder=7)
c.text(V3_PROBE - 0.9, 10.85,
       f"V3 F1-42\n{V3_PROBE:.2f}%",
       ha="right", va="center", fontsize=6.6, color=V3_COLOR,
       linespacing=1.25, zorder=8)
c.text(FROZEN_FINAL_LN + 1.0, 10.85,
       f"Frozen final LN\n{FROZEN_FINAL_LN:.2f}%",
       ha="left", va="center", fontsize=6.6, color=BLUE,
       linespacing=1.25, zorder=8)

handles_c = [
    Patch(facecolor=PURPLE, alpha=0.86, edgecolor="white",
          label="Frozen Qwen (30)"),
    Line2D([0], [0], color=V3_COLOR, lw=2.0, marker="D", ms=4.2,
           mec="white", mew=0.8, label="V3 F1-42 (after training)"),
]
c.legend(handles=handles_c, loc="center right", bbox_to_anchor=(0.997, 0.45),
         fontsize=5.8, handlelength=1.1, handletextpad=0.35,
         borderaxespad=0.15, labelspacing=0.3)

panel(c, "(c)", "Pinyin accuracy distribution", title_size=8.4)
c.set_xlim(32, 101)
c.set_xticks([40, 50, 60, 70, 80, 90, 100])
c.set_ylim(0, 12.4)
c.set_yticks([0, 2, 4, 6, 8])
c.tick_params(axis="both", labelsize=7.0)
c.set_xlabel("Full pinyin accuracy (%)", fontsize=7.8)
c.set_ylabel("Number of readout positions", fontsize=7.6)

# ---------------------------------------------------------------- (d) prompting
groups = np.arange(2)
w = 0.34
frozen_vals = [FROZEN_PY_2SHOT, FROZEN_BD_0SHOT_F1]
v3_vals = [V3_PY_2SHOT, V3_BD_0SHOT_F1]
d.bar(groups - w / 2, frozen_vals, width=w, color=BLUE, zorder=2,
      label="Frozen Qwen")
d.bar(groups + w / 2, v3_vals, width=w, color=V3_COLOR, zorder=2,
      label="V3 F1-42")
for i in range(2):
    d.text(groups[i] - w / 2, frozen_vals[i] + 0.65, f"{frozen_vals[i]:.2f}",
           ha="center", va="bottom", fontsize=6.6, color=INK)
    d.text(groups[i] + w / 2, v3_vals[i] + 0.65, f"{v3_vals[i]:.2f}",
           ha="center", va="bottom", fontsize=6.6, color=INK)
panel(d, "(d)", "Direct prompting (matched)")
d.set_xticks(groups, ["Pinyin 2-shot\naccuracy", "Boundary 0-shot\nF1"],
             fontsize=7.0)
d.set_xlim(-0.55, 1.55)
d.set_ylim(0, 32.5)
d.set_yticks([0, 10, 20, 30])
d.tick_params(axis="y", labelsize=7.2)
d.set_ylabel("Percentage (%)", fontsize=7.6)
d.legend(loc="upper right", fontsize=6.4, handlelength=1.1,
         handletextpad=0.35, labelspacing=0.3, borderaxespad=0.2)

# ---------------------------------------------------------------- footnote
note = textwrap.fill(
    "Note: Frozen Qwen (blue) = base model before V3 pretraining; V3 F1-42 "
    "(orange) = Qwen after V3 pretraining + F1 local-pinyin fine-tuning. "
    "Diamonds mark V3 final-layer retest points: pinyin probe "
    f"{V3_PROBE:.2f}% ({V3_PROBE_POS:,} test positions; seed 42/43/44 mean) "
    f"and boundary probe {V3_BOUNDARY:.2f}% F1 ({V3_BND_POS:,} positions; "
    "seed mean; x-offset in (b) for visibility). V3 has only final-layer "
    "retest points; layer-wise V3 curves are not yet available. "
    "Direct-prompt V3 is partial: pinyin 2-shot "
    f"{V3_PY_2SHOT:.2f}% (valid {V3_PY_2SHOT_VALID:,}) and boundary 0-shot "
    f"F1 {V3_BD_0SHOT_F1:.2f}% (accuracy {V3_BD_0SHOT_ACC:.2f}%, valid "
    f"{V3_BD_0SHOT_VALID:,}); other conditions are pending.", width=152)
fig.text(0.012, 0.012, note, fontsize=5.9, color=MUTED, ha="left", va="bottom",
         linespacing=1.3)
fig.get_layout_engine().set(rect=(0, 0.145, 1, 0.855))

save(fig, "probe_knowledge_v3")
print("wrote", OUT / "probe_knowledge_v3.pdf", "and .png")
