#!/usr/bin/env python3
"""Draw the English data_v3_pretrain figure (seven mainline variants).

Self-contained: reads only ../data/v3_pretrain_curves_test.csv and writes
vector PDF + 300 dpi PNG files into ../figs_en/.

Layout: two side-by-side panels.
  (a) Full training trajectories (10 test-PPL points per variant).
  (b) Final-phase zoom on the last 4 evaluation points, with leader-line
      labels at the right so the final ranking is readable.
All visible text is English. Style follows the original report figures:
DejaVu Sans, white background, no top/right spines, muted gridlines,
Type 42 embedded fonts.
"""
from pathlib import Path
import csv
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text as MplText

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE.parent / "figs_en"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style / font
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

INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"

# Seven mainline variants: distinct colour + marker + line style each.
# full keeps purple, text keeps teal, bndw keeps red (same as the
# mainline ranking figure); the mechanism controls get the other colours.
VARIANTS = ["perm", "full", "rf32", "rf64", "rf128", "text", "bndw"]
STYLE = {
    "perm":  dict(color="#2F6FA8", marker="D", ls="-",
                  label="perm (permuted pinyin)"),
    "full":  dict(color="#6B4C9A", marker="o", ls=(0, (5, 2)),
                  label="full (full speech branch)"),
    "rf32":  dict(color="#D9822B", marker="^", ls=(0, (1.2, 1.2)),
                  label="rf32 (receptive field 32)"),
    "rf64":  dict(color="#7A8699", marker="v", ls=(0, (5, 1.5, 1.5, 1.5)),
                  label="rf64 (receptive field 64)"),
    "rf128": dict(color="#8C6D31", marker="P", ls=(0, (2.5, 1.5)),
                  label="rf128 (receptive field 128)"),
    "text":  dict(color="#2E8B84", marker="s", ls=(0, (4, 1.5, 1, 1.5, 1, 1.5)),
                  label="text (no speech branch)"),
    "bndw":  dict(color="#C7544B", marker="X", ls="-",
                  label="bndw (boundary loss weight 0.2)"),
}
EXPECTED_FINAL = {
    "perm": 35.1954, "full": 35.2138, "rf32": 35.2205, "rf64": 35.2245,
    "rf128": 35.2291, "text": 35.2327, "bndw": 35.3250,
}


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


# ---------------------------------------------------------------- load data
with open(DATA / "v3_pretrain_curves_test.csv", newline="",
          encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f) if r["variant"] in VARIANTS]

points = {}
for v in VARIANTS:
    pts = [(int(r["step"]), float(r["ppl"]))
           for r in rows if r["variant"] == v]
    pts.sort()
    assert len(pts) == 10, (v, len(pts))
    points[v] = pts
    ppl = pts[-1][1]
    assert abs(ppl - EXPECTED_FINAL[v]) < 5e-5, (v, ppl, EXPECTED_FINAL[v])

# ---------------------------------------------------------------- figure
fig, (a, b) = plt.subplots(
    1, 2, figsize=(6.9, 3.05), layout="constrained",
    gridspec_kw=dict(width_ratios=[1.0, 1.02]),
)

# (a) Full trajectories
for v in VARIANTS:
    st = STYLE[v]
    xs = [s / 1000.0 for s, _ in points[v]]
    ys = [p for _, p in points[v]]
    a.plot(xs, ys, color=st["color"], lw=1.45, marker=st["marker"],
           ms=3.0, ls=st["ls"], label=st["label"], zorder=3,
           solid_capstyle="round", markeredgewidth=0.7)
    a.scatter([xs[-1]], [ys[-1]], s=26, color=st["color"],
              edgecolor="white", lw=0.8, zorder=5)

a.set_xlim(0.5, 12.3)
a.set_ylim(35.15, 36.05)
a.set_xticks([2, 4, 6, 8, 10, 12])
a.set_yticks([35.2, 35.4, 35.6, 35.8, 36.0])
a.set_xlabel("Training steps (thousands)", fontsize=8.0)
a.set_ylabel("Test PPL (lower is better)", fontsize=8.0)
a.grid(axis="y", color=GRID, lw=0.8)
a.set_axisbelow(True)
a.set_title("(a) Full training trajectories", loc="left", fontsize=8.8,
            fontweight="bold", color=INK, pad=6)
leg = a.legend(loc="upper right", fontsize=6.5, handlelength=2.1,
               handletextpad=0.5, labelspacing=0.34, borderaxespad=0.35)
for line in leg.get_lines():
    line.set_linewidth(1.3)

# (b) Final-phase zoom: last 4 evaluation points
for v in VARIANTS:
    st = STYLE[v]
    xs = [s / 1000.0 for s, _ in points[v][-4:]]
    ys = [p for _, p in points[v][-4:]]
    b.plot(xs, ys, color=st["color"], lw=1.45, marker=st["marker"],
           ms=3.4, ls=st["ls"], zorder=3, solid_capstyle="round",
           markeredgewidth=0.7)
    b.scatter([xs[-1]], [ys[-1]], s=40, color=st["color"],
              edgecolor="white", lw=0.9, zorder=5)

# Right-margin leader-line labels, sorted by final PPL (best on top).
final_sorted = sorted(VARIANTS, key=lambda v: points[v][-1][1])
label_y = [35.158, 35.178, 35.198, 35.218, 35.238, 35.258]
label_x = 12.28
for v, ly in zip(final_sorted, label_y):
    st = STYLE[v]
    fx, fy = points[v][-1][0] / 1000.0, points[v][-1][1]
    b.annotate(f"{v} {fy:.4f}", xy=(fx, fy), xytext=(label_x, ly),
               ha="left", va="center", fontsize=6.2, color=st["color"],
               arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.6,
                               shrinkA=0, shrinkB=3,
                               connectionstyle="arc3,rad=0.0"))
# bndw is well separated; label it right at its endpoint level.
v = "bndw"
st = STYLE[v]
fx, fy = points[v][-1][0] / 1000.0, points[v][-1][1]
b.annotate(f"{v} {fy:.4f}", xy=(fx, fy), xytext=(label_x, 35.325),
           ha="left", va="center", fontsize=6.2, color=st["color"],
           arrowprops=dict(arrowstyle="-", color=st["color"], lw=0.6,
                           shrinkA=0, shrinkB=3))

b.set_xlim(8.05, 13.45)
b.set_ylim(35.14, 35.49)
b.set_xticks([8.294, 9.478, 10.663, 11.848],
             ["8.294", "9.478", "10.663", "11.848"])
b.set_yticks([35.15, 35.20, 35.25, 35.30, 35.35, 35.40, 35.45])
b.tick_params(axis="x", labelsize=7.0)
b.set_xlabel("Training steps (thousands)", fontsize=8.0)
b.set_ylabel("Test PPL (zoom)", fontsize=8.0)
b.grid(axis="y", color=GRID, lw=0.8)
b.set_axisbelow(True)
b.set_title("(b) Final phase (last 4 evals)", loc="left", fontsize=8.8,
            fontweight="bold", color=INK, pad=6)

note = textwrap.fill(
    "Note: seed 42; y-axis is test PPL = exp(loss), 10 evaluation points "
    "(9 intermediate test_loss + final test_nll) per variant; train_window "
    "is not used. Panel (b) zooms the last 4 points; right labels give "
    "final PPL, best to worst.",
    width=128)
fig.text(0.012, 0.012, note, fontsize=6.0, color=MUTED, ha="left",
         va="bottom", linespacing=1.3)
fig.get_layout_engine().set(rect=(0, 0.085, 1, 0.915))

save(fig, "data_v3_pretrain")
print("wrote", OUT / "data_v3_pretrain.pdf", "and .png")
