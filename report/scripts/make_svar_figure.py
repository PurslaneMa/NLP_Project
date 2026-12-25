#!/usr/bin/env python3
"""Draw the Svar fine-tuning figure (five variants from the full-42 checkpoint).

Self-contained: reads only ../data/*.csv relative to this script, and writes
vector PDF + 300 dpi PNG into ../figs_en/ (data_v3_svar.pdf / .png).

Variants: Sfull, Srand, Srf32, Srf64, Srf128 (Snobnd and Sperm excluded).
Style follows scripts_en/plots_data_en.py: DejaVu Sans, white background,
blue/red/purple/teal palette, no top/right spines, muted gridlines, Type 42
fonts. Every visible text element is English.
"""
from pathlib import Path
import csv
import textwrap

import numpy as np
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

BLUE, RED, PURPLE, TEAL = "#2F6FA8", "#C7544B", "#6B4C9A", "#2E8B84"
ORANGE = "#C9894A"
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"


def add_note(fig, text, width=100, bottom=0.11, fontsize=6.2):
    fig.text(0.012, 0.012, textwrap.fill(text, width=width),
             fontsize=fontsize, color=MUTED, ha="left", va="bottom",
             linespacing=1.3)
    fig.get_layout_engine().set(rect=(0.008, bottom, 0.984, 1 - bottom))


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


def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- load data
KEEP = ["Sfull", "Srand", "Srf32", "Srf64", "Srf128"]
SVAR_EXPECTED = {"Sfull": 35.1620, "Srand": 35.1664, "Srf32": 35.1691,
                 "Srf64": 35.1570, "Srf128": 35.1578}

svar_points = {}
for r in read_csv("v3_svar_curves_test.csv"):
    if r["variant"] not in KEEP:
        continue
    if r["metric"] not in ("test_loss", "test_nll"):
        continue
    svar_points.setdefault(r["variant"], []).append({
        "step": int(r["step"]),
        "metric": r["metric"],
        "loss": float(r["loss"]),
        "ppl": float(r["ppl"]),
    })
for v in list(svar_points):
    pts = sorted(svar_points[v], key=lambda x: x["step"])
    assert len(pts) == 10 and pts[-1]["metric"] == "test_nll", v
    svar_points[v] = pts
assert set(svar_points) == set(KEEP)
for v, exp in SVAR_EXPECTED.items():
    assert abs(svar_points[v][-1]["ppl"] - exp) < 1e-6, v

# full pretraining baseline (seed 42), from the pretraining-curve CSV
full_pts = [r for r in read_csv("v3_pretrain_curves_test.csv")
            if r["variant"] == "full" and r["metric"] == "test_nll"]
assert len(full_pts) == 1
FULL_BASELINE = float(full_pts[0]["ppl"])
assert abs(FULL_BASELINE - 35.2138) < 1e-6


# ---------------------------------------------------------------- figure
def fig_svar():
    # ascending final PPL, best at the top of panel (a)
    svar_order = sorted(KEEP, key=lambda v: svar_points[v][-1]["ppl"])
    svar_label = {
        "Sfull": "Sfull\n(stress 0.05 + local pinyin 0.1)",
        "Srand": "Srand\n(random stress 0.05)",
        "Srf32": "Srf32\n(RF32 fine-tune)",
        "Srf64": "Srf64\n(RF64 fine-tune)",
        "Srf128": "Srf128\n(RF128 fine-tune)",
    }
    # markers and colours for panel (b); same semantic grouping in panel (a):
    # red/orange = speech-objective variants, teal = RF fine-tune controls
    style = {
        "Sfull": dict(color=RED, marker="o", ms=3.0),
        "Srand": dict(color=ORANGE, marker="s", ms=3.0),
        "Srf32": dict(color=TEAL, marker="^", ms=3.2),
        "Srf64": dict(color=BLUE, marker="D", ms=2.8),
        "Srf128": dict(color=PURPLE, marker="v", ms=3.2),
    }
    bar_col = {
        "Sfull": RED, "Srand": ORANGE,
        "Srf32": TEAL, "Srf64": TEAL, "Srf128": TEAL,
    }

    svar_final = {v: svar_points[v][-1]["ppl"] for v in svar_order}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.1), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.18, 1.05]))
    ys = np.arange(len(svar_order))[::-1]
    svals = [svar_final[v] for v in svar_order]
    scols = [bar_col[v] for v in svar_order]

    xlo, xhi = 35.150, 35.222
    a.hlines(ys, xlo, svals, color="#D6DEE8", lw=1.6, zorder=1)
    a.scatter(svals, ys, s=48, color=scols, edgecolor="white", lw=1.0,
              zorder=3)
    for yi, val in zip(ys, svals):
        a.text(val + 0.0012, yi, f"{val:.4f}", va="center", ha="left",
               fontsize=6.7, color=INK)
    a.axvline(FULL_BASELINE, color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=0)
    a.text(FULL_BASELINE - 0.0008, ys[0] + 0.65,
           f"full baseline\n{FULL_BASELINE:.4f}",
           ha="right", va="top", fontsize=6.0, color=MUTED)
    a.set_yticks(ys, [svar_label[v] for v in svar_order], fontsize=6.0)
    a.set_ylim(-0.6, len(svar_order) - 0.4 + 0.55)
    a.set_xlim(xlo, xhi)
    a.set_xticks([35.16, 35.18, 35.20, 35.22])
    a.set_xlabel("Final test PPL (lower is better)", fontsize=7.8)
    a.grid(axis="x", color=GRID, lw=0.7)
    a.set_axisbelow(True)
    a.set_title("(a) Svar final test PPL (seed 42)", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    ymin, ymax = np.inf, -np.inf
    for v in svar_order:
        pts = svar_points[v]
        xs = [p["step"] / 1000.0 for p in pts]
        yv = [p["ppl"] for p in pts]
        ymin = min(ymin, min(yv))
        ymax = max(ymax, max(yv))
        st = style[v]
        b.plot(xs, yv, color=st["color"], lw=1.35, marker=st["marker"],
               ms=st["ms"], alpha=0.90, label=v, zorder=2,
               solid_capstyle="round", markeredgecolor="white",
               markeredgewidth=0.5)
        b.scatter([xs[-1]], [yv[-1]], s=34, color=st["color"],
                  marker=st["marker"], edgecolor="white", lw=0.8, zorder=4)
    b.set_xlim(0, 12.9)
    b.set_ylim(ymin - 0.005, ymax + 0.017)
    b.set_xticks([0, 2, 4, 6, 8, 10, 12])
    b.set_yticks([35.16, 35.18, 35.20, 35.22, 35.24])
    b.set_xlabel("Training steps (thousands)", fontsize=7.8)
    b.set_ylabel("Test PPL", fontsize=7.8)
    b.grid(axis="y", color=GRID, lw=0.7)
    b.set_axisbelow(True)
    b.set_title("(b) Svar PPL trajectories", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3,
             fontsize=5.9, handlelength=1.4, columnspacing=1.0,
             borderaxespad=0.2, frameon=False)
    add_note(fig,
             "Note: Five variants fine-tuned from the full-42 checkpoint "
             "(seed 42); dashed line: full pretraining baseline "
             f"{FULL_BASELINE:.4f}.",
             width=116, bottom=0.10, fontsize=5.8)
    save(fig, "data_v3_svar")


if __name__ == "__main__":
    fig_svar()
    print("wrote", OUT / "data_v3_svar.pdf", OUT / "data_v3_svar.png")
