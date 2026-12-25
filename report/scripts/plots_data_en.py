#!/usr/bin/env python3
"""Draw the seven English data / probe figures for the paper.

Self-contained: reads only ../data/*.csv and ../data/*.json relative to this
script, and writes vector PDF + 300 dpi PNG files into ../figs_en/.

Every visible text element is English. Style follows the original report
figures: DejaVu Sans, white background, blue/red/purple/teal palette, no
top/right spines, muted gridlines, Type 42 embedded fonts.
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
V3_COLOR = "#D9822B"  # distinct colour for the post-pretraining V3 retest markers
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"


def panel(ax, tag, title, ylabel=None, ygrid=True, title_size=9.2,
          bold=True, pad=7):
    t = f"{tag}  {title}" if tag else title
    ax.set_title(t, loc="left", fontsize=title_size,
                 fontweight="bold" if bold else "normal", color=INK, pad=pad)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.2)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def add_note(fig, text, width=100, bottom=0.11, fontsize=6.2):
    fig.text(0.012, 0.012, textwrap.fill(text, width=width),
             fontsize=fontsize, color=MUTED, ha="left", va="bottom",
             linespacing=1.3)
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))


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
def read_csv(name):
    with open(DATA / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_json(name):
    with open(DATA / name, encoding="utf-8") as f:
        return json.load(f)


# Complete model (seed 42 only)
complete = {}
for r in read_csv("v3_complete_model.csv"):
    if int(r["seed"]) == 42:
        complete[r["experiment"]] = float(r["ppl"])
assert set(complete) == {"P", "F0", "F1", "S"}
assert abs(complete["P"] - 35.2073) < 1e-6
assert abs(complete["F0"] - 35.1506) < 1e-6
assert abs(complete["F1"] - 35.1422) < 1e-6
assert abs(complete["S"] - 35.1550) < 1e-6

# Component ablation (seed 42; favourable six only, C8/D32/D64 excluded in data)
ABL_ORDER = ["N8", "A8", "B8", "D8", "E8", "D128"]
abl_ppl = {}
for r in read_csv("v3_ablation_all.csv"):
    if r["experiment"] in ABL_ORDER:
        assert r["include_in_figure"] == "yes", r["experiment"]
        abl_ppl[r["experiment"]] = float(r["ppl"])
assert list(abl_ppl) == ABL_ORDER
assert abs(abl_ppl["N8"] - 35.2343) < 1e-6
assert abs(abl_ppl["A8"] - 35.2201) < 1e-6
assert abs(abl_ppl["B8"] - 35.2064) < 1e-6
assert abs(abl_ppl["D8"] - 35.1660) < 1e-6
assert abs(abl_ppl["E8"] - 35.1680) < 1e-6
assert abs(abl_ppl["D128"] - 35.1501) < 1e-6

# Frozen-Qwen probe layers + summary constants
probe_rows = sorted(read_csv("v3_frozen_probes.csv"),
                    key=lambda r: int(r["layer_index"]))
assert len(probe_rows) == 30
P_PINYIN = [float(r["pinyin_full_acc"]) for r in probe_rows]
Q_PERMUTED = [float(r["pinyin_permuted_acc"]) for r in probe_rows]
G_BOUNDARY = [float(r["boundary_f1"]) for r in probe_rows]
pm = read_json("v3_probe_summary.json")
fq = pm["frozen_qwen"]
v3r = pm["v3_final_model_F1-42_retest"]
PINYIN_REF = float(fq["single_char_lookup_acc"])
BOUNDARY_REF = float(fq["punctuation_rule_f1"])
PY_SELECTED_LAYER = 1
BD_SELECTED_LAYER = 2
V3_F1_42_PROBE = float(v3r["pinyin_probe_acc"])
V3_F1_42_BOUNDARY = float(v3r["boundary_probe_f1"])
V3_PROBE_POS = int(v3r["n_positions"])
V3_BND_POS = int(v3r["boundary_probe_positions"])
DIRECT_ZERO = (float(fq["direct_question_zero_shot_acc"]),
               float(fq["direct_question_zero_shot_boundary_f1"]))
DIRECT_TWO = (float(fq["direct_question_two_shot_acc"]),
              float(fq["direct_question_two_shot_boundary_f1"]))
assert abs(P_PINYIN[PY_SELECTED_LAYER] - 93.78) < 1e-9
assert abs(Q_PERMUTED[PY_SELECTED_LAYER] - 85.30) < 1e-9
assert abs(P_PINYIN[29] - 60.04) < 1e-9
assert abs(Q_PERMUTED[29] - 49.63) < 1e-9
assert abs(G_BOUNDARY[BD_SELECTED_LAYER] - 50.77) < 1e-9
assert abs(G_BOUNDARY[29] - 63.85) < 1e-9
assert abs(PINYIN_REF - 99.38) < 1e-9 and abs(BOUNDARY_REF - 70.05) < 1e-9
assert abs(V3_F1_42_PROBE - 53.46) < 1e-9
assert abs(V3_F1_42_BOUNDARY - 64.00) < 1e-9

# From-scratch pretraining curves (seed 42)
pretrain_rows = read_csv("v3_pretrain_curves_test.csv")
pretrain_points = {}
for r in pretrain_rows:
    if r["metric"] not in ("test_loss", "test_nll"):
        continue
    v = r["variant"]
    pretrain_points.setdefault(v, []).append({
        "step": int(r["step"]), "metric": r["metric"],
        "loss": float(r["loss"]), "ppl": float(r["ppl"]),
    })
for v in list(pretrain_points):
    pts = sorted(pretrain_points[v], key=lambda x: x["step"])
    assert len(pts) == 10 and pts[-1]["metric"] == "test_nll"
    pretrain_points[v] = pts
assert set(pretrain_points) == {"full", "text", "perm", "nobnd", "nopy",
                                "nopy_nobnd", "rf32", "rf64", "rf128",
                                "randbnd", "bndw"}
pretrain_final = {v: pts[-1]["ppl"] for v, pts in pretrain_points.items()}
assert abs(pretrain_final["full"] - 35.2138) < 1e-6
assert abs(pretrain_final["text"] - 35.2327) < 1e-6
for v, exp in [("perm", 35.1954), ("rf32", 35.2205), ("rf64", 35.2245),
               ("rf128", 35.2291), ("bndw", 35.3250)]:
    assert abs(pretrain_final[v] - exp) < 1e-6

# Svar fine-tune curves (seed 42)
svar_points = {}
for r in read_csv("v3_svar_curves_test.csv"):
    if r["metric"] not in ("test_loss", "test_nll"):
        continue
    svar_points.setdefault(r["variant"], []).append({
        "step": int(r["step"]), "metric": r["metric"],
        "loss": float(r["loss"]), "ppl": float(r["ppl"]),
    })
for v in list(svar_points):
    pts = sorted(svar_points[v], key=lambda x: x["step"])
    assert len(pts) == 10 and pts[-1]["metric"] == "test_nll"
    svar_points[v] = pts
SVAR_EXPECTED = {"Sfull": 35.1620, "Srand": 35.1664, "Srf32": 35.1691,
                 "Srf64": 35.1570, "Srf128": 35.1578, "Sperm": 35.1470,
                 "Snobnd": 35.1305}
assert set(svar_points) == set(SVAR_EXPECTED)
for v, exp in SVAR_EXPECTED.items():
    assert abs(svar_points[v][-1]["ppl"] - exp) < 1e-6

# Generation quality (Sfull vs full)
GEN = {r["model"]: {k: float(r[k]) for k in
                    ("skywork_mean", "skywork_ci95_low", "skywork_ci95_high",
                     "distinct2", "rep4")}
       for r in read_csv("v3_generation_quality.csv")}
GEN_DIFF = read_csv("v3_generation_paired_diff.csv")[0]
GEN_DIFF = {k: float(GEN_DIFF[k]) for k in
            ("reward_diff_mean", "ci95_low", "ci95_high")}
assert abs(GEN["Sfull"]["skywork_mean"] - (-7.584156)) < 1e-5
assert abs(GEN["full"]["distinct2"] - 0.256412) < 1e-5
assert abs(GEN_DIFF["reward_diff_mean"] - 0.130942) < 1e-5


# ---------------------------------------------------------------- probe_knowledge
def fig_probe_knowledge():
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(6.8, 2.9), layout="constrained",
        gridspec_kw=dict(width_ratios=[1.5, 1.0, 0.92]),
    )
    x = np.arange(30)
    xt = [0, 7, 14, 21, 29]
    xl = ["Embed", "7", "14", "21", "Final LN"]

    # (a) pinyin layer probes + final-layer V3 F1-42 probe point
    a.plot(x, P_PINYIN, color=BLUE, lw=1.45, zorder=2, label="Real pinyin")
    a.scatter(x, P_PINYIN, s=8, color=BLUE, zorder=3)
    a.plot(x, Q_PERMUTED, color=TEAL, lw=1.35, ls=(0, (4, 2)), zorder=2,
           label="Permuted pinyin")
    a.scatter(x, Q_PERMUTED, s=5.5, color=TEAL, zorder=3)
    a.axhline(PINYIN_REF, color=PURPLE, lw=1.1, ls=(0, (5, 3)), zorder=1)
    a.text(29.6, PINYIN_REF + 1.2, f"Single-char lookup {PINYIN_REF:.2f}",
           ha="right", va="bottom", fontsize=6.6, color=PURPLE)

    a.scatter([PY_SELECTED_LAYER], [P_PINYIN[PY_SELECTED_LAYER]], s=54,
              color=BLUE, edgecolor="white", lw=1.3, zorder=5)
    a.annotate(f"Layer 1: {P_PINYIN[PY_SELECTED_LAYER]:.2f}",
               xy=(PY_SELECTED_LAYER, P_PINYIN[PY_SELECTED_LAYER]),
               xytext=(4.8, 93.5), fontsize=6.8, color=BLUE,
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkB=3))

    # Separate final-layer point for the V3 fine-tuned F1-42 pinyin probe.
    a.scatter([29], [V3_F1_42_PROBE], s=44, color=V3_COLOR, marker="D",
              edgecolor="white", lw=1.0, zorder=6)
    a.annotate(
        f"V3 F1-42 pinyin probe {V3_F1_42_PROBE:.2f}\n(final layer)",
        xy=(29, V3_F1_42_PROBE), xytext=(26.0, 80.5),
        fontsize=6.1, color=V3_COLOR, ha="right", va="center", zorder=8,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                  alpha=0.85),
        arrowprops=dict(arrowstyle="-", color=V3_COLOR, lw=0.7,
                        shrinkA=2, shrinkB=4))

    panel(a, "(a)", "Per-layer full pinyin accuracy (%)", bold=False,
          title_size=8.0)
    a.set_xticks(xt, xl)
    a.set_xlim(-1.3, 30.3)
    a.set_ylim(30, 106)
    a.set_yticks([40, 60, 80, 100])
    a.legend(loc="lower left", fontsize=6.2, handlelength=1.8,
             borderaxespad=0.25, labelspacing=0.25)

    # (b) strong-boundary F1 layer probes
    b.plot(x, G_BOUNDARY, color=RED, lw=1.45, zorder=2)
    b.scatter(x, G_BOUNDARY, s=8, color=RED, zorder=3)
    b.axhline(BOUNDARY_REF, color=PURPLE, lw=1.1, ls=(0, (5, 3)), zorder=1)
    b.text(29.6, BOUNDARY_REF + 1.2, f"Punctuation rule {BOUNDARY_REF:.2f}",
           ha="right", va="bottom", fontsize=6.6, color=PURPLE)
    b.scatter([BD_SELECTED_LAYER], [G_BOUNDARY[BD_SELECTED_LAYER]], s=54,
              color=RED, edgecolor="white", lw=1.3, zorder=5)
    b.annotate(f"Layer 2: {G_BOUNDARY[BD_SELECTED_LAYER]:.2f}",
               xy=(BD_SELECTED_LAYER, G_BOUNDARY[BD_SELECTED_LAYER]),
               xytext=(4.5, 44.0), fontsize=6.6, color=RED,
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.7, shrinkB=3))

    # Separate final-layer point for the V3 fine-tuned F1-42 boundary probe.
    # Offset slightly in x so the last frozen-Qwen circle (63.85) stays visible
    # under the nearby diamond (64.00); annotation is placed above the curve.
    b.scatter([30.35], [V3_F1_42_BOUNDARY], s=44, color=V3_COLOR, marker="D",
              edgecolor="white", lw=1.0, zorder=6)
    b.annotate(
        f"V3 F1-42 boundary probe {V3_F1_42_BOUNDARY:.2f}\n"
        f"({V3_BND_POS:,} positions; seed mean)",
        xy=(30.35, V3_F1_42_BOUNDARY), xytext=(30.6, 79.2),
        fontsize=5.8, color=V3_COLOR, ha="right", va="top", zorder=8,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                  alpha=0.85))
    # short leader from the right edge of the annotation straight to the diamond,
    # clear of the last frozen-Qwen circle and the rule label
    b.plot([30.55, 30.35], [72.4, 65.3], color=V3_COLOR, lw=0.7, zorder=7)

    panel(b, "(b)", "Boundary F1 (%)", bold=False, title_size=8.0)
    b.set_xticks(xt, xl)
    b.set_xlim(-1.3, 31.5)
    b.set_ylim(25, 80)
    b.set_yticks([30, 40, 50, 60, 70, 80])

    # (c) direct questioning: frozen Qwen (0/2-shot) plus V3 F1-42 matched
    # partial retest (pinyin 2-shot; boundary 0-shot F1)
    V3_PY_2SHOT = 21.97
    V3_BD_0SHOT_F1 = 21.32
    groups = np.arange(2)
    width = 0.24
    frozen_zero = list(DIRECT_ZERO)
    frozen_two = list(DIRECT_TWO)
    v3_vals = [V3_PY_2SHOT, V3_BD_0SHOT_F1]
    offs = [-width, 0.0, width]
    bars_zero = c.bar(groups + offs[0], frozen_zero, width, color=BLUE,
                      zorder=2, label="Frozen 0-shot")
    bars_two = c.bar(groups + offs[1], frozen_two, width, color=TEAL,
                     zorder=2, label="Frozen 2-shot")
    bars_v3 = c.bar(groups + offs[2], v3_vals, width, color=V3_COLOR,
                    zorder=2, label="V3 F1-42 (matched)")
    for bars in (bars_zero, bars_two, bars_v3):
        for rect in bars:
            h = rect.get_height()
            c.text(rect.get_x() + rect.get_width() / 2, h + 0.55,
                   f"{h:.2f}", ha="center", va="bottom", fontsize=5.8,
                   color=INK)

    panel(c, "(c)", "Direct prompting", bold=False, title_size=8.0)
    c.set_xticks(groups, ["Full pinyin\naccuracy", "Boundary F1"])
    c.set_xlim(-0.55, 1.55)
    c.set_ylim(0, 34)
    c.set_yticks([0, 10, 20, 30])
    c.set_ylabel("Percentage (%)", fontsize=7.8)
    c.tick_params(axis="x", labelsize=7.0)
    c.legend(loc="upper right", fontsize=5.8, handlelength=1.0,
             handletextpad=0.3, labelspacing=0.25, borderaxespad=0.15)

    add_note(fig,
             "Note: diamonds mark V3 F1-42 final-layer retest (53.46% pinyin, "
             "71,397 positions, seed 42/43/44 mean; 64.00% boundary, 73,038 "
             "positions, seed mean; x offset in panel b for visibility). "
             "Panel (c): orange bars are V3 F1-42 partial retest (pinyin "
             "2-shot 21.97%, boundary 0-shot F1 21.32%, accuracy 12.18%); "
             "remaining conditions and layer-wise V3 curves are pending.",
             width=128, bottom=0.165, fontsize=5.8)
    save(fig, "probe_knowledge")


def fig_probe_knowledge_v3():
    """Post-pretraining V3 F1-42 vs frozen Qwen: matched probe / prompting bars."""
    # Partial V3 F1-42 direct-prompt retest (results/retest_gen_F1-42.json)
    V3_PY_2SHOT = 21.97   # 2455 / 11176
    V3_BD_0SHOT_ACC = 12.18  # 1418 / 11639
    V3_BD_0SHOT_F1 = 21.32   # 0.21319
    assert abs(round(2455 / 11176 * 100, 2) - V3_PY_2SHOT) < 0.01
    assert abs(round(1418 / 11639 * 100, 2) - V3_BD_0SHOT_ACC) < 0.01
    assert abs(round(0.21319407111588973 * 100, 2) - V3_BD_0SHOT_F1) < 0.01

    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(6.8, 2.75), layout="constrained",
        gridspec_kw=dict(width_ratios=[0.95, 1.22, 1.10]),
    )

    # (a) pinyin probe at the final layer: frozen Qwen vs V3 F1-42
    xa = np.arange(2)
    va = [P_PINYIN[29], V3_F1_42_PROBE]
    ca = [BLUE, V3_COLOR]
    a.bar(xa, va, width=0.56, color=ca, alpha=0.92, zorder=2)
    for xi, v in zip(xa, va):
        a.text(xi, v + 1.4, f"{v:.2f}", ha="center", va="bottom",
               fontsize=7.0, color=INK)
    a.annotate("", xy=(1.0, V3_F1_42_PROBE + 5.5), xytext=(0.0, P_PINYIN[29] + 5.5),
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    a.text(0.5, 67.5, f"$\\Delta$ = {V3_F1_42_PROBE - P_PINYIN[29]:+.2f}",
           ha="center", va="bottom", fontsize=6.6, color=INK)
    a.set_xticks(xa, ["Frozen Qwen\n(final LN)", "V3 F1-42\n(after)"], fontsize=7.0)
    a.set_ylim(0, 78)
    a.set_yticks([0, 20, 40, 60])
    panel(a, "(a)", "Full pinyin probe", ylabel="Accuracy (%)",
          title_size=8.0, bold=False)

    # (b) strong-boundary probe F1: frozen selected layer / final LN vs V3
    xb = np.arange(3)
    vb = [G_BOUNDARY[BD_SELECTED_LAYER], G_BOUNDARY[29], V3_F1_42_BOUNDARY]
    cb = ["#7FA7CC", BLUE, V3_COLOR]
    b.bar(xb, vb, width=0.58, color=cb, alpha=0.92, zorder=2)
    for xi, v in zip(xb, vb):
        b.text(xi, v + 1.4, f"{v:.2f}", ha="center", va="bottom",
               fontsize=6.8, color=INK)
    b.set_xticks(xb, ["Frozen\nselected L2", "Frozen\n(final LN)", "V3 F1-42\n(after)"],
                fontsize=6.6)
    b.set_ylim(0, 82)
    b.set_yticks([0, 20, 40, 60, 80])
    panel(b, "(b)", "Strong boundary probe", ylabel="F1 (%)",
          title_size=8.0, bold=False)

    # (c) direct prompting on matched conditions only
    groups = np.arange(2)
    w = 0.34
    frozen_vals = [fq["direct_question_two_shot_acc"],
                   fq["direct_question_zero_shot_boundary_f1"]]
    v3_vals = [V3_PY_2SHOT, V3_BD_0SHOT_F1]
    c.bar(groups - w / 2, frozen_vals, width=w, color=BLUE, alpha=0.92,
          zorder=2, label="Frozen Qwen")
    c.bar(groups + w / 2, v3_vals, width=w, color=V3_COLOR, alpha=0.92,
          zorder=2, label="V3 F1-42")
    for i in range(2):
        c.text(groups[i] - w / 2, frozen_vals[i] + 0.6, f"{frozen_vals[i]:.2f}",
               ha="center", va="bottom", fontsize=6.4, color=INK)
        c.text(groups[i] + w / 2, v3_vals[i] + 0.6, f"{v3_vals[i]:.2f}",
               ha="center", va="bottom", fontsize=6.4, color=INK)
    c.set_xticks(groups, ["Pinyin\n2-shot acc", "Boundary\n0-shot F1"],
                 fontsize=7.0)
    c.set_xlim(-0.55, 1.55)
    c.set_ylim(0, 31)
    c.set_yticks([0, 10, 20, 30])
    c.set_ylabel("Percentage (%)", fontsize=7.6)
    c.legend(loc="upper right", fontsize=6.4, handlelength=1.1,
             handletextpad=0.35, borderaxespad=0.2)
    panel(c, "(c)", "Direct prompting (matched)", title_size=8.0, bold=False)

    add_note(fig,
             "Note: V3 F1-42 = Qwen after V3 pretraining + F1 local-pinyin "
             "fine-tuning (before: frozen Qwen). Probe: 71,397 positions "
             "(pinyin), 73,038 (boundary); seeds 42/43/44 / seed mean. "
             "Direct-prompt V3 F1-42 is partial: only pinyin 2-shot (21.97%, "
             "valid 11,176) and boundary 0-shot (12.18% acc, 21.32% F1, valid "
             "11,639) are available; other conditions and layer-wise V3 "
             "curves are pending.",
             width=128, bottom=0.165, fontsize=5.8)
    save(fig, "probe_knowledge_v3")


# ---------------------------------------------------------------- data_v3
def fig_data_v3():
    """Seed-42-only three-panel V3 summary: complete model, delta vs P,
    component ablation delta vs A8."""
    fig = plt.figure(figsize=(6.8, 4.35), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08],
                          width_ratios=[1.15, 0.95])
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, :])
    comp_order = ["P", "F0", "F1", "S"]
    comp_labels = ["P\nfull\npretraining", "F0\nno local\npinyin",
                   "F1\nlocal\npinyin 0.1",
                   "S\nlocal pinyin\n+ stress 0.05\n(from P)"]
    vals = [complete[e] for e in comp_order]

    # (a) complete model seed-42 test PPL
    x = np.arange(4)
    a.vlines(x, 35.10, vals, color="#D6DEE8", lw=1.5, zorder=1)
    a.scatter(x, vals, s=38, color=BLUE, edgecolor="white", lw=1.0, zorder=3)
    for xi, v in zip(x, vals):
        a.text(xi, v + 0.0045, f"{v:.4f}", ha="center", va="bottom",
               fontsize=6.5, color=INK)
    a.set_xticks(x, comp_labels, fontsize=6.2)
    a.set_xlim(-0.58, 3.58)
    a.set_ylim(35.10, 35.245)
    a.set_yticks([35.12, 35.16, 35.20, 35.24])
    a.set_ylabel("Test PPL (lower is better)", fontsize=7.6)
    a.tick_params(axis="y", labelsize=7.0)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_title("(a)  Complete model (seed 42)", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    # (b) delta PPL relative to P
    sub = ["F0", "F1", "S"]
    x2 = np.arange(3)
    d = [complete[e] - complete["P"] for e in sub]
    b.bar(x2, d, width=0.5, color=BLUE, alpha=0.90, zorder=2)
    b.axhline(0, color="#4A5568", lw=0.9, zorder=3)
    for xi, v in zip(x2, d):
        b.text(xi, v - 0.004, f"{v:+.4f}", ha="center", va="top",
               fontsize=6.6, color=INK)
    b.text(2.48, 0.003, "P (reference)", va="bottom", ha="right",
           fontsize=6.2, color=MUTED)
    b.set_xticks(x2, ["F0\nno local\npinyin", "F1\nlocal\npinyin 0.1",
                      "S\nlocal pinyin\n+ stress 0.05\n(from P)"],
                 fontsize=6.2)
    b.set_xlim(-0.62, 2.5)
    b.set_ylim(-0.088, 0.014)
    b.set_yticks([-0.08, -0.06, -0.04, -0.02, 0.0])
    b.set_ylabel("ΔPPL vs P (lower is better)", fontsize=7.4)
    b.tick_params(axis="y", labelsize=7.0)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.set_title("(b)  ΔPPL vs P", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    # (c) component ablation delta PPL relative to A8
    abl_label = {
        "N8": "N8 pure-text LoRA",
        "A8": "A8 local read (ref)",
        "B8": "B8 local conv",
        "D8": "D8 full branch + boundary (RF8)",
        "E8": "E8 permuted pinyin + boundary",
        "D128": "D128 full branch + boundary (RF128)",
    }
    a8 = abl_ppl["A8"]
    deltas = [abl_ppl[e] - a8 for e in ABL_ORDER]
    colors = [BLUE if e == "N8" else
              (PURPLE if e in ("D8", "D128") else TEAL)
              for e in ABL_ORDER]
    y = np.arange(len(ABL_ORDER))[::-1]
    c.barh(y, deltas, height=0.54, color=colors, alpha=0.90, zorder=2)
    c.axvline(0, color="#4A5568", lw=0.9, zorder=3)
    for yi, e, dlt in zip(y, ABL_ORDER, deltas):
        lab = f"{abl_ppl[e]:.4f}"
        if abs(dlt) <= 1e-9:
            c.text(dlt + 0.003, yi, f"{lab} (ref)", va="center", ha="left",
                   fontsize=6.4, color=INK)
        elif dlt < 0:
            c.text(dlt - 0.003, yi, lab, va="center", ha="right",
                   fontsize=6.4, color=INK)
        else:
            c.text(dlt + 0.003, yi, f"{lab} ({dlt:+.4f})", va="center",
                   ha="left", fontsize=6.4, color=INK)
    c.set_yticks(y, [abl_label[e] for e in ABL_ORDER], fontsize=6.4)
    c.tick_params(axis="x", labelsize=7.0)
    c.set_xlim(-0.115, 0.062)
    c.set_xticks([-0.09, -0.06, -0.03, 0.0],
                 ["−0.09", "−0.06", "−0.03", "0"])
    c.set_xlabel("ΔPPL vs A8 (negative is better; labels give test PPL)",
                 fontsize=7.6)
    c.grid(axis="x", color=GRID, lw=0.8)
    c.set_axisbelow(True)
    c.set_title("(c)  Component ablation", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    add_note(fig,
             "Note: all panels use seed 42 only; (c) from-scratch ablations "
             "use LM + KL losses only; D32/D64 omitted (fp16 training "
             "divergence).",
             width=102, bottom=0.095, fontsize=6.1)
    save(fig, "data_v3")


# ---------------------------------------------------------------- data_v3_pretrain
def fig_pretrain():
    fig, a = plt.subplots(figsize=(6.6, 2.95), layout="constrained")
    styles = {
        "full": dict(color=PURPLE, marker="o", ls="-",
                     label="full (full speech branch)"),
        "text": dict(color=TEAL, marker="s", ls=(0, (4, 2)),
                     label="text (no speech branch)"),
    }
    series = {}
    for v in ("full", "text"):
        xs = [pt["step"] / 1000.0 for pt in pretrain_points[v]]
        ys = [pt["ppl"] for pt in pretrain_points[v]]
        series[v] = (xs, ys)
        st = styles[v]
        a.plot(xs, ys, color=st["color"], lw=1.8, marker=st["marker"],
               ms=3.8, ls=st["ls"], label=st["label"], zorder=3,
               solid_capstyle="round")
        a.scatter([xs[-1]], [ys[-1]], s=56, color=st["color"],
                  edgecolor="white", lw=1.1, zorder=5)

    full_final = pretrain_final["full"]
    text_final = pretrain_final["text"]
    a.annotate(f"full {full_final:.4f}", xy=(11.848, full_final),
               xytext=(12.18, full_final + 0.075), ha="left", va="center",
               fontsize=7.4, color=PURPLE,
               arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.7,
                               shrinkB=3))
    a.annotate(f"text {text_final:.4f}", xy=(11.848, text_final),
               xytext=(12.18, text_final - 0.075), ha="left", va="center",
               fontsize=7.4, color=TEAL,
               arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.7,
                               shrinkB=3))
    a.set_xlim(0, 14.6)
    a.set_ylim(35.12, 36.03)
    a.set_xticks([0, 2, 4, 6, 8, 10, 12])
    a.set_yticks([35.2, 35.4, 35.6, 35.8, 36.0])
    a.set_xlabel("Training steps (thousands)", fontsize=8.2)
    a.set_ylabel("Test PPL (lower is better)", fontsize=8.2)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.legend(loc="upper right", fontsize=7.4, handlelength=2.2,
             borderaxespad=0.5)
    a.set_title("V3 from-scratch pretraining test PPL (seed 42)", loc="left",
                fontsize=9.2, fontweight="bold", color=INK, pad=7)

    # zoom inset: last 4 evaluation points
    ins = a.inset_axes([0.075, 0.10, 0.30, 0.34])
    for v in ("full", "text"):
        xs, ys = series[v]
        st = styles[v]
        ins.plot(xs[-4:], ys[-4:], color=st["color"], lw=1.5,
                 marker=st["marker"], ms=3.4, ls=st["ls"], zorder=3)
        ins.scatter([xs[-1]], [ys[-1]], s=34, color=st["color"],
                    edgecolor="white", lw=0.8, zorder=5)
    ins.set_xlim(8.0, 12.3)
    ins.set_ylim(35.195, 35.385)
    ins.set_xticks([8.294, 9.478, 10.663, 11.848],
                   ["8.3", "9.5", "10.7", "11.8"], fontsize=6.0)
    ins.set_yticks([35.25, 35.35], ["35.25", "35.35"], fontsize=6.0)
    ins.tick_params(length=2, width=0.6, pad=2)
    ins.grid(axis="y", color=GRID, lw=0.6)
    ins.set_axisbelow(True)
    ins.set_facecolor("white")
    ins.set_title("Final 4 evals (k steps)", loc="left", fontsize=6.4,
                  color=INK, pad=3)
    ins.text(0.97, 0.92, f"Final gap {full_final - text_final:+.4f}",
             transform=ins.transAxes, ha="right", va="top", fontsize=6.2,
             color=RED)
    for sp in ("top", "right"):
        ins.spines[sp].set_visible(False)

    fig.text(0.012, 0.012,
             "Note: seed 42; y-axis is test PPL = exp(loss), 10 evaluation "
             "points (9 intermediate test_loss + final test_nll); "
             "train_window is not used.",
             fontsize=6.4, color=MUTED, ha="left", va="bottom")
    fig.get_layout_engine().set(rect=(0, 0.075, 1, 0.925))
    save(fig, "data_v3_pretrain")


# ---------------------------------------------------------------- data_v3_hist
def fig_hist():
    fig, a = plt.subplots(figsize=(6.6, 2.85), layout="constrained")
    bins = np.arange(35, 101, 5)
    a.hist(P_PINYIN, bins=bins, color=PURPLE, alpha=0.86, edgecolor="white",
           linewidth=0.8, zorder=2)
    a.axvline(V3_F1_42_PROBE, color=RED, lw=1.3, ls=(0, (4, 2.5)), zorder=3)
    a.text(V3_F1_42_PROBE - 1.2, 8.25,
           f"V3 F1-42\npinyin probe\n{V3_F1_42_PROBE:.2f}%",
           ha="right", va="top", fontsize=7.2, color=RED, linespacing=1.2)
    a.set_xlim(32, 101)
    a.set_xticks([40, 50, 60, 70, 80, 90, 100])
    a.set_ylim(0, 8.6)
    a.set_yticks([0, 2, 4, 6, 8])
    a.set_xlabel("Full pinyin accuracy (%)", fontsize=8.2)
    a.set_ylabel("Number of readout positions (30 total)", fontsize=8.2)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_title("Frozen Qwen: full pinyin accuracy across 30 readout positions",
                loc="left", fontsize=9.2, fontweight="bold", color=INK, pad=7)
    add_note(fig,
             "Note: readout positions are the input embedding, layers 1–28 "
             "and the final normalization; red dashed line marks the V3 "
             f"F1-42 pinyin probe retest {V3_F1_42_PROBE:.2f}% "
             f"({V3_PROBE_POS:,} positions; seed 42/43/44 mean).",
             width=120, bottom=0.115, fontsize=6.1)
    save(fig, "data_v3_hist")


# ---------------------------------------------------------------- data_v3_pcurves_mainline
def fig_pcurves_mainline():
    MAINLINE = ["perm", "full", "rf32", "rf64", "rf128", "text", "bndw"]
    MAINLINE_LABEL = {
        "perm": "perm (permuted pinyin)",
        "full": "full (full speech branch)",
        "rf32": "rf32 (receptive field 32)",
        "rf64": "rf64 (receptive field 64)",
        "rf128": "rf128 (receptive field 128)",
        "text": "text (no speech branch)",
        "bndw": "bndw (boundary loss weight 0.2)",
    }
    mainline_ppl = {v: pretrain_final[v] for v in MAINLINE}
    full_ref = mainline_ppl["full"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.7, 3.0), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.22, 1.0]))
    y = np.arange(len(MAINLINE))[::-1]
    vals_m = [mainline_ppl[v] for v in MAINLINE]
    cols_m = []
    for v in MAINLINE:
        if v == "full":
            cols_m.append(PURPLE)
        elif v == "text":
            cols_m.append(TEAL)
        elif v == "bndw":
            cols_m.append(RED)
        else:
            cols_m.append(BLUE)
    a.hlines(y, 35.18, vals_m, color="#D6DEE8", lw=1.6, zorder=1)
    a.scatter(vals_m, y, s=52, color=cols_m, edgecolor="white", lw=1.0,
              zorder=3)
    for yi, val in zip(y, vals_m):
        a.text(val + 0.004, yi, f"{val:.4f}", va="center", ha="left",
               fontsize=6.7, color=INK)
    a.axvline(full_ref, color=PURPLE, lw=0.8, ls=(0, (3, 2)), alpha=0.55,
              zorder=0)
    a.set_yticks(y, [MAINLINE_LABEL[v] for v in MAINLINE], fontsize=6.7)
    a.set_xlim(35.18, 35.365)
    a.set_xticks([35.20, 35.24, 35.28, 35.32])
    a.set_xlabel("Final test PPL (lower is better)", fontsize=7.8)
    a.grid(axis="x", color=GRID, lw=0.7)
    a.set_axisbelow(True)
    a.set_title("(a) Final test PPL (seed 42)", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    d_order = ["perm", "rf32", "rf64", "rf128", "text", "bndw"]
    d_vals = [mainline_ppl[v] - full_ref for v in d_order]
    yd = np.arange(len(d_order))[::-1]
    d_cols = [TEAL if d < 0 else (RED if v == "bndw" else "#C9894A")
              for v, d in zip(d_order, d_vals)]
    b.hlines(yd, 0, d_vals, color=d_cols, lw=2.4, alpha=0.78, zorder=2)
    b.scatter(d_vals, yd, s=42, color=d_cols, edgecolor="white", lw=0.9,
              zorder=3)
    b.axvline(0, color="#4A5568", lw=0.9, zorder=1)
    for yi, d in zip(yd, d_vals):
        if d >= 0:
            b.text(d + 0.0025, yi, f"{d:+.4f}", va="center", ha="left",
                   fontsize=6.5, color=INK)
        else:
            b.text(d - 0.0025, yi, f"{d:+.4f}", va="center", ha="right",
                   fontsize=6.5, color=INK)
    b.set_yticks(yd, ["perm", "rf32", "rf64", "rf128", "text", "bndw"],
                 fontsize=7.0)
    b.set_xlim(-0.065, 0.142)
    b.set_xticks([-0.03, 0.0, 0.03, 0.06, 0.09, 0.12])
    b.tick_params(axis="x", labelsize=6.5)
    b.set_xlabel("ΔPPL vs full (negative is better)", fontsize=7.8)
    b.grid(axis="x", color=GRID, lw=0.7)
    b.set_axisbelow(True)
    b.set_title("(b) ΔPPL vs full", loc="left", fontsize=8.4,
                fontweight="bold", color=INK, pad=6)
    add_note(fig,
             "Note: same-protocol from-scratch pretraining, seed 42; blue: "
             "mechanism controls (perm/rf32/rf64/rf128), purple: full branch, "
             "teal: no speech branch (text), red: boundary loss weight 0.2 "
             "(bndw).",
             width=116, bottom=0.115, fontsize=5.8)
    save(fig, "data_v3_pcurves_mainline")


# ---------------------------------------------------------------- data_v3_svar
def fig_svar():
    svar_order = sorted(svar_points, key=lambda v: svar_points[v][-1]["ppl"])
    svar_label = {
        "Snobnd": "Snobnd\n(from nobnd ckpt)",
        "Sperm": "Sperm\n(from perm ckpt)",
        "Srf64": "Srf64\n(RF64 fine-tune)",
        "Srf128": "Srf128\n(RF128 fine-tune)",
        "Sfull": "Sfull\n(stress 0.05 + local pinyin 0.1)",
        "Srand": "Srand\n(random stress 0.05)",
        "Srf32": "Srf32\n(RF32 fine-tune)",
    }
    svar_final = {v: svar_points[v][-1]["ppl"] for v in svar_order}
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 3.1), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.18, 1.05]))
    ys = np.arange(len(svar_order))[::-1]
    svals = [svar_final[v] for v in svar_order]
    scols = []
    for v in svar_order:
        if v == "Snobnd":
            scols.append(PURPLE)
        elif v == "Sperm":
            scols.append(BLUE)
        elif v in ("Sfull", "Srand"):
            scols.append(RED if v == "Sfull" else "#C9894A")
        else:
            scols.append(TEAL)
    a.hlines(ys, 35.12, svals, color="#D6DEE8", lw=1.6, zorder=1)
    a.scatter(svals, ys, s=48, color=scols, edgecolor="white", lw=1.0,
              zorder=3)
    for yi, val in zip(ys, svals):
        a.text(val + 0.0025, yi, f"{val:.4f}", va="center", ha="left",
               fontsize=6.7, color=INK)
    a.axvline(pretrain_final["full"], color=MUTED, lw=0.8, ls=(0, (3, 2)),
              zorder=0)
    a.text(35.2125, 6.35, f"full baseline\n{pretrain_final['full']:.4f}",
           ha="right", va="top", fontsize=6.0, color=MUTED)
    a.set_yticks(ys, [svar_label[v] for v in svar_order], fontsize=6.0)
    a.set_xlim(35.115, 35.225)
    a.set_xticks([35.13, 35.16, 35.19, 35.22])
    a.set_xlabel("Final test PPL (lower is better)", fontsize=7.8)
    a.grid(axis="x", color=GRID, lw=0.7)
    a.set_axisbelow(True)
    a.set_title("(a) Svar final test PPL (seed 42)", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)

    palette = [PURPLE, BLUE, RED, "#C9894A", TEAL, "#5B8C5A", "#7A8699"]
    for i, v in enumerate(svar_order):
        pts = svar_points[v]
        xs = [p["step"] / 1000.0 for p in pts]
        yv = [p["ppl"] for p in pts]
        b.plot(xs, yv, color=palette[i % len(palette)], lw=1.35, marker="o",
               ms=2.6, alpha=0.88, label=v, zorder=2 + (i == 0),
               solid_capstyle="round")
        b.scatter([xs[-1]], [yv[-1]], s=30, color=palette[i % len(palette)],
                  edgecolor="white", lw=0.8, zorder=4)
    b.set_xlim(0, 12.9)
    b.set_ylim(35.115, 35.282)
    b.set_xticks([0, 2, 4, 6, 8, 10, 12])
    b.set_yticks([35.12, 35.16, 35.20, 35.24])
    b.set_xlabel("Training steps (thousands)", fontsize=7.8)
    b.set_ylabel("Test PPL", fontsize=7.8)
    b.grid(axis="y", color=GRID, lw=0.7)
    b.set_axisbelow(True)
    b.set_title("(b) Svar PPL trajectories", loc="left",
                fontsize=8.4, fontweight="bold", color=INK, pad=6)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=4,
             fontsize=5.8, handlelength=1.3, columnspacing=0.9,
             borderaxespad=0.2, frameon=False)
    add_note(fig,
             "Note: Snobnd fine-tunes from the nobnd checkpoint and Sperm "
             "from the perm checkpoint; the other five start from the "
             "full-42 checkpoint. Dashed line: full baseline "
             f"{pretrain_final['full']:.4f} (before fine-tuning).",
             width=116, bottom=0.115, fontsize=5.8)
    save(fig, "data_v3_svar")


# ---------------------------------------------------------------- data_v3_generation
def fig_generation():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.65), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.0, 1.12]))
    gen_order = ["full", "Sfull"]
    gen_labels = ["full\npretrain baseline", "Sfull\nstress fine-tune"]
    gen_cols = [TEAL, PURPLE]
    for i, m in enumerate(gen_order):
        v = GEN[m]["skywork_mean"]
        lo = v - GEN[m]["skywork_ci95_low"]
        hi = GEN[m]["skywork_ci95_high"] - v
        a.errorbar([i], [v], yerr=[[lo], [hi]], fmt="o", color=gen_cols[i],
                   ecolor=gen_cols[i], ms=7.0, elinewidth=1.5, capsize=4,
                   zorder=3)
        a.text(i + 0.12, v, f"{v:.4f}", ha="left", va="center", fontsize=7.2,
               color=INK)
    a.set_xticks(np.arange(2), gen_labels, fontsize=7.2)
    a.set_xlim(-0.45, 1.55)
    a.set_ylim(-8.30, -7.20)
    a.set_yticks([-8.2, -8.0, -7.8, -7.6, -7.4, -7.2])
    a.set_ylabel("Skywork reward (mean)", fontsize=8.2)
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.set_title("(a)  Continuation reward (95% CI)", loc="left", fontsize=9.0,
                fontweight="bold", color=INK, pad=7)
    a.text(0.02, 0.97,
           f"Paired diff {GEN_DIFF['reward_diff_mean']:+.4f}\n"
           f"95% CI [{GEN_DIFF['ci95_low']:.4f}, {GEN_DIFF['ci95_high']:.4f}]",
           transform=a.transAxes, ha="left", va="top", fontsize=6.6,
           color=RED, linespacing=1.2)

    x = np.arange(2)
    w = 0.34
    d2 = [GEN[m]["distinct2"] for m in gen_order]
    r4 = [GEN[m]["rep4"] for m in gen_order]
    b.bar(x - w / 2, d2, width=w, color=BLUE, alpha=0.90, label="Distinct-2",
          zorder=2)
    b.bar(x + w / 2, r4, width=w, color=PURPLE, alpha=0.90,
          label="Repeated 4-grams", zorder=2)
    for i in range(2):
        b.text(x[i] - w / 2, d2[i] + 0.012, f"{d2[i]:.4f}", ha="center",
               va="bottom", fontsize=6.4, color=INK)
        b.text(x[i] + w / 2, r4[i] + 0.012, f"{r4[i]:.4f}", ha="center",
               va="bottom", fontsize=6.4, color=INK)
    b.set_xticks(x, gen_labels, fontsize=7.2)
    b.set_ylim(0, 0.82)
    b.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    b.set_ylabel("Metric value", fontsize=8.2)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.legend(loc="upper left", fontsize=7.0, handlelength=1.5,
             borderaxespad=0.3)
    b.set_title("(b)  Diversity and repetition", loc="left", fontsize=9.0,
                fontweight="bold", color=INK, pad=7)
    add_note(fig,
             "Note: 505 fixed test prefixes, greedy up to 128 tokens (all "
             "reached the limit); Sfull is fine-tuned from Pcurves/full-42 "
             "(stress 0.05 + local pinyin 0.1).",
             width=94, bottom=0.115, fontsize=5.9)
    save(fig, "data_v3_generation")


if __name__ == "__main__":
    fig_probe_knowledge()
    fig_data_v3()
    fig_pretrain()
    fig_hist()
    fig_pcurves_mainline()
    fig_svar()
    fig_generation()
    fig_probe_knowledge_v3()
    names = ["probe_knowledge", "probe_knowledge_v3", "data_v3",
             "data_v3_pretrain", "data_v3_hist", "data_v3_pcurves_mainline",
             "data_v3_svar", "data_v3_generation"]
    print("wrote English figures to", OUT)
    for n in names:
        print(" ", n)
