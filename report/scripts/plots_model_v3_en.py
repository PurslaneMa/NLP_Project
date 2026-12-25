#!/usr/bin/env python3
"""V3 architecture figure (English version).

Text backbone (left) + speech / prosody branch (right).
Key fixes over the old figure:
  * the boundary head sits in the main generation loop (not in the
    training-only box): predict boundary -> backfill as the next valid
    token's boundary embedding; training uses gold labels;
  * training-only heads are only history distribution, local pinyin, stress;
  * the layer-7 tap is drawn as read-only (no residual back to Qwen);
  * no character embedding on the branch input.
Outputs figs_en/model_v3.pdf/.png and model_v3_paper.pdf/.png (same figure).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "figs_en"
OUT.mkdir(exist_ok=True)

W_IN, H_IN = 8.2, 6.58
XMAX, YMAX = 136.0, 106.0
PT_PER_UNIT = W_IN * 72.0 / XMAX

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "text.color": "#1F2D3A",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

BLUE = "#2F6FA8"
BLUE_F = "#E8F0F8"
BLUE_HI = "#D8E7F6"
RED = "#B85C52"
RED_F = "#FBEEEB"
PURPLE = "#6B4C9A"
PURPLE_F = "#F1ECF8"
ORANGE = "#C4761F"
ORANGE_F = "#FDF3E6"
INK = "#1F2D3A"
MUTED = "#5F6F80"
EDGE = "#A9B7C7"
PLAIN_F = "#F5F7FA"
ARROW = "#7C8B9C"

DASH = (0, (4.2, 2.2))
PDASH = (0, (3.2, 2.0))


def fig_model_v3_en():
    fig, a = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(0.004, 0.004, 0.996, 0.996)
    a.set_xlim(0, XMAX)
    a.set_ylim(-3.2, YMAX)
    a.axis("off")

    warnings = []

    def text(x, y, s, fs=8.6, color=INK, weight="normal", ha="center",
             va="center", rotation=0, zorder=6, linespacing=1.25,
             style="normal"):
        return a.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color,
                      fontweight=weight, rotation=rotation, zorder=zorder,
                      linespacing=linespacing, fontstyle=style)

    def box(cx, cy, w, h, ec, fill, lw=1.0, ls="solid", zorder=2):
        p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=1.15",
                           fc=fill, ec=ec, lw=lw, linestyle=ls, zorder=zorder)
        a.add_patch(p)
        return p

    def lines_in_box(cx, cy, w, h, lines, ec="none", fill=PLAIN_F,
                     lw=1.0, ls="solid", zorder=2, gap=1.25, check=True,
                     name=""):
        """lines: list of (text, fontsize, weight, color[, style])."""
        if ec != "none":
            box(cx, cy, w, h, ec, fill, lw=lw, ls=ls, zorder=zorder)
        norm = []
        for item in lines:
            t, fs, wt, col = item[:4]
            st = item[4] if len(item) > 4 else "normal"
            norm.append((t, fs, wt, col, st))
        heights = [fs * gap / PT_PER_UNIT for _, fs, _, _, _ in norm]
        total = sum(heights)
        y = cy + total / 2.0
        for (t, fs, wt, col, st), hh in zip(norm, heights):
            yc = y - hh / 2.0
            tx = text(cx, yc, t, fs=fs, color=col, weight=wt, style=st,
                      zorder=zorder + 3)
            y -= hh
            if check:
                fig.canvas.draw()
                bb = tx.get_window_extent(fig.canvas.get_renderer())
                inv = a.transData.inverted()
                (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0],
                                                    [bb.x1, bb.y1]])
                if (x1 - x0) > (w - 1.6) or (x0 < cx - w / 2 + 0.4) or \
                        (x1 > cx + w / 2 - 0.4):
                    warnings.append(
                        f"OVERFLOW {name}: {t!r} width={x1-x0:.1f} "
                        f"box={w:.1f} span=({x0:.1f},{x1:.1f}) "
                        f"box=({cx-w/2:.1f},{cx+w/2:.1f})")

    def route(pts, color, lw=1.15, ls="solid", arrow=True, zorder=4,
              halo=True, arrow_start=False):
        xs, ys = zip(*pts)
        if halo and ls == "solid":
            a.plot(xs, ys, color="white", lw=lw + 2.6, zorder=zorder - 0.1,
                   solid_capstyle="round", solid_joinstyle="round",
                   linestyle="solid")
        a.plot(xs, ys, color=color, lw=lw, zorder=zorder,
               solid_capstyle="round", solid_joinstyle="round",
               linestyle=ls, dash_capstyle="round")
        if arrow:
            a.annotate("", xy=pts[-1], xytext=pts[-2],
                       arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                       shrinkA=0, shrinkB=0,
                                       mutation_scale=9.5,
                                       linestyle="solid"),
                       zorder=zorder + 0.2)
        if arrow_start:
            a.annotate("", xy=pts[0], xytext=pts[1],
                       arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                       shrinkA=0, shrinkB=0,
                                       mutation_scale=9.5,
                                       linestyle="solid"),
                       zorder=zorder + 0.2)

    # ======================================================= headers
    LX, LW = 25.0, 36.0          # left column x 7..43
    RX, RW = 86.5, 52.0          # right column x 60.5..112.5

    text(LX + 2.6, 101.9, "Text backbone · Qwen3-1.7B-Base (frozen)",
         fs=9.5, color=BLUE, weight="bold")
    text(LX + 2.6, 99.0, "28 layers · LoRA r = 8 on q/v in every layer",
         fs=8.1, color=MUTED)
    text(RX, 101.9, "Speech & prosody branch (V3)",
         fs=10.6, color=RED, weight="bold")
    text(RX, 99.0, "pinyin + boundary embedding only · no character embedding",
         fs=8.5, color=MUTED)

    # ======================================================= left column
    L = {}
    left_defs = [
        ("tok", 89.0, 5.0, [
            ("Generated tokens (BPE prefix)", 8.8, "normal", INK)]),
        ("q16", 81.0, 5.0, [
            ("Qwen blocks 1–6", 8.8, "normal", INK)]),
        ("l7", 72.2, 6.9, [
            ("Layer 7 · semantic state h$^{(7)}$", 8.7, "bold", BLUE),
            ("2048-d · read-only tap → branch", 7.6, "normal", BLUE, "italic")]),
        ("q813", 63.4, 5.0, [
            ("Qwen blocks 8–13", 8.8, "normal", INK)]),
        ("l14", 54.4, 7.3, [
            ("Layer 14 · reader", 8.7, "bold", BLUE),
            ("8-scale softmax · per-scale slot attn", 7.6, "normal", INK),
            ("tanh gate → residual (valid tokens)", 7.6, "normal", INK)]),
        ("q1520", 45.4, 5.0, [
            ("Qwen blocks 15–20", 8.8, "normal", INK)]),
        ("l21", 36.4, 7.3, [
            ("Layer 21 · reader", 8.7, "bold", BLUE),
            ("8-scale softmax · per-scale slot attn", 7.6, "normal", INK),
            ("tanh gate → residual (valid tokens)", 7.6, "normal", INK)]),
        ("q2228", 27.4, 5.0, [
            ("Qwen blocks 22–28", 8.8, "normal", INK)]),
        ("prelm", 17.6, 8.0, [
            ("Pre-LM-head read", 8.7, "bold", BLUE),
            ("local H$^0$ (last 8) + global Z (38 slots)", 7.6, "normal", INK),
            ("two gates (bias −4) → residual", 7.6, "normal", INK)]),
        ("lm", 8.6, 5.4, [
            ("Frozen LM head → next token", 8.8, "normal", INK)]),
    ]
    for key, cy, hh, lines in left_defs:
        is_hi = key in ("l7", "l14", "l21", "prelm")
        ec = BLUE if is_hi else EDGE
        fc = BLUE_HI if key == "l7" else (BLUE_F if is_hi else PLAIN_F)
        lw = 1.35 if key == "l7" else (1.15 if is_hi else 0.95)
        lines_in_box(LX, cy, LW, hh, lines, ec=ec, fill=fc, lw=lw,
                     name=key)
        L[key] = (cy, hh)

    # vertical chain arrow left
    order = ["tok", "q16", "l7", "q813", "l14", "q1520", "l21", "q2228",
             "prelm", "lm"]
    for k1, k2 in zip(order, order[1:]):
        y1 = L[k1][0] - L[k1][1] / 2
        y2 = L[k2][0] + L[k2][1] / 2
        route([(LX, y1), (LX, y2)], ARROW, lw=1.2, halo=False)

    # ======================================================= right column
    R = {}
    right_defs = [
        ("inp", 86.4, 12.8, RED, RED_F, 1.05, [
            ("Pinyin emb.: initial 32 · final 64 · tone 16", 8.5, "normal", INK),
            ("→ Linear 112→128", 8.3, "normal", MUTED),
            ("+ Boundary emb. of previous valid token", 8.5, "normal", INK),
            ("(6 classes × 8, missing 5) → Linear 8→128", 8.3, "normal", INK),
            ("no character embedding", 8.0, "normal", RED, "italic")]),
        ("enc", 74.8, 6.4, RED, RED_F, 1.0, [
            ("Intra-token Transformer (2 layers, 4 heads)", 8.5, "normal", INK),
            ("+ pooling token → H$^0$ (128-d per valid token)", 8.5,
             "normal", INK)]),
        ("conv", 66.2, 6.4, RED, RED_F, 1.0, [
            ("7 × causal conv (kernel 2, left pad, GELU)", 8.5,
             "normal", INK),
            ("8 scales H$^0$–H$^7$ · main RF8 · abl. RF32/64/128", 8.2,
             "normal", INK)]),
        ("queries", 56.4, 8.0, RED, RED_F, 1.0, [
            ("Learnable queries · 38 slots (16/8/4/2/2/2/2/2)", 8.4,
             "normal", INK),
            ("self-attn → cosine causal prefix pooling", 8.3, "normal", INK),
            ("→ MLP → dynamic memory M", 8.3, "normal", INK)]),
        ("fusion", 46.0, 8.6, PURPLE, PURPLE_F, 1.15, [
            ("Semantic fusion · reads Qwen layer-7 h$^{(7)}$", 8.4, "bold",
             PURPLE),
            ("LN + Linear 2048→128 (K, V); M is query", 8.2, "normal", INK),
            ("38-slot causal cross-attention → Z", 8.3, "normal", INK)]),
        ("z", 36.7, 5.2, PURPLE, "#E4DAF2", 1.25, [
            ("Prosody latent Z · 38 slots × 128", 9.0, "bold", PURPLE)]),
    ]
    for key, cy, hh, ec, fc, lw, lines in right_defs:
        lines_in_box(RX, cy, RW, hh, lines, ec=ec, fill=fc, lw=lw,
                     name=key)
        R[key] = (cy, hh)

    # boundary head: main loop (orange, solid box)
    bw, bh, bcy = 52.0, 11.0, 26.3
    lines_in_box(RX, bcy, bw, bh, [
        ("Boundary head · train + generation", 8.7, "bold", ORANGE),
        ("mean(Z) → 5 boundary classes (0–4)", 8.3, "normal", INK),
        ("train: gold-label CE (w = 0.05)", 8.2, "normal", INK),
        ("generation: argmax → backfill next token", 8.2, "normal", INK),
    ], ec=ORANGE, fill=ORANGE_F, lw=1.35, gap=1.25, name="bnd")
    R["bnd"] = (bcy, bh)

    # vertical chain right
    rorder = ["inp", "enc", "conv", "queries", "fusion", "z"]
    for k1, k2 in zip(rorder, rorder[1:]):
        y1 = R[k1][0] - R[k1][1] / 2
        y2 = R[k2][0] + R[k2][1] / 2
        route([(RX, y1), (RX, y2)], RED, lw=1.25, halo=False)
    # Z -> boundary head (mean of slots)
    route([(RX, R["z"][0] - R["z"][1] / 2), (RX, bcy + bh / 2)],
          ORANGE, lw=1.3, halo=False)
    text(RX + 1.8, (R["z"][0] - R["z"][1] / 2 + bcy + bh / 2) / 2 + 0.1,
         "mean(Z)", fs=7.6, color=ORANGE, ha="left")

    # training-only auxiliary panel: three separate mini-cards, side by side
    AX, AW, AY, AH = RX, 52.0, 10.6, 17.6
    box(AX, AY, AW, AH, PURPLE, "#FAF7FD", lw=1.0, ls=PDASH, zorder=1.8)
    text(AX, 17.55, "Training-only heads (removed at inference)",
         fs=8.4, color=PURPLE, weight="bold")
    cards = [
        ("History dist.", "mean(Z) → 77", "w = 0.05"),
        ("Local pinyin", "H$^0$ → 26/45/6", "w = 0.1 (F1, S)"),
        ("Stress", "mean(Z) → 2", "w = 0.05 (S)"),
    ]
    cw, ch, cy = 15.33, 11.6, 9.2
    for i, (head, val, wtxt) in enumerate(cards):
        cx = AX - AW / 2 + 1.5 + cw / 2 + i * (cw + 1.5)
        box(cx, cy, cw, ch, "#D8CCEA", "#FFFFFF", lw=0.85, zorder=2.4)
        text(cx, cy + 3.55, head, fs=7.7, color=PURPLE, weight="bold")
        text(cx, cy + 0.20, val, fs=8.0, color=INK)
        text(cx, cy - 3.15, wtxt, fs=7.4, color=MUTED)

    # ======================================================= h^(7) read-only tap
    l7y = L["l7"][0]
    fuy = R["fusion"][0]
    h7x, v7x = 56.0, 56.0
    route([(LX + LW / 2, l7y), (v7x, l7y), (v7x, fuy),
           (RX - RW / 2, fuy)], BLUE, lw=1.3, ls=DASH, zorder=4)
    text(47.0, l7y + 1.9, "h$^{(7)}$", fs=8.6, color=BLUE,
         weight="bold")

    # ======================================================= Z bus to readers / pre-LM
    zy = R["z"][0]
    zbx = 52.0
    route([(RX - RW / 2, zy), (zbx, zy)], PURPLE, lw=1.3, arrow=False,
          halo=False, zorder=3.8)
    y_l14, y_l21, y_pre = L["l14"][0], L["l21"][0], L["prelm"][0]
    a.plot([zbx, zbx], [y_pre, y_l14], color=PURPLE, lw=1.3, zorder=3.8,
           solid_capstyle="round")
    for yt in (y_l14, y_l21, y_pre):
        route([(zbx, yt), (LX + LW / 2, yt)], PURPLE, lw=1.3, zorder=4.0)
    text(54.2, 47.2, "Z: 38 slots", fs=7.5, color=PURPLE, rotation=90)

    # ======================================================= H0 local lane
    ency = R["enc"][0]
    h0x_top, h0x_l, h0y_top = 59.0, 3.2, 95.7
    route([(RX - RW / 2, ency), (h0x_top, ency), (h0x_top, h0y_top),
           (h0x_l, h0y_top), (h0x_l, y_pre), (LX - LW / 2, y_pre)],
          RED, lw=1.25, zorder=3.6)
    text(1.55, 56.5, "H$^0$ · local read (last 8 valid tokens)",
         fs=7.7, color=RED, rotation=90)

    # ======================================================= boundary feedback loop
    bnd_right = RX + bw / 2
    loopx = 118.5
    inpy = R["inp"][0]
    route([(bnd_right, bcy), (loopx, bcy), (loopx, inpy),
           (RX + RW / 2, inpy)], ORANGE, lw=1.35, ls=DASH, zorder=4)
    text(loopx + 2.2, 55.0, "Generation: predicted boundary",
         fs=8.0, color=ORANGE, weight="bold", rotation=90)
    text(loopx + 5.9, 55.0,
         "backfills next valid token's boundary embedding",
         fs=8.0, color=ORANGE, rotation=90)

    # ======================================================= legend (bottom)
    def sample_line(x0, y0, ls, color):
        a.annotate("", xy=(x0 + 5.2, y0), xytext=(x0, y0),
                   arrowprops=dict(arrowstyle="-|>", color=color, lw=1.35,
                                   shrinkA=0, shrinkB=0, mutation_scale=9.5,
                                   linestyle=ls), zorder=6)

    y1, y2 = -0.10, -1.95
    sample_line(8.0, y1, "solid", ARROW)
    text(14.2, y1, "data flow", fs=7.4, color=INK, ha="left")
    sample_line(27.0, y1, DASH, BLUE)
    text(33.2, y1, "read-only semantic tap (no residual to Layer 7)",
         fs=7.4, color=INK, ha="left")
    box(81.3, y1, 4.0, 2.0, PURPLE, "#FAF7FD", lw=1.0, ls=PDASH, zorder=6)
    text(84.5, y1, "training-only heads (removed at inference)",
         fs=7.4, color=INK, ha="left")

    sample_line(8.0, y2, DASH, ORANGE)
    text(14.2, y2,
         "boundary feedback — training: gold boundary labels (teacher forcing); "
         "generation: self-predicted boundary backfills next token",
         fs=7.4, color=INK, ha="left")

    fig.canvas.draw()
    inv = a.transData.inverted()
    for tx in a.texts:
        bb = tx.get_window_extent(fig.canvas.get_renderer())
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if x0 < 0.2 or x1 > XMAX - 0.2 or y0 < -3.1 or y1 > YMAX - 0.2:
            warnings.append(
                f"CANVAS EDGE: {tx.get_text()!r} bbox=({x0:.1f},{y0:.1f})-"
                f"({x1:.1f},{y1:.1f})")

    if warnings:
        print("LAYOUT WARNINGS:")
        for w in warnings:
            print("  ", w)
    else:
        print("layout check: no text overflow detected")

    for stem in ("model_v3", "model_v3_paper"):
        fig.savefig(OUT / f"{stem}.pdf")
        fig.savefig(OUT / f"{stem}.png", dpi=260)
    plt.close(fig)
    print("wrote", OUT / "model_v3.pdf/.png", "and", OUT / "model_v3_paper.pdf/.png")


if __name__ == "__main__":
    fig_model_v3_en()
