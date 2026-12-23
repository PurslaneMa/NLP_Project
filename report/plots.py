import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({
    "font.family": "Microsoft YaHei",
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
INK, MUTED, GRID = "#24323F", "#6B7A8C", "#E4E9F0"
S42, S43 = "#2F6FA8", "#C7544B"


def panel(ax, tag, title, ylabel=None):
    ax.set_title(f"{tag}  {title}", loc="left", fontsize=9.2, fontweight="bold", color=INK, pad=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(name + ".pdf")
    fig.savefig(name + ".png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- layers (E1)
def fig_layers():
    p = [93.73, 93.78, 92.84, 87.6, 85.33, 83.9, 80.39, 77.86, 74.91, 72.7, 70.4, 68.93, 66.79,
         65.71, 64.21, 63.78, 62.84, 62.19, 63.05, 65.92, 69.1, 69.97, 67.96, 66.59, 63.11, 61.78,
         58.77, 51.56, 48.13, 60.04]
    q = [88.12, 85.30, 83.42, 74.27, 70.01, 66.99, 62.19, 56.88, 53.04, 49.72, 47.28, 44.65, 42.17,
         40.75, 39.17, 38.54, 37.87, 37.52, 39.16, 44.22, 51.09, 53.93, 52.77, 50.02, 47.49, 44.95,
         42.69, 39.27, 39.16, 49.63]
    g = [32.14, 44.63, 50.77, 53.97, 54.97, 55.84, 58.36, 60.09, 61.22, 61.57, 61.82, 62.58, 61.7,
         60.91, 63.15, 63.05, 63.01, 63.49, 61.23, 61.35, 58.7, 60.01, 59.31, 59.4, 59.33, 58.34,
         59.49, 59.07, 60.37, 63.85]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.5), layout="constrained")
    xt = [0, 7, 14, 21, 29]
    xl = ["嵌入", "7", "14", "21", "归一化"]

    for ax, y, col, sel, ref, reflab in [
        (a, p, BLUE, 1, 99.38, "查字表 99.38"),
        (b, g, RED, 2, 70.05, "标点规则 70.05"),
    ]:
        ax.plot(range(30), y, color=col, lw=1.5, zorder=2)
        ax.scatter(range(30), y, s=9, color=col, zorder=3)
        if ax is a:
            ax.plot(range(30), q, color=TEAL, lw=1.35, ls=(0, (4, 2)), zorder=2)
            ax.scatter(range(30), q, s=6, color=TEAL, zorder=3)
            ax.text(15.2, 32.8, "置换拼音", color=TEAL, fontsize=7.4)
        ax.axhline(ref, color=PURPLE, lw=1.1, ls=(0, (5, 3)), zorder=1)
        ax.text(29.6, ref + 1.2, reflab, ha="right", va="bottom", fontsize=7.4, color=PURPLE)
        ax.scatter([sel], [y[sel]], s=54, color=col, edgecolor="white", lw=1.3, zorder=5)
        ax.set_xticks(xt, xl)
        ax.set_xlim(-1.3, 30.3)

    panel(a, "(a)", "逐层完整拼音准确率 (%)")
    a.set_ylim(30, 105)
    a.set_yticks([40, 60, 80, 100])
    a.annotate("第 1 层 93.78", xy=(1, 93.78), xytext=(6.2, 97.2), fontsize=7.6, color=BLUE,
               arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, shrinkB=3))

    panel(b, "(b)", "逐层强边界 F1 (%)")
    b.set_ylim(25, 80)
    b.set_yticks([30, 40, 50, 60, 70, 80])
    b.annotate("第 2 层 50.77", xy=(2, 50.77), xytext=(5.0, 40.8), fontsize=7.6, color=RED,
               arrowprops=dict(arrowstyle="-", color=RED, lw=0.7, shrinkB=3))
    save(fig, "layers")


# ---------------------------------------------------------------- delta (V1 E2/E3)
def fig_delta():
    # PPL minus LoRA, in per-mille-ish PPL units (negative is better)
    rows = [("字符", -0.03555, -0.02531), ("卷积", +0.00072, +0.00631), ("记忆", -0.03727, -0.03622),
            ("+拼音", -0.02208, -0.03341), ("置换码", -0.03436, -0.02356)]
    b42 = [0.01519, 0.000307, 0.017027, 0.008132]
    b43 = [0.00281, 0.001364, 0.010511, 0.003878]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.55), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1.15, 1]))

    yy = np.arange(len(rows))[::-1]
    for y, (name, v42, v43) in zip(yy, rows):
        a.plot([v42, v43], [y, y], color="#C9D2DD", lw=1.2, zorder=1)
        a.scatter(v42, y, s=30, color=S42, marker="o", zorder=3)
        a.scatter(v43, y, s=30, color=S43, marker="D", zorder=3)
    a.axvline(0, color="#4A5568", lw=0.9)
    a.set_yticks(yy, [r[0] for r in rows])
    a.set_xlim(-0.043, 0.012)
    a.set_xticks([-0.04, -0.03, -0.02, -0.01, 0, 0.01])
    a.set_xlabel("ΔPPL 相对 LoRA（负值更好）", fontsize=8.2)
    a.grid(axis="x", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    panel(a, "(a)", "相对 LoRA 的困惑度变化")

    x = np.arange(4)
    b.plot(x, b42, color=S42, marker="o", ms=4.2, lw=1.4, label="种子 42")
    b.plot(x, b43, color=S43, marker="D", ms=4.2, lw=1.4, ls=(0, (5, 2.2)), label="种子 43")
    b.axhline(0, color="#4A5568", lw=0.9)
    b.set_xticks(x, ["RF8", "RF32", "RF64", "RF128"])
    b.set_ylim(-0.0012, 0.020)
    b.set_yticks([0, 0.005, 0.010, 0.015, 0.020])
    b.set_ylabel("ΔPPL（加拼音 − 纯字符）", fontsize=8.2)
    b.annotate("正值：拼音更差", xy=(2.6, 0.0183), fontsize=7.2, color=MUTED, ha="center")
    panel(b, "(b)", "加入拼音后的困惑度变化")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=S42, marker="o", ms=4.2, lw=1.4, label="种子 42"),
         Line2D([], [], color=S43, marker="D", ms=4.2, lw=1.4, ls=(0, (5, 2.2)), label="种子 43")]
    fig.legend(handles=h, loc="outside lower center", ncol=2, fontsize=7.4, handletextpad=0.4, columnspacing=1.6)
    save(fig, "delta")


# ---------------------------------------------------------------- history (E4)
def fig_history():
    s42 = [71.84, 38.60, 21.32, 12.5, 7.95, 2.80, .80, .45]
    s43 = [76.13, 45.36, 25.24, 14.96, 8.42, 5.60, .98, .51]
    M = np.array([
        [9.1, 30.65, 30.2, 23.65, 16.3, 10.3, 6.1, 3.6],
        [21.4, 26.35, 29, 23.3, 16.25, 10.3, 6.1, 3.6],
        [32.5, 30.9, 28.65, 23.2, 16.15, 10.25, 6.1, 3.6],
        [40.15, 34.85, 28.75, 23.2, 16.15, 10.2, 6.1, 3.6],
        [45.7, 38.35, 30, 23.35, 16.25, 10.25, 6.1, 3.6],
        [49.35, 41.15, 31.45, 23.65, 16.3, 10.3, 6.1, 3.6],
        [51.35, 43.1, 32.8, 24.05, 16.4, 10.3, 6.1, 3.6],
        [51.95, 43.95, 33.9, 24.45, 16.55, 10.35, 6.1, 3.6],
    ])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.55), layout="constrained",
                               gridspec_kw=dict(width_ratios=[1, 1.28]))
    x = np.arange(1, 9)
    a.plot(x, s42, color=S42, marker="o", ms=3.8, lw=1.4, label="种子 42")
    a.plot(x, s43, color=S43, marker="D", ms=3.8, lw=1.4, ls=(0, (5, 2.2)), label="种子 43")
    a.annotate("卷积前 71.8 / 76.1", xy=(1, 71.84), xytext=(1.4, 82), fontsize=7.2, color=MUTED,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=2))
    a.annotate("第 8 层 0.45 / 0.51", xy=(8, .48), xytext=(4.6, 26), fontsize=7.2, color=MUTED,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkB=2))
    a.set_xticks(x)
    a.set_xlim(0.6, 8.4)
    a.set_ylim(0, 88)
    a.set_yticks([0, 20, 40, 60, 80])
    a.set_xlabel("尺度 k（感受野 $R_k$）", fontsize=8.2)
    a.legend(loc="upper right", fontsize=7.2, handletextpad=0.4)
    panel(a, "(a)", "末字完整拼音准确率 (%)")

    b.grid(False)
    cmap = LinearSegmentedColormap.from_list("js", ["#F6F9FC", "#DAE7F3", "#9CC0DF", "#4C86B8", "#1E4D78"])
    im = b.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=56)
    for (i, j), v in np.ndenumerate(M):
        b.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.6,
               color="white" if v > 34 else "#22313F")
    b.set_xticks(range(8), ["1", "2", "4", "8", "16", "32", "64", "128"])
    b.set_yticks(range(8), range(1, 9))
    b.set_xlabel("历史窗口宽度", fontsize=8.2)
    b.set_ylabel("尺度 k", fontsize=8.2)
    b.tick_params(length=2)
    panel(b, "(b)", "历史音节分布误差（JS × 100）")
    b.set_ylabel("尺度 k", fontsize=8.2)
    cb = fig.colorbar(im, ax=b, fraction=0.045, pad=0.025)
    cb.ax.tick_params(labelsize=6.6, length=2)
    cb.outline.set_linewidth(0.5)
    save(fig, "history")


# ---------------------------------------------------------------- model (V2)
def fig_model():
    fig, a = plt.subplots(figsize=(6.6, 4.2))
    fig.subplots_adjust(0.008, 0.008, 0.992, 0.988)
    a.set_xlim(0, 100)
    a.set_ylim(0, 103)
    a.axis("off")

    FILL = {BLUE: "#E8F0F8", RED: "#FBEDEA", PURPLE: "#F1ECF8", MUTED: "#F4F6F9", "#8B98A8": "#FFFFFF"}
    EDGE_PLAIN = "#A9B7C7"

    def box(cx, cy, w, h, text, ec, fs=7.5, fill=None, lw=0.9, weight="normal", tcolor=None):
        p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=1.0",
                           fc=fill or FILL.get(ec, "#F4F6F9"), ec=ec, lw=lw, zorder=2)
        a.add_patch(p)
        a.text(cx, cy, text, ha="center", va="center", fontsize=fs,
               color=tcolor or (INK if ec == EDGE_PLAIN else ec), fontweight=weight, linespacing=1.28, zorder=3)

    def vlink(x, y1, y2, color="#7C8B9C", lw=0.9):
        a.annotate("", xy=(x, y2), xytext=(x, y1),
                   arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                   mutation_scale=8))

    def hline(pts, color, lw=1.0, arrow=True):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        a.plot(xs, ys, color=color, lw=lw, zorder=1, solid_capstyle="round", solid_joinstyle="round")
        if arrow:
            a.annotate("", xy=pts[-1], xytext=pts[-2],
                       arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
                                       mutation_scale=8))

    # column headers
    a.text(17.0, 100.6, "文本主干（Qwen3-1.7B-Base + LoRA）", ha="center", va="center",
           fontsize=8.6, fontweight="bold", color=BLUE)
    a.text(74.5, 100.6, "语音与韵律分支", ha="center", va="center",
           fontsize=8.6, fontweight="bold", color=RED)

    ys = [93.0, 84.6, 76.2, 67.8, 59.4, 51.0, 42.6, 34.2, 25.8, 17.4]
    left = [
        ("已生成的词元", EDGE_PLAIN, None, "normal", 7.3),
        ("Qwen 块 1–6", EDGE_PLAIN, None, "normal", 7.3),
        ("Qwen 块 7（输出语义状态）", BLUE, None, "normal", 7.3),
        ("Qwen 块 8–13", EDGE_PLAIN, None, "normal", 7.3),
        ("第 14 层：交叉注意 + 门控", BLUE, "#DDE9F5", "bold", 7.3),
        ("Qwen 块 15–20", EDGE_PLAIN, None, "normal", 7.3),
        ("第 21 层：交叉注意 + 门控", BLUE, "#DDE9F5", "bold", 7.3),
        ("Qwen 块 22–28", EDGE_PLAIN, None, "normal", 7.3),
        ("最终读取：局部 H0 + 全局槽，双门控", BLUE, "#DDE9F5", "bold", 6.9),
        ("LM Head → 下一词元", EDGE_PLAIN, None, "normal", 7.3),
    ]
    for y, (t, ec, fc, wt, fs) in zip(ys, left):
        box(17.0, y, 29.0, 5.2, t, ec, fs=fs, fill=fc, weight=wt, lw=1.0 if wt == "bold" else 0.85)
    for i in range(len(ys) - 1):
        vlink(17.0, ys[i] - 2.6, ys[i + 1] + 2.6)

    rys = [93.0, 84.6, 76.2, 67.8, 59.4, 51.0]
    right = [
        "汉字 + 拼音（声母 / 韵母 / 声调，可选）",
        "词元内小 Transformer 与池化",
        "局部特征 H0",
        "因果卷积 × 7（8 个尺度）",
        "逐尺度可学习查询（38 个槽）",
        "动态记忆 M（前缀加权汇聚）",
    ]
    for y, t in zip(rys, right):
        box(74.5, y, 39.0, 5.2, t, RED, fs=7.5)
    for i in range(len(rys) - 1):
        vlink(74.5, rys[i] - 2.6, rys[i + 1] + 2.6, color=RED)
    # semantic fusion + prosodic latents
    box(74.5, 42.6, 39.0, 5.2, "语义融合（因果交叉注意，读第 7 层）", PURPLE, fs=7.5)
    vlink(74.5, 59.4 - 2.6, 42.6 + 2.6, color=PURPLE)
    box(74.5, 34.2, 39.0, 5.2, "韵律潜变量", PURPLE, fs=7.5, weight="bold", fill="#E6DDF3")
    vlink(74.5, 42.6 - 2.6, 34.2 + 2.6, color=PURPLE)
    box(74.5, 24.0, 39.0, 6.0, "辅助头（仅训练时）：局部拼音 · 边界 · 历史分布", PURPLE, fs=7.0,
        fill="#FAF7FD", lw=0.85)
    a.patches[-1].set_linestyle((0, (3, 2)))
    vlink(74.5, 34.2 - 2.6, 24.0 + 3.0, color=PURPLE, lw=0.8)

    # lane 1: Qwen layer 7 semantic state -> semantic fusion (enter upper part of box edge)
    hline([(31.5, 76.2), (50.0, 76.2), (50.0, 44.8), (55.0, 44.8)], color=BLUE, lw=1.0)
    a.text(51.2, 60.5, "语义状态", rotation=90, ha="left", va="center", fontsize=7.0, color=BLUE)

    # lane 2: prosodic latents bus -> readout at 14 / 21 / final
    hline([(55.0, 34.2), (45.0, 34.2), (45.0, 59.4), (31.5, 59.4)], color=PURPLE, lw=1.0)
    hline([(45.0, 42.6), (31.5, 42.6)], color=PURPLE, lw=1.0)
    hline([(45.0, 25.8), (31.5, 25.8)], color=PURPLE, lw=1.0)
    a.text(46.1, 51.0, "潜变量", rotation=90, ha="left", va="center", fontsize=7.0, color=PURPLE)

    a.text(50.0, 7.5, "辅助头只在训练时接入，推理时移除；虚线框表示辅助监督。",
           ha="center", va="center", fontsize=7.0, color=MUTED)
    save(fig, "model")


if __name__ == "__main__":
    fig_layers()
    fig_delta()
    fig_history()
    fig_model()
    print("done")
