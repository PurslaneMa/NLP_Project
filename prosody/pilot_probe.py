"""Current token-end phonetic probes. Never used by the generator."""

from collections import Counter
import csv
import random
from functools import lru_cache
import torch
from torch.nn import functional as F
from pypinyin import pinyin, Style
from .phonetics import align, readings, ids, I, F as FINALS

SIZES = (len(I), len(FINALS), 5)


@lru_cache(None)
def poly(c):
    return len(pinyin(c, style=Style.TONE3, heteronym=True)[0]) > 1


def prepare(lines, tok, seed, limit):
    rows = []
    seen = set()
    stats = Counter()
    for line in lines:
        text = line.strip()
        key = "".join(c for c in text if c.isalnum())
        if not key or key in seen:
            continue
        seen.add(key)
        ts, parts = align(tok, text)
        if len(ts) < 2 or len(ts) > 256:
            stats["skipped_length"] += 1
            continue
        labels = []
        py = readings(text)
        pos = 0
        for j, part in enumerate(parts):
            pos += len(part)
            stats["tokens"] += 1
            stats[
                "empty_byte_step" if not part else "single_char" if len(part) == 1 else "multi_char"
            ] += 1
            if not part or not py[pos - 1]:
                continue
            i, f, t = ids(py[pos - 1])
            if min(i, f) < 2:
                continue
            labels.append((j, part[-1], (i - 2, f - 2, t - 1)))
        if labels:
            rows.append((text, ts, labels))
        if len(rows) >= limit:
            break
    if len(rows) < 10:
        raise ValueError("need at least 10 unique Chinese lines of 2..256 tokens")
    random.Random(seed).shuffle(rows)
    n = len(rows) - max(2, len(rows) // 5)
    return rows[:n], rows[n:], dict(stats)


@torch.no_grad()
def extract(lm, rows, device, batch):
    chunks = []
    labels = []
    for start in range(0, len(rows), batch):
        group = rows[start : start + batch]
        ts = [torch.tensor(r[1]) for r in group]
        tokens = torch.nn.utils.rnn.pad_sequence(ts, batch_first=True).to(device)
        mask = torch.arange(tokens.size(1))[None, :] < torch.tensor(list(map(len, ts)))[:, None]
        hs = lm.model(
            input_ids=tokens,
            attention_mask=mask.to(device),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        idx = []
        for b, (_, _, ys) in enumerate(group):
            for j, c, y in ys:
                idx.append((b, j))
                labels.append((c, y))
        b, t = torch.tensor(idx, device=device).T
        chunks.append(torch.stack([h[b, t] for h in hs]).to(device="cpu", dtype=torch.float16))
        del hs
    return torch.cat(chunks, dim=1), labels


def groups(train, labels):
    # Count every training character, including those inside multi-character tokens.
    counts = Counter("".join(r[0] for r in train))
    chars = [c for c, _ in labels]
    return {
        "all": [True] * len(chars),
        "frequent": [counts[c] >= 5 for c in chars],
        "rare": [0 < counts[c] < 5 for c in chars],
        "unseen": [counts[c] == 0 for c in chars],
        "poly_candidate": [poly(c) for c in chars],
    }


def scores(y, p, n):
    cm = torch.bincount(y * n + p, minlength=n * n).view(n, n)
    f = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return float((y == p).float().mean()), float(f[cm.sum(1) > 0].mean())


def probe(lm, train, test, a):
    x, labels = extract(lm, train, a.device, a.batch)
    v, r = extract(lm, test, a.device, a.batch)
    masks = groups(train, r)
    y = torch.tensor([item for _, item in labels], device=a.device)
    t = torch.tensor([item for _, item in r])
    majority = y.mode(0).values.cpu()
    with (a.out / "layers.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "task", "group", "count", "accuracy", "macro_f1", "majority_accuracy"])
        for k in range(len(x)):
            torch.manual_seed(a.seed)
            u = x[k].to(a.device, dtype=torch.float32)
            z = v[k].to(a.device, dtype=torch.float32)
            mu = u.mean(0)
            sd = u.std(0, unbiased=False).clamp_min(1e-4)
            u = (u - mu) / sd
            z = (z - mu) / sd
            head = torch.nn.Linear(u.shape[-1], sum(SIZES)).to(a.device)
            opt = torch.optim.AdamW(head.parameters(), lr=0.002)
            for _ in range(a.epochs):
                for ix in torch.randperm(len(u), device=a.device).split(256):
                    logits = head(u[ix]).split(SIZES, -1)
                    loss = sum(F.cross_entropy(p, y[ix, j]) for j, p in enumerate(logits))
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                for j, (name, p) in enumerate(
                    zip(("initial", "final", "tone"), head(z).split(SIZES, -1))
                ):
                    pred = p.argmax(-1).cpu()
                    for key, m in masks.items():
                        if any(m):
                            acc, f1 = scores(t[m, j], pred[m], SIZES[j])
                            w.writerow(
                                [
                                    k,
                                    name,
                                    key,
                                    sum(m),
                                    acc,
                                    f1,
                                    float((t[m, j] == majority[j]).float().mean()),
                                ]
                            )
            f.flush()
            print("probe", k, "/", len(x) - 1, flush=True)
    assert all(p.grad is None for p in lm.parameters())
    return dict(
        train=len(labels), test=len(r), groups={k: sum(v) for k, v in masks.items()}, layers=len(x)
    )


def plot(a):
    with (a.out / "layers.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    last = max(int(row["layer"]) for row in rows)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 690" font-family="sans-serif" fill="#19334b">',
        '<rect width="100%" height="100%" fill="#f7fafc"/>',
    ]

    def label(x, y, text, size=14, color="#19334b"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{text}</text>')

    label(36, 45, "拼音线性探针 · 各层准确率", 25)
    label(
        36,
        73,
        "随机权重 · 仅验证流程" if a.tiny else "Qwen3-1.7B · 当前 token 末字 · 自动读音标签",
        15,
    )
    colors = {"initial": "#007f77", "final": "#315bd1", "tone": "#b54921"}
    for j, (key, task) in enumerate(zip(colors, ["声母", "韵母", "声调"])):
        label(710 + j * 90, 46, task, 18, colors[key])
    for index, (group, name) in enumerate(
        [
            ("all", "全部"),
            ("unseen", "训练未见字"),
            ("frequent", "训练高频字"),
            ("rare", "训练低频字"),
            ("poly_candidate", "多音候选字"),
        ]
    ):
        x = 70 + 490 * (index % 2)
        y = 130 + 190 * (index // 2)
        sub = [row for row in rows if row["group"] == group]
        label(x, y - 12, name + "   n = " + (sub[0]["count"] if sub else "0"), 16)
        for pct in [0, 50, 100]:
            h = y + 120 - 1.2 * pct
            label(x - 42, h + 5, f"{pct}%", 12)
            svg.append(f'<path d="M{x} {h}h390" stroke="#d7e2ec"/>')
        for k in sorted({0, last // 2, last}):
            label(x + 390 * k / last - 4, y + 139, k, 12)
        for key, color in colors.items():
            pts = " ".join(
                f"{x + 390 * int(r['layer']) / last},{y + 120 - 120 * float(r['accuracy'])}"
                for r in sub
                if r["task"] == key
            )
            if pts:
                svg.append(
                    f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>'
                )
    label(560, 536, "读图说明", 18)
    label(560, 570, "横轴为层号，0 表示输入嵌入。")
    label(560, 598, "频次按探针训练语料统计，高频阈值为 5 次。")
    label(560, 626, "多音候选来自词典，分组可以重叠。")
    svg.append("</svg>")
    (a.out / "layers.svg").write_text("\n".join(svg), encoding="utf8")
