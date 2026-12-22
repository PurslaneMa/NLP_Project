"""Offline text-only proposals. Never pass bidirectional teacher states into a causal LM."""

import json
import random
import re
import argparse
from collections import Counter
from pathlib import Path
import torch
from torch import nn


def parse(line):
    chars = []
    labels = []
    for item in re.findall(r"#[1-4]|[一-鿿]", line):
        if item.startswith("#"):
            if not labels or labels[-1]:
                return
            labels[-1] = int(item[1])
        else:
            chars.append(item)
            labels.append(0)
    if 6 <= len(chars) <= 70 and labels[-1] == 4 and 4 not in labels[:-1]:
        return "".join(chars), labels


class Boundary(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 96, padding_idx=0)
        self.rnn = nn.GRU(96, 128, num_layers=2, dropout=0.15, batch_first=True, bidirectional=True)
        self.out = nn.Linear(256, 5)

    def forward(self, x, lens):
        z = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lens, batch_first=True, enforce_sorted=False
        )
        h, _ = self.rnn(z)
        return self.out(nn.utils.rnn.pad_packed_sequence(h, batch_first=True)[0])


def batches(rows, vocab, device):
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        lengths = [len(s) for s, y in batch]

        def pad(a, p):
            return torch.tensor([v + [p] * (max(lengths) - len(v)) for v in a], device=device)

        yield (
            pad([[vocab.get(c, 1) for c in s] for s, y in batch], 0),
            lengths,
            pad([y for s, y in batch], -100),
        )


def train(root, out, device):
    lines = (root / "prosody.txt").read_text().splitlines()
    exclude = set()
    for name in ["zh20k.txt", "udnew.txt", "../pilot500.txt"]:
        exclude.update(re.sub("[^一-鿿]", "", s) for s in (root / name).read_text().splitlines())
    rows = []
    for s in lines:
        r = parse(s)
        if r and r[0] not in exclude:
            exclude.add(r[0])
            rows.append(r)
    # Contiguous held-out tail before training order shuffling.
    fit, test = rows[:-5000], rows[-5000:]
    rng = random.Random(2026)
    rng.shuffle(fit)
    vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(s for s, _ in fit))))}
    net = Boundary(len(vocab) + 2).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    print("training", len(fit), len(test), len(vocab), flush=True)
    for epoch in range(4):
        rng.shuffle(fit)
        net.train()
        for x, lens, y in batches(fit, vocab, device):
            loss = nn.functional.cross_entropy(net(x, lens).flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        print(epoch, float(loss), flush=True)
    net.eval()
    cm = torch.zeros(5, 5, dtype=torch.long, device=device)
    with torch.no_grad():
        for x, lens, y in batches(test, vocab, device):
            pred = net(x, lens).argmax(-1)
            mask = (y >= 0) & (y != 4)
            cm += torch.bincount((5 * y[mask] + pred[mask]), minlength=25).reshape(5, 5)
    f1 = 2 * cm.diag() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    report = dict(
        train=len(fit),
        heldout=len(test),
        internal_confusion=cm.tolist(),
        internal_f1=f1[:4].tolist(),
    )
    print(report, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(vocab=vocab, weights=net.state_dict()), out / "boundary.pt")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


def propose(text, probs):
    import jieba.posseg as pos
    import jieba.analyse as analyse

    n = len(text)
    b = [None] * n
    pause = [None] * n
    conf = [None] * n
    ix = [i for i, c in enumerate(text) if "一" <= c <= "鿿"]
    for j, i in enumerate(ix):
        b[i] = int(probs[j, :4].argmax()) if j < len(ix) - 1 else 4
        conf[i] = round(float(probs[j, b[i]]), 4)
        if j < len(ix) - 1:
            pause[i] = round(float(probs[j, 2] + probs[j, 3]), 4)
    # Heuristic semantic focus spans only. Never manufacture acoustic stress or silence labels.
    keywords = dict(analyse.extract_tags(text, topK=12, withWeight=True))
    words = []
    offset = 0
    for word, tag in pos.cut(text):
        start = text.index(word, offset)
        offset = start + len(word)
        if tag.startswith(("n", "v", "a", "m")) and word in keywords:
            words.append((keywords[word], start, offset))
    focus = [dict(start=i, end=j, text=text[i:j]) for _, i, j in sorted(words, reverse=True)[:2]]
    return dict(
        text=text,
        source="text_weak_v1",
        boundary=b,
        confidence=conf,
        pause_boundary_score=pause,
        focus_candidates=focus,
        stress=None,
        pause_ms=None,
    )


@torch.no_grad()
def apply(path, out, device):
    ck = torch.load(out / "boundary.pt", weights_only=True, map_location=device)
    net = Boundary(len(ck["vocab"]) + 2).to(device)
    net.load_state_dict(ck["weights"])
    net.eval()
    lines = path.read_text().splitlines()
    rows = [(re.sub("[^一-鿿]", "", s), []) for s in lines]
    if not all(1 <= len(s) <= 70 for s, _ in rows):
        raise ValueError("split into 1..70 Han characters")
    count = Counter()
    offset = 0
    with (out / (path.stem + ".weak.jsonl")).open("w") as f:
        for x, lens, _ in batches(rows, ck["vocab"], device):
            for p in net(x, lens).softmax(-1).cpu():
                row = propose(lines[offset], p)
                count.update(v for v in row["boundary"] if v is not None)
                print(json.dumps(row, ensure_ascii=False), file=f)
                offset += 1
    print("annotated", offset, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--root", type=Path, default=Path("../data/extended"))
    p.add_argument("--out", type=Path, default=Path("runs/weak01"))
    p.add_argument("--input", type=Path)
    a = p.parse_args()
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.train:
        train(a.root, a.out, device)
    if a.input:
        apply(a.input, a.out, device)
