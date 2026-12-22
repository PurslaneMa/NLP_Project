"""Exploratory frozen LM rescoring. Run from NLP with python -m prosody.sound_choice."""

import json
import hashlib
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import Qwen3ForCausalLM
from .phonetics import readings, ids, align, I, F as FINALS

sizes = (len(I) + 2, len(FINALS) + 2, 6)
grid = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]


@lru_cache(None)
def first(c):
    return tuple(ids(readings(c)[0])) if "\u3400" <= c <= "\u9fff" else (0, 0, 0)


@torch.no_grad()
def collect(lm, tok, lines):
    # Lexicon fixed before scoring. Byte fragments and non-Han tokens retain their mass.
    lex = [
        first(tok.decode([i], skip_special_tokens=False)[:1])
        for i in range(tok.get_vocab_size(False))
    ]
    lex.extend([(0, 0, 0)] * (lm.config.vocab_size - len(lex)))
    table, group = torch.tensor(lex).unique(dim=0, return_inverse=True)
    assert not table[0].any()
    group = group.cuda()
    rows = []
    for ix, line in enumerate(lines):
        if ix % 2000 == 0:
            print("phonetics", ix, flush=True)
        ts, chunks = align(tok, line)
        seen = [(0, 0, 0)] * 4
        prefix = ""
        for j, part in enumerate(chunks[:-1]):
            prefix += part
            if part:
                for py in readings(prefix)[-len(part) :]:
                    if py:
                        seen.append(tuple(ids(py)))
            rows.append((ts[j + 1], seen[-4:]))
    masses = []
    gold = []
    for start in range(0, len(lines), 8):
        if start % 1000 == 0:
            print("Qwen", start, flush=True)
        seq = [torch.tensor(align(tok, s)[0]) for s in lines[start : start + 8]]
        x = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True).cuda()
        mask = (
            torch.arange(x.size(1), device="cuda")[None, :]
            < torch.tensor(list(map(len, seq)), device="cuda")[:, None]
        )
        h = lm.model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        h = h[:, :-1][mask[:, 1:]]
        targets = x[:, 1:][mask[:, 1:]]
        for a, b in zip(h.split(64), targets.split(64)):
            p = lm.lm_head(a).float().log_softmax(-1)
            gold.append(-p.gather(1, b[:, None]).flatten())
            masses.append(
                p.new_zeros((len(a), len(table)), dtype=torch.float64)
                .scatter_add_(1, group.expand_as(p), p.double().exp())
                .float()
            )
    y, history = zip(*rows)
    nll = torch.cat(gold).double()
    mass = torch.cat(masses).double()
    print("alignment", len(rows), len(nll), "max mass error", float((mass.sum(1) - 1).abs().max()))
    assert len(rows) == len(nll) and torch.allclose(mass.sum(1), torch.ones_like(nll), atol=1e-4)
    return (
        table.cuda(),
        group[torch.tensor(y, device="cuda")],
        torch.tensor(history, device="cuda"),
        nll,
        mass,
    )


def run():
    import sys

    name = sys.argv[1]
    path = Path("../data/extended") / (name + ".txt")
    lines = path.read_text(encoding="utf8").splitlines()
    n = len(lines)
    assert n == len(set(lines))
    out = Path("runs") / ("choice_" + name)
    out.mkdir(exist_ok=False)
    tok = Tokenizer.from_file("../base/tokenizer.json")
    lm = (
        Qwen3ForCausalLM.from_pretrained("../base", dtype=torch.bfloat16, local_files_only=True)
        .cuda()
        .eval()
        .requires_grad_(False)
    )
    table, g, history, nll, mass = collect(lm, tok, lines)
    del lm
    counts = torch.tensor([len(align(tok, s)[0]) - 1 for s in lines], device="cuda")
    sid = torch.repeat_interleave(torch.arange(n, device="cuda"), counts)
    parts = {
        "train": sid < n * 7 // 10,
        "dev": (sid >= n * 7 // 10) & (sid < n * 85 // 100),
        "test": sid >= n * 85 // 100,
    }
    tr = parts["train"] & (g > 0)
    y = table[g]

    def means(x):
        return {name: x[m].mean(0).tolist() for name, m in parts.items()}

    results = dict(
        corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        grid=grid,
        baseline=means(nll),
        coverage=means((g > 0).float()),
        counts={k: int(v.sum()) for k, v in parts.items()},
    )
    print(results, flush=True)
    prior = [
        (torch.bincount(v[tr], minlength=s) + 1).float().log().log_softmax(0)
        for v, s in zip(y.T, sizes)
    ]
    for width in (1, 2, 4):
        x = (
            torch.cat(
                [F.one_hot(col, n) for col, n in zip(history[:, -width:].unbind(-1), sizes)], -1
            )
            .flatten(1)
            .float()
        )
        for shuffle in (False, True):
            torch.manual_seed(42)
            head = torch.nn.Linear(x.size(1), sum(sizes), device="cuda")
            with torch.no_grad():
                head.weight.zero_()
                head.bias.copy_(torch.cat(prior))
            opt = torch.optim.AdamW(head.parameters(), lr=0.015)
            train_x = x[tr]
            if shuffle:
                train_x = train_x[torch.randperm(len(train_x), device="cuda")]
            for _ in range(20):
                logits = head(train_x).split(sizes, -1)
                loss = sum(F.cross_entropy(p, t) for p, t in zip(logits, y[tr].T))
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = [p.log_softmax(1) for p in head(x).split(sizes, -1)]
                chunks = []
                gold_gain = []
                for i in range(0, len(x), 4096):
                    sl = slice(i, i + 4096)
                    gain = sum((p[sl] - b)[:, c] for p, b, c in zip(pred, prior, table.T))
                    w = mass[sl, 1:].contiguous()
                    true = gain.gather(1, g[sl, None]).flatten()
                    gold_gain.append(true)
                    chunk = []
                    for alpha in grid:
                        z = (
                            (w * (gain[:, 1:] * alpha).double().expm1()).sum(1)
                            / w.sum(1).clamp_min(1e-30)
                        ).log1p()
                        chunk.append(nll[sl] + torch.where(g[sl] > 0, z - alpha * true, 0.0))
                    chunks.append(torch.stack(chunk, 1))
                scores = torch.cat(chunks)
                gold_gain = torch.cat(gold_gain)
                assert torch.allclose(scores[:, 0], nll)
                metrics = means(scores)
                best = min(range(len(grid)), key=metrics["dev"].__getitem__)
                info = dict(
                    nll=metrics,
                    dev_alpha=grid[best],
                    sound_gain_nats={
                        k: gold_gain[m & (g > 0)].mean().item() for k, m in parts.items()
                    },
                )
                key = f"history{width}_" + ("shuffled" if shuffle else "real")
                mask = parts["test"]
                delta = scores[:, best] - nll
                dist = torch.zeros(n, dtype=torch.double, device="cuda").scatter_add_(0, sid, delta)
                test_idx = torch.arange(n * 85 // 100, n, device="cuda")
                gen = torch.Generator(device="cuda").manual_seed(2026)
                pick = test_idx[
                    torch.randint(
                        len(test_idx), (1000, len(test_idx)), generator=gen, device="cuda"
                    )
                ]
                d = dist[pick].sum(1) / counts[pick].sum(1)
                info["paired_delta_ci95"] = torch.quantile(d, d.new_tensor([0.025, 0.975])).tolist()
                results[key] = info
                print(key, info, flush=True)
    (out / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
