import sys, json, math, codecs, random
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from tokenizers import Tokenizer
from prosody.phonetics import BYTE
from transformers import AutoTokenizer, AutoModelForSequenceClassification

D = Path('runs/E6')
tok_file = Tokenizer.from_file('../base/tokenizer.json')


@lru_cache(None)
def raw(tid):
    s = tok_file.id_to_token(tid)
    return bytes(BYTE[c] for c in s) if s and all(c in BYTE for c in s) else b''


def detok(ids):
    dec = codecs.getincrementaldecoder('utf8')('replace')
    return dec.decode(b''.join(raw(int(i)) for i in ids), final=False)


data = np.load('runs/E2/data.npz')
words = data['words'].reshape(-1, 513)
splits = data['splits']
test = [int(x) for x in np.flatnonzero(splits == 2)]
assert len(test) == 505


def load_arm(arm):
    rows = {}
    p = D / f'{arm}-42' / 'continuations.jsonl'
    with p.open() as f:
        for line in f:
            k, row = json.loads(line)
            rows[int(k)] = row
    assert len(rows) == 505, (arm, len(rows))
    out = {}
    for idx in test:
        assert idx in rows, (arm, idx)
        out[idx] = (detok(words[idx, :128]), detok(rows[idx]))
    return out


arms = sys.argv[1:] or ['A', 'B', 'C', 'D']
data_by = {a: load_arm(a) for a in arms}
for a in arms:
    print('loaded', a, len(data_by[a]), flush=True)

judge_dir = '../judge/reward'
tok = AutoTokenizer.from_pretrained(judge_dir, local_files_only=True, padding_side='right')
judge = AutoModelForSequenceClassification.from_pretrained(
    judge_dir, dtype=torch.bfloat16, local_files_only=True, num_labels=1, device_map={'': 0}
).eval()
judge.config.pad_token_id = tok.pad_token_id

pairs = []
for a in arms:
    for idx in test:
        prompt, cont = data_by[a][idx]
        pairs.append((a, idx, prompt, cont))
order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][2]) + len(pairs[i][3]))
scores = {a: {} for a in arms}
with torch.no_grad():
    for s in range(0, len(order), 16):
        idxs = order[s:s + 16]
        texts = [
            tok.apply_chat_template(
                [dict(role='user', content='请自然续写下列中文，直接输出续文。\n' + pairs[i][2]),
                 dict(role='assistant', content=pairs[i][3])],
                tokenize=False,
            )
            for i in idxs
        ]
        enc = tok(texts, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda:0')
        vals = judge(**enc).logits.float().flatten().tolist()
        for i, v in zip(idxs, vals):
            a, idx, _, _ = pairs[i]
            scores[a][idx] = float(v)
        if s % 160 == 0:
            print('scored', s, len(order), flush=True)

rng = np.random.default_rng(42)
summary = {}
for a in arms:
    vals = np.array([scores[a][idx] for idx in test], dtype=np.float64)
    boot = np.array([vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(10000)])
    summary[a] = dict(n=len(vals), mean=float(vals.mean()),
                      ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
    print('SUMMARY', a, summary[a], flush=True)

# paired differences between conditions on the same 505 prefixes
diffs = {}
for a, b in [('Sfull', 'full')]:
    if a in scores and b in scores:
        d = np.array([scores[a][idx] - scores[b][idx] for idx in test], dtype=np.float64)
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        diffs[f'{a}-{b}'] = dict(mean=float(d.mean()),
                                 ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                 wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))
        print('DIFF', f'{a}-{b}', diffs[f'{a}-{b}'], flush=True)

outdir = D / 'score42'
outdir.mkdir(exist_ok=True)
(outdir / 'reward.json').write_text(json.dumps(dict(
    summary=summary,
    diffs=diffs,
    scores={a: {str(k): v for k, v in scores[a].items()} for a in arms},
), ensure_ascii=False, indent=2))
print('DONE', outdir / 'reward.json', flush=True)
