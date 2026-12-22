import sys, json, codecs, math
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
import mauve
from tokenizers import Tokenizer
from prosody.phonetics import BYTE
from transformers import AutoTokenizer, AutoModel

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
test = [int(x) for x in np.flatnonzero(data['splits'] == 2)]
assert len(test) == 505

arms = sys.argv[1:] or ['A', 'B', 'C', 'D']
texts_by = {}
ref_texts = [detok(words[idx, 128:256]) for idx in test]
for arm in arms:
    rows = {}
    with (D / f'{arm}-42' / 'continuations.jsonl').open() as f:
        for line in f:
            k, row = json.loads(line)
            rows[int(k)] = row
    assert len(rows) == 505
    texts_by[arm] = [detok(rows[idx]) for idx in test]

ft = AutoTokenizer.from_pretrained('../base', padding_side='right')
ft.pad_token = ft.eos_token
encoder = AutoModel.from_pretrained('../base', dtype=torch.bfloat16).cuda().eval()


@torch.inference_mode()
def feats(texts):
    out = []
    for i in range(0, len(texts), 16):
        sub = [s or ft.eos_token for s in texts[i:i + 16]]
        enc = ft(sub, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
        h = encoder(**enc, use_cache=False).last_hidden_state
        last = enc.attention_mask.sum(1) - 1
        out.append(h[torch.arange(len(sub), device='cuda'), last].float().cpu().numpy())
        if i % 160 == 0:
            print('feat', i, len(texts), flush=True)
    return np.concatenate(out)


ref_f = feats(ref_texts)
res = {}
for arm in arms:
    gen_f = feats(texts_by[arm])
    r = {}
    for nb in [8, 16, 32]:
        vals = []
        for seed in range(5):
            v = float(mauve.compute_mauve(p_features=ref_f.copy(), q_features=gen_f.copy(),
                                          num_buckets=nb, seed=seed, verbose=False).mauve)
            vals.append(v)
        r[str(nb)] = vals
        print(arm, nb, vals, np.mean(vals), flush=True)
    res[arm] = r
outdir = D / 'score42'
outdir.mkdir(exist_ok=True)
(outdir / 'mauve.json').write_text(json.dumps(res, indent=2))
print('DONE', outdir / 'mauve.json')
