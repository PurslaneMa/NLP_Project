import sys, json, codecs, gzip, random, unicodedata
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

arm = sys.argv[1]
seed = int(sys.argv[2])
mode = sys.argv[3]
orig_arm = arm
tag = f'{arm}-{seed}'
SMOKE = '--smoke' in sys.argv
EPOCHS = 1 if SMOKE else 10
sys.argv = [sys.argv[0], arm, str(seed)]
torch.set_num_threads(4)
src = Path('runs/E6/pretrain_full_v3.py' if arm.startswith('P') else 'runs/E6/train_from_full_v3.py').read_text().split('kl_buffer=torch.zeros')[0]
exec(src)
import codecs
from prosody.phonetics import BYTE
exec(Path('runs/E2/prepE2.py').read_text().split("D=Path")[0])
charid = {int(c): i + 2 for i, c in enumerate(vocab)}

wt = torch.load(Path('runs/E6') / tag / 'best.pt', map_location='cpu', weights_only=True)['weights']
model.load_state_dict(wt, strict=False)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

@__import__('functools').lru_cache(None)
def raw(tid):
    s = t.id_to_token(tid)
    return bytes(BYTE[c] for c in s) if s and all(c in BYTE for c in s) else b''

def token_rows(s):
    ids = t.encode(s).ids
    dec = codecs.getincrementaldecoder('utf8')('replace')
    hist = []
    posns = []
    for j, tid in enumerate(ids):
        piece = raw(int(tid))
        chars = encode(dec.decode(piece)) if piece else []
        if chars:
            hist.append([[a, b, c, 5, charid.get(u, 1), 0] for u, a, b, c in chars])
            posns.append(j)
    return ids, hist, posns

def build_inputs(batch_texts):
    data = [token_rows(s) for s in batch_texts]
    maxT = max(len(x[0]) for x in data)
    mx = max(len(x[1]) for x in data)
    width = max([1] + [len(g) for _, h, _ in data for g in h])
    tokens = np.zeros((len(data), maxT), np.int64)
    mask = np.zeros((len(data), maxT), bool)
    x = np.zeros((len(data), mx, width, 6), np.int64)
    valid = np.zeros((len(data), mx), bool)
    posns = np.zeros((len(data), mx), np.int64)
    for j, (ids, hist, ps) in enumerate(data):
        tokens[j, :len(ids)] = ids
        mask[j, :len(ids)] = True
        for k, (part, p) in enumerate(zip(hist, ps)):
            valid[j, k] = True
            posns[j, k] = p
            x[j, k, :len(part)] = part
    tokens_t, mask_t = torch.as_tensor(tokens, device='cuda'), torch.as_tensor(mask, device='cuda')
    valid_t, posns_t = torch.as_tensor(valid, device='cuda'), torch.as_tensor(posns, device='cuda')
    for _pass in range(2):
        x_t = torch.as_tensor(x, device='cuda')
        _, _, z = decode(tokens_t, mask_t, x_t, valid_t, posns_t)
        bl = bridge.bnd(z.mean(2)).argmax(-1)
        for j, (_, hist, _) in enumerate(data):
            for k in range(1, len(hist)):
                b = int(bl[j, k - 1].item())
                for cidx in range(x.shape[2]):
                    if x[j, k, cidx, 4] != 0:
                        x[j, k, cidx, 3] = b
    return tokens_t, mask_t, torch.as_tensor(x, device='cuda'), valid_t, posns_t

def load_rows(kind):
    D = Path('runs/E02' if kind == 'pinyin' else 'runs/E1')
    ids = json.load(open(D / 'ids.json'))
    def read(k, n):
        with gzip.open('../data/e0%s/short/%s.jsonl.gz' % ('2' if kind == 'pinyin' else '1', k), 'rt') as f:
            a = f.readlines()
        if n:
            a = random.Random(42).sample(a, n)
        return list(map(json.loads, a))
    sets = [read('train', 20000), read('dev', 1000), read('test', 0)]
    assert len(sets[2]) == 2970
    assert [[r['id'] for r in s] for s in sets] == ids[:3]
    if SMOKE:
        sets = [read('train', 50)[:3], read('dev', 10)[:3], read('test', 0)[:3]]
    rows = []
    ends = []
    flags = []
    if kind == 'pinyin':
        for s in sets:
            for r in s:
                tt = r['text']
                for i, p, valid, poly, srcc in zip(r['char_index'], r['offline_phone'], r['phone_mask'], r['poly'], r['source_code'], strict=True):
                    if not valid:
                        continue
                    flags.append((poly, srcc == 'a'))
                    if min(p[:2]) < 2 or p[2] < 1:
                        continue
                    rows.append((tt[:i + 1], p[:3], i != r['char_index'][-1], i + 1 < len(tt) and unicodedata.category(tt[i + 1])[0] == 'P', r['id']))
            ends.append(len(rows))
    else:
        for s in sets:
            for r in s:
                tt = r['text']
                for i, p in zip(r['char_index'], r['offline_phone'], strict=True):
                    if min(p[:2]) < 2 or p[2] < 1:
                        continue
                    rows.append((tt[:i + 1], p[:3] + [r['boundary'][i]], i != r['char_index'][-1], i + 1 < len(tt) and unicodedata.category(tt[i + 1])[0] == 'P', r['id']))
            ends.append(len(rows))
    return rows, ends, flags, ids

def extract(kind):
    rows, ends, flags, ids = load_rows(kind)
    a, b, c = ends
    y = torch.tensor([r[1] for r in rows], device='cuda')
    print('rows', kind, ends, 'chars', len(rows), 'maxlen', max(len(r[0]) for r in rows), flush=True)
    order = sorted(range(c), key=lambda j: len(rows[j][0]))
    H = torch.empty((c, 2048), dtype=torch.bfloat16, device='cuda')
    with torch.no_grad():
        for j in range(0, c, 32):
            ix = order[j:j + 32]
            tokens, mask, x, valid, posns = build_inputs([rows[i][0] for i in ix])
            h = decode(tokens, mask, x, valid, posns)[0]
            H[ix] = h[torch.arange(len(ix), device='cuda'), torch.tensor([len(tok_seqs[rows[i][0]]) for i in ix], device='cuda') - 1].to(torch.bfloat16)
            if j % 25600 == 0:
                print('extract', kind, j, c, flush=True)
    return H, y, rows, ends, flags, ids

# patch token_rows to also keep ids list for last-token index
_orig_token_rows = token_rows
tok_seqs = {}
def token_rows(s):
    ids, hist, posns = _orig_token_rows(s)
    tok_seqs[s] = ids
    return ids, hist, posns

H, y, rows, ends, flags, ids = extract(mode)
model.cpu()
torch.cuda.empty_cache()
a, b, c = ends
D = Path('runs/E6')
rng = np.random.default_rng(seed)
out = {}
if mode == 'pinyin':
    sizes = [26, 45, 6]
    test = rows[b:]
    def evaluate(W, B):
        with torch.no_grad():
            z = (H[b:].float() @ W + B)
            parts = z.split(sizes, -1)
            pred = torch.stack([p.argmax(-1) for p in parts], -1)
            gold = y[b:]
            ok = (pred == gold).all(-1).float().mean().item()
            return ok
    res = []
    for ps in [42, 43, 44]:
        torch.manual_seed(ps)
        W = torch.empty(2048, 77, device='cuda').uniform_(-2048 ** -.5, 2048 ** -.5).requires_grad_()
        B = torch.zeros(1, 77, device='cuda', requires_grad=True)
        opt = torch.optim.AdamW([W, B], lr=.001, weight_decay=.01)
        best = float('inf'); bw = bb = None; be = 0
        for ep in range(1, EPOCHS + 1):
            perm = torch.randperm(a, device='cuda')
            tot = 0.
            for ix in perm.split(1024):
                opt.zero_grad(set_to_none=True)
                z = H[ix].float() @ W + B
                parts = z.split(sizes, -1)
                loss = sum(F.cross_entropy(p, y[ix, k], reduction='none') for k, p in enumerate(parts)) / 3
                l = loss.mean()
                l.backward(); opt.step(); tot += float(l) * len(ix)
            with torch.no_grad():
                v = 0.
                for j in range(a, b, 1024):
                    ix = torch.arange(j, min(b, j + 1024), device='cuda')
                    z = H[ix].float() @ W + B
                    parts = z.split(sizes, -1)
                    v += float(sum(F.cross_entropy(p, y[ix, k], reduction='sum') for k, p in enumerate(parts)) / 3)
                v /= (b - a)
            if v < best:
                best = v; bw = W.detach().clone(); bb = B.detach().clone(); be = ep
            print('pinyin probe', ps, 'ep', ep, 'train', tot / a, 'dev', v, flush=True)
        acc = evaluate(bw, bb)
        res.append(dict(seed=ps, best_epoch=be, dev=best, test_phone=acc))
        print('pinyin probe seed', ps, 'test', acc, flush=True)
    out = dict(kind='pinyin', arm=orig_arm, seed=seed, c=c, test_n=len(test), seeds=res,
               test_phone=float(np.mean([r['test_phone'] for r in res])))
else:
    sizes = [26, 45, 6, 5]
    gap = torch.tensor([r[2] for r in rows[b:]], device='cuda')
    pun = torch.tensor([r[3] for r in rows[b:]], device='cuda')
    gold = y[b:]
    def evaluate(W, B):
        with torch.no_grad():
            z = H[b:].float() @ W + B
            parts = z.split(sizes, -1)
            pr = parts[3].argmax(-1) >= 2
            gt = gold[:, 3] >= 2
            f1 = (2 * (pr & gt & gap).sum() / ((pr & gap).sum() + (gt & gap).sum()).clamp_min(1)).item()
            return f1
    res = []
    for ps in [42, 43, 44]:
        torch.manual_seed(ps)
        W = torch.empty(2048, 82, device='cuda').uniform_(-2048 ** -.5, 2048 ** -.5).requires_grad_()
        B = torch.zeros(1, 82, device='cuda', requires_grad=True)
        opt = torch.optim.AdamW([W, B], lr=.001, weight_decay=.01)
        best = float('inf'); bw = bb = None; be = 0
        for ep in range(1, EPOCHS + 1):
            perm = torch.randperm(a, device='cuda')
            tot = 0.
            for ix in perm.split(1024):
                opt.zero_grad(set_to_none=True)
                z = H[ix].float() @ W + B
                parts = z.split(sizes, -1)
                loss = sum(F.cross_entropy(p, y[ix, k], reduction='none') for k, p in enumerate(parts)) / 4
                l = loss.mean()
                l.backward(); opt.step(); tot += float(l) * len(ix)
            with torch.no_grad():
                v = 0.
                for j in range(a, b, 1024):
                    ix = torch.arange(j, min(b, j + 1024), device='cuda')
                    z = H[ix].float() @ W + B
                    parts = z.split(sizes, -1)
                    v += float(sum(F.cross_entropy(p, y[ix, k], reduction='sum') for k, p in enumerate(parts)) / 4)
                v /= (b - a)
            if v < best:
                best = v; bw = W.detach().clone(); bb = B.detach().clone(); be = ep
            print('boundary probe', ps, 'ep', ep, 'train', tot / a, 'dev', v, flush=True)
        f1 = evaluate(bw, bb)
        res.append(dict(seed=ps, best_epoch=be, dev=best, test_gap=f1))
        print('boundary probe seed', ps, 'test gap f1', f1, flush=True)
    out = dict(kind='boundary', arm=orig_arm, seed=seed, c=c, test_n=len(gold), seeds=res,
               test_gap=float(np.mean([r['test_gap'] for r in res])))

p = D / f'retest_{mode}_{tag}.json'
p.write_text(json.dumps(out, indent=2))
print('DONE', out, flush=True)
