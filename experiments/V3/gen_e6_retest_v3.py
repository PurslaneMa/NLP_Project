import sys, json, codecs, gzip, re, random
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer

variant = sys.argv[1]
seed = int(sys.argv[2])
conditions = sys.argv[3].split(',') if len(sys.argv) > 3 else ['0:2', '1:0']
SMOKE = '--smoke' in sys.argv
sys.argv = [sys.argv[0], variant, str(seed)]
torch.set_num_threads(4)
src = 'runs/E6/pretrain_full_v3.py' if variant.startswith('P') else 'runs/E6/train_from_full_v3.py'
exec(Path(src).read_text().split('kl_buffer=torch.zeros')[0])
import codecs
from prosody.phonetics import BYTE, I, F as PHF
exec(Path('runs/E2/prepE2.py').read_text().split("D=Path")[0])
charid = {int(c): i + 2 for i, c in enumerate(vocab)}
tok = AutoTokenizer.from_pretrained('../base', padding_side='left')
tok.pad_token = tok.eos_token

if not SMOKE:
    wt = torch.load(Path('runs/E6') / f'{variant}-{seed}' / 'best.pt', map_location='cpu', weights_only=True)['weights']
    model.load_state_dict(wt, strict=False)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

@__import__('functools').lru_cache(None)
def raw(tid):
    s = t.id_to_token(tid)
    return bytes(BYTE[c] for c in s) if s and all(c in BYTE for c in s) else b''

D = Path('runs/E1')
e1ids = json.load(open(D / 'ids.json'))
def select(k, ls):
    wanted = set(ls)
    with gzip.open('../data/e01/short/' + k + '.jsonl.gz', 'rt') as f:
        data = {r['id']: r for r in map(json.loads, f) if r['id'] in wanted}
    return [data[i] for i in ls]
train = select('train', e1ids[0][:100])
test = select('test', e1ids[3])
inv = lambda d: {v: k for k, v in d.items()}
ii, ff = inv(I), inv(PHF)

def examples(r, k):
    tt = r['text']
    h = r['char_index']
    if k == 2:
        yield -1, tt, ''.join(c + ('#' + str(u) if u else '') for c, u in zip(tt, r['boundary']))
        return
    for i, (x, y, z) in zip(h, r['offline_phone']):
        if k == 0 and min(x, y) > 1 and z:
            yield i, tt[:i] + '【' + tt[i] + '】' + tt[i + 1:], (ii[x] + ff[y] + str(z)).replace('ü', 'v')
        if k == 1 and i != h[-1]:
            yield i, tt[:i + 1] + '|' + tt[i + 1:], str(int(r['boundary'][i] >= 2))

instructions = ['写出【】内汉字的拼音，只输出小写拼音和声调数字，轻声5，ü写v。',
                '判断竖线处是否为韵律短语或更高级边界。只输出1表示是，0表示否。']
def pairs(s):
    return '文本：' + s + '\n答案：'

def token_rows(s):
    ids_ = tok(s, add_special_tokens=False).input_ids
    dec = codecs.getincrementaldecoder('utf8')('replace')
    hist = []
    posns = []
    for j, tid in enumerate(ids_):
        piece = raw(int(tid))
        chars = encode(dec.decode(piece)) if piece else []
        if chars:
            hist.append([[a, b, c, 5, charid.get(u, 1), 0] for u, a, b, c in chars])
            posns.append(j)
    return ids_, hist, posns

@torch.inference_mode()
def generate(prompts, cap=6, max_batch=32):
    outs = []
    for lo in range(0, len(prompts), max_batch):
        batch = prompts[lo:lo + max_batch]
        rows = [token_rows(s) for s in batch]
        T0 = max(len(x[0]) for x in rows)
        n = len(rows)
        tokens = np.zeros((n, T0), np.int64)
        mask = np.zeros((n, T0), bool)
        hist = []
        posns = []
        decs = []
        for j, (ids_, h, ps) in enumerate(rows):
            off = T0 - len(ids_)
            tokens[j, off:] = ids_
            mask[j, off:] = True
            hist.append(h)
            posns.append([off + p for p in ps])
            decs.append(codecs.getincrementaldecoder('utf8')('replace'))
        gen = [[] for _ in range(n)]
        done = [False] * n
        tokens = torch.tensor(tokens, device='cuda')
        mask = torch.tensor(mask, device='cuda')
        def build_args():
            mx = max(1, max(map(len, hist)))
            width = max([1] + [len(g) for row in hist for g in row])
            x = np.zeros((n, mx, width, 6), np.int64)
            valid = np.zeros((n, mx), bool)
            p = np.zeros((n, mx), np.int64)
            for j in range(n):
                valid[j, :len(hist[j])] = True
                p[j, :len(hist[j])] = posns[j]
                for i, part in enumerate(hist[j]):
                    x[j, i, :len(part)] = part
            return [torch.as_tensor(v, device='cuda') for v in (x, valid, p)]
        # Prefix passes: parse pinyin already in x; predict boundaries and wire them into prompt history.
        for _pass in range(2):
            x, valid, p = build_args()
            _, _, z = decode(tokens, mask, x, valid, p)
            bl = bridge.bnd(z.mean(2)).argmax(-1)
            for j, row in enumerate(hist):
                for i in range(1, len(row)):
                    b = int(bl[j, i - 1].item())
                    for part in row[i]:
                        part[3] = b
        for step in range(cap):
            x, valid, p = build_args()
            hh, local, z = decode(tokens, mask, x, valid, p)
            h = hh[:, -1]
            bl = bridge.bnd(z.mean(2)).argmax(-1)
            bpred = [int(bl[j, len(hist[j]) - 1].item()) if len(hist[j]) else 5 for j in range(n)]
            nxt = lm.lm.lm_head(h).argmax(-1).tolist()
            Tcur = tokens.size(1)
            new_tok = np.array(nxt, np.int64)[:, None]
            tokens = torch.cat([tokens, torch.tensor(new_tok, device='cuda')], 1)
            mask = torch.cat([mask, torch.tensor([[not d] for d in done], device='cuda')], 1)
            for j, tid in enumerate(nxt):
                if done[j]:
                    continue
                gen[j].append(tid)
                piece = raw(int(tid))
                chars = encode(decs[j].decode(piece)) if piece else []
                if chars:
                    hist[j].append([[a, b, c, bpred[j], charid.get(u, 1), 0] for u, a, b, c in chars])
                    posns[j].append(Tcur)
                txt = tok.decode(gen[j], skip_special_tokens=True)
                if '\n' in txt or len(gen[j]) >= cap:
                    done[j] = True
            if all(done):
                break
        for j in range(n):
            txt = tok.decode(gen[j], skip_special_tokens=True)
            if '\n' in txt:
                txt = txt.split('\n')[0]
            outs.append(txt.strip())
        print('gen batch', lo, len(prompts), flush=True)
    return outs

results = []
for cond in conditions:
    k, shot = map(int, cond.split(':'))
    pool = [x for r in train if len(r['text']) <= 32 for x in examples(r, k)]
    demos = [pool[0], next(x for x in pool if x[2] != pool[0][2] and (k == 1 or x[1] != pool[0][1]))]
    pre = instructions[k] + '\n' + ''.join(pairs(s) + g + '\n' for _, s, g in demos[:shot])
    tasks = sorted([(r['id'], i, s, g) for r in test for i, s, g in examples(r, k)], key=lambda q: len(q[2]))
    if SMOKE:
        tasks = tasks[:40]
    prompts = [pre + pairs(q[2]) for q in tasks]
    ans = generate(prompts, cap=6, max_batch=32)
    with open(Path('runs/E6') / f'retest_answers_{variant}-{seed}_{k}_{shot}.jsonl', 'w') as f:
        for (rid, i, s, g), a in zip(tasks, ans):
            print(json.dumps([rid, i, s, g, a], ensure_ascii=False), file=f)
    n = valid = hit = tp = fp = fn = 0
    for (rid, i, s, g), a in zip(tasks, ans):
        p = a.strip().lower().replace('ü', 'v') if k == 0 else a.strip()
        n += 1
        hit += int(p == g)
        ok = bool(re.fullmatch('[a-zê]+[1-5]' if k == 0 else '[01]', p))
        if k == 1:
            tp += int(p == g == '1'); fp += int(p == '1' and g == '0'); fn += int(p != '1' and g == '1')
        valid += int(ok)
    rec = dict(task=k, shots=shot, n=n, valid=valid, correct=hit, tp=tp, fp=fp, fn=fn)
    if k == 1:
        rec['f1'] = 2 * tp / max(1, 2 * tp + fp + fn)
    print('RESULT', rec, flush=True)
    results.append(rec)

out = dict(arm=variant, seed=seed, conditions=results)
Path('runs/E6') .joinpath(f'retest_gen_{variant}-{seed}.json').write_text(json.dumps(out, indent=2))
print('DONE', out, flush=True)
