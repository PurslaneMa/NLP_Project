import sys, json, math
from pathlib import Path
import torch

variant = sys.argv[1]
seed = int(sys.argv[2])
sys.argv = [sys.argv[0], variant, str(seed)]
torch.set_num_threads(4)
torch.cuda.set_per_process_memory_fraction(0.30)
src = Path('runs/E2/train.py').read_text().split('kl_buffer=torch.zeros')[0]
exec(src)
vint = int(variant)
out = D / f'{variant}-{seed}'
if vint != 0:
    state = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)['weights']
    assert set(state) == {k for k, p in model.named_parameters() if p.requires_grad}
    model.load_state_dict(state, strict=False)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
charids = {int(c): i + 2 for i, c in enumerate(vocab)}


def score_rows(rows, batch_size=16):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    total = 0.0
    n = 0
    for s in range(0, len(order), batch_size):
        sub = [rows[i] for i in order[s:s + batch_size]]
        b = len(sub)
        L = max(len(ts) for ts, act in sub)
        T = max(len(act) for ts, act in sub)
        C = max(max((len(piece) for j, piece in act), default=0) for ts, act in sub)
        tokens = torch.zeros((b, L), device='cuda', dtype=torch.long)
        mask = torch.zeros((b, L), device='cuda', dtype=torch.bool)
        x = torch.zeros((b, T, C, 6), device='cuda', dtype=torch.long)
        valid = torch.zeros((b, T), device='cuda', dtype=torch.bool)
        rev = torch.zeros((b, L), device='cuda', dtype=torch.long)
        for bi, (ts, active) in enumerate(sub):
            tokens[bi, :len(ts)] = torch.tensor(ts, dtype=torch.long, device='cuda')
            mask[bi, :len(ts)] = True
            for ai, (j, piece) in enumerate(active):
                valid[bi, ai] = True
                rev[bi, j] = ai + 1
                for ci, (i, f, t, c) in enumerate(piece):
                    x[bi, ai, ci, 0] = i
                    x[bi, ai, ci, 1] = f
                    x[bi, ai, ci, 2] = t
                    x[bi, ai, ci, 3] = 0
                    x[bi, ai, ci, 4] = charids.get(c, 1)
                    x[bi, ai, ci, 5] = 0
        if vint == 0:
            h = lm.reference(tokens, mask)
        elif vint == 1:
            h = lm.trunk(tokens, mask, None)
        else:
            slots = forward(x, valid)
            active = rev > 0
            index = (rev - 1).clamp_min(0)
            mem = [v.gather(1, index[:, :, None, None].expand(-1, -1, v.size(2), v.size(3))) for v in slots]
            h = lm.trunk(tokens, mask, (mem, active))
        ce, _ = text_losses(lm.lm, h, tokens, mask, chunk=128)
        k = int(mask[:, 1:].sum())
        total += float(ce) * k
        n += k
    return total / n, n


with torch.no_grad():
    data = json.loads(Path('runs/long16/ood.json').read_text())
    res = {}
    for name, rows in data.items():
        nll, n = score_rows(rows)
        res[name] = dict(nll=nll, ppl=float(math.exp(nll)), tokens=n, rows=len(rows))
        print(name, res[name], flush=True)
outdir = Path('runs/ood22')
outdir.mkdir(exist_ok=True)
(outdir / f'{variant}-{seed}.json').write_text(json.dumps(res, ensure_ascii=False))
