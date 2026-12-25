import sys, math, json, torch, numpy as np
from pathlib import Path

variant = sys.argv[1]
seed = int(sys.argv[2])
exec(Path('runs/V3/train_svar_v3.py').read_text().split('kl_buffer=torch.zeros')[0])
if variant != 'full':
    wt = torch.load(Path('runs/Svar') / f'{variant}-{seed}' / 'best.pt', map_location='cpu', weights_only=True)['weights']
    model.load_state_dict(wt, strict=False)
model.eval()
lm.eval()

def prep(ix):
    steps = np.arange(L[ix].max())[None, :]
    mask = steps < L[ix, None]
    tokens = torch.as_tensor(words[np.where(mask, bounds[ix, None] + steps, 0)], device='cuda', dtype=torch.long)
    mask = torch.as_tensor(mask, device='cuda')
    x, valid = batch(ix)
    indices = seq[np.array(ix), None] + np.arange(x.size(1))[None, :]
    indices = torch.as_tensor(indices.clip(max=len(pos) - 1), device='cuda')
    positions = pos_gpu[indices].masked_fill(~valid, 0)
    yt = labels[indices].masked_fill(~valid[..., None], -1)
    return tokens, mask, x, valid, positions, yt

def set_bnd(x, valid, bnd):
    x2 = x.clone()
    x2[..., 3] = bnd.masked_fill(~valid, 0)[..., None]
    return x2

def gold_bnd(yt):
    bnd = torch.full_like(yt[..., 0], 5)
    if yt.size(1) > 1:
        bnd[:, 1:] = yt[:, :-1, 3].clamp(0, 4)
    return bnd

@torch.no_grad()
def score_mode(ids, mode, passes=2):
    val = 0.0
    n = 0
    agree_c = 0
    agree_n = 0
    for ix in groups(ids):
        tokens, mask, x, valid, positions, yt = prep(ix)
        gb = gold_bnd(yt)
        if mode == 'gold':
            bnd = gb
            h, local, z = decode(tokens, mask, set_bnd(x, valid, bnd), valid, positions)
            pred_for_agree = None
        elif mode == 'const5':
            bnd = torch.full_like(gb, 5)
            h, local, z = decode(tokens, mask, set_bnd(x, valid, bnd), valid, positions)
            pred_for_agree = None
        elif mode == 'pred':
            bnd = torch.full_like(gb, 5)
            pred = None
            for _ in range(passes):
                h, local, z = decode(tokens, mask, set_bnd(x, valid, bnd), valid, positions)
                pred = bridge.bnd(z.mean(2)).argmax(-1)
                if pred.ndim == 3:
                    pred = pred.squeeze(-1)
                bnd = torch.full_like(gb, 5)
                if pred.size(1) > 1:
                    bnd[:, 1:] = pred[:, :-1]
            h, local, z = decode(tokens, mask, set_bnd(x, valid, bnd), valid, positions)
            pred_for_agree = pred
        else:
            raise ValueError(mode)
        ce, kl = text_losses(lm.lm, h, tokens, mask, chunk=128)
        k = int(mask[:, 1:].sum())
        val += float(ce) * k
        n += k
        if pred_for_agree is not None:
            ok = (yt[:, :, 3] >= 0)
            agree_c += int((pred_for_agree[ok] == yt[:, :, 3][ok]).sum())
            agree_n += int(ok.sum())
    out = dict(mode=mode, test_nll=val / n, test_ppl=math.exp(val / n), n=n)
    if agree_n:
        out['boundary_agree'] = agree_c / agree_n
        out['agree_n'] = agree_n
    return out

res = []
for mode in ['gold', 'const5', 'pred']:
    r = score_mode(test, mode)
    res.append(r)
    print('RESULT', variant, seed, json.dumps(r), flush=True)
out = Path('runs/V3') / f'eval_bnd_source_{variant}-{seed}.json'
out.write_text(json.dumps(res, indent=2))
print('SAVED', out, flush=True)
