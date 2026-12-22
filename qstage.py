"""Standalone stage 3. Learn Q by forecasting external boundary tags, never stress."""
import argparse,torch,time,json,hashlib,random
from pathlib import Path
import numpy as np
import torch.nn.functional as F
from prosody.factory import config,build

ap=argparse.ArgumentParser()
ap.add_argument('arm',choices=['phone','history'])
ap.add_argument('--check',action='store_true')
ap.add_argument('--device',default='cuda')
a=ap.parse_args()
torch.set_num_threads(3)
torch.manual_seed(42)
root=Path('runs/qbound1')
cfg=config('configs/qwen128.json')
cfg['mode']='full'
m=build(cfg,3,device=a.device)
m.observed.zero_();m.observed[2]=True
for name,p in m.named_parameters():
    p.requires_grad_(name.startswith(('memory.','enc.')))
opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=3e-4)
with np.load(root/'data.npz') as data:
    ph,off,seq,splits=[data[k] for k in ('ph','off','seq','splits')]
lengths=np.diff(seq)
def batches(split,epoch):
    ix=np.flatnonzero(splits==split)
    ix=ix[lengths[ix].argsort(kind='stable')].tolist()
    rng=random.Random(42+epoch)
    packs=[]
    for j in range(0,len(ix),512):
        group=ix[j:j+512]
        size=max(1,min(192,2048//int(lengths[group[-1]])))
        if split==0:rng.shuffle(group)
        packs.extend(group[i:i+size] for i in range(0,len(group),size))
    if split==0:rng.shuffle(packs)
    return packs
def batch(ix):
    steps=np.arange(lengths[ix].max())[None,:]
    active=steps<lengths[ix,None]
    ids=np.where(active,seq[ix,None]+steps,0)
    lens=np.where(active,off[ids+1]-off[ids],0)
    chars=np.arange(lens.max())
    good=chars<lens[...,None]
    x=ph[np.where(good,off[ids,None]+chars,0)]
    x[~good]=0
    return tuple(torch.as_tensor(v,device=a.device) for v in (x.astype('int64'),active))
def forward(x,valid):
    y=x.new_zeros((*x.shape[:-1],7),dtype=torch.float)
    known=y.bool()
    if a.arm=='history':
        y[...,2]=x[...,3]
        known[...,2]=x[...,2]>0
    z=m.enc(x[...,:3],y,known).masked_fill(~valid[...,None],0)
    levels=m.memory.cnn(z)
    logits=[]
    for bank,h,head in zip(m.memory.scales,levels,m.memory.forecasts):
        slots,_=bank(h,valid)
        logits.append(head(slots.mean(2))[...,7:12])
    return logits
def objective(x,valid):
    logits=forward(x,valid)
    end=(x[...,2]!=0).sum(2).clamp_min(1)-1
    target=x[...,3].gather(2,end[...,None]).squeeze(2)
    one=F.one_hot(target,5).float().cumsum(1)
    losses=[]
    for k,pred in enumerate(logits):
        w=2**k
        if w>=valid.size(1):break
        dist=(one[:,w:]-one[:,:-w])/w
        mask=valid[:,w:]
        ce=-(dist*pred[:,:-w].log_softmax(-1)).sum(-1)
        losses.append((ce*mask).sum()/mask.sum().clamp_min(1))
    next_logits=torch.stack(logits).mean(0)[:,:-1]
    ce=F.cross_entropy(next_logits.transpose(1,2),target[:,1:],reduction='none')
    count=valid[:,1:].sum()
    total=(ce*valid[:,1:]).sum()
    return total/count+0.5*torch.stack(losses).mean(),total.detach(),count
if a.check:
    x,mask=batch([int(lengths.argmax())])
    assert x.shape[1]>128
    m.eval()
    with torch.no_grad():
        full=forward(x,mask)
        prefix=forward(x[:,:18],mask[:,:18])
        for u,v in zip(full,prefix):
            torch.testing.assert_close(u[:,:18],v,rtol=1e-4,atol=1e-5)
    m.train()
    loss,_,_=objective(x,mask);loss.backward()
    for bank in m.memory.scales:
        g=bank.seeds.grad
        assert torch.isfinite(g).all() and (g.abs().sum(1)>0).all()
    opt.step()
    print('PASS',a.arm,'causal, 38 Q gradients, loss',loss.item())
    raise SystemExit
dest=root/a.arm
dest.mkdir(exist_ok=False)
tok=hashlib.sha256(Path('../base/tokenizer.json').read_bytes()).hexdigest()
best=float('inf')
def epoch_run(split,ep):
    m.train(split==0)
    total=cnt=0
    with torch.set_grad_enabled(split==0):
        for j,ix in enumerate(batches(split,ep)):
            if split==0:opt.zero_grad(set_to_none=True)
            loss,s,n=objective(*batch(ix))
            if split==0:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            total+=s.item();cnt+=int(n)
            if split==0 and j%200==0:print(ep,j,total/cnt,flush=True)
    return total/cnt
for ep in range(3):
    tr=epoch_run(0,ep)
    va=epoch_run(1,ep)
    row=dict(epoch=ep+1,train_next_ce=tr,valid_next_ce=va)
    print(row,flush=True)
    with (dest/'metrics.jsonl').open('a') as f:print(json.dumps(row),file=f)
    if va<best:
        best=va
        torch.save(dict(stage=3,weights=m.state_dict(),epoch=ep+1,arm=a.arm,
                   signature=dict(tokenizer=tok,cfg=cfg,stage=3,adapters=False,seed=42,base=None)),
                   dest/'best.tmp')
        (dest/'best.tmp').replace(dest/'best.pt')
m.load_state_dict(torch.load(dest/'best.pt',map_location=a.device,weights_only=True)['weights'])
print('test_next_ce',epoch_run(2,0))
