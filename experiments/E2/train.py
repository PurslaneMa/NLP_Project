import sys,random,json,torch,numpy as np
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from prosody.model import TokenEncoder
from prosody.memory import Memory
from prosody.factory import config,build
from prosody.objectives import text_losses
D=Path('runs/E2')
variant=sys.argv[1];v=int(variant);seed=int(sys.argv[2]);arm=variant
out=D/f'{v}-{seed}'
torch.set_num_threads(3)
data=np.load(D/'data.npz')
words,pos,off,seq,splits,ph,vocab=[data[k] for k in ('words','pos','off','seq','splits','ph','vocab')]
lengths=np.diff(seq);bounds=np.arange(len(splits)+1)*513
if v==6:
 key=data['tab'][(ph[:,0]*64+ph[:,1])*8+ph[:,2]]
 ph[:,0]=key//512;ph[:,1]=(key//8)%64;ph[:,2]=key%8
class Direct(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Linear(128,2048,bias=False)
  self.gate=nn.Parameter(torch.tensor(.01))
 def forward(self,h,mem):
  zs,active=mem
  return self.gate.tanh()*self.proj(zs[0].squeeze(2)).masked_fill(~active[...,None],0)
torch.manual_seed(seed)
cfg=config('configs/qwen128.json');cfg['mode']='phonetic'
lm=build(cfg,4,'../base',device='cuda')
if v in (2,3):lm.readers=nn.ModuleDict({k:Direct() for k in lm.readers}).cuda()
for k,p in lm.named_parameters():p.requires_grad_((v>=1 and k.startswith('lora.')) or (v>=2 and k.startswith('readers.')))
torch.manual_seed(seed)
m=nn.Module()
if v>=2:
 m.enc=TokenEncoder()
 m.char=nn.Embedding(len(vocab)+2,128,padding_idx=0)
 for name,p in m.enc.named_parameters():
  if name.startswith(('linear','cat')) or (v<5 and name.startswith(('initial','final','tone'))):p.requires_grad_(False)
 if v>=3:
  m.memory=Memory(128,[16,8,4,2,2,2,2,2],4)
  for conv in m.memory.cnn.filters:conv.dilation=(1,)
  del m.memory.forecasts
  if v==3:del m.memory.scales
 if v>=5:m.project=nn.Linear(112,128,bias=False)
m.cuda()
model=nn.ModuleDict({'tp':m,'qwen':lm})
params=[p for p in model.parameters() if p.requires_grad]
if v:opt=torch.optim.AdamW(params,lr=1e-4,fused=True)
print('parameters',sum(p.numel() for p in params),flush=True)
def forward(x,valid):
 b,t,c,_=x.shape
 e=m.enc
 z=m.char(x[...,4])
 if v>=5:z=z+m.project(torch.cat([e.initial(x[...,0]),e.final(x[...,1]),e.tone(x[...,2])],-1))
 z=z.reshape(b*t,c,128)+e.positions(c,x.device)
 h=e.enc(torch.cat((e.pool.expand(b*t,-1,-1),z),1),src_key_padding_mask=F.pad(x[...,4].eq(0).reshape(b*t,c),(1,0),value=False))
 h=h[:,0].reshape(b,t,-1).masked_fill(~valid[...,None],0)
 if v==2:return [h.unsqueeze(2)]
 levels=m.memory.cnn(h)
 if v==3:return [levels[-1].unsqueeze(2)]
 return [bank(z,valid)[0] for bank,z in zip(m.memory.scales,levels)]

def batch(ix):
    steps=np.arange(lengths[ix].max())[None,:]
    active=steps<lengths[ix,None]
    ids=np.where(active,seq[ix,None]+steps,0)
    lens=np.where(active,off[ids+1]-off[ids],0)
    chars=np.arange(lens.max())
    good=chars<lens[...,None]
    x=ph[np.where(good,off[ids,None]+chars,0)]
    x[~good]=0
    return tuple(torch.as_tensor(v,device='cuda') for v in (x.astype('int64'),active))

lam=0.;ck={'epoch':0}
L=np.diff(bounds)
train,dev,test=[np.flatnonzero(splits==k).tolist() for k in range(3)]
def groups(ids,epoch=None):
    ids=sorted(ids,key=L.__getitem__)
    rng=random.Random(seed+(epoch or 0))
    if epoch is not None:
        for i in range(0,len(ids),128):
            part=ids[i:i+128];rng.shuffle(part);ids[i:i+128]=part
    packs=[];pack=[];mx=0
    for i in ids:
        if pack and (len(pack)+1)*max(mx,L[i])>1280:
            packs.append(pack);pack=[];mx=0
        pack.append(i);mx=max(mx,L[i])
    if pack:packs.append(pack)
    if epoch is not None:rng.shuffle(packs)
    return packs
def loss(ix):
    steps=np.arange(L[ix].max())[None,:]
    mask=steps<L[ix,None]
    tokens=torch.as_tensor(words[np.where(mask,bounds[ix,None]+steps,0)],device='cuda',dtype=torch.long)
    mask=torch.as_tensor(mask,device='cuda')

    if v==0:h=lm.reference(tokens,mask)
    elif v==1:h=lm.trunk(tokens,mask,None)
    else:
        x,valid=batch(ix)
        slots=forward(x,valid)
        # Unpack Q only at the source token. Non-speaking tokens get zero injection.
        rev=np.zeros(mask.shape,np.int64)
        bi,j=np.nonzero(np.arange(x.size(1))[None,:]<lengths[ix,None])
        rev[bi,pos[seq[np.array(ix)[bi]]+j]]=j+1
        rev=torch.as_tensor(rev,device='cuda')
        active=rev>0
        index=(rev-1).clamp_min(0)
        mem=[v.gather(1,index[:,:,None,None].expand(-1,-1,v.size(2),v.size(3))) for v in slots]
        h=lm.trunk(tokens,mask,(mem,active))
    with torch.no_grad():
        ref=lm.reference(tokens,mask) if model.training else None
    ce,kl=text_losses(lm.lm,h,tokens,mask,reference=ref,chunk=128)
    if model.training:
        assert ref is not None and not ref.requires_grad
        kl_buffer.add_(kl.detach())
    extra=0;sums=torch.ones(5,device=h.device)
    return ce+lam*extra+.1*kl,ce.detach(),int(mask[:,1:].sum()),sums
@torch.no_grad()
def score(ids):
    model.eval()
    val=n=0;s=torch.zeros(5,device='cuda',dtype=torch.double)
    for ix in groups(ids):
        _,ce,k,auxs=loss(ix)
        val+=float(ce)*k;n+=k;s+=auxs
    model.train();lm.lm.eval()
    return val/n,float(s[0]/s[-1])
def weights():
    return {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}

kl_buffer=torch.zeros((),device='cuda')

out.mkdir(exist_ok=True)
step=0
def log(**metrics):
    line=json.dumps(dict(step=step,**metrics),allow_nan=False)
    print(line,flush=True)
    with (out/'curve.jsonl').open('a') as f:print(line,file=f)

model.train();lm.lm.eval()
if not v:
    devn=score(dev)[0];testn=score(test)[0]
    log(validation=devn,test_nll=testn)
    sys.exit()
tr=random.Random(923).sample(train,32)
dv=random.Random(924).sample(dev,32)
def probe():
    a,b=score(tr);c,d=score(dv)
    log(train_fixed=a,dev_fixed=c,gap=c-a)
print('init',arm,seed,lam,ck['epoch'],len(train),len(dev),len(test),flush=True)
if '--check' not in sys.argv:probe()
best=1e9
for epoch in range(2):
    acc=cnt=updates=0;kl_buffer.zero_()
    for ix in groups(train,epoch):
        opt.zero_grad(set_to_none=True)
        total,ce,k,_=loss(ix)
        total.backward()

        if step==0:
            missing=[k for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing,missing
            if v>=2: assert m.char.weight.grad.norm()>0
            if v>=4: assert m.memory.scales[0].seeds.grad.norm()>0
            if v>=5: assert m.enc.tone.weight.grad.norm()>0
            if '--check' in sys.argv:print('PASS',v);sys.exit()
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();step+=1
        updates+=1;acc+=float(ce)*k;cnt+=k
        if step in (1,25) or step%100==0:
            log(train_window=acc/cnt,teacher_kl=float(kl_buffer)/updates);acc=cnt=updates=0;kl_buffer.zero_()
        if step%500==0:probe()
    val,bound=score(dev);fit,fb=score(tr)
    log(epoch=epoch+1,validation=val,epoch_gap=val-fit)
    if val<best:
        best=val
        torch.save(dict(weights=weights(),variant=variant,seed=seed,pre=ck['epoch'],epoch=epoch+1,lam=lam,cfg=cfg),out/'best.tmp')
        (out/'best.tmp').replace(out/'best.pt')
saved=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
model.load_state_dict(saved['weights'],strict=False)
t,b=score(test);fit,fb=score(tr)
log(test_nll=t,best_dev=best,best_epoch=saved['epoch'],test_gap=t-fit)



