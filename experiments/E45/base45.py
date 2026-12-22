from pathlib import Path
import os,sys
R=Path('runs/E45')
kind,rf,seed,stage=sys.argv[1:5]
seed=int(seed);rf=int(rf)
pure=kind in ('pure','sem','fusion')
v={'char':4,'rand':6,'init':5}.get(kind,5)
sys.argv[1:3]=[str(v),str(seed)]
src=Path('runs/E2/train.py').read_text()
src=src[:src.index('class Direct')]+src[src.index('torch.manual_seed(seed)\nm=nn.Module()'):src.index('model=nn.ModuleDict')]+src[src.index('def forward(x,valid)'):src.index('L=np.diff(bounds)')]
src=src.replace('z=m.char(x[...,4])','z=0 if pure else m.char(x[...,4])').replace('return [bank(z,valid)[0] for bank,z in zip(m.memory.scales,levels)]','return torch.stack(levels,2) if kind=="cnn" else torch.stack([bank(z,valid)[0].mean(2) for bank,z in zip(m.memory.scales,levels)],2)')
exec(src)
if rf==128:
 for i,c in enumerate(m.memory.cnn.filters):c.dilation=(2**i,)
if not pure and kind!='init':
 path=Path('runs/E2')/f'{v}-{seed}' if rf==8 else Path('runs/E3')/f'RF128-{v}-{seed}'
 ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
 state={k[3:]:p for k,p in ck['weights'].items() if k.startswith('tp.')}
 assert all(k in state for k,p in m.named_parameters() if p.requires_grad)
 m.load_state_dict(state,strict=False)
if pure:m.char.requires_grad_(False)
a=np.load(R/'targets.npz')
sets=[a[k].tolist() for k in ('train','dev','test')]
ys={i:torch.tensor(a[str(i)],device='cuda',dtype=torch.long) for s in sets for i in s}
sizes=[26,45,6,5];widths=[1,2,4,8,16,32,64,128,-1,-8,-32]
name=f'{stage}-{kind}-{rf}-{seed}'
def file(st,k=kind):return R/f'{st}-{k}-{rf}-{seed}.pt'
torch.manual_seed(seed+int(stage=='post')*100)
W=nn.Parameter(torch.randn(8,128,902,device='cuda')*.01)
B=nn.Parameter(torch.zeros(8,1,902,device='cuda'))
def targets(y):
 b,t,_=y.shape
 z=torch.cat([F.one_hot(col.clamp_min(0),n)*(col>=0).unsqueeze(-1) for n,col in zip(sizes,y.unbind(-1))],-1).float()
 cs=F.pad(z.cumsum(1),(0,0,1,0))
 end=torch.arange(1,t+1,device='cuda')[:,None]
 w=torch.tensor(widths,device='cuda')
 left=end-w.clamp_min(0);right=end-w.clamp_max(0)
 return (cs[:,right.clamp_max(t)]-cs[:,left.clamp_min(0)])*((left>=0)&(right<=t))[None,:,:,None]*(y[:,:,3]>=0)[:,:,None,None]*(y[:,:,3]>=0)[:,(right-1).clamp_max(t-1)].unsqueeze(-1)
def objective(h,y,metric=False):
 z=(torch.bmm(h.flatten(0,1).transpose(0,1),W)+B).reshape(8,-1,11,82)
 gold=targets(y).reshape(-1,11,82)
 losses=[];counts=[];acc=[];js=[]
 for j,(pred,g) in enumerate(zip(z.split(sizes,-1),gold.split(sizes,-1))):
  n=g.sum(-1,keepdim=True);g=g/n.clamp_min(1)
  logp=pred.log_softmax(-1)
  losses.append(-(logp*g).sum((1,3)))
  counts.append((n>0).sum((0,2)))
  if metric:
   p=logp.exp();mid=((p+g)*.5).clamp_min(1e-12).log()
   js.append((.5*((p*(logp-mid)+g*(g.clamp_min(1e-12).log()-mid))*(n>0))).sum((1,3)))
   acc.append(pred[:,:,[0,8]].argmax(-1))
 l=torch.stack(losses,-1);c=torch.stack(counts,-1)
 if metric:
  pred=torch.stack(acc,-1)
  truth=torch.stack([g[:,[0,8]].argmax(-1) for g in gold.split(sizes,-1)],-1)
  valid=gold[:,[0,8],:26].sum(-1)>0
  good=((pred[...,:3]==truth[...,:3]).all(-1)*valid).sum(1)
  conf=F.one_hot(truth[...,3]*5+pred[...,3],25)*(gold[:,[0,8],-5:].sum(-1)>0)[None,:,:,None]
  return [l,c,torch.stack(js,-1),good,conf.sum(1)]
 return l,c

