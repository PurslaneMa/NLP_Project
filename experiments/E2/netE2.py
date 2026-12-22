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

