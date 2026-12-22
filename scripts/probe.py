"""Stage 1. python probe.py --smoke or python probe.py --data ../data/dataset"""
from pathlib import Path
import argparse,json,random,unicodedata
import torch
from transformers import AutoTokenizer,AutoModel
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=Path('../data/dataset'))
p.add_argument('--model',default='../base')
p.add_argument('--smoke',action='store_true')
p.add_argument('--strip',action='store_true')
p.add_argument('--epochs',type=int,default=10)
p.add_argument('--batch',type=int,default=8)
a=p.parse_args()
torch.manual_seed(42)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def load(split):
 if a.smoke:
  out=[]
  for i,s in enumerate(['风停了，雨还在下。','操场上有人打球。','今天的天气很好！','火车终于来了。','河面上起了雾。','昨天我去了公园。','他今天来吗？','我明天就回家。']):
   k=i+10*(split=='valid')
   y={n:[(j+k)%m if ch.isalpha() else None for j,ch in enumerate(s)] for n,m in tasks.items()}
   out.append(dict(id=str(k),text=s,prosody=y,metadata=dict(group_id=str(k))))
  return out
 return [json.loads(l) for l in (a.data/(split+'.jsonl')).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
tasks={'stress':3,'pause_after':4,'boundary':5}
train,val=load('train'),load('valid')
if not a.smoke:
 for key in [lambda r:r['id'],lambda r:r['metadata']['group_id'],lambda r:''.join(c for c in r['text'] if c.isalnum())]:
  assert not set(map(key,train)) & set(map(key,val)),'train/valid overlap'
tok=AutoTokenizer.from_pretrained(a.model,use_fast=True)
model=AutoModel.from_pretrained(a.model,dtype=torch.bfloat16 if dev=='cuda' else torch.float32).to(dev).eval().requires_grad_(False)
layers=[0,model.config.num_hidden_layers//2,model.config.num_hidden_layers]
@torch.no_grad()
def extract(rows):
 feats={l:[] for l in layers};labs=[]
 for start in range(0,len(rows),a.batch):
  batch=rows[start:start+a.batch]
  idx=[[i for i,c in enumerate(r['text']) if not (a.strip and unicodedata.category(c).startswith('P'))] for r in batch]
  lines=[''.join(r['text'][i] for i in ids) for r,ids in zip(batch,idx)]
  b=tok(lines,padding=True,add_special_tokens=False,return_offsets_mapping=True,return_tensors='pt')
  offsets=b.pop('offset_mapping').tolist()
  if b.input_ids.shape[1]>512:raise ValueError('split long sentences before probing')
  hs=model(**b.to(dev),output_hidden_states=True,use_cache=False).hidden_states
  inds=[]
  for j,r in enumerate(batch):
   ps=r['prosody']
   assert all(ps.get(k) is None or len(ps[k])==len(r['text']) for k in tasks),r['id']
   valid=[u for u,(lo,hi) in enumerate(offsets[j]) if hi>lo]
   for t,nxt in zip(valid,valid[1:]):
    end=offsets[j][t][1]
    if end!=offsets[j][nxt][0]:continue
    i=idx[j][end-1]
    if not r['text'][i].isalpha():continue
    if not any(z.isalpha() for z in r['text'][i+1:]):continue
    y=[]
    for k,m in tasks.items():
     v=ps[k][i] if ps.get(k) is not None else None
     if v is not None and v not in range(m):raise ValueError((r['id'],k,v))
     y.append(-100 if v is None else v)
    if max(y)<0:continue
    inds.append((j,t));labs.append(y)
  if inds:
   u,v=zip(*inds)
   for l in layers:feats[l].append(hs[l][list(u),list(v)].cpu().clone())
  del hs
 if not labs:raise ValueError('no internal labeled token ends')
 return {l:torch.cat(x) for l,x in feats.items()},torch.tensor(labs)
X,Y=extract(train);V,T=extract(val)
print('SYNTHETIC PIPELINE CHECK ONLY' if a.smoke else 'TOKEN-END CURRENT LABEL PROBE',len(Y),len(T),flush=True)
for l in layers:
 for j,(task,n) in enumerate(tasks.items()):
  mask=Y[:,j]>=0;valid=T[:,j]>=0
  if not mask.any() or not valid.any():continue
  x=X[l][mask].float().to(dev);y=Y[mask,j].to(dev)
  z=V[l][valid].float().to(dev);t=T[valid,j]
  mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(1e-4)
  x=(x-mu)/sd;z=(z-mu)/sd
  head=torch.nn.Linear(x.shape[1],n).to(dev)
  opt=torch.optim.AdamW(head.parameters(),lr=.001)
  for _ in range(a.epochs):
   for ix in torch.randperm(len(y),device=dev).split(256):
    loss=torch.nn.functional.cross_entropy(head(x[ix]),y[ix]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():
   pred=head(z).argmax(-1).cpu()
   cm=torch.bincount(t*n+pred,minlength=n*n).reshape(n,n)
   f1=2*cm.diag()/(cm.sum(0)+cm.sum(1)).clamp_min(1)
   print(json.dumps(dict(layer=l,task=task,macro_f1=f1[cm.sum(1)>0].mean().item(),confusion=cm.tolist())),flush=True)
assert all(x.grad is None for x in model.parameters())
print('PROBE_OK')
