from pathlib import Path
src=Path('runs/E6/train.py').read_text().split('kl_buffer=torch.zeros')[0]
src=src.replace('return h,[bank','trace["cnn"]=levels[-1];return h,[bank').replace('return h+expand(delta).to(h.dtype),local,z','''trace["out"]=torch.stack([local,trace["cnn"],bank.mean(2),z.mean(2),L.reshape(b,t,d),G.reshape(b,t,d)],2)
 return h+expand(delta).to(h.dtype),local,z''')
exec(src)
trace={}
smoke='--smoke' in sys.argv
if not smoke:
 state=torch.load(out/'best.pt',map_location='cpu',weights_only=True)['weights']
 assert set(state)==set(weights())
 model.load_state_dict(state,strict=False)
model.eval().requires_grad_(False)
a=np.load('runs/E45/targets.npz')
sets=[a[k].tolist() for k in ('train','dev','test')]
if smoke:sets=[s[:8] for s in sets]
cache={};ys={}
@torch.no_grad()
def extract(ix):
 steps=np.arange(513)[None,:]
 tokens=torch.as_tensor(words[bounds[ix,None]+steps],device='cuda',dtype=torch.long)
 x,valid=batch(ix)
 ind=seq[np.array(ix),None]+np.arange(x.size(1))[None,:]
 positions=pos_gpu[torch.tensor(ind.clip(max=len(pos)-1),device='cuda')].masked_fill(~valid,0)
 decode(tokens,torch.ones_like(tokens,dtype=torch.bool),x,valid,positions)
 for i,r in zip(ix,trace.pop('out')):
  cache[i]=r[:lengths[i]].half().clone()
  ys[i]=torch.tensor(a[str(i)],device='cuda',dtype=torch.long)
  assert torch.equal(ys[i][:,:4],labels[seq[i]:seq[i+1]])
for s in sets:
 for j in range(0,len(s),4):extract(s[j:j+4])
 print('features',len(s))
mu=ss=n=0
for i in sets[0]:
 h=cache[i].float();mu+=h.sum(0);ss+=h.square().sum(0);n+=len(h)
mu/=n;sd=(ss/n-mu.square()).clamp_min(1e-8).sqrt()
sizes=[26,45,6,5];widths=[1,2,4,8,16,32,64,128,-1,-8,-32]
torch.manual_seed(seed)
W=nn.Parameter(torch.randn(6,128,902,device='cuda')*.01)
B=nn.Parameter(torch.zeros(6,1,902,device='cuda'))
opt=torch.optim.AdamW([W,B],lr=.001)
s=Path('runs/E45/base45.py').read_text()
s=s[s.index('def targets'):].replace('reshape(8,-1,11,82)','reshape(6,-1,11,82)').replace('return [l,c,torch.stack(js,-1),good,conf.sum(1)]','''clean=conf[:,:,0]*((y[:,:,4].flatten()==0)[None,:,None])
  return [l,c,torch.stack(js,-1),good,conf.sum(1),clean.sum(1)]''')
exec(s)
def feats(ix):return (nn.utils.rnn.pad_sequence([cache[i] for i in ix],batch_first=True).float()-mu)/sd
joint=False;kind='phone';name=f'V2probe-{arm}-{seed}'
R=Path('runs/V2')
def file(stage):return R/(name+'.pt')
stage='probe'
t=Path('runs/E45/train45.py').read_text()
s=t[t.index('def run('):].replace('range(1,11)','range(1,2 if smoke else 51)').replace('if ep-be>=2:break','').replace('dict(W=W.detach(),B=B.detach(),m=m.state_dict(),epoch=ep)','dict(W=W.detach(),B=B.detach(),mu=mu,sd=sd,epoch=ep)').replace("m.load_state_dict(ck['m']);",'').replace('l,c,js,good,conf=run','l,c,js,good,conf,clean=run').replace('reshape(8,2,5,5)','reshape(6,2,5,5)').replace('conf=f,n=c','conf=f,clean=clean.reshape(6,5,5),n=c')
if smoke:name+='-smoke'
exec(s)
print(res['phone'][:,0])
