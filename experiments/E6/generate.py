from pathlib import Path
exec(Path('runs/E6/train.py').read_text().split('kl_buffer=torch.zeros')[0])
import codecs
from prosody.phonetics import BYTE
exec(Path('runs/E2/prepE2.py').read_text().split("D=Path")[0])
charid={int(c):i+2 for i,c in enumerate(vocab)}
check='--smoke' in sys.argv
if not check:
 wt=torch.load(out/'best.pt',map_location='cpu',weights_only=True)['weights']
 assert set(wt)=={k for k,p in model.named_parameters() if p.requires_grad}
 model.load_state_dict(wt,strict=False)
model.eval()
eos=lm.lm.config.eos_token_id
stop=set(eos if isinstance(eos,list) else [eos])
@__import__('functools').lru_cache(None)
def raw(tid):
 s=t.id_to_token(tid)
 return bytes(BYTE[c] for c in s) if s and all(c in BYTE for c in s) else b''
@torch.inference_mode()
def generate(ix):
 n=len(ix)
 dec=[codecs.getincrementaldecoder('utf8')('replace') for _ in ix]
 hist=[[] for _ in ix];posns=[[] for _ in ix];y=[[] for _ in ix]
 def push(j,tid,i):
  ch=encode(dec[j].decode(raw(int(tid))))
  if ch:
   hist[j].append([(a,b,c,0,charid.get(u,1),0) for u,a,b,c in ch])
   posns[j].append(i)
 prompt=words.reshape(-1,513)[ix,:128]
 for j,row in enumerate(prompt):
  for i,tid in enumerate(row):push(j,tid,i)
  k=ix[j];start=seq[k];end=start+len(hist[j])
  assert posns[j]==[int(u) for u in pos[start:seq[k+1]] if u<128]
  assert np.array_equal([c for part in hist[j] for c in part],ph[off[start]:off[end]])
 tokens=torch.tensor(prompt,device='cuda',dtype=torch.long)
 finished=set()
 for step in range(3 if check else 128):
  mx=max(1,max(map(len,hist)));width=max([1]+[len(g) for row in hist for g in row])
  x=np.zeros((n,mx,width,6),np.int64);p=np.zeros((n,mx),np.int64)
  for j,row in enumerate(hist):
   p[j,:len(row)]=posns[j]
   for i,part in enumerate(row):x[j,i,:len(part)]=part
  valid=torch.arange(mx,device='cuda')[None,:]<torch.tensor(list(map(len,hist)),device='cuda')[:,None]
  args=(tokens,torch.ones_like(tokens,dtype=torch.bool),torch.tensor(x,device='cuda'),valid,torch.tensor(p,device='cuda'))
  h=decode(*args)[0][:,-1]
  if step==0:
   head=bridge.head
   del bridge.head
   torch.testing.assert_close(h,decode(*args)[0][:,-1])
   bridge.head=head
  nxt=lm.lm.lm_head(h).argmax(-1)
  for j,z in enumerate(nxt.tolist()):
   if z in stop:finished.add(j)
   if j not in finished:y[j].append(z);push(j,z,128+step)
  tokens=torch.cat([tokens,nxt[:,None]],1)
  if len(finished)==n:break
 return y
if check:
 print('generation PASS',generate(test[:3]));sys.exit()
ys=[]
with open(out/'continuations.jsonl','w') as f:
 for i in range(0,len(test),12):
  ix=test[i:i+12];rows=generate(ix);ys.extend(rows)
  for k,row in zip(ix,rows):print(json.dumps([k,row]),file=f)
  print(i,len(ys),flush=True)
def grams(r,n):return list(zip(*(r[i:] for i in range(n))))
bi=[v for r in ys for v in grams(r,2)]
rep=[1-len(set(g))/len(g) for r in ys if (g:=grams(r,4))]
stats=dict(n=len(ys),mean_len=float(np.mean(list(map(len,ys)))),distinct2=len(set(bi))/max(1,len(bi)),rep4=float(np.mean(rep)),eligible=len(rep))
(out/'generation.json').write_text(json.dumps(stats))
print(stats)
