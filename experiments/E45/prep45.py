import gzip,json,random,numpy as np
from pathlib import Path
D=Path('runs/E45')
a=np.load('runs/E2/data.npz')
seq,off,pos,words=[a[k] for k in ('seq','off','pos','words')]
out={};j=0
for k,n in zip(['train','dev','test'],[2000,200,505]):
 ix=np.flatnonzero(a['splits']==j).tolist()
 ix=random.Random(4242).sample(ix,n)
 out[k]=ix;wanted=set(ix)
 with gzip.open('../data/e02/long/'+k+'.jsonl.gz','rt') as f,gzip.open('../data/e01/incoming/'+k+'.labels.jsonl.gz','rt') as g:
  for i,r,b in zip(np.flatnonzero(a['splits']==j),f,g,strict=True):
   if i not in wanted:continue
   r=json.loads(r);b=json.loads(b)
   assert b['text']==r['text'] and b['id']==r['id'] and np.array_equal(words[i*513:i*513+513],r['tokens'])
   t=r['token_index'];idx=np.flatnonzero(np.diff(t+[100000]))
   assert np.array_equal(np.array(t)[idx],pos[seq[i]:seq[i+1]])
   y=[]
   for u in idx:
    p=r['char_index'][u]
    y.append((r['offline_phone'][u] if r['phone_mask'][u] else [-1]*3)+[b['boundary'][p],int(p+1<len(r['text']) and r['text'][p+1] in '，,、；;：:。！？!?…｡')])
   out[str(i)]=np.array(y,np.int16)
 j+=1;print(k,n)
np.savez(D/'targets.npz',**out)
print('READY')
