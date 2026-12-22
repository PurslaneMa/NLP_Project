from pathlib import Path
import numpy as np,json,gzip,collections
from functools import lru_cache
from prosody.phonetics import readings,ids,stream
from tokenizers import Tokenizer
t=Tokenizer.from_file('../base/tokenizer.json')
@lru_cache(None)
def encode(s):
 try:p=readings(s)
 except ValueError:p=[readings(c)[0] for c in s]
 return [(ord(c),*ids(v)) for c,v in zip(s,p,strict=True) if '一'<=c<='鿿']
D=Path('runs/E2')
words=[];pos=[];off=[0];seq=[0];splits=[];ph=[];vocab={}
for k,name in enumerate(['train','dev','test']):
 for line in gzip.open('../data/e02/long/'+name+'.jsonl.gz','rt'):
  r=json.loads(line);w=r['tokens'];assert len(w)==513
  parts=list(stream(t,w)); assert ''.join(parts)==r['text'] and len(parts)==513
  splits.append(k);words.append(w)
  for j,s in enumerate(parts):
   chars=encode(s)
   if not chars:continue
   pos.append(j)
   for c,i,f,z in chars:
    if k==0:vocab.setdefault(c,len(vocab)+2)
    ph.append((i,f,z,0,vocab.get(c,1),0))
   off.append(len(ph))
  seq.append(len(pos))
 print(name,len(words),len(ph))
assert np.bincount(splits).tolist()==[11847,549,505]
ph=np.asarray(ph,np.int32)
a=ph[:off[seq[11847]],:3]
key=lambda p:(p[:,0]*64+p[:,1])*8+p[:,2]
v,n=np.unique(key(a),return_counts=True)
v=v[np.argsort(-n,kind='stable')]
rng=np.random.default_rng(1729)
tab=np.arange(32*64*8)
for g in np.array_split(v[v>0],max(1,len(v)//16)):
 perm=rng.permutation(g)
 tab[perm]=np.roll(perm,1)
np.savez(D/'data.tmp',words=np.asarray(words,np.int32).reshape(-1),pos=pos,off=off,seq=seq,splits=splits,ph=ph,vocab=list(vocab),tab=tab)
(D/'data.tmp.npz').replace(D/'data.npz')
print('OK',len(vocab),len(v),sum(key(a)==0))
