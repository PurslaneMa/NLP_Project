import gzip,json,numpy as np
d=np.load('runs/E2/data.npz')
seq,pos,words=[d[k] for k in ('seq','pos','words')]
y=np.full((len(pos),4),-1,np.int16)
for k,name in enumerate(['train','dev','test']):
 with gzip.open('../data/e02/long/'+name+'.jsonl.gz','rt') as f,gzip.open('../data/e01/incoming/'+name+'.labels.jsonl.gz','rt') as g:
  for i,l,r in zip(np.flatnonzero(d['splits']==k),f,g,strict=True):
   a=json.loads(l);b=json.loads(r)
   assert a['id']==b['id'] and a['text']==b['text'] and np.array_equal(a['tokens'],words[i*513:i*513+513])
   ix=np.flatnonzero(np.diff(a['token_index']+[999]))
   assert np.array_equal(pos[seq[i]:seq[i+1]],np.array(a['token_index'])[ix])
   y[seq[i]:seq[i+1]]=[(a['offline_phone'][j] if a['phone_mask'][j] else [-1]*3)+[b['boundary'][a['char_index'][j]]] for j in ix]
 print(name,i)
assert y[:,3].min()>=0
np.save('runs/E6/y.npy',y)
print('OK',y.shape)
