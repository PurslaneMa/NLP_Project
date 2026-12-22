import torch as t, gzip,json,itertools,pickle,collections
from pathlib import Path
from g2pM.g2pM import G2pM,BOS_TOKEN,EOS_TOKEN,UNK_TOKEN
from prosody.phonetics import I,F
D=Path('runs/E02')
m=G2pM()
state={k:t.as_tensor(v,device='cuda',dtype=t.float32) for k,v in pickle.load(open(D/'lib/g2pM/np_ckpt.pkl','rb')).items()}
emb=state['embedding.weight']
l=t.nn.LSTM(emb.size(1),m.weight_hh.shape[1],bidirectional=True,batch_first=True).cuda()
l.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('lstm.')})
def fc(x,i):return t.nn.functional.linear(x,state[f'logit_layer.{i}.weight'],state[f'logit_layer.{i}.bias'])
@t.inference_mode()
def run(ss):
 seq=[t.tensor([m.char2idx.get(c,m.char2idx[UNK_TOKEN]) for c in [BOS_TOKEN,*s,EOS_TOKEN]]) for s in ss]
 p=t.nn.utils.rnn.pack_padded_sequence(emb[t.nn.utils.rnn.pad_sequence(seq,batch_first=True).cuda()],list(map(len,seq)),batch_first=True,enforce_sorted=False)
 z=t.nn.utils.rnn.pad_packed_sequence(l(p)[0],batch_first=True)[0]
 h=fc(fc(z[:,1:],0).relu(),2).argmax(-1).tolist()
 return [[m.idx2class[i] if len(m.cedict.get(c,[]))>1 else m.cedict.get(c,[c])[0] for i,c in zip(row,s)] for s,row in zip(ss,h)]
ii={v:k for k,v in I.items()};ff={v:k for k,v in F.items()}
ids=json.load(open('runs/E1/ids.json'))
for d in ['short','long']:
 for k in ['test','dev','train']:
  name=d+'_'+k
  N=0;diff=collections.Counter()
  with gzip.open('../data/e01/'+d+'/'+k+'.jsonl.gz','rt') as f,gzip.open(D/(name+'.gz'),'wt',compresslevel=1) as out:
   while batch:=list(itertools.islice(f,512 if d=='short' else 24)):
    rows=list(map(json.loads,batch))
    pred=run([r['text'] for r in rows])
    for r,ps in zip(rows,pred):
     s=r['text']
     if N<10:assert ps==m(s,char_split=True)
     N+=1
     q=[]
     for i,(x,y,z) in zip(r['char_index'],r['offline_phone'],strict=True):
      old=ii[x]+ff[y]+str(z); new=ps[i].replace('u:','ü').replace('v','ü')
      q.append(new)
      if old!=new:diff[s[i],old,new]+=1
     print(json.dumps([r['id'],q],ensure_ascii=False),file=out)
  print(name,N,sum(diff.values()),diff.most_common(12),flush=True)

