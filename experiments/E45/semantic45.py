import numpy as np,torch
from pathlib import Path
from transformers import AutoModel
R=Path('runs/E45')
a=np.load(R/'targets.npz')
idx=np.concatenate([a[k] for k in ['train','dev','test']])
data=np.load('runs/E2/data.npz')
seq,pos=data['seq'],data['pos']
model=AutoModel.from_pretrained('../base',dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
model.layers=model.layers[:7]
torch.manual_seed(4242)
projection=torch.linalg.qr(torch.randn(2048,128,device='cuda'))[0]
out=np.lib.format.open_memmap(R/'tmp.npy',mode='w+',dtype=np.float16,shape=(len(idx),513,128))
words=data['words'].reshape(-1,513)
with torch.no_grad():
 for j in range(0,len(idx),8):
  ix=idx[j:j+8]
  x=torch.tensor(words[ix],device='cuda',dtype=torch.long)
  h=model(input_ids=x,use_cache=False,output_hidden_states=True)
  z=torch.nn.functional.layer_norm(h.last_hidden_state.float()@projection,(128,)).cpu().numpy()
  for u,i in enumerate(ix):
   p=pos[seq[i]:seq[i+1]]
   out[j+u,:len(p)]=z[u,p]
  if j%400==0:print(j)
out.flush()
(R/'tmp.npy').replace(R/'semantic.npy')
