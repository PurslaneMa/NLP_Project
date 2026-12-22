import torch as t,numpy as np,glob
t.set_num_threads(3)
a=np.load('targets.npz')
def get(k):return [t.tensor(a[str(i)][:,:3]).long() for i in a[k]]
tr=t.cat(get('train'));tr=tr[tr[:,0]>=0]
ys=t.nn.utils.rnn.pad_sequence(get('test'),batch_first=True,padding_value=-2)
for w in [1,8,32,128]:
 vals=[]
 for j,n in enumerate([26,45,6]):
  p=t.bincount(tr[:,j],minlength=n).double()/len(tr)
  y=ys[:,:,j]
  cs=t.nn.functional.pad((t.nn.functional.one_hot(y.clamp_min(0),n)*(y>=0).unsqueeze(-1)).cumsum(1),(0,0,1,0))
  h=(cs[:,w:]-cs[:,:-w])[y[:,w-1:]!=-2].double()
  h=h[h.sum(1)>0];h/=h.sum(1,keepdim=True)
  def ent(x):return -(x*x.clamp_min(1e-30).log()).sum(-1)
  vals.append((ent((h+p)/2)-(ent(h)+ent(p))/2).mean().item())
 print(w,np.mean(vals))
for f in sorted(glob.glob('*-phone-*-4*.done')):
 if f.startswith(('att50','postC')):
  d=t.load(f,map_location='cpu',weights_only=True)
  print(f,[round(x,6) for x in d['js'][:,[0,3,5,7],:3].mean((0,2)).tolist()],float(d['phone'][:,0].mean()))
