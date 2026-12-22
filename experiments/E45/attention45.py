from pathlib import Path
R=Path('runs/E45')
base=(R/'base45.py').read_text()
base=base.replace('torch.stack([bank(z,valid)[0].mean(2)','torch.cat([bank(z,valid)[0]')
base=base.replace('z=(torch.bmm(h.flatten(0,1).transpose(0,1),W)+B).reshape(8,-1,11,82)','z=attend(h)')
exec(base)
assert kind=='phone' and stage=='att50'
m.requires_grad_(False).eval()
Q=nn.Parameter(torch.randn(8,128,4,device='cuda')*.05)
def attend(h):
 slots=h.flatten(0,1).split([16,8,4,2,2,2,2,2],1)
 pooled=[]
 for k,x in enumerate(slots):
  weights=(x@Q[k]).softmax(1)
  pooled.append(weights.transpose(1,2)@x)
 p=torch.stack(pooled)
 outs=[]
 for j,w in enumerate(W.view(8,128,11,82).split(sizes,-1)):
  outs.append(torch.bmm(p[:,:,j],w.reshape(8,128,-1)).view(8,-1,11,sizes[j]))
 return torch.cat(outs,-1)+B.view(8,1,11,82)
joint=False
opt=torch.optim.AdamW([Q,W,B],lr=.001)
t=(R/'train45.py').read_text()
s=t[t.index('cache={}'):].replace('range(1,11)','range(1,51)').replace('if ep-be>=2:break','').replace('assert W.grad.norm()>0','assert W.grad.norm()>0 and Q.grad.norm()>0 and not any(p.grad is not None for p in m.parameters())').replace('[W,B,*m.parameters()]','[Q,W,B]').replace('dict(W=W.detach()', 'dict(Q=Q.detach(),W=W.detach()').replace("m.load_state_dict(ck['m']);","Q.data.copy_(ck['Q']);m.load_state_dict(ck['m']);")
semantic=False
exec(s)
