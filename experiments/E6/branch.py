R=Path('runs/E6')
out=R/f'{arm}-{seed}'
labels=torch.tensor(np.load(R/'y.npy'),device='cuda',dtype=torch.long)
saved=torch.load(D/f'5-{seed}'/'best.pt',map_location='cpu',weights_only=True)
assert set(saved['weights'])=={k for k,p in model.named_parameters() if p.requires_grad}
model.load_state_dict(saved['weights'],strict=False)
if arm in ('C','D'):
 m.load_state_dict(torch.load(f'runs/E45/jointC-phone-8-{seed}.pt',map_location='cpu',weights_only=True)['m'])
lm.use_checkpoint=False
torch.manual_seed(seed+900)
class Bridge(nn.Module):
 def __init__(self):
  super().__init__()
  self.semantic=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,128))
  self.cross=nn.MultiheadAttention(128,4,batch_first=True)
  self.norm=nn.LayerNorm(128)
  self.query=nn.Linear(2048,128)
  self.local=nn.MultiheadAttention(128,4,batch_first=True)
  self.globalread=nn.MultiheadAttention(128,4,batch_first=True)
  self.proj=nn.ModuleList([nn.Linear(128,2048,bias=False) for _ in range(2)])
  self.gate=nn.Linear(2048,2)
  nn.init.constant_(self.gate.bias,-4.)
  self.head=nn.Linear(128,77).requires_grad_(arm in ('B','D'))
  self.bnd=nn.Linear(128,5)
  self.bag=nn.Linear(128,77)
bridge=Bridge().cuda()
model['bridge']=bridge
def decode(tokens,mask,x,valid,positions):
 local,slots=forward(x,valid)
 b,t,d=local.shape
 bank=torch.cat(slots,2)
 sizes=[z.size(2) for z in slots]
 mem=[];state=[]
 rows=torch.arange(b,device='cuda')[:,None]
 active=torch.zeros_like(mask)
 active[rows.expand_as(valid)[valid],positions[valid]]=True
 def expand(z):
  dst=z.new_zeros(b,tokens.size(1),*z.shape[2:])
  dst[active]=z[valid]
  return dst
 def inject(_,args,res):
  sem=bridge.semantic((res[0] if isinstance(res,tuple) else res).float())
  # Each active query sees all text tokens through its own position.
  keys=torch.arange(tokens.size(1),device='cuda')
  blocked=keys[None,None,:]>positions[...,None]
  q=bank.flatten(1,2)
  block=blocked.repeat_interleave(bank.size(2),1).repeat_interleave(4,0)
  z=bridge.norm(bank+bridge.cross(q,sem,sem,attn_mask=block,need_weights=False)[0].view_as(bank))
  state.append(z)
  mem.extend(expand(v) for v in z.split(sizes,2))
 hook=lm.lm.model.layers[6].register_forward_hook(inject)
 try:h=lm.trunk(tokens,mask,(mem,active))
 finally:hook.remove()
 z=state[0]
 ht=h[rows,positions].float()
 q=bridge.query(ht).reshape(b*t,1,d)
 prev=torch.arange(t,device='cuda')[:,None]-torch.arange(7,-1,-1,device='cuda')
 kv=local[:,prev.clamp_min(0)].reshape(b*t,8,d)
 L=bridge.local(q,kv,kv,key_padding_mask=(prev<0).repeat(b,1),need_weights=False)[0]
 kv=z.flatten(0,1)
 G=bridge.globalread(q,kv,kv,need_weights=False)[0]
 gate=bridge.gate(ht).sigmoid()
 delta=sum(bridge.proj[i](a.reshape(b,t,d))*gate[...,i:i+1] for i,a in enumerate([L,G]))
 return h+expand(delta).to(h.dtype),local,z
def auxiliary(local,z,y):
 def parts(h):return h.split([26,45,6],-1)
 loc=0.
 if arm in ('B','D'):
  loc=sum(F.cross_entropy(p.flatten(0,1),target.flatten(),ignore_index=-1) for p,target in zip(parts(bridge.head(local)),y.unbind(-1)))/3
 boundary=F.cross_entropy(bridge.bnd(z.mean(2)).flatten(0,1),y[...,3].flatten(),ignore_index=-1)
 # Last 128 active positions, complete windows only.
 bag=0.
 for p,target in zip(parts(bridge.bag(z.mean(2))),y.unbind(-1)):
  a=F.one_hot(target.clamp_min(0),p.size(-1))*(target>=0).unsqueeze(-1)
  c=F.pad(a.float().cumsum(1),(0,0,1,0))
  cnt=c[:,128:]-c[:,:-128]
  ok=(y[:,127:,3]>=0)&(cnt.sum(-1)>0)
  bag+=-(F.normalize(cnt,p=1,dim=-1)*p[:,127:].log_softmax(-1)).sum(-1)[ok].mean()/3
 return .1*loc+.05*boundary+.05*bag

