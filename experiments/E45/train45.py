exec(open('runs/E45/base45.py').read())
semantic=kind in ('fusion','sem','qwen')
if semantic:
 sem=np.load(R/'semantic.npy',mmap_mode='r')
 offsets={i:j for j,i in enumerate(sum(sets,[]))}
if kind=='fusion':
 m.cross=nn.MultiheadAttention(128,4,batch_first=True,device='cuda')
 m.norm=nn.LayerNorm(128,device='cuda')
joint=stage=='joint'
if joint or stage=='post':
 ck=torch.load(file('probe' if joint else 'joint'),weights_only=True)
 m.load_state_dict(ck['m'])
 if joint:
  W.data.copy_(ck['W']);B.data.copy_(ck['B'])
elif kind=='fusion':
 m.load_state_dict(torch.load(file('joint','pure'),weights_only=True)['m'],strict=False)
if not joint or kind=='sem':m.requires_grad_(False).eval()
opt=torch.optim.AdamW([{'params':[W,B],'lr':.0003 if joint else .001},{'params':[p for p in m.parameters() if p.requires_grad],'lr':.0001}])
cache={}
def feats(ix):
 if not joint and ix[0] in cache:return nn.utils.rnn.pad_sequence([cache[i] for i in ix],batch_first=True).float()
 x,valid=batch(ix)
 if semantic:
  s=torch.tensor(sem[[offsets[i] for i in ix],:x.shape[1]],device='cuda',dtype=torch.float)
 if kind in ('sem','qwen'):h=s.unsqueeze(2).expand(-1,-1,8,-1)
 else:h=forward(x,valid)
 if kind=='fusion':
  b,t,k,d=h.shape
  q=h.flatten(1,2)
  mask=torch.ones(t,t,dtype=torch.bool,device='cuda').triu(1).repeat_interleave(k,0)
  h=m.norm(h+m.cross(q,s,s,attn_mask=mask,need_weights=False)[0].view_as(h))
 if not joint:
  for i,r in zip(ix,h):cache[i]=r[:lengths[i]].half().clone()
  return h.half().float()
 return h
def run(split,ep):
 ids=sets[split].copy()
 if not split:random.Random(seed+ep).shuffle(ids)
 sums=None
 for j in range(0,len(ids),8):
  ix=ids[j:j+8]
  y=nn.utils.rnn.pad_sequence([ys[i] for i in ix],batch_first=True,padding_value=-1)
  with torch.set_grad_enabled(not split):
   vals=objective(feats(ix),y,split==2)
   if not split:
    opt.zero_grad(set_to_none=True)
    loss=lossfn(*vals)
    loss.backward()
    if j==0 and ep==1:
     assert W.grad.norm()>0
     if joint and kind!='sem':assert m.memory.scales[0].seeds.grad.norm()>0 and m.enc.tone.weight.grad.norm()>0
     if joint and kind=='fusion':assert m.cross.in_proj_weight.grad.norm()>0
     print(name,'gradient OK',float(loss.detach()),flush=True)
    nn.utils.clip_grad_norm_([W,B,*m.parameters()],1.,error_if_nonfinite=True)
    opt.step()
   sums=[z.detach().double() for z in vals] if sums is None else [a+b.detach() for a,b in zip(sums,vals)]
 return sums
def lossfn(l,c):
 x=l/c.clamp_min(1)
 phone=x[:,:,:3].mean(-1)
 hist=phone[:,1:8].mean()
 base=phone[:,8].mean()+.5*phone[:,0].mean()+.25*hist+.25*phone[:,9:].mean()
 if kind in ('fusion','sem'):return x[:,[0,8],3].mean()+.25*x[:,:,3].mean()+.25*base
 return base if kind=='pure' else base+.5*x[:,:,3].mean()
def log(**kw):
 print(name,kw,flush=True)
 with open(R/'metrics.jsonl','a') as f:print(json.dumps(dict(name=name,**kw)),file=f)
best=float('inf')
for ep in range(1,11):
 tr=float(lossfn(*run(0,ep)));dev=float(lossfn(*run(1,ep)))
 log(epoch=ep,train=tr,dev=dev)
 if dev<best:
  best=dev;be=ep
  torch.save(dict(W=W.detach(),B=B.detach(),m=m.state_dict(),epoch=ep),file(stage))
 if ep-be>=2:break
ck=torch.load(file(stage),weights_only=True)
m.load_state_dict(ck['m']);W.data.copy_(ck['W']);B.data.copy_(ck['B'])
l,c,js,good,conf=run(2,0)
f=conf.reshape(8,2,5,5)
macro=(2*f.diagonal(dim1=-2,dim2=-1)/(f.sum(-1)+f.sum(-2)).clamp_min(1)).mean(-1)
res=dict(ce=(l/c),js=js/c,phone=good/c[[0,8],0],macro=macro,conf=f,n=c)
log(best=be,phone=float(res['phone'][:,0].mean()),future=float(res['phone'][:,1].mean()),boundary=float(macro[:,0].mean()))
torch.save(res,R/(name+'.done'))

