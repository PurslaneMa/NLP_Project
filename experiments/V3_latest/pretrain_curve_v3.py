import sys,random,json,torch,numpy as np
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from prosody.model import TokenEncoder
from prosody.memory import Memory
from prosody.factory import config,build
from prosody.objectives import text_losses

variant=sys.argv[1]; seed=int(sys.argv[2]); arm=variant
is_rf = variant.startswith('rf')
rf = int(variant[2:]) if is_rf else 8
assert variant in ('full','perm','nobnd','nopy','text','rf32','rf64','rf128','randbnd','bndw','nopy_nobnd')
text = variant=='text'
use_bnd = variant in ('full','perm','randbnd','bndw') or is_rf
use_py = variant in ('full','perm','nobnd','randbnd','bndw') or is_rf
use_perm = variant=='perm'
guarded = rf>8
D=Path('runs/E2')
R=Path('runs/Pcurves')
out=R/f'{variant}-{seed}'
torch.set_num_threads(3)
data=np.load(D/'data.npz')
words,pos,off,seq,splits,ph,vocab=[data[k] for k in ('words','pos','off','seq','splits','ph','vocab')]
ph=np.array(ph)
if use_perm:
    key=data['tab'][(ph[:,0]*64+ph[:,1])*8+ph[:,2]]
    ph[:,0]=key//512; ph[:,1]=(key//8)%64; ph[:,2]=key%8
if variant in ('nopy','nopy_nobnd'):
    ph[:,0:3]=0
lengths=np.diff(seq); bounds=np.arange(len(splits)+1)*513

torch.manual_seed(seed)
cfg=config('configs/qwen128.json'); cfg['mode']='phonetic'
lm=build(cfg,4,'../base',device='cuda')
for k,p in lm.named_parameters():
    p.requires_grad_(k.startswith('lora.') or (not text and k.startswith('readers.')))
lm.use_checkpoint=False

if not text:
    torch.manual_seed(seed)
    m=nn.Module()
    m.enc=TokenEncoder()
    m.char=nn.Embedding(len(vocab)+2,128,padding_idx=0)
    for name,p in m.enc.named_parameters():
        if name.startswith('linear') or name.startswith(('cat.0','cat.1')):
            p.requires_grad_(False)
        if not use_py and name.startswith(('initial','final','tone')):
            p.requires_grad_(False)
    m.memory=Memory(128,[16,8,4,2,2,2,2,2],4)
    dil={8:[1]*7,32:[1,1,1,4,4,8,12],64:[1,1,1,4,8,16,32],128:[1,2,4,8,16,32,64]}[rf]
    for i,conv in enumerate(m.memory.cnn.filters): conv.dilation=(dil[i],)
    del m.memory.forecasts
    m.project=nn.Linear(112,128,bias=False)
    m.bnd_proj=nn.Linear(8,128,bias=False)
    m.char.requires_grad_(False)
    m.cuda()
    rf_shapes=[1]
    for conv in m.memory.cnn.filters: rf_shapes.append(rf_shapes[-1]+conv.dilation[0])
    rf_t=torch.tensor(rf_shapes,device='cuda',dtype=torch.long)
    decay=torch.arange(8,device='cuda',dtype=torch.float32)*np.log(2.)
    _ck=torch.load(f'runs/E45/jointC-phone-8-{seed}.pt',map_location='cpu',weights_only=True)['m']
    _miss,_unexp=m.load_state_dict(_ck,strict=False)
    print('E45 warm start',len(_ck),'missing',_miss,'unexpected',_unexp,flush=True)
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
            self.head=nn.Linear(128,77).requires_grad_(False)
            self.bnd=nn.Linear(128,5)
            self.bag=nn.Linear(128,77)
    bridge=Bridge().cuda()
    bridge.bnd.requires_grad_(use_bnd)
    bridge.bag.requires_grad_(use_py)
    model=nn.ModuleDict({'tp':m,'qwen':lm,'bridge':bridge})
    y_np=np.load('runs/E6/y.npy')
    if variant=='randbnd':
        bcol=y_np[...,3].copy()
        idx=np.flatnonzero(bcol>=0)
        rng=np.random.default_rng(20261224)
        y_np[...,3]=bcol
        y_np[idx,3]=bcol[idx][rng.permutation(len(idx))]
    labels=torch.tensor(y_np,device='cuda',dtype=torch.long)
    del y_np
else:
    model=nn.ModuleDict({'qwen':lm})

def forward(x,valid):
    b,t,c,_=x.shape
    e=m.enc
    z=m.project(torch.cat([e.initial(x[...,0]),e.final(x[...,1]),e.tone(x[...,2])],-1))
    bnd=e.cat[2](x[...,3].clamp(0,5))
    z=(z+m.bnd_proj(bnd)).reshape(b*t,c,128)+e.positions(c,x.device)
    h=e.enc(torch.cat((e.pool.expand(b*t,-1,-1),z),1),src_key_padding_mask=F.pad(x[...,4].eq(0).reshape(b*t,c),(1,0),value=False))
    h=h[:,0].reshape(b,t,-1).masked_fill(~valid[...,None],0)
    levels=m.memory.cnn(h)
    cnt=valid.long().cumsum(1)
    slots=[]
    for k,(bank,z) in enumerate(zip(m.memory.scales,levels)):
        ok=valid & (cnt>=rf_t[k]) if guarded else valid
        s=bank(z,ok)[0]
        if guarded: s=s.masked_fill(~ok[...,None,None],0)
        slots.append(s)
    return h,slots

def decode(tokens,mask,x,valid,positions):
    if text:
        return lm.trunk(tokens,mask,None),None,None
    local,slots=forward(x,valid)
    b,t,d=local.shape
    bank=torch.cat(slots,2)
    sizes=[z.size(2) for z in slots]
    avail_slots=None
    if slots and guarded:
        cnt_scale=valid.long().cumsum(1)[...,None]>=rf_t
        avail_slots=torch.cat([cnt_scale[...,k:k+1].expand(-1,-1,n) for k,n in enumerate(sizes)],2)
    mem=[];state=[]
    rows=torch.arange(b,device='cuda')[:,None]
    active=torch.zeros_like(mask)
    active[rows.expand_as(valid)[valid],positions[valid]]=True
    avail_text=active.long().cumsum(1)[...,None]>=rf_t if slots and guarded else None
    def expand(z):
        dst=z.new_zeros(b,tokens.size(1),*z.shape[2:])
        dst[active]=z[valid]
        return dst
    def inject(_,args,res):
        sem=bridge.semantic((res[0] if isinstance(res,tuple) else res).float())
        keys=torch.arange(tokens.size(1),device='cuda')
        blocked=(keys[None,None,:]>positions[...,None])|(~mask)[:,None,:]
        q=bank.flatten(1,2)
        block=blocked.repeat_interleave(bank.size(2),1).repeat_interleave(4,0)
        z=bridge.norm(bank+bridge.cross(q,sem,sem,attn_mask=block,need_weights=False)[0].view_as(bank))
        if guarded: z=z.masked_fill(~avail_slots[...,None],0)
        state.append(z)
        mem.extend(expand(v) for v in z.split(sizes,2))
    sel_hooks=[]
    if slots and guarded:
        def mask_selector(_,args,out):
            return (out-decay).masked_fill((~avail_text)&active[...,None],-1e9)
        sel_hooks=[r.selector.register_forward_hook(mask_selector) for r in lm.readers.values()]
    hook=lm.lm.model.layers[6].register_forward_hook(inject)
    try: h=lm.trunk(tokens,mask,(mem,active))
    finally:
        hook.remove()
        for sel in sel_hooks: sel.remove()
    z=state[0]
    ht=h[rows,positions].float()
    q=bridge.query(ht).reshape(b*t,1,d)
    prev=torch.arange(t,device='cuda')[:,None]-torch.arange(7,-1,-1,device='cuda')
    kv=local[:,prev.clamp_min(0)].reshape(b*t,8,d)
    L=bridge.local(q,kv,kv,key_padding_mask=(prev<0).repeat(b,1),need_weights=False)[0]
    kv=z.flatten(0,1)
    if guarded:
        slot_k=torch.repeat_interleave(torch.arange(8,device='cuda'),torch.tensor(sizes,device='cuda'))
        bias=(-decay[slot_k]).expand(b*t,len(slot_k)).clone()
        bias=bias.masked_fill(((~avail_slots)&valid[...,None]).flatten(0,1),-1e9)
        G=bridge.globalread(q,kv,kv,attn_mask=bias[:,None,:].repeat_interleave(4,0),need_weights=False)[0]
    else:
        G=bridge.globalread(q,kv,kv,need_weights=False)[0]
    gate=bridge.gate(ht).sigmoid()
    delta=sum(bridge.proj[i](a.reshape(b,t,d))*gate[...,i:i+1] for i,a in enumerate([L,G]))
    return h+expand(delta).to(h.dtype),local,z

def auxiliary(z,y):
    boundary=0.; bag=0.
    if use_bnd:
        boundary=F.cross_entropy(bridge.bnd(z.mean(2)).flatten(0,1),y[...,3].flatten(),ignore_index=-1)
    if use_py:
        def parts(h): return h.split([26,45,6],-1)
        for p,target in zip(parts(bridge.bag(z.mean(2))),y.unbind(-1)):
            a=F.one_hot(target.clamp_min(0),p.size(-1))*(target>=0).unsqueeze(-1)
            c=F.pad(a.float().cumsum(1),(0,0,1,0))
            cnt=c[:,128:]-c[:,:-128]
            ok=(y[:,127:,3]>=0)&(cnt.sum(-1)>0)
            bag+=-(F.normalize(cnt,p=1,dim=-1)*p[:,127:].log_softmax(-1)).sum(-1)[ok].mean()/3
    return (.2 if variant=='bndw' else .05)*boundary+.05*bag

params=[p for p in model.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=1e-4,fused=True)
print('variant',variant,'parameters',sum(p.numel() for p in params),flush=True)

def batch(ix):
    steps=np.arange(lengths[ix].max())[None,:]
    active=steps<lengths[ix,None]
    ids=np.where(active,seq[ix,None]+steps,0)
    lens=np.where(active,off[ids+1]-off[ids],0)
    chars=np.arange(lens.max())
    good=chars<lens[...,None]
    x=ph[np.where(good,off[ids,None]+chars,0)]
    x[~good]=0
    return tuple(torch.as_tensor(v,device='cuda') for v in (x.astype('int64'),active))

L=np.diff(bounds)
train,dev,test=[np.flatnonzero(splits==k).tolist() for k in range(3)]
def groups(ids,epoch=None):
    ids=sorted(ids,key=L.__getitem__)
    rng=random.Random(seed+(epoch or 0))
    if epoch is not None:
        for i in range(0,len(ids),128):
            part=ids[i:i+128];rng.shuffle(part);ids[i:i+128]=part
    packs=[];pack=[];mx=0
    for i in ids:
        if pack and (len(pack)+1)*max(mx,L[i])>1280:
            packs.append(pack);pack=[];mx=0
        pack.append(i);mx=max(mx,L[i])
    if pack:packs.append(pack)
    if epoch is not None:rng.shuffle(packs)
    return packs
pos_gpu=torch.tensor(pos,device='cuda',dtype=torch.long)

def loss(ix):
    steps=np.arange(L[ix].max())[None,:]
    mask=steps<L[ix,None]
    tokens=torch.as_tensor(words[np.where(mask,bounds[ix,None]+steps,0)],device='cuda',dtype=torch.long)
    mask=torch.as_tensor(mask,device='cuda')
    if text:
        h=lm.trunk(tokens,mask,None)
        extra=0.
    else:
        x,valid=batch(ix)
        indices=seq[np.array(ix),None]+np.arange(x.size(1))[None,:]
        indices=torch.as_tensor(indices.clip(max=len(pos)-1),device='cuda')
        positions=pos_gpu[indices].masked_fill(~valid,0)
        yt=labels[indices].masked_fill(~valid[...,None],-1)
        bnd_in=torch.full_like(yt[...,0],5)
        if use_bnd and yt.size(1)>1:
            bnd_in[:,1:]=yt[:,:-1,3].clamp(0,4)
        x=x.clone(); x[...,3]=bnd_in.masked_fill(~valid,0)[...,None]
        h,local,z=decode(tokens,mask,x,valid,positions)
        extra=auxiliary(z,yt) if model.training else 0.
    with torch.no_grad():
        ref=lm.reference(tokens,mask) if model.training else None
    ce,kl=text_losses(lm.lm,h,tokens,mask,reference=ref,chunk=128)
    if model.training:
        assert ref is not None and not ref.requires_grad
        kl_buffer.add_(kl.detach())
    return ce+extra+.1*kl,ce.detach(),int(mask[:,1:].sum())

@torch.no_grad()
def score(ids):
    model.eval()
    val=n=0
    for ix in groups(ids):
        _,ce,k=loss(ix)
        val+=float(ce)*k;n+=k
    model.train();lm.lm.eval()
    return val/n

kl_buffer=torch.zeros((),device='cuda')
out.mkdir(parents=True,exist_ok=True)
step=0
def log(**metrics):
    line=json.dumps(dict(step=step,**metrics),allow_nan=False)
    print(line,flush=True)
    with (out/'curve.jsonl').open('a') as f:print(line,file=f)

model.train();lm.lm.eval()
print('init',variant,seed,len(train),len(dev),len(test),flush=True)
eval_steps=set(int(round(11848*k/10)) for k in range(1,10))
best=1e9
for epoch in range(2):
    acc=cnt=updates=0;kl_buffer.zero_()
    for ix in groups(train,epoch):
        opt.zero_grad(set_to_none=True)
        total,ce,k=loss(ix)
        total.backward()
        if step==0:
            missing=[k for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing,missing
            if not text:
                assert m.bnd_proj.weight.grad.abs().sum()>0
                if use_py:
                    assert m.enc.initial.weight.grad.abs().sum()>0 and m.enc.tone.weight.grad.norm()>0
                if use_bnd:
                    assert m.enc.cat[2].weight.grad.abs().sum()>0 and bridge.bnd.weight.grad is not None
                if use_py:
                    assert bridge.bag.weight.grad is not None
                assert all(c.weight.grad.norm()>0 for c in m.memory.cnn.filters)
                assert m.memory.scales[0].seeds.grad.norm()>0
                assert all(u.in_proj_weight.grad.norm()>0 for u in [bridge.cross,bridge.local,bridge.globalread])
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step(); step+=1; updates+=1
        acc+=float(ce)*k; cnt+=k
        if step in (1,25) or step%100==0:
            log(train_window=acc/cnt,teacher_kl=float(kl_buffer)/updates);acc=cnt=updates=0;kl_buffer.zero_()
        if step in eval_steps and str(variant)!='':
            tl=score(test)
            log(test_loss=tl)
        if '--smoke' in sys.argv and step>=2:
            print('SMOKE DONE',variant,flush=True);sys.exit(0)
    val=score(dev)
    log(epoch=epoch+1,validation=val)
    if val<best:
        best=val
        torch.save(dict(weights={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad},variant=variant,seed=seed,epoch=epoch+1,cfg=cfg),out/'best.tmp')
        (out/'best.tmp').replace(out/'best.pt')
t=score(test)
log(test_nll=t,best_dev=best)
