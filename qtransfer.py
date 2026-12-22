"""Run from NLP root. Input is the prefix-only cache built by precache.py."""
import argparse, json, time, random, os, hashlib
from pathlib import Path
import numpy as np
import torch
from prosody.factory import build, config
from prosody.objectives import text_losses
from prosody.phonetics import I,F

p=argparse.ArgumentParser()
p.add_argument("--arm",required=True,choices=["phone","history"])
p.add_argument("--transfer",required=True,choices=["encoder-cnn-q","encoder-cnn"])
p.add_argument("--check",action="store_true")
p.add_argument("mode",choices=["text","real","random","flat","frozen","notone","constant"])
p.add_argument("--data",default="zh")
p.add_argument("--seed",type=int,default=42)
p.add_argument("--epochs",type=int,default=3)
p.add_argument("--budget",type=int,default=640)
p.add_argument("--lr",type=float,default=1e-4)
p.add_argument("--rescore",action="store_true",help="save individual held-out sentence losses only")
a=p.parse_args()
root=Path("runs/history")
assert a.mode=="real" and a.data=="all"
pre=Path("runs/qbound1")/a.arm
out=pre/f"{a.data}-{a.transfer}-{a.seed}"
if not a.rescore and not a.check:out.mkdir(exist_ok=False)
torch.set_num_threads(3)
torch.manual_seed(a.seed)
src=root/(a.data+".jsonl")
cfg=config("configs/qwen128.json")
if a.mode=="flat":cfg["query_counts"]=[sum(cfg["query_counts"])]
cfg["mode"]="text" if a.mode=="text" else "phonetic"
device="cpu" if a.check else "cuda"
if a.check:
    cfg["insert_layers"]=[1,2]
m=build(cfg,4,None if a.check else "../base",device=device,adapters=True)
from prosody.train import load_weights
if a.check:
    model=build(cfg,3,device="cpu")
    source=dict(stage=3,weights=model.state_dict())
else:
    source=torch.load(pre/"best.pt",weights_only=True,map_location="cpu")
    assert source["arm"]==a.arm
    assert source["signature"]["tokenizer"]==hashlib.sha256(Path("../base/tokenizer.json").read_bytes()).hexdigest()
    assert source["signature"]["cfg"]["query_counts"]==cfg["query_counts"]
    assert json.loads((pre.parent/"data.json").read_text())["history"]==hashlib.sha256(src.read_bytes()).hexdigest()
load_weights(m,source,a.transfer)
if a.check:
    assert torch.equal(m.memory.cnn.filters[0].weight,model.memory.cnn.filters[0].weight)
    assert torch.equal(m.memory.scales[0].seeds,model.memory.scales[0].seeds)==(a.transfer=="encoder-cnn-q")
    print("PASS transfer",a.transfer)
    raise SystemExit
del source
m.observed.zero_()
for name,v in m.named_parameters():
    if not name.startswith(("lora.","enc.","memory.cnn.","memory.scales.","readers.")):
        v.requires_grad_(False)
params=[v for v in m.parameters() if v.requires_grad]
opt=torch.optim.AdamW(params,lr=a.lr,fused=True)
rows=[]
with src.open() as f:
    for line in f:
        ts,parts=json.loads(line)
        assert len(ts)>=2 and len(ts)==len(parts)
        ph=np.zeros((len(ts),max(1,max(map(len,parts))),3),dtype=np.int16)
        if a.mode!="text":
            for j,part in enumerate(parts):
                for k,(c,i,r,t) in enumerate(part):
                    if not t:continue
                    if a.mode=="random":
                        rng=random.Random(c+1729)
                        i,r,t=rng.randint(2,len(I)+1),rng.randint(2,len(F)+1),rng.randint(1,5)
                    if a.mode=="constant":i,r,t=2,2,1
                    if a.mode=="notone":t=1
                    ph[j,k]=i,r,t
        rows.append((ts,ph))
n=len(rows)
u,v=(n*7//10,n*85//100) if a.data=="zh" else (n-6000,n-3000)
assert 0<u<v<n
def groups(indices,seed=None):
    ids=sorted(indices,key=lambda i:len(rows[i][0]))
    rng=random.Random(seed)
    if seed is not None:
        for k in range(0,len(ids),128):
            tmp=ids[k:k+128];rng.shuffle(tmp);ids[k:k+128]=tmp
    packs=[];pack=[];mx=0
    for i in ids:
        l=len(rows[i][0])
        if pack and (len(pack)+1)*max(mx,l)>a.budget:
            packs.append(pack);pack=[];mx=0
        pack.append(i);mx=max(mx,l)
    if pack:packs.append(pack)
    if seed is not None:rng.shuffle(packs)
    return packs
def loss(ix):
    b=len(ix);t=max(len(rows[i][0]) for i in ix)
    x=np.zeros((b,t),dtype=np.int64)
    mask=np.zeros((b,t),dtype=bool)
    ph=np.zeros((b,t,max(rows[i][1].shape[1] for i in ix),3),dtype=np.int64)
    for j,i in enumerate(ix):
        ts,s=rows[i];x[j,:len(ts)]=ts;mask[j,:len(ts)]=True
        ph[j,:len(ts),:s.shape[1]]=s
    nt=int(mask[:,1:].sum())
    x,mask,ph=[torch.as_tensor(w,device=device) for w in (x,mask,ph)]
    mem=None
    if a.mode!="text":
        y=ph.new_zeros((*ph.shape[:-1],7),dtype=torch.float)
        _,mem,_=m.prepare(ph,y,y.bool(),mask,4)
    h=m.trunk(x,mask,mem)
    if a.rescore:
        live=mask[:,1:]
        hh=h[:,:-1][live]
        labels=x[:,1:][live]
        ce=torch.cat([torch.nn.functional.cross_entropy(m.lm.lm_head(w).float(),z,reduction="none")
                      for w,z in zip(hh.split(256),labels.split(256))])
        return ce.split(live.sum(1).tolist())
    return text_losses(m.lm,h,x,mask,chunk=256)[0],nt
@torch.no_grad()
def score(ix):
    m.eval()
    tot=cnt=0
    for pack in groups(ix):
        val,k=loss(pack);tot+=float(val)*k;cnt+=k
    m.train();m.lm.eval()
    return tot/cnt
def write(**kw):
    record=json.dumps(dict(step=step,tokens=count,seconds=round(time.time()-begin,2),
                 peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2),**kw),allow_nan=False)
    with (out/"curve.jsonl").open("a") as f:print(record,file=f)
    print(record,flush=True)
if a.rescore:
    ck=torch.load(out/"best.pt",weights_only=True,map_location="cpu")
    assert cfg==ck["config"]
    assert {k for k,w in m.named_parameters() if w.requires_grad}==set(ck["weights"])
    m.load_state_dict(ck["weights"],strict=False)
    m.eval()
    values={}
    with torch.no_grad():
        for ix in groups(range(v,n)):
            for j,z in zip(ix,loss(ix)):
                values[j]=(len(z),float(z.sum()))
    result=np.array([values[j] for j in range(v,n)])
    test=result[:,1].sum()/result[:,0].sum()
    orig=json.loads((out/"curve.jsonl").read_text().splitlines()[-1])["test"]
    print(a.mode,test,orig)
    assert abs(orig-test)<1e-5
    np.save(out/"test.npy",result)
    raise SystemExit
begin=time.time();step=count=0
small=random.Random(923).sample(range(u,v),min(384,v-u))
write(args=vars(a),config=cfg,rows=[u,v-u,n-v],params=sum(v.numel() for v in params),
      sha256=hashlib.file_digest(src.open("rb"),"sha256").hexdigest() if hasattr(hashlib,"file_digest") else hashlib.sha256(src.read_bytes()).hexdigest())
write(dev384=score(small))
best=float("inf")
for epoch in range(a.epochs):
    packs=groups(range(u),a.seed+epoch)
    seen=acc=0
    for j,ix in enumerate(packs):
        opt.zero_grad(set_to_none=True)
        val,nt=loss(ix)
        val.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();count+=nt;step+=1;seen+=nt;acc+=float(val.detach())*nt
        if (j+1)%100==0 or j==len(packs)-1 or step in (1,25):
            write(epoch=epoch+1,train_window=acc/seen,dev384=score(small))
            seen=acc=0
    dev=score(range(u,v))
    write(epoch=epoch+1,dev=dev)
    if dev<best:
        best=dev
        torch.save(dict(epoch=epoch+1,config=cfg,args=vars(a),
                        weights={k:w.detach().cpu() for k,w in m.named_parameters() if w.requires_grad}),out/"best.tmp")
        os.replace(out/"best.tmp",out/"best.pt")
ck=torch.load(out/"best.pt",weights_only=True,map_location="cpu")
m.load_state_dict(ck["weights"],strict=False)
write(best_epoch=ck["epoch"],best_dev=best,test=score(range(v,n)))
