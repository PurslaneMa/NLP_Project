import json, sys, torch
from pathlib import Path
sys.path.insert(0,sys.argv[1] if len(sys.argv)>1 else ".")
from prosody.memory import Memory
torch.set_num_threads(2)
torch.manual_seed(13)
cfg=json.loads(Path(sys.argv[2] if len(sys.argv)>2 else "configs/qwen128.json").read_text())
m=Memory(cfg["dim"],cfg["query_counts"],cfg["heads"]).eval()
assert len(m.cnn.filters)==7
x=torch.randn(1,131,128,requires_grad=True)
g=torch.autograd.grad(m.cnn(x)[-1][:,-1].sum(),x)[0]
assert g[0,:3].count_nonzero()==0 and (g[0,3:].abs().sum(-1)>0).all()
with torch.no_grad():
    valid=torch.ones(1,131,dtype=torch.bool)
    valid[:,5]=False
    mem,_=m(x,valid)
    assert sum(y.size(2) for y in mem)==38
    cache={}
    for i in range(x.size(1)):
        step,_=m(x[:,i:i+1],valid[:,i:i+1],cache)
        for a,b in zip(step,mem):
            torch.testing.assert_close(a,b[:,i:i+1],atol=1e-5,rtol=1e-4)
    print("PASS: 128 active inputs, 38 slots, batch vs streaming with gap")
