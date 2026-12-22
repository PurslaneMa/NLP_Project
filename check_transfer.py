import torch
from prosody.factory import build,config
from prosody.train import load_weights
cfg=config("configs/qwen.json")
cfg["insert_layers"]=[1,2]
torch.manual_seed(71)
src=build(cfg,3)
with torch.no_grad():
    for p in src.parameters(): p.add_(0.123)
state=dict(stage=3,weights=src.state_dict())
for mode,n in (("encoder",1),("encoder-cnn",2),("encoder-cnn-q",3),("full",4)):
    torch.manual_seed(52)
    dst=build(cfg,4,adapters=False)
    before={k:v.clone() for k,v in dst.state_dict().items()}
    load_weights(dst,state,mode)
    for k,v in dst.state_dict().items():
        take=k in state["weights"] if n==4 else k.startswith(("enc.","memory.cnn.","memory.scales.")[:n])
        assert torch.equal(v,state["weights"][k] if take else before[k]),(mode,k)
    assert not any(p.requires_grad for p in dst.lora.parameters())
    assert all(p.requires_grad for p in dst.memory.parameters())
    print(mode,"PASS")
