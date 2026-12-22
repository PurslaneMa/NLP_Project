"""Visualize the actual trained branch during teacher-forced prefix evaluation."""
import torch,json
from pathlib import Path
from tokenizers import Tokenizer
from prosody.factory import build
from prosody.phonetics import align, readings
from prosody.pilot import example,batch
import torch.nn.functional as F
root=Path('runs/history')
tok=Tokenizer.from_file('../base/tokenizer.json')
sentence='我原本以为今天会下雨，没想到天气却格外晴朗。'
tokens,parts=align(tok,sentence)
inputs=batch([example(tok,sentence)],'cuda')
x,valid,ph,y,known=inputs[:5]
result=dict(parts=parts,py=[],banks=[],layers={})
prefix=''
for s in parts:
    prefix+=s
    result['py'].append(' '.join(''.join(map(str,r)) if r else '—' for r in readings(prefix)[len(prefix)-len(s):]))
with torch.no_grad():
    ck=torch.load(root/'zh-real-42/best.pt',map_location='cpu',weights_only=True)
    m=build(ck['config'],4,'../base',device='cuda')
    m.load_state_dict(ck['weights'],strict=False)
    m.eval()
    m.observed.zero_()
    enc,mem,_=m.prepare(ph,y,known,valid,4)
    active=mem[1]
    result['active']=active[0].tolist()
    for bank,z in zip(m.memory.scales,m.memory.cnn.masked(enc,active)):
        k=bank.kv(z).chunk(2,-1)[0]
        q=bank.seeds
        q=q+bank.self_attn(q,q,q,need_weights=False)[0]
        w=(6*(F.normalize(k.float(),dim=-1)@F.normalize(q.float(),dim=-1).T)).exp()*active[...,None]
        result['banks'].append(w[0].T.tolist())
    def hook(i):
        def save(_,args,value):
            result['layers'][i]=value[0].softmax(-1).tolist()
        return save
    for i,r in m.readers.items():
        r.selector.register_forward_hook(hook(str(int(i)+1)))
    for name in ['real','text']:
        if name=='text':
            state=torch.load(root/'zh-text-42/best.pt',map_location='cpu',weights_only=True)
            m.load_state_dict(state['weights'],strict=False)
        h=m.trunk(x,valid,mem if name=='real' else None)
        probs=m.lm.lm_head(h[0]).float().softmax(-1)
        val,ix=probs.topk(4)
        result[name]=[[[tok.decode([j]),p] for j,p in zip(js,ps)] for js,ps in zip(ix.tolist(),val.tolist())]
        result[name+'next']=probs[:-1].gather(1,x[0,1:,None]).flatten().tolist()
(root/'trace.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
print(parts,result['real'][-3])
