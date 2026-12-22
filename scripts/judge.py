from pathlib import Path
import torch,json,sys,os
from transformers import AutoTokenizer,AutoModelForSequenceClassification
path=Path(os.environ.get('REWARD_DIR','../judge/reward'))
class Judge:
    def __init__(self,device=None):
        self.device=device or ('cuda:1' if torch.cuda.device_count()>1 else 'cuda:0')
        self.t=AutoTokenizer.from_pretrained(path,padding_side='right')
        self.m=AutoModelForSequenceClassification.from_pretrained(path,dtype=torch.bfloat16,num_labels=1).to(self.device).eval().requires_grad_(False)
        self.m.config.pad_token_id=self.t.pad_token_id

    @torch.inference_mode()
    def score(self,prompts,texts):
        if len(prompts)!=len(texts) or not texts: raise ValueError('expected paired nonempty lists')
        batch=[]
        for p,t in zip(prompts,texts):
            if not p.strip() or not t.strip() or any(k in p+t for k in self.t.all_special_tokens): raise ValueError('empty or reserved input')
            batch.append(self.t.apply_chat_template([dict(role='user',content=p),dict(role='assistant',content=t)],tokenize=False))
        x=self.t(batch,add_special_tokens=False,padding=True,return_tensors='pt')
        if x.input_ids.shape[1]>4096: raise ValueError('4096 token limit')
        return self.m(**x.to(self.device)).logits[:,0].float().cpu().tolist()

if __name__=='__main__':
    judge=Judge()
    if len(sys.argv)>1:
        with open(sys.argv[1],encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                row['reward']=judge.score([row['prompt']],[row['text']])[0]
                print(json.dumps(row,ensure_ascii=False),flush=True)
    else:
        for p,a,b in [('用一句中文描写雨后的校园。','雨停了，操场上的积水映着教学楼和一小片蓝天。','雨后雨后校园校园，校园校园校园。'),('续写一句话：末班车开走了，','她收起车票，沿着路灯下的人行道慢慢往家走。','三角形的内角和是一百八十度。')]:
            scores=judge.score([p,p],[a,b])
            print(p,scores,judge.score([p],[a]),flush=True)
        print('peak GiB',torch.cuda.max_memory_allocated(judge.device)/2**30)


