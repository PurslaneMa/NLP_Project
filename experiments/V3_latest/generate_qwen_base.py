import json, sys, torch, numpy as np, codecs
from pathlib import Path
from functools import lru_cache
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoModelForCausalLM
from prosody.phonetics import BYTE

out = Path('runs/E6/Qwen-42')
out.mkdir(parents=True, exist_ok=True)
data = np.load('runs/E2/data.npz')
words = data['words']
splits = data['splits']
test = [int(x) for x in np.flatnonzero(splits == 2)]
assert len(test) == 505
prompts = words.reshape(-1, 513)[test, :128].astype(np.int64)

tok_file = Tokenizer.from_file('/data/base/tokenizer.json')
@lru_cache(None)
def raw(tid):
    s = tok_file.id_to_token(tid)
    return bytes(BYTE[c] for c in s) if s and all(c in BYTE for c in s) else b''
def detok(ids):
    dec = codecs.getincrementaldecoder('utf8')('replace')
    return dec.decode(b''.join(raw(int(i)) for i in ids), final=False)

auto_tok = AutoTokenizer.from_pretrained('/data/base', local_files_only=True)
model = AutoModelForCausalLM.from_pretrained('/data/base', dtype=torch.bfloat16, local_files_only=True, device_map={'': 0})
model.eval()
eos = model.config.eos_token_id
stops = set(eos if isinstance(eos, list) else [eos])
# ensure deterministic greedy independent of generation_config
model.generation_config.do_sample = False
model.generation_config.temperature = None
model.generation_config.top_p = None
model.generation_config.top_k = None
pad_id = auto_tok.pad_token_id if auto_tok.pad_token_id is not None else list(stops)[0]

ys = []
with open(out / 'continuations.jsonl', 'w') as f, torch.inference_mode():
    for i in range(0, len(test), 12):
        ix = test[i:i + 12]
        inp = torch.tensor(prompts[i:i + 12], dtype=torch.long, device='cuda')
        gen = model.generate(inp, attention_mask=torch.ones_like(inp), max_new_tokens=128,
                             do_sample=False, pad_token_id=pad_id, eos_token_id=list(stops)[0])
        new = gen[:, inp.size(1):].cpu().numpy()
        rows = []
        for row in new:
            ids = []
            for t in row.tolist():
                if t in stops:
                    break
                ids.append(int(t))
            rows.append(ids)
        ys.extend(rows)
        for k, row in zip(ix, rows):
            print(json.dumps([k, row]), file=f)
        print(i, len(ys), flush=True)

def grams(r, n):
    return list(zip(*(r[i:] for i in range(n))))
bi = [v for r in ys for v in grams(r, 2)]
rep = [1 - len(set(g)) / len(g) for r in ys if (g := grams(r, 4))]
stats = dict(n=len(ys), mean_len=float(np.mean(list(map(len, ys)))),
             distinct2=len(set(bi)) / max(1, len(bi)),
             rep4=float(np.mean(rep)), eligible=len(rep))
(out / 'generation.json').write_text(json.dumps(stats))
print(stats, flush=True)
