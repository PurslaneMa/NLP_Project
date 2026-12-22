"""Align external boundary tags to existing prefix-only pinyin. No stress/pause labels."""
from pathlib import Path
from collections import Counter
import json,re,hashlib,numpy as np

H=Path('runs/history')
R=Path('runs/qbound1')
R.mkdir(exist_ok=True)
source=Path('../data/extended/prosody.txt')
tags={}
counts=Counter()
for raw in source.read_text().splitlines():
    raw=raw.strip()
    text=re.sub(r'#[1234]','',raw).strip()
    if '#' in text or not re.search(r'#[1234]',raw):continue
    lab=bytearray(len(text))
    ok=True
    for j,m in enumerate(re.finditer(r'#([1234])',raw)):
        pos=m.start()-2*j-1
        if not (0<=pos<len(text)) or lab[pos]:ok=False;break
        lab[pos]=int(m[1])
    if not ok:continue
    if text in tags and tags[text]!=lab:tags[text]=None
    else:tags[text]=lab
texts=(H/'all.txt').read_text().splitlines()
assert len(texts)==266502
phone=bytearray();off=[0];seq=[0];splits=[]
hist=np.zeros((3,5),dtype='int64')
with (H/'all.jsonl').open() as f:
    for idx,(text,line) in enumerate(zip(texts,f,strict=True)):
        split=int(idx>=260502)+int(idx>=263502)
        lab=tags.get(text)
        if lab is None:counts['absent_or_conflicting']+=1;continue
        ts,parts=json.loads(line)
        assert ''.join(chr(p[0]) for seg in parts for p in seg)==text
        n=0;active=[]
        for seg in parts:
            tok=[]
            for c,i,r,t in seg:
                if t:tok.append((i,r,t,lab[n]))
                elif lab[n]:counts['tag_on_unvoiced']+=1
                n+=1
            if tok:active.append(tok)
        if len(active)<2:counts['too_short']+=1;continue
        for j,tok in enumerate(active):
            for p in tok:phone.extend(p)
            off.append(off[-1]+len(tok))
            if j:hist[split,tok[-1][3]]+=1
        seq.append(seq[-1]+len(active));splits.append(split)
assert (hist>0).all()
out=dict(ph=np.frombuffer(phone,dtype=np.uint8).reshape(-1,4),off=np.array(off),
         seq=np.array(seq),splits=np.array(splits,dtype=np.uint8))
info=dict(rows=np.bincount(splits).tolist(),next_boundary=hist.tolist(),qa=dict(counts),
          source=hashlib.sha256(source.read_bytes()).hexdigest(),
          history=hashlib.sha256((H/'all.jsonl').read_bytes()).hexdigest())
print(info,flush=True)
np.savez(R/'tmp.npz',**out)
(R/'tmp.npz').replace(R/'data.npz')
(R/'data.json').write_text(json.dumps(info))
