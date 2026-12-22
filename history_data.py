"""Extend the existing training partition, retaining both evaluation sets in order."""
import json,re,random,hashlib
from pathlib import Path
src=Path('../data/extended')
out=Path('runs/history')
def read(p):return p.read_text().splitlines()
def norm(s):return ''.join(c for c in s if c.isalnum())
old=read(src/'zh20k.txt')
held={norm(json.loads(l)['text']) for l in read(src.parent/'debate/heldout_v1/heldout.jsonl')}
held.update(map(norm,read(src.parent/'pilot500.txt')+read(src/'udnew.txt')))
seen=set(map(norm,old))|held
raw=read(src/'prosody.txt')
blocks=[raw[i:i+100] for i in range(0,len(raw),100)]
random.Random(2026).shuffle(blocks)
extra=[]
for block in blocks:
    for s in block:
        s=re.sub(r'#[1-4]','',s).strip()
        k=norm(s)
        if k in seen or not 8<=len(s)<=256 or len(re.findall('[一-鿿]',s))<6 or '<|' in s or '#' in s:continue
        extra.append(s);seen.add(k)
train=[s for s in old[:14000] if norm(s) not in held]+extra
assert not set(map(norm,train)) & set(map(norm,old[14000:]))
allrows=train+old[14000:]
with (out/'all.txt').open('x') as f:
    for s in allrows:print(s,file=f)
print(dict(train=len(train),valid=3000,test=3000,chars=sum(map(len,train)),long_chars=sum(len(s)>=128 for s in train),overlap=sum(norm(s) in held for s in old)))
