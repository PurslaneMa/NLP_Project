"""Partner JSONL checks and prefix-safe model inputs."""
import argparse
import json
import math
import unicodedata
from pathlib import Path
from .phonetics import align, ids, readings, split

CAT = {"stress": 3, "pause_after": 4, "boundary": 5}
REAL = ["pitch", "duration_ms", "intensity", "pause_ms"]


def array(d, k, n):
    a = d.get(k)
    if a is None:
        return [None]*n
    if not isinstance(a, list) or len(a) != n:
        raise ValueError(k + " must align with text")
    return a


def validate(row):
    if not isinstance(row.get("prompt", ""), str):
        raise ValueError("expected string prompt")
    s = row["text"]
    if not s.strip() or unicodedata.normalize("NFC", s) != s:
        raise ValueError("expected nonempty NFC text")
    if not row["id"] or not row["metadata"]["group_id"]:
        raise ValueError("empty ID")
    local, p, g = row["local"], row["prosody"], row["global"]
    n = len(s)
    for k in ("pinyin","initial","final","tone","word_boundary"):
        array(local, k, n)
    for k in [*CAT, *REAL, "start_ms", "end_ms"]:
        for j,v in enumerate(array(p,k,n)):
            if v is None:
                continue
            if type(v) not in (int,float) or not math.isfinite(v):
                raise ValueError(f"{k}[{j}] invalid number")
            if k in CAT and (type(v)!=int or v not in range(CAT[k])):
                raise ValueError(f"{k}[{j}] invalid class")
            if k not in CAT and k!="intensity" and v<0:
                raise ValueError(k+" negative")
            if s[j].isspace() or unicodedata.category(s[j]).startswith("P"):
                raise ValueError(f"{k}[{j}] label on punctuation")
    prev = 0
    for a,b in zip(array(p,"start_ms",n),array(p,"end_ms",n)):
        if a is None and b is None:
            continue
        if a is None or b is None or not prev <= a < b:
            raise ValueError("invalid interval")
        prev = b
    for j,(py,i,f,t) in enumerate(zip(*(local[k] for k in ("pinyin","initial","final","tone")))):
        if all(v is None for v in (py,i,f,t)):
            continue
        if (not isinstance(i,str) or not isinstance(f,str) or not f or py != i+f
            or type(t)!=int or t not in range(1,6) or split(py+str(t)) != (i,f,t)
            or s[j].isspace() or unicodedata.category(s[j]).startswith("P")):
            raise ValueError(f"reading mismatch at {j}")
    if g.get("tone_counts") is not None and g["tone_counts"] != [local["tone"].count(k) for k in range(1,6)]:
        raise ValueError("tone_counts mismatch")


def records(path):
    with open(path, encoding="utf-8-sig") as f:
        for line_num,line in enumerate(f,1):
            try:
                row = json.loads(line)
                validate(row)
            except Exception as e:
                raise ValueError(f"{path}:{line_num}: {e}") from e
            yield row


def check(paths):
    seen, groups, texts = set(), {}, {}
    for path in paths:
        size = 0
        for r in records(path):
            size += 1
            if r["id"] in seen:
                raise ValueError("duplicate id: "+r["id"])
            seen.add(r["id"])
            normalized = "".join(c for c in r["text"] if c.isalnum()) or r["text"]
            for index,key in [(groups,r["metadata"]["group_id"]),(texts,normalized)]:
                if index.setdefault(key,path)!=path:
                    raise ValueError("cross-split overlap: "+r["id"])
        if not size:
            raise ValueError(f"empty split: {path}")
    if not seen:
        raise ValueError("empty dataset")
    return len(seen)


class Dataset:
    def __init__(self,path,tokenizer,include_prompt=False):
        self.include_prompt = include_prompt
        self.rows = list(records(path))
        self.tok = tokenizer

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        r = self.rows[index]
        text, p = r["text"], r["prosody"]
        ts,chunks = align(self.tok,text)
        n = len(text)
        labels = list(zip(*(array(p,k,n) for k in [*CAT,*REAL])))
        data = []
        end = 0
        for part in chunks:
            start = end
            end += len(part)
            py = readings(text[:end])[start:end]
            data.append([(ids(x),labels[j]) for j,x in enumerate(py,start)])
        if self.include_prompt and r.get("prompt"):
            prefix = self.tok.encode(r["prompt"],add_special_tokens=False).ids
            return prefix+ts, [None]*len(prefix)+data
        return ts,data


def collate(samples):
    import torch
    B,T = len(samples),max(len(t) for t,_ in samples)
    C = max(1,max(len(c or []) for _,seq in samples for c in seq))
    tokens = torch.zeros(B,T,dtype=torch.long)
    valid = torch.zeros(B,T,dtype=torch.bool)
    reply = torch.zeros_like(valid)
    phon = torch.zeros(B,T,C,3,dtype=torch.long)
    values = torch.zeros(B,T,C,7)
    known = torch.zeros_like(values,dtype=torch.bool)
    for b,(ts,data) in enumerate(samples):
        tokens[b,:len(ts)] = torch.tensor(ts)
        valid[b,:len(ts)] = True
        for t,part in enumerate(data):
            if part is None:
                continue
            reply[b,t] = True
            for j,(py,labels) in enumerate(part):
                phon[b,t,j] = torch.tensor(py)
                for k,v in enumerate(labels):
                    if v is not None:
                        values[b,t,j,k] = v
                        known[b,t,j,k] = True
    batch = tokens,valid,phon,values,known
    return batch if torch.equal(reply,valid) else (*batch,reply)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files",nargs="+",type=Path)
    print("validated:",check(p.parse_args().files))
