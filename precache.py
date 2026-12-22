import multiprocessing as mp, json, sys, os
from pathlib import Path
from tokenizers import Tokenizer
from prosody.phonetics import align,ids,readings
os.environ['TOKENIZERS_PARALLELISM']='false'
tok=Tokenizer.from_file('../base/tokenizer.json')
def row(text):
    ts,parts=align(tok,text)
    i=0
    ph=[]
    for s in parts:
        i+=len(s)
        ph.append([[ord(c),*ids(p)] for c,p in zip(s,readings(text[:i])[i-len(s):])])
    return json.dumps([ts,ph],separators=(',',':'))
if __name__=='__main__':
    src,dest=map(Path,sys.argv[1:])
    lines=src.read_text().splitlines()
    with mp.Pool(min(8,os.cpu_count())) as pool,open(str(dest)+'.tmp','w') as f:
        for i,r in enumerate(pool.imap(row,lines,chunksize=32)):
            print(r,file=f)
            if i%5000==0: print(i,flush=True)
    os.replace(str(dest)+'.tmp',dest)
    print('complete',len(lines))
