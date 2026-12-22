import json,sys,re,hashlib,collections,functools,pathlib
from tokenizers import Tokenizer
from pypinyin import pinyin,Style
D=pathlib.Path(__file__).resolve().parents[1]/'assets'
def py(s,multi=False):
 return [[v.replace("v","ü") for v in row if re.fullmatch('[a-züê]+[1-5]',v)] for row in pinyin(s,style=Style.TONE3,heteronym=multi,neutral_tone_with_five=True,errors=lambda s:list(s))]
@functools.lru_cache(None)
def choices(c):return py(c,True)[0]
def first(s):return [x[0] if x else None for x in py(s)]
def rows(f):
 for l in open(f,encoding='utf8'):
  if l.startswith('# text = '):yield l[9:].strip()
def table(file):
 D.mkdir(exist_ok=True)
 t=Tokenizer.from_file(file)
 stats=collections.Counter()
 with (D/'lookup.jsonl').open('w',encoding='utf8') as out:
  for i in sorted(t.get_vocab(True).values()):
   s=t.decode([i],skip_special_tokens=False)
   if i>=t.get_vocab_size(False):k='special'
   elif '�' in s:k='buffer_or_replacement'
   elif re.fullmatch('[一-鿿]+',s):k='han'
   elif re.search('[一-鿿㐀-䶿𠀀-𲎯]',s):k='other_han'
   else:k='other'
   r=dict(id=i,text=s,kind=k)
   stats[k]+=1
   if 'han' in k:
    a=first(s)
    b=[list(dict.fromkeys(choices(c)+([v] if v else []))) for c,v in zip(s,a)]
    assert len(a)==len(s)
    r.update(default=a,candidates=b)
    if k=='han':
     stats['missing']+=int(None in a)
     stats['multiple_candidate']+=int(any(len(v)>1 for v in b))
   print(json.dumps(r,ensure_ascii=False),file=out)
 print(stats,hashlib.sha256(open(file,'rb').read()).hexdigest())
if __name__=='__main__':table(sys.argv[1])

