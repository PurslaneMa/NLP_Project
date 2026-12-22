import gzip,json,collections,re,hashlib
from pathlib import Path
from prosody.phonetics import I,F,ids,split
from pypinyin import pinyin,Style
from functools import lru_cache
D=Path('runs/E02')
root=Path('../data/e02')
root.mkdir(exist_ok=True)
ii={v:k for k,v in I.items()};ff={v:k for k,v in F.items()}
@lru_cache(None)
def poly(c):return len(set(pinyin(c,style=Style.TONE3,heteronym=True,neutral_tone_with_five=True)[0]))>1
rules=[
 ('曲目',0,'qu3'),('专横',1,'heng4'),('大模大样',1,'mu2'),
 ('首都(?:是|为|位于|塔那那利佛|北京|机场|城市)',1,'du1'),
 ('(?:颈部|总|实际|最大|平均|全|相对|有效|物理|单位)长度',-2,'chang2'),
 ('长(?:度为|度是|度达|达[一二三四五六七八九十百千万0-9]|篇小说|沙市|江|城|度约)',0,'chang2'),
 ('(?:全|总|体|河|身|周|柄|轴)长(?:约|达|为|[:：]|[一二三四五六七八九十百千万0-9])',1,'chang2'),
 ('(?:发行|张|首|出道|主打|个人|唯一)单曲',-1,'qu3'),
 ('编曲|主打曲|歌曲|乐曲',-1,'qu3'),('曲率|曲折',0,'qu1'),
 ('(?:在|中|下|上|内|外|地|路|步)行走',1,'xing2'),
 ('(?:模特|金融|各个|制造|整个|旅游|服务|这个|所属)行业',-2,'hang2'),
 ('朝代',0,'chao2'),('重庆(?:市|寄|大学|人|站)',0,'chong2'),
 ('(?:去|来|的|不|正|在|先|已|要|法|会|能|再|做|好|行|作)处理',1,'chu3'),
 ('觉得(?:苦恼|自己|他|她|我|有|很|是|这|那)',0,'jue2'),
 ('(?:奥运会|大会|委员会)计划',-3,'hui4')]
rules=[(re.compile(w),j,p) for w,j,p in rules]
manifest=json.load(open('runs/E1/ids.json'))
for d in ['short','long']:
 (root/d).mkdir(exist_ok=True)
 for idx,k in enumerate(['test','dev','train']):
  name=d+'_'+k
  subset=set(manifest[2-idx]);stats=collections.Counter();part=collections.Counter()
  with gzip.open('../data/e01/'+d+'/'+k+'.jsonl.gz','rt') as f,gzip.open(D/(name+'.gz'),'rt') as g,gzip.open(root/d/(k+'.jsonl.gz'),'wt',compresslevel=1) as out,gzip.open(D/(name+'.audit.gz'),'wt',compresslevel=1) as audit:
   for line,other in zip(f,g,strict=True):
    r=json.loads(line);rid,q=json.loads(other);assert rid==r['id']
    s=r['text'];fix={}
    for pat,j,p in rules:
     for m in pat.finditer(s):fix[(m.start() if j>=0 else m.end())+j]=p
    mask=[];multi=[];status=[]
    for u,(i,orig,new) in enumerate(zip(r['char_index'],r['offline_phone'],q,strict=True)):
     x,y,z=orig;old=ii[x]+ff[y]+str(z)
     val=fix.get(i,old)
     ok=old==new or i in fix
     state='rule' if i in fix else ('agree' if ok else 'mask')
     if val!=old:
      v=ids(split(val)); assert min(v[:2])>=2 and v[2]>0
      r['offline_phone'][u]=v
     if old!=new or i in fix:
      print(json.dumps([rid,i,s[max(0,i-7):i+8],old,new,val,state],ensure_ascii=False),file=audit)
     mask.append(int(ok));multi.append(int(poly(s[i])));status.append(state[0])
     for count in ([stats,part] if d=='short' and rid in subset else [stats]):
      count['n']+=1;count[state]+=1;count['changed']+=int(val!=old);count['diff']+=int(old!=new);count['poly']+=multi[-1];count['poly_ok']+=multi[-1]*ok
    r.update(phone_mask=mask,poly=multi,source_code=''.join(status))
    print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=out)
  print(name,dict(stats),dict(part),flush=True)

