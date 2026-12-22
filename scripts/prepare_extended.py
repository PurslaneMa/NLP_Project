from pathlib import Path
import re,random
def norm(s):return ''.join(c for c in s if c.isalnum())
seen={norm(s) for s in Path('../pilot500.txt').read_text().splitlines()}
def clean(lines):
    for s in lines:
        s=s.strip()
        key=norm(s)
        if key in seen or not 8<=len(s)<=65 or len(re.findall('[一-鿿]',s))<6 or '<|' in s:continue
        seen.add(key)
        yield s
ud=list(clean(s[9:] for s in Path("file5").read_text().splitlines() if s.startswith('# text = ')))
random.Random(2026).shuffle(ud)
Path('udnew.txt').write_text('\n'.join(ud)+'\n')
rows=Path("prosody.txt").read_text().splitlines()
blocks=[rows[i:i+100] for i in range(0,len(rows),100)]
random.Random(2026).shuffle(blocks)
large=list(clean(re.sub(r'#[1-4]','',s) for block in blocks for s in block))[:20000]
Path('zh20k.txt').write_text('\n'.join(large)+'\n')
print(len(ud),len(large))
