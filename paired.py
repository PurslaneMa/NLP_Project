from pathlib import Path
import numpy as np,json
root=Path('runs/history')
def load(m):return np.load(root/f'zh-{m}-42/test.npy')
real=load('real')
for mode in ['text','random','constant']:
    if not (root/f'zh-{mode}-42/test.npy').exists():continue
    alt=load(mode)
    assert np.array_equal(real[:,0],alt[:,0])
    n=real[:,0];d=real[:,1]-alt[:,1]
    rng=np.random.default_rng(42)
    vals=[]
    for _ in range(100):
        i=rng.integers(0,len(n),size=(50,len(n)))
        vals.extend(d[i].sum(1)/n[i].sum(1))
    print(json.dumps(dict(vs=mode,delta=d.sum()/n.sum(),ci95=np.quantile(vals,[.025,.975]).tolist(),sentences=len(n))))
