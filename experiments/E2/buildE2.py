from pathlib import Path
D=Path('runs/E2')
s=Path('long20.py').read_text()
def cut(a,b):return s[s.index(a):s.index(b,s.index(a))]
f=(D/'netE2.py').read_text()+cut('def batch(ix)','def forward(').replace('a.device',"'cuda'")+"""
lam=0.;ck={'epoch':0}
"""+cut('L=np.diff(bounds)','    x,valid=batch(ix)')+cut('    steps=np.arange(L[ix]', '    # Unpack')+"""
    if v==0:h=lm.reference(tokens,mask)
    elif v==1:h=lm.trunk(tokens,mask,None)
    else:
        x,valid=batch(ix)
        slots=forward(x,valid)
"""+''.join('    '+line for line in cut('    # Unpack','    with torch.no_grad():').splitlines(True))+cut('    with torch.no_grad():\n        ref=',"out=Path('runs/long20')")+"""
out.mkdir(exist_ok=True)
"""+cut('step=0\ndef log','tr=random.Random')+"""
model.train();lm.lm.eval()
if not v:
    devn=score(dev)[0];testn=score(test)[0]
    log(validation=devn,test_nll=testn)
    sys.exit()
"""+cut('tr=random.Random','        if step%50==0')+cut('        opt.zero_grad','        if step==0:')+"""
        if step==0:
            missing=[k for k,p in model.named_parameters() if p.requires_grad and p.grad is None]
            assert not missing,missing
            if v>=2: assert m.char.weight.grad.norm()>0
            if v>=4: assert m.memory.scales[0].seeds.grad.norm()>0
            if v>=5: assert m.enc.tone.weight.grad.norm()>0
            if '--check' in sys.argv:print('PASS',v);sys.exit()
"""+cut('        nn.utils.clip_grad_norm_', '    if True:\n        snap=')+s[s.index('    if val<best:'):]
f=f.replace('probe()\nbest=',"if '--check' not in sys.argv:probe()\nbest=").replace(',boundary_gap=d-b','')
compile(f,'train','exec')
(D/'train.py').write_text(f)
(D/'watch.py').write_text(Path('sw20.py').read_text().replace('runs/long20','runs/E2').replace('Long512-','E2-RF8-').replace('swanlab.log(d,step=step)','swanlab.log(dict(d,update=step))').replace('epochs=2','epochs=0 if arm=="0" else 2'))

