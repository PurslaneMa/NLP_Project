from pathlib import Path
R=Path('runs/E6')
s=Path('runs/E2/train.py').read_text().replace('v=int(variant)','v=5').replace('params=[p for p', (R/'branch.py').read_text()+'\nparams=[p for p').replace('return [bank(z,valid)','return h,[bank(z,valid)')
s=s[:s.index('    if v==0:h=lm.reference')]+"""
    x,valid=batch(ix)
    indices=seq[np.array(ix),None]+np.arange(x.size(1))[None,:]
    indices=torch.as_tensor(indices.clip(max=len(pos)-1),device='cuda')
    positions=pos_gpu[indices].masked_fill(~valid,0)
    h,local,z=decode(tokens,mask,x,valid,positions)
    if '--check' in sys.argv:
        with torch.no_grad():
            tok=tokens.clone();tok[:,256:]=0
            x2=x.clone();x2[positions>=256]=0
            alt=decode(tok,mask,x2,valid,positions)[0]
            torch.testing.assert_close(h[:,:256],alt[:,:256],rtol=.001,atol=.001)
            print('causal pass')
    extra=auxiliary(local,z,labels[indices].masked_fill(~valid[...,None],-1)) if model.training else 0
"""+s[s.index('    with torch.no_grad():\n        ref='):]
s=s.replace('def loss(ix):',"pos_gpu=torch.tensor(pos,device='cuda',dtype=torch.long)\ndef loss(ix):").replace('extra=0;sums=', 'sums=').replace('ce+lam*extra','ce+extra').replace("if '--check' in sys.argv:print('PASS',v);sys.exit()", """assert all(u.in_proj_weight.grad.norm()>0 for u in [bridge.cross,bridge.local,bridge.globalread])
            assert (bridge.head.weight.grad is not None)==(arm in ('B','D'))
            if '--check' in sys.argv:print('PASS',arm,float(total.detach()));sys.exit()""").replace('lam=0.;','lam=.1 if arm in ("B","D") else 0.;')
s=s.replace("if '--check' not in sys.argv:probe()", "if '--check' not in sys.argv:probe()")
s=s.replace('if step%500==0:probe()', 'if step%1000==0:probe()')
compile(s,'train','exec')
(R/'train.py').write_text(s)
w=Path('runs/E2/watch.py').read_text().replace('runs/E2','runs/E6').replace('E2-RF8-','E6-final-').replace('aux_weight=0. if arm in "DEFGHRS" else 0,w_multiscale=0.,w_pronunciation=0.',"boundary=.05,bag=.05,local_weight=.1 if arm in ('B','D') else 0.")
(R/'watch.py').write_text(w)

