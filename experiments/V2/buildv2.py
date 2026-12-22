from pathlib import Path
R=Path('runs/V2')
s=Path('runs/E6/train.py').read_text()
s=s.replace('v=5;','v="ABCDE".index(variant[0])+2;rf=int(variant[1:]);')
s=s.replace('for conv in m.memory.cnn.filters:conv.dilation=(1,)',"""for i,conv in enumerate(m.memory.cnn.filters):conv.dilation=({8:[1]*7,32:[1,1,1,4,4,8,12],64:[1,1,1,4,8,16,32],128:[1,2,4,8,16,32,64]}[rf][i],)""")
s=s.replace('lm.readers=nn.ModuleDict({k:Direct() for k in lm.readers}).cuda()','lm.readers=nn.ModuleDict()')
s=s[:s.index("R=Path('runs/E6')")]+"""R=Path('runs/V2')
out=R/f'{arm}-{seed}'
"""+s[s.index('lm.use_checkpoint=False'):]
s=s.replace('def decode(','''for module in [bridge.head,bridge.bag,bridge.bnd]:module.requires_grad_(False)
if v<4:
 for module in [bridge.semantic,bridge.cross,bridge.norm,bridge.globalread,bridge.proj[1]]:module.requires_grad_(False)
def decode(''')
s=s.replace('if v==2:return [h.unsqueeze(2)]','if v==2:return h,[]').replace('if v==3:return [levels[-1].unsqueeze(2)]','if v==3:return levels[-1],[]')
s=s.replace('bank=torch.cat(slots,2)','bank=torch.cat(slots,2) if slots else None')
s=s.replace('hook=lm.lm.model.layers[6].register_forward_hook(inject)','hook=lm.lm.model.layers[6].register_forward_hook(inject) if slots else None').replace('finally:hook.remove()','finally:\n  if hook:hook.remove()').replace('z=state[0]','z=state[0] if slots else None')
s=s.replace(' kv=z.flatten(0,1)',' if not slots:\n  delta=bridge.proj[0](L.reshape(b,t,d))*bridge.gate(ht).sigmoid()[...,:1]\n  return h+expand(delta).to(h.dtype),local,None\n kv=z.flatten(0,1)')
s=s[:s.index('def auxiliary')]+s[s.index('params=[p for p'):]
s=s.replace('indices.clip(max=len(pos)-1)','indices.clip(max=len(pos)-1)')
s=s[:s.index('    extra=auxiliary')]+ '    extra=0\n'+s[s.index('    with torch.no_grad():\n        ref='):]
s=s.replace('for u in [bridge.cross,bridge.local,bridge.globalread]','for u in ([bridge.cross,bridge.local,bridge.globalread] if v>=4 else [bridge.local])')
s=s.replace('if v>=5: assert m.enc.tone','if v>=3: assert all(c.weight.grad.norm()>0 for c in m.memory.cnn.filters)\n            if v>=5: assert m.enc.tone')
compile(s,'train','exec')
(R/'train.py').write_text(s)
w=Path('runs/E6/watch.py').read_text().replace('runs/E6','runs/V2').replace('E6-final','V2-abl').replace('boundary=.05,bag=.05','boundary=0,bag=0')
(R/'watch.py').write_text(w)

