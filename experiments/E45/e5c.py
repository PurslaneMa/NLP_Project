from pathlib import Path
R=Path('runs/E45')
source45=(R/'attention45.py').read_text()
exec(source45[:source45.index('assert kind')])
assert stage in ('att50','jointC','postC')
torch.manual_seed(seed+100*(stage=='postC'))
if stage=='postC':
 W.data.normal_(0,.01)
exec(source45[source45.index('Q=nn.Parameter'):source45.index('joint=False')])
semantic=kind in ('sem','fusion')
if semantic:
 sem=np.load(R/'semantic.npy',mmap_mode='r')
 offsets={i:j for j,i in enumerate(sum(sets,[]))}
if kind=='fusion':
 m.cross=nn.MultiheadAttention(128,4,batch_first=True,device='cuda')
 m.norm=nn.LayerNorm(128,device='cuda')
joint=stage=='jointC'
if joint or stage=='postC':
 ck=torch.load(file('att50' if joint else 'jointC'),weights_only=True)
 m.load_state_dict(ck['m'])
 if joint:
  for p,key in zip((Q,W,B),('Q','W','B')):p.data.copy_(ck[key])
  print('warm start',ck['epoch'],flush=True)
elif kind=='fusion':
 m.load_state_dict(torch.load(file('jointC','pure'),weights_only=True)['m'],strict=False)
if not joint:m.requires_grad_(False).eval()
opt=torch.optim.AdamW([{'params':[Q,W,B],'lr':.0003 if joint else .001},{'params':[p for p in m.parameters() if p.requires_grad],'lr':.0001}])
t=(R/'train45.py').read_text()
s=t[t.index('cache={}'):].replace('range(1,11)','range(1,11 if joint else 51)').replace('if ep-be>=2:break','if joint and ep-be>=2:break')
s=s.replace('assert W.grad.norm()>0','assert W.grad.norm()>0 and (kind=="sem" or Q.grad.norm()>0)').replace('[W,B,*m.parameters()]','[Q,W,B,*m.parameters()]')
s=s.replace('dict(W=W.detach()', 'dict(Q=Q.detach(),W=W.detach()').replace("m.load_state_dict(ck['m']);","Q.data.copy_(ck['Q']);m.load_state_dict(ck['m']);")
s=s.replace('expand(-1,-1,8,-1)','expand(-1,-1,38,-1)')
s=s.replace('mask=torch.ones(t,t,dtype=torch.bool,device=\'cuda\').triu(1).repeat_interleave(k,0)','mask=torch.ones(t,t,dtype=torch.bool,device="cuda").triu(1).repeat_interleave(k,0)')
s=s.replace('return base if kind==\'pure\' else base+.5*x[:,:,3].mean()', 'return base if kind=="pure" and joint else base+.5*x[:,:,3].mean()')
exec(s)

