"""Is the shaking (1/2 sum F * move^2) what is lost in the old rooms?  All copies of s2 (7) and s3 (c) at the end of their lives.  CPU only."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, re
Z=torch.load('signal_map2.pt',map_location='cpu'); S=Z['S']; F=Z['F'].double(); mo=S['old']['m'].double()
sh=torch.load('shapes.pt'); names=[n[0] for n in sh['names']]; part=sh['part']
import sys; sys.argv=['x','-']
base=None
def base_():
    import torch as t; q=t.load('WORK/nursery/out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt',map_location='cpu',weights_only=False); return q
q=base_(); print(type(q), list(q.keys())[:6] if isinstance(q,dict) else '')
sd=q if isinstance(q,dict) and all(hasattr(v,'shape') for v in q.values()) else next(v for v in q.values() if isinstance(v,dict))
th0=torch.zeros(len(F)); miss=[]
for (k,a,b,s) in sh['names']:
    if k in sd: th0[a:b]=sd[k].flatten().float()
    else: miss.append(k)
print('missing',miss)
for n in ('s2','s3'):
    t=torch.load(n+'_th.pt',map_location='cpu'); last=[l for l in open(n+'.txt',encoding='utf-8') if 'old mean' in l][-1]; loss=torch.tensor([float(x) for x in last.split('old mean')[1].split('|')[0].split()]); new=torch.tensor([float(x) for x in last.split('|')[-1].split()[1:]])
    D=(t-th0).double(); sh2=.5*(F*D*D).sum(1); fo=(mo*D).sum(1); print(n,'loss ',' '.join('%6.3f'%x for x in loss)); print(n,'shake',' '.join('%6.3f'%x for x in sh2)); print(n,'first',' '.join('%6.3f'%x for x in fo)); print(n,'len  ',' '.join('%6.3f'%x for x in D.norm(dim=1)));print(n,'new  ',' '.join('%6.2f'%x for x in new))
    c=torch.corrcoef(torch.stack([loss.double(),-sh2]))[0,1]; r=lambda x:x.argsort().argsort().double(); print('   alike',float(c),'in order',float(torch.corrcoef(torch.stack([r(loss),r(-sh2)]))[0,1]))
