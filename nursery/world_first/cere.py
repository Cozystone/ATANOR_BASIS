"""A little brain behind the big one (12-28 KST).  For each of its movements the child keeps one page: by how much, on average, what came differed from what it had expected.  About to move, it corrects its expectation by that page.  So the cerebellum is thought to work: a copy of the command goes in, the error comes back, the expectation is mended within the life, without touching the weights.  Nineteen pages in a quick and a slow hand, no more however long it lives.
Given by the designer: that there is such an organ, its two paces (a tenth and three hundredths a look), that it feeds what the child foresees will change.  Learnt: the expectation it corrects, the code it is written in, how much to trust each pace.  Found out in each stay: what every movement does."""
import torch, torch.nn as nn, torch.nn.functional as F; from change import ChRecalling; from brain import Z
PACE=(.03,.1)
class Cere(ChRecalling):
    def __init__(s): super().__init__(); s.trust=nn.Parameter(torch.tensor([1.5,.5]))
    def start(s,n,dev): return dict(super().start(n,dev),p=torch.zeros(1,n,19,2,Z,device=dev))
    def own(s,z): return F.normalize(s.alter(z[...,:s.H]).float(),dim=-1)
    def lay(s,mem,y,v,did):
        r=super().lay(mem,y,v,did); T,B=y.shape[:2]
        with torch.no_grad():
            before={k:x[:-1] for k,x in r.items() if k in ('k','v','on')}; q=s.own(ChRecalling.about(s,torch.cat([mem['y'],y[:-1]]),did,before)); dv=(v-torch.cat([mem['x'],v[:-1]])).float(); er=s.came(dv)-q; go=(dv.norm(dim=2)>.5)&torch.cat([mem['on'][-1:],r['on'][-T:-1]]); i=torch.arange(B,device=y.device); p=mem['p'][-1].float().clone(); pace=torch.tensor(PACE,device=y.device)[None,:,None]; P=[]
            for t in range(T): o=p[i,did[t]]; p=p.clone(); p[i,did[t]]=o+pace*(er[t][:,None]-o)*go[t][:,None,None]; P.append(p)
        r['p']=torch.stack(P); return r
    def keep(s,m): return dict(super().keep(m),p=m['p'][-1:].float())
    def about(s,y,w,m=None):
        z=super().about(y,w,m); 
        if m is None: return torch.cat([z.float(),z.new_zeros(*z.shape[:-1],Z).float()],-1)
        i=torch.arange(w.shape[-1],device=w.device); g=m['p'][-1][i,w] if y.ndim==2 else m['p'][-len(y):][torch.arange(len(y),device=w.device)[:,None],i[None],w]; return torch.cat([z.float(),(g*s.trust[:,None]).sum(-2).float()],-1)
    def ahead(s,z,j): return super().ahead(z[...,:s.H],j)
    def coming(s,z): return F.normalize(s.own(z)+z[...,s.H:],dim=-1)
