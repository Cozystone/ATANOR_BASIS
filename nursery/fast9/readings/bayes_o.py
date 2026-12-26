"""What the best LEARNER can get in room o, not one who knows: it knows the nine clues exist, not which count.  Exact belief over 9 single clues and the pairs; each cell of a table is one of 3 kinds or none.
greedy: takes the most likely good kind.  python tmp/bayes_o.py"""
import sys; sys.path[:0]=['.','fast9']
import torch, infant2 as I, roomO as O
from infant2 import DEV,K
n=1500;T=256
def run(hid,how,seed=5):
    w=O.Wo(n,torch.Generator(device=DEV).manual_seed(seed),hid);i=w.i
    P=torch.tensor(O.ALL,device=DEV) if how!='singles' else None
    H=[(a,b) for a,b in O.ALL]+[(a,a) for a in range(9)] if how=='all' else [(a,a) for a in range(9)]
    A=torch.tensor(H,device=DEV);h=len(H);solo=A[:,0]==A[:,1]
    lw=torch.zeros(n,h,device=DEV); pr=torch.tensor([.88/3]*3+[.12],device=DEV); post=pr.log().expand(n,h,9,4).clone(); ii=i[:,None].expand(n,h); hh=torch.arange(h,device=DEV).expand(n,h)
    ok=torch.zeros(4,device=DEV)
    for t in range(T):
        w.sense();c=w.clue; cell=c[:,A[:,0]]*3+torch.where(solo,0,c[:,A[:,1]]); q=post[ii,hh,cell]; p=(q-q.logsumexp(2,True)).exp()   # n h 4
        W=lw.softmax(1); m=(W[:,:,None]*p).sum(1)     # n 4
        ps=m[:,:3].gather(1,w.o); a=ps.argmax(1); k=w.o[i,a]; hit=w.ok_[i,a]
        rest=(ps.max(1).values<.25); a=torch.where(rest,torch.full_like(a,K),a)
        r=w.step(a); w.store=w.store.clamp(min=.2); w.alive[:]=True; ok[t*4//T]+=r[2].float().mean()/(T/4)
        t1=~rest; kk=k[:,None].expand(n,h); like=torch.where(hit[:,None],p.gather(2,kk[...,None])[...,0],1-p.gather(2,kk[...,None])[...,0]).clamp(min=1e-3); lw=lw+torch.where(t1[:,None],like.log(),0.)
        e=torch.full((n,h,4),0.,device=DEV); hitm=hit[:,None,None]; eq=torch.nn.functional.one_hot(kk,4).bool(); e=torch.where(hitm,torch.where(eq,0.,-7.),torch.where(eq,-7.,0.)); post[ii,hh,cell]=q+torch.where(t1[:,None,None],e,0.)
    return ok
with torch.no_grad():
    for hid in (False,True):
        for how in ('all','singles'): print('HELD ' if hid else 'lived',how,' '.join('%.2f'%v for v in run(hid,how).tolist()),flush=True)
