"""C: how well can it be done at all, and by which way of learning? Nobody starves. Learners see only looks and what touching brought."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
from torch.nn import functional as F
def run(kind,hid,n=4000,lr=.5):
    g=torch.Generator().manual_seed(3); w=I.WC(n,g,hid); I.Base.floor=.2; i=torch.arange(n); W=torch.zeros(n,8); post=torch.zeros(n,16); hit=tot=0; ax=torch.arange(16); last=None
    for t in range(I.L):
        w.sense(); X=w.look
        if t%4==0: tried=torch.zeros(n,3)
        if kind=='delta': q=(X*W[:,None]).sum(2)
        elif kind=='bayes': z=X[:,:,ax//2]*(1-2.*(ax%2)); q=(post.softmax(1)[:,None]*(z.argsort(1).argsort(1)==2)).sum(2)
        else: q=last if last is not None and t%4 else torch.rand(n,3)      # remembers only this set
        a=q.add(torch.rand(n,3)*1e-3).argmax(1); s0=w.store.clone(); p=w.probe.clone(); ok=a==w.best; hit+=int((ok&p).sum()); tot+=int(p.sum()); v=w.v[i,a]; w.step(a)
        if kind=='delta': x=X[i,a]; W+=lr*(v/I.GAIN-(W*x).sum(1))[:,None]*x/(x*x).sum(1,keepdim=True)
        elif kind=='bayes': post=post+torch.where((z.argsort(1).argsort(1)[i,a]==(v/I.GAIN).round().long()[:,None]+1),0.,-9.)
        else: last=torch.where(F.one_hot(a,3)>0,v[:,None],last if last is not None and t%4 else torch.zeros(n,3))
    I.Base.floor=0.; return round(hit/tot,3)
for hid in (False,True): print('hidden' if hid else 'met','bayes',run('bayes',hid),*(f'delta lr{l} {run("delta",hid,lr=l)}' for l in (.2,.5,1.)),'this set only',run('set',hid))
