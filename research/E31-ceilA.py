"""A: what simple ways of living score, nobody starving: win-stay (one beat of memory) against remembering this life's outcomes."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
for hid in (False,True):
    for way in ('win-stay','delta .5','delta 1'):
        torch.manual_seed(0); g=torch.Generator().manual_seed(3); n=3000; I.Base.floor=.2; w=I.WA(n,g,hid); i=torch.arange(n); W=torch.zeros(n,8); hit=tot=0; last=None
        for t in range(I.L):
            w.sense(); X=w.look; q=(X*W[:,None]).sum(2)
            if way=='win-stay': q=torch.zeros(n,3) if last is None else (X*last[0][:,None]).sum(2)*last[1][:,None]
            a=(q+torch.rand(n,3)*1e-3).argmax(1); v=w.v[i,a]; x=X[i,a]; _,_,ok,p,_=w.step(a); hit+=int((ok&p).sum()); tot+=int(p.sum()); last=(x,v.sign()); lr=float(way.split()[-1]) if 'delta' in way else 0; W=W+lr*(v/I.GAIN-(W*x).sum(1))[:,None]*x/(x*x).sum(1,keepdim=True)
        print('A','hidden' if hid else 'met',way,round(hit/tot,3))
