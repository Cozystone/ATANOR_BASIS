"""A: how fast could one find out anew? One who knows the kind of life (thing or place decides; the lamp turns it or not) but not the worths, and forgets everything when the thing it trusted disappoints: takes what is known good; otherwise what is not yet known to be bad or empty. An upper guide, not the infant's own situation (it must also find out the kind of life).
second line: the same, never minding the lamp and always going by the thing."""
import os; os.environ['CUDA_VISIBLE_DEVICES']='-1'
import torch, infant2 as I
torch.set_num_threads(5); K=I.K; n=3000; i=torch.arange(n)
for way in ('knows the kind of life','goes by the thing, no lamp'):
    g=torch.Generator().manual_seed(4); I.Base.floor=.2; W=I.WORLDS['A'](n,g,True); M=torch.full((n,2,K),9.); hit=tot=0; since=torch.zeros(n); B=[[0,0] for _ in range(5)]; prev=None; kinds={}
    for t in range(I.L):
        W.sense(); w=W.w; st=w.st.clone(); since=torch.where(st!=prev,torch.zeros(n),since+1) if prev is not None else since; prev=st; pl,la=w.b['place'],w.b['lamp']&w.lamp
        if way[0]=='g': pl,la=pl&False,la&False
        c=la.long(); slotted=torch.where(pl[:,None],torch.arange(K).expand(n,K),w.slot); known=M[i,c].gather(1,slotted); sc=torch.where(known>8,.5+torch.rand(n,K,generator=g)*.1,torch.where(known>0,2.,torch.where(known<0,-1.,0.))); a=sc.argmax(1); ok=a==W.best; pr=W.probe
        hit+=int((ok&pr).sum()); tot+=int(pr.sum())
        for q,(lo,hi) in enumerate(((0,0),(1,1),(2,2),(3,5),(6,99))): m=pr&(since>=lo)&(since<=hi); B[q][0]+=int((ok&m).sum()); B[q][1]+=int(m.sum())
        for nm,m in (('thing',~w.b['place']&~w.b['lamp']),('thing+lamp',~w.b['place']&w.b['lamp']),('place',w.b['place']&~w.b['lamp']),('place+lamp',w.b['place']&w.b['lamp'])): z=kinds.setdefault(nm,[0,0]); z[0]+=int((ok&pr&m).sum()); z[1]+=int((pr&m).sum())
        v=W.v[i,a].clone(); q=slotted[i,a]; bad=(known[i,a]<8)&(known[i,a].sign()!=v.sign()); M=torch.where(bad[:,None,None],torch.full_like(M,9.),M); M[i,c,q]=v; W.step(a)
    print(f'{way:28s} all {hit/tot:.2f} |',' '.join(f'{k} {x/y:.2f}' for k,(x,y) in kinds.items()),'| looks since the change 0,1,2,3-5,6+:',' '.join(f'{x/y:.2f}' for x,y in B),flush=True)
I.Base.floor=0.
