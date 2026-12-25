"""room 2, held pairs: does the being get better within one life, and does the perfect rememberer?  by eighths of 64 looks, then in a life twice as long"""
import sys; sys.path[:0]=['fast10','.']; sys.argv=['x','-']
import torch, anyroom as Y, infant2 as I
OP=1901858568; p=Y.J.load([f'out/snap/law4_2_{s}_u1200.pt' for s in (4283,4284,4285)]); R=I.WORLDS['2']
with torch.no_grad():
    for T in (64,128):
        c=torch.zeros(8,3,device=Y.DEV); a=torch.zeros(8,3,device=Y.DEV)
        class Q(R):
            def step(s,x): q=s.probe.clone(); al=s.alive.clone(); r=super().step(x); j=min(7,(s.t-1)*8//T); c[j]+=(r[2]&q&al).view(3,-1).sum(1); a[j]+=(q&al).view(3,-1).sum(1); return r
        I.WORLDS['now']=Q; Y.lives(p,[('now',1200)],OP,41,True,floors=(.2,),T=T); print(T,'looks | right among the living, by eighths:',' '.join('%.2f'%v for v in (c/a.clamp(min=1)).mean(1).tolist()),flush=True)
