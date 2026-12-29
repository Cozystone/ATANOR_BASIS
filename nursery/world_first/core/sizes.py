"""eps = .3/N : the same two lines at every size.  Since |y|^2 <= N always (tanh), one look can shrink the lively direction by at most 30 %, never past zero."""
import torch, sys, time
from core import Core,dev
for N,B,T in ((2,64,4000),(8,64,6000),(32,64,12000),(128,16,30000),(256,8,40000),(512,4,60000),(1024,2,60000),(2048,1,40000)):
    c=Core(B,N,seed=1,eps=.3/N,w=.2 if N<=32 else 1/N**.5); t0=time.time(); top=0.
    def run(T,read=1500):
        global top
        L=[]
        for k in range(T): 
            c.look(); 
            if k%50==0: top=max(top,c.W.abs().max().item())
            if k>=T-read: L.append((c.x**2).mean(1))
        v=torch.stack(L).mean(0); return f'{v.min():.3f}..{v.max():.3f}' if torch.isfinite(v).all() else 'BURST'
    a=run(T); t1=top; s=torch.linalg.svdvals(c.W); b=(s.max()/s.min()).item(); c.W=c.W*100; h=run(T//2); c.W=c.W*.01; l=run(int(T*1.5)); m=N//2; c.W[:,:m]=0; c.W[:,:,:m]=0; c.x[:,:m]=0; d=run(T*2 if N<=256 else T)
    print(f'N {N:4d} eps {.3/N:.5f} | level {a}, biggest wire on its way {t1:.2f}, strongest/weakest direction {b:.2f} | x100: {h} | x1/100: {l} | half the cells cut: {d} | {time.time()-t0:.0f} s',flush=True)
