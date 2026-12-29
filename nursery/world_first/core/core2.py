"""The same two lines, but the second one can no longer overshoot, whatever the number of cells:
   before:  W <- (I + eps (e I - y y')) W              bursts once eps |y|^2 > 2, that is with many cells
   now:     W <- (1 + eps e) (I + eps y y')^-1 W   =   (1+eps e) (W - eps y (y'W)/(1 + eps |y|^2))
The bracket shrinks the lively direction by 1/(1+eps|y|^2), always between 0 and 1: never past zero, never the other way round."""
import torch, math, sys, time
from core import Core,dev
class Safe(Core):
    def look(s,u=None,z=None,mask=None):
        r=lambda *n:torch.randn(*n,generator=s.g,device=s.W.device,dtype=s.W.dtype)
        p=torch.tanh(torch.einsum('bij,bj->bi',s.W,s.x if u is None else s.x+u)); y=p if z is None else torch.where(mask,z,p); y=y+s.spark*r(*y.shape)
        q=torch.einsum('bi,bij->bj',y,s.W); s.W=(1+s.eps*s.e)*(s.W-(s.eps/(1+s.eps*(y*y).sum(1)))[:,None,None]*y[:,:,None]*q[:,None,:])+s.spark*r(*s.W.shape); s.x=y; return p
if __name__=='__main__':
    for N,B in ((2,64),(8,64),(32,64),(128,16),(256,8),(512,4),(1024,2)):
        for eps in (.01,.1):
            t=[]
            for K in (Core,Safe):
                c=K(B,N,seed=1,eps=eps); top=0.; lv=[]
                for k in range(4000 if N<=256 else 1500):
                    c.look(); top=max(top,c.W.abs().max().item()) if k%20==0 else top
                    if k>=(3000 if N<=256 else 1000): lv.append((c.x**2).mean(1))
                l=torch.stack(lv).mean(0); ok=torch.isfinite(l)
                txt=f'level {l[ok].min():.3f}..{l[ok].max():.3f}, biggest wire ever {top:.2f}' if ok.all() else f'BURST in {(~ok).sum()} of {B}'
                if ok.all():                                    # shoves, only if it stands
                    s=[]
                    for f in (100.,.01): 
                        c.W=c.W*f; 
                        for k in range(3000 if N<=256 else 1500): c.look()
                        X=[]; 
                        for k in range(300): c.look(); X.append((c.x**2).mean(1))
                        v=torch.stack(X).mean(0); s.append(f'{v.min():.2f}..{v.max():.2f}' if torch.isfinite(v).all() else 'BURST')
                    txt+=f'; after wires x100 {s[0]}, then x1/100 {s[1]}'
                t.append(txt)
            print(f'N {N:4d} eps {eps:<4g} | before: {t[0]:95s} | now: {t[1]}',flush=True)
