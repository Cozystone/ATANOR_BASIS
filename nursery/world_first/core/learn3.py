"""Between freedom (every direction kept alive) and habit (one shared level): is there a place where what was heard stays AND the core does not sink into one tune?
   W <- W + eps (e - |x|^2/N) W  +  free (e I - x x') W  +  eta (y - p) x'
Hears A, B, C (three rhythms, two channels each), then silence for ten hours.  Kept: is each tune still in it?  Asked by a short cue of 26 s through that tune's
channels at another speed-free moment: only a tap (the first half turn), then its own doing is listened to for 26 s.  Floor: a core that never heard them."""
import torch, math, sys
from learn2 import *
def look3(c,s,eta,rd,free,e=.25,eps=.01,spark=1e-6):
    x,W,V=c['x'],c['W'],c['V']; r=lambda *n:torch.randn(*n,generator=c['g'],device=dev,dtype=F)
    a=torch.einsum('bij,bj->bi',W,x); p=squash(a,rd); y=p if s is None else squash(a+torch.einsum('bij,bj->bi',V,s),rd); y=y+spark*r(*y.shape)
    q=eps*(e-(y*y).mean(1))[:,None,None]; D=q*W; c['V']=V+q*V
    if free: D=D+free*(e*W-mul(y,y,W))
    if s is not None and eta: D=D+eta*(y-p)[:,:,None]*x[:,None,:]
    c['W']=W+D+spark*r(*W.shape); c['x']=y; return c
if __name__=='__main__':
    B=128; g=torch.Generator(dev).manual_seed(9); base=torch.exp(torch.empty(B,device=dev,dtype=F).uniform_(math.log(6),math.log(14),generator=g)); K=3
    P=[base*(1.45**k) for k in range(K)]; order=[torch.rand(B,generator=g,device=dev,dtype=F)>.5 for _ in range(2)]
    P[0],P[1]=torch.where(order[0],P[1],P[0]),torch.where(order[0],P[0],P[1]); P[1],P[2]=torch.where(order[1],P[2],P[1]),torch.where(order[1],P[1],P[2])
    def tone(k,t,ph=0.): s=torch.zeros(B,2*K,device=dev,dtype=F); s[:,2*k]=torch.cos(2*math.pi*t/P[k]+ph); s[:,2*k+1]=torch.sin(2*math.pi*t/P[k]+ph); return s
    N=int(sys.argv[1]); LISTEN=int(sys.argv[2]); v=float(sys.argv[3])
    for rd in (0,1):
        for free in (0.,3e-5,1e-4,3e-4,1e-3,3e-3):
            for eta in (.03,0.):
                if eta==0. and free not in (0.,3e-4): continue
                c=new(B,N,2*K,v=v)
                for t in range(-3000,0): c=look3(c,None,0,rd,free)
                hot=[]
                for k in range(K):
                    for t in range(LISTEN): c=look3(c,tone(k,t),eta,rd,free); hot.append((c['x']**2).mean(1).max())
                txt=[]
                for hrs,skip in (('at once',500),('1 h',27000),('10 h',245000 if '--long' in sys.argv else 0)):
                    if not skip: continue
                    X=[]
                    for t in range(skip): 
                        c=look3(c,None,eta,rd,free)
                        if t%25<1 and t>skip-20000: pass
                        if t>=skip-1500: X.append(c['x'])
                    X=torch.stack(X[-1500:] if len(X)>=1500 else X,1); sh=[share(X,p).mean().item() for p in P]; C=torch.linalg.eigvalsh((X.transpose(1,2)@X).cpu()); lv=((C.sum(1)**2)/(C**2).sum(1)).mean().item(); L=(X**2).mean((1,2))
                    rec=[]
                    for k in range(K):
                        d={i:(z.clone() if i!='g' else z) for i,z in c.items()}
                        for t in range(12): d=look3(d,3*tone(k,t),0,rd,free)
                        Y=[]
                        for t in range(200): d=look3(d,None,0,rd,free); Y.append(d['x'])
                        rec.append(share(torch.stack(Y,1),P[k]).mean().item())
                    txt.append(f'{hrs}: hums A {sh[0]:.2f} B {sh[1]:.2f} C {sh[2]:.2f}, live {lv:.1f}, level {L.median():.3f}; tapped: A {rec[0]:.2f} B {rec[1]:.2f} C {rec[2]:.2f}')
                print(f'N {N} {"round" if rd else "cells"} free {free:<6g} eta {eta:<4g}| '+' | '.join(txt),flush=True)
