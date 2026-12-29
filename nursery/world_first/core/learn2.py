"""Hear rhythm A, then rhythm B (each through its own two channels, or both through the same two), then silence.  What is left of A and of B after an hour?
Measured fairly: the share of all its activity that lies within 3 % of the heard rhythm (a core that never heard it gives the floor)."""
import torch, math, sys
from core import dev,F,DT
mul=lambda u,v,A:u[:,:,None]*torch.einsum('bi,bij->bj',v,A)[:,None,:]
def squash(a,round_): 
    if not round_: return torch.tanh(a)
    n=(a**2).mean(1,keepdim=True).sqrt().clamp_min(1e-30); return a/n*torch.tanh(n)
def new(B,N,M,seed=0,w=.2,v=1.):
    g=torch.Generator(dev).manual_seed(seed); r=lambda *n:torch.randn(*n,generator=g,device=dev,dtype=F)
    return dict(x=.3*r(B,N),W=torch.eye(N,device=dev,dtype=F)+w*r(B,N,N),V=v*r(B,N,M),g=g)
def look(c,s,learn,keep,eta,rd,e=.25,eps=.01,spark=1e-6):
    x,W,V=c['x'],c['W'],c['V']; r=lambda *n:torch.randn(*n,generator=c['g'],device=dev,dtype=F)
    a=torch.einsum('bij,bj->bi',W,x); p=squash(a,rd); y=p if s is None else squash(a+torch.einsum('bij,bj->bi',V,s),rd); y=y+spark*r(*y.shape); D=0*W
    if s is not None and eta:
        if learn=='turn': D=eta*(mul(y,p,W)-mul(p,y,W))
        elif learn=='delta': D=eta*(y-p)[:,:,None]*x[:,None,:]
        elif learn=='hebb': D=eta*y[:,:,None]*x[:,None,:]
    if keep=='white': D=D+eps*(e*W-mul(y,y,W)); c['V']=V+eps*(e*V-mul(y,y,V))
    elif keep=='cell': q=eps*(e-y*y)[:,:,None]; D=D+q*W; c['V']=V+q*V
    elif keep=='one': q=eps*(e-(y*y).mean(1))[:,None,None]; D=D+q*W; c['V']=V+q*V
    c['W']=W+D+spark*r(*W.shape); c['x']=y; return c
def share(X,P):
    B,T,N=X.shape; w=torch.hann_window(T,device=dev,dtype=F)[None,:,None]; S=(torch.fft.rfft((X-X.mean(1,keepdim=True))*w,dim=1).abs()**2).sum(2); f=torch.arange(S.shape[1],device=dev,dtype=F)/T
    near=((f[None]*P[:,None]).clamp_min(1e-9).log().abs()<.03)|((f[None]-1/P[:,None]).abs()<1.5/T); return (S*near).sum(1)/S.sum(1).clamp_min(1e-300)
if __name__=='__main__':
    B=192; LISTEN=3000; g=torch.Generator(dev).manual_seed(9); draw=lambda:torch.exp(torch.empty(B,device=dev,dtype=F).uniform_(math.log(6),math.log(40),generator=g))
    A=draw(); C=draw(); bad=(A/C).log().abs()<.15; C=torch.where(bad,A*1.4,C)
    tone=lambda P,t:torch.stack([torch.cos(2*math.pi*t/P),torch.sin(2*math.pi*t/P)],1); O=torch.zeros(B,2,device=dev,dtype=F)
    for same in (0,1):
        print('A and B come through','the same two channels' if same else 'two channels each'); M=2 if same else 4
        for N in (4,8,16):
            for rd in (0,1):
                for learn,keep,eta in (('none','white',0),('turn','white',.03),('delta','white',.03),('delta','cell',.03),('delta','one',.03),('delta','none',.03)):
                    c=new(B,N,M); 
                    for t in range(-3000,0): c=look(c,None,learn,keep if keep!='none' else 'cell',0,rd)
                    lv=[]
                    def hear(P,k,c):
                        for t in range(LISTEN): s=tone(P,t); s=s if same else torch.cat([s,O] if k==0 else [O,s],1); c=look(c,s,learn,keep,eta,rd); lv.append((c['x']**2).mean(1))
                        return c
                    def after(c,skip):
                        for t in range(skip): c=look(c,None,learn,keep,eta,rd)
                        X=[]
                        for t in range(1500): c=look(c,None,learn,keep,eta,rd); X.append(c['x'])
                        X=torch.nan_to_num(torch.stack(X,1)); return c,share(X,A).mean().item(),share(X,C).mean().item(),(X**2).mean((1,2))
                    c=hear(A,0,c); d={k:(v.clone() if k!='g' else v) for k,v in c.items()}; _,a0,_,_=after(d,1500); c=hear(C,1,c); c,a1,b1,L=after(c,1500); c,a2,b2,L2=after(c,24000); lv=torch.stack(lv)
                    print(f'  N {N:2d} {"round " if rd else "cellwise"} {learn:5s}+{keep:5s}| A after hearing A {a0:.2f} | after B too: A {a1:.2f} B {b1:.2f} | an hour on: A {a2:.2f} B {b2:.2f} | level: hearing {lv.median():.2f} (up to {lv.max():.2f}), an hour on {L2.median():.3f} ({L2.min():.3f}..{L2.max():.3f})',flush=True)
