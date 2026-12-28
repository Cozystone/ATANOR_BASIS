"""The same links, and one thing more: links that were strong together call one another. No places, no copies, no notice that the body changed: one overlaid sheet of links among links, mended a little at every look.
s  the strengths as the last seconds alone would have them (bounded, shared)
M  links among links, starts at nought: M += eta (s - M s) s' / s's
now  what moved together in the last second or so; M now = the strengths it calls up
used strengths = shared( r + kappa M now )"""
import sys; from hebb1 import *
torch.set_num_threads(16)
def share_p(x,p,k): a=x.abs()**p; return a*x.sign()*0+a*x/(a.sum(-2,keepdim=True)*1.+k) if 0 else a*x/(a.sum(-2,keepdim=True)+k)
def live(X,M0,S0,tau=60,p=6,k=.03,kap=0.,eta=1/500.,tnow=8,lives=range(8),clean=1,every=1):
    lives=list(lives); q,u=X[lives][...,:16],X[lives][...,54:]; n=len(lives); C=torch.zeros(n,16,16); Cu=torch.ones(n,16); Cq=torch.ones(n,16); A=torch.zeros(n,16,16); M=torch.zeros(n,256,256); P=torch.zeros(n,T-H,16); a=1/tau; b=1/tnow; t0=time.time()
    for t in range(T-H):
        x=u[:,t,:,None]*q[:,t,None]; C+=(x-C)*a; Cu+=(u[:,t]**2-Cu)*a; Cq+=(q[:,t]**2-Cq)*a; A+=(x-A)*b; r=C/(Cu[...,None]*Cq[:,None]).clamp(min=.02).sqrt()
        if kap:
            call=torch.einsum('lab,lb->la',M,A.reshape(n,-1)).reshape(n,16,16); w=share_p(r+kap*call,p,k); s=share_p(r,p,k).reshape(n,-1); e=s-torch.einsum('lab,lb->la',M,s); M+=eta*e[...,None]*(s/(s.pow(2).sum(1,keepdim=True)+1.))[:,None]
        else: w=share_p(r,p,k)
        P[:,t]=torch.einsum('lij,li->lj',w,u[:,t+H])
    out=torch.zeros(L,T-H,16); out[lives]=P*S0[lives][:,:T-H,:16]+M0[lives][:,:T-H,:16]; return out,t0
if __name__=='__main__':
    X,M,S=norm()
    for nm,kw in(('no calling',dict()),('calling, k 1',dict(kap=1.)),('calling, k 2',dict(kap=2.)),('calling, k 4',dict(kap=4.)),('calling, k 2, slower sheet',dict(kap=2.,eta=1/2000.)),('calling, k 2, quicker sheet',dict(kap=2.,eta=1/120.)),('calling, k 2, now = 2 s',dict(kap=2.,tnow=15)),('calling, k 2, now = .5 s',dict(kap=2.,tnow=4))):
        P,t0=live(X,M,S,**kw); marks(P,nm,t0)
