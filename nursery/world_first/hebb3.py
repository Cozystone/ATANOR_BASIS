"""hebb2 with every strength bounded by one: a link can be called up, never above its full strength."""
import sys; from hebb1 import *
torch.set_num_threads(16)
def share_b(x,p,k): a=x.abs()**p; return x.clamp(-1,1)*a/(a.sum(-2,keepdim=True)+k)
def live(X,M0,S0,tau=60,p=6,k=.03,kap=0.,eta=1/500.,tnow=8,lives=range(8),gate=0.,reach=0):
    lives=list(lives); q,u=X[lives][...,:16],X[lives][...,54:]; n=len(lives); z=lambda *a:torch.zeros(n,*a); C,Cu,Cq=z(16,16),z(16)+1,z(16)+1; A,Au,Aq=z(16,16),z(16)+1,z(16)+1; M=z(256,256); P=z(T-H,16); a=1/tau; b=1/tnow; t0=time.time(); st=[]
    for t in range(T-H):
        x=u[:,t,:,None]*q[:,t,None]; C+=(x-C)*a; Cu+=(u[:,t]**2-Cu)*a; Cq+=(q[:,t]**2-Cq)*a; r=C/(Cu[...,None]*Cq[:,None]).clamp(min=.02).sqrt()
        if kap:
            A+=(x-A)*b; Au+=(u[:,t]**2-Au)*b; Aq+=(q[:,t]**2-Aq)*b; now=(A/(Au[...,None]*Aq[:,None]).clamp(min=.02).sqrt()).reshape(n,-1)
            call=torch.einsum('lab,lb->la',M,now).reshape(n,16,16); w=share_b(r+kap*call,p,k); s=share_b(r,p,k).reshape(n,-1); e=s-torch.einsum('lab,lb->la',M,s); M+=eta*e[...,None]*(s/(s.pow(2).sum(1,keepdim=True)+1.))[:,None]
            if t%500==0: st.append(call.abs().amax((1,2)).mean().item())
        else: w=share_b(r,p,k)
        P[:,t]=torch.einsum('lij,li->lj',w,u[:,t+H])
    out=torch.zeros(L,T-H,16); out[lives]=P*S0[lives][:,:T-H,:16]+M0[lives][:,:T-H,:16]; live.st=st; return out,t0
if __name__=='__main__':
    X,M,S=norm()
    for nm,kw in eval(sys.argv[1]) if len(sys.argv)>1 else (('no calling',dict()),('calling, k 1',dict(kap=1.)),('calling, k 2',dict(kap=2.)),('calling, k 4',dict(kap=4.)),('calling, k 2, slower sheet',dict(kap=2.,eta=1/2000.)),('calling, k 2, quicker sheet',dict(kap=2.,eta=1/120.)),('calling, k 2, now = 2 s',dict(kap=2.,tnow=15)),('calling, k 2, now = .5 s',dict(kap=2.,tnow=4))):
        P,t0=live(X,M,S,**kw); marks(P,nm,t0); print('      strongest call, by time',np.round(live.st[::9],2)) if live.st else None
