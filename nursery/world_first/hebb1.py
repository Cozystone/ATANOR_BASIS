"""Links that strengthen by themselves with what moves together of late (Hebb), nothing learnt before, nothing told. One-hour lives. Joints one second ahead, told the movements to come: the rivals' own question."""
import numpy as np,torch,time,sys
torch.set_grad_enabled(False); torch.set_num_threads(14); H=8
Z=torch.from_numpy(np.load('out/d2hour.npy').copy()).float(); B=np.load('out/d2hour_which.npy').astype(int); L,T,_=Z.shape; sd=torch.from_numpy(np.load('out/d2short.npy',mmap_mode='r')[:60].reshape(-1,70).std(0)+1e-3).float()
ago,vis=np.zeros((L,T),int),np.ones((L,T),int)
for l in range(L):
    s=0; met={B[l,0]:1}
    for i in range(1,T):
        if B[l,i]!=B[l,i-1]: s=i; met[B[l,i]]=met.get(B[l,i],0)+1
        ago[l,i]=i-s; vis[l,i]=met[B[l,i]]
same=np.zeros((L,T),bool); same[:,:T-H]=B[:,:T-H]==B[:,H:]
def marks(P,nm,t0,lives=range(4,8),frm=9090):      # P [L,T-H,16] raw joints foreseen for t+H, answered at t
    lives=list(lives); y=Z[lives][:,H:,:16]; x=Z[lives][:,:-H,:16]; E=((P[lives]-y)/sd[:16])**2; Q=((y-x)/sd[:16])**2; a,v=ago[lives][:,:T-H],vis[lives][:,:T-H]; late=np.arange(T-H)[None]>=frm
    r=lambda m:float(np.mean([(1-E[k][torch.from_numpy(m[k])].sum()/Q[k][torch.from_numpy(m[k])].sum()).item() for k in range(len(lives)) if m[k].sum()>30]))
    print(f'{nm:40s} all %.3f | new, 5 s %.3f | back, 5 s %.3f | back, 5-20 s %.3f | after 20 s %.3f   %.0f s'%(r(late&(a>=0)),r((a<38)&(v==1)&(a+0>=0)&(np.arange(T-H)[None]>300)),r(late&(a<38)&(v>1)),r(late&(a>=38)&(a<152)&(v>1)),r(late&(a>=152)),time.time()-t0),flush=True)
def norm(slow=4500):      # each line fits itself slowly to its own mean and spread
    m=torch.zeros(L,70); v=torch.ones(L,70); O=torch.zeros_like(Z); M=torch.zeros(L,T,70); S=torch.zeros(L,T,70)
    for t in range(T):
        k=max(1/(t+1),1/slow); M[:,t]=m; S[:,t]=v.sqrt()+1e-3; m=m+(Z[:,t]-m)*k; v=v+((Z[:,t]-m)**2-v)*k
    return ((Z-M)/S).clamp(-4,4),M,S
if __name__=='__main__':
    X,M,S=norm(); q,u=X[...,:16],X[...,54:]
    def hebb(tau,phi,arm=None):
        t0=time.time(); C=torch.zeros(L,16,16); Cu=torch.ones(L,16); Cq=torch.ones(L,16); P=torch.zeros(L,T-H,16); a=1/tau
        for t in range(T-H):
            C+=(u[:,t,:,None]*q[:,t,None]-C)*a; Cu+=(u[:,t]**2-Cu)*a; Cq+=(q[:,t]**2-Cq)*a
            if t%2==0 or 1: r=C/(Cu[...,None]*Cq[:,None]).clamp(min=.02).sqrt(); P[:,t]=torch.einsum('lij,li->lj',phi(r),u[:,t+H])
        return P*S[:,:T-H,:16]+M[:,:T-H,:16],t0
    p3=lambda r:r**3
    def share_(p,k):      # links into one line share a bounded strength
        def f(r): x=r.abs()**p; return r*x/(x.sum(1,keepdim=True)+k)
        return f
    for tau in(60,150,340):
        for nm,phi in(('as it is',lambda r:r),('cubed',p3),('shared p2',share_(2,.1)),('shared p4',share_(4,.05)),('shared p8',share_(8,.01))):
            P,t0=hebb(tau,phi); marks(P,f'lingers {tau*.132:.0f} s, {nm}',t0)
