import sys,time,numpy as np,torch
from tissue import *
torch.set_grad_enabled(False); torch.set_num_threads(14); dev=sys.argv[1]; T=int(sys.argv[2])
Z=torch.from_numpy(np.load('out/d2hour.npy')[:4,:T].copy()).float(); W=np.load('out/d2hour_which.npy')[:4,:T].astype(int); sd=np.load('out/d2short.npy',mmap_mode='r')[:60].reshape(-1,70).std(0)+1e-3
def marks(P,when,nm,t0):
    E,Q=score(P,when,Z,sd); L=len(E); late=np.broadcast_to(when[None]>=T//3,E.shape[:2]); ago=np.zeros((L,len(when)),int); vis=ago.copy()
    for l in range(L):
        s=0; met={W[l,0]:1}; a=np.zeros(T,int); v=np.ones(T,int)
        for i in range(1,T):
            if W[l,i]!=W[l,i-1]: s=i; met[W[l,i]]=met.get(W[l,i],0)+1
            a[i]=i-s; v[i]=met[W[l,i]]
        ago[l],vis[l]=a[when],v[when]
    r=lambda m:share(E,Q,m)[:,0].mean()
    print(f'{nm:34s} joints all %.3f | first 5 s %.3f | 5-20 s %.3f | after 20 s %.3f || speeds %.3f skin %.3f  %.0f s'%(r(late),r(late&(ago<38)),r(late&(ago>=38)&(ago<152)),r(late&(ago>=152)),share(E,Q,late)[:,1].mean(),share(E,Q,late)[:,2].mean(),time.time()-t0),flush=True)
def ideal(L,taus,rest=0,seed=0):      # a ruler, not a brain: only the overlaps the sheet says are wanted, wired by hand
    A=ARM; p=[(i,j) for i in range(16) for j in range(16) if A[i]==A[j]]; f=[]; tau=[]; g=np.random.default_rng(seed)
    for t in taus:
        for i,j in p:
            for a in(0,1):
                for b in(0,1): f.append((54+i+70*a,j+70*b)); tau.append(t)
    n=len(f); sec=[(140+k,54+i+70*a) for k,(i,j) in enumerate([(i,j) for t in taus for i,j in p for a in(0,1) for b in(0,1)]) for a in(0,1)]; tau+= [3.]*len(sec); f=np.array(f+sec); print('ideal cells',len(f),'of them first',n); return np.repeat(f[None,:,0],L,0),np.repeat(f[None,:,1],L,0),np.repeat(np.array(tau)[None],L,0)
import tissue as TT
def run_ideal(Z,c,taus):
    s1,s2,tau=ideal(len(Z),taus); old=TT.wire; TT.wire=lambda g,N,c,L:(s1,s2); c=Cfg(c,N=s1.shape[1]); init=Tissue.__init__
    def ini(s,*a,**k): init(s,*a,**k); s.tau=torch.as_tensor(tau).float().to(s.dev)
    Tissue.__init__=ini
    try: return run(Z,c,1,dev,every=8,start=T//3)
    finally: TT.wire=old; Tissue.__init__=init
# the answer that knows nothing of the body: everything goes back to its own mean
when=np.arange(T//3,T-9,8); m=Z[:,:T//3,:54].mean(1); marks(m[:,None].expand(-1,len(when),-1).float(),when,'goes back to its mean',time.time())
for nm,c in eval(sys.argv[3]).items():
    t0=time.time(); taus=c.pop('ideal',None); P,when,t=run_ideal(Z,Cfg(BASE,**c),taus) if taus else run(Z,Cfg(BASE,**c),1,dev,every=8,start=T//3); marks(P,when,nm,t0)
