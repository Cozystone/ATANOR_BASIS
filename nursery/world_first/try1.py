import sys,time,numpy as np,torch
from tissue import *
torch.set_grad_enabled(False); torch.set_num_threads(12); dev=sys.argv[1]; T=int(sys.argv[2]); N=int(sys.argv[3])
Z=torch.from_numpy(np.load('out/d2hour.npy')[:4,:T].copy()).float(); W=np.load('out/d2hour_which.npy')[:4,:T]; Zs=np.load('out/d2short.npy',mmap_mode='r')[:60]; sd=Zs.reshape(-1,70).std(0)+1e-3
for nm,c in(('lines only',Cfg(BASE,N=0)),('tissue',Cfg(BASE,N=N))):
    t0=time.time(); P,when,t=run(Z,c,1,dev,said=T//4,every=8,start=T//3); E,Q=score(P,when,Z,sd); late=np.broadcast_to(when[None]>=T*2//3,E.shape[:2]); print(nm,'joints speeds skin, last third',share(E,Q,late).mean(0).round(3),'%.0f s'%(time.time()-t0),flush=True)
