"""The same four hour-lives (4-7), the same moments (after 20 minutes, every 4th look), the same question for all: joints one second ahead."""
from hebb1 import *; from hebb3 import live; from tissue import run,Cfg,BASE
LV=[4,5,6,7]; W_=np.arange(9092,T-H-9,4)
def m2(P,nm):      # P [4,len(W_),16]
    y=Z[LV][:,W_+H,:16]; x=Z[LV][:,W_,:16]; E=((P-y)/sd[:16])**2; Q=((y-x)/sd[:16])**2; a,v=ago[LV][:,W_],vis[LV][:,W_]
    r=lambda m:[round((1-E[k][torch.from_numpy(m[k])].sum()/Q[k][torch.from_numpy(m[k])].sum()).item(),3) for k in range(4) if m[k].sum()>8]
    f=lambda m:'%.3f'%np.mean(r(m)); print(f'{nm:44s} all {f(a>=0)} {r(a>=0)} | back 5 s {f((a<38)&(v>1))} | back 5-20 s {f((a>=38)&(a<152)&(v>1))} | after 20 s {f(a>=152)}',flush=True)
X,M,S=norm()
for nm,c in(('lines alone',Cfg(BASE,N=0)),('overlap cells, 4,000 by lot',Cfg(BASE,N=4000))): P,w,_=run(Z[LV],c,1,'cpu',every=4,start=9092); i=np.isin(w,W_); m2(P[:,torch.from_numpy(i)][...,:16],nm)
for nm,kw in(('links that strengthen, no calling',{}),('links that strengthen and call (k 1)',dict(kap=1.))): P,_=live(X,M,S,**kw); m2(P[LV][:,W_],nm)
