"""The shallow rival with many more lives behind it: python shallow_more.py LIVES   (counts only are kept; seeds 60 up)"""
import sys,time,numpy as np,multiprocessing as mp,pickle,arm
from shallow import feats,load,tell,O
def some(x): return [(feats(q),q[4][4]) for q in arm.price(x)]
if __name__=='__main__':
    n=int(sys.argv[1]); t=time.time(); j=[([6000000+i for i in k],60000+q) for q,k in enumerate(np.array_split(np.arange(n),n//16))]
    with mp.Pool(6) as p: R=sum(p.imap_unordered(some,j),[])
    A,ya=np.stack([r[0] for r in R]),np.stack([r[1] for r in R]); np.savez(O+'shallow_lives.npz',A=A,y=ya); print(n,'lives',round(time.time()-t),'s',flush=True)
    B,yb=load(52); mu,sd=A.reshape(-1,A.shape[2]).mean(0),A.reshape(-1,A.shape[2]).std(0)+1e-6; a,b=[(q-mu)/sd for q in (A,B)]; L=np.log1p(ya)-np.log1p(ya).mean(1,keepdims=True); ok,K=pickle.load(open(O+'armread_52.pkl','rb')); from sklearn.ensemble import HistGradientBoostingRegressor as H
    for m in (384,1500,len(A)):
        p=np.mean([H(max_iter=400,learning_rate=.04,max_leaf_nodes=16,min_samples_leaf=40,l2_regularization=1,random_state=s,early_stopping=True).fit(a[:m].reshape(-1,a.shape[2]),L[:m].ravel()).predict(b.reshape(-1,b.shape[2])).reshape(-1,5) for s in range(4)],0); g=tell(f'shallow rival after {m} lives',p,yb)
        for q in K:
            if q[0]=='b': d=(K[q]-g)[ok]; print(f'      {q} minus it: {np.nanmean(d):+.3f}+-{np.nanstd(d)/ok.sum()**.5:.3f}',flush=True)
