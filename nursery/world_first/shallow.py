"""A stronger rival than any tally so far (12-28): it too has lived other lives.  Counts taken from one life (how much moved after each movement, whole blocks of 8 looks, by likeness, lately, how often, how far its joint was already pushed), and what they are worth learnt over the 384 lives of seed 51.  No pictures foreseen, no running thought.  Read on seed 52 beside the children."""
import pickle,numpy as np,sys,warnings; warnings.filterwarnings('ignore')
O='D:/ATANOR-experiments/world-first/out/'
def feats(x):
    e,_,d,f5,F,_n=x; f=e.astype(np.int16); z=e.astype(np.float32).reshape(240,32,2,32,2,3).mean((2,4)).reshape(240,-1); dd=d[1:]; mu=np.abs(z[1:]-z[:-1]).mean(1)
    c1=np.r_[0,(np.abs(f[1:]-f[:-1]).max(3)>40).sum((1,2))].astype(float); far=((z-z[-1])**2).sum(1); W=[np.exp(-(far-far.min())/(np.median(far)+1e-6)/k)+1e-6 for k in (.1,.3,1.)]; ts=np.arange(8,240,8)      # movement d[t] gives look t; a block t..t+7 begins from look t-1
    big=np.array([(np.abs(f[t+7]-f[t-1]).max(2)>40).sum() for t in ts],float); bd=d[ts]; R=[]
    for i in range(5):
        k=np.r_[False,dd==i]; b=bd==i; r=[]
        q=np.r_[0,mu]
        for w in (np.ones(240),*W): r+=[(w*q)[k].sum()/max(w[k].sum(),1e-9),(w*c1)[k].sum()/max(w[k].sum(),1e-9),(w[ts-1]*big)[b].sum()/max(w[ts-1][b].sum(),1e-9)]
        last=np.flatnonzero(b); r+=[big[last[-1]] if len(last) else 0,(29-last[-1]) if len(last) else 40,b.sum(),big[b].max() if b.any() else 0,big[b].min() if b.any() else 0,sum(.95**(239-t) for t in np.flatnonzero(d==i)),float(bd[-1]==i)]
        R.append(r)
    R=np.array(R); return np.concatenate([R,R-R.mean(0),np.broadcast_to(np.r_[big.mean(),mu.mean()],(5,2))],1)
def load(s):
    X=pickle.load(open(O+f'armprice_{s}.pkl','rb')); return np.stack([feats(x) for x in X]),np.stack([x[4][4] for x in X])
def tell(k,P,last):
    n=len(last); ok=(last.max(1)>=6)&(last.max(1)>last.min(1)); g=last[np.arange(n),P.argmax(1)]/np.maximum(last.mean(1),1e-9); pr=np.array([np.mean([.5 if P[i,a]==P[i,b] else (P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)]); print(f'{k:46s} effect {g[ok].mean():.2f} | pairs {np.nanmean(pr[ok]):.3f}+-{np.nanstd(pr[ok])/ok.sum()**.5:.3f}',flush=True); return pr
if __name__=='__main__':
    A,ya=load(51); B,yb=load(52); L=lambda y:np.log1p(y)-np.log1p(y).mean(1,keepdims=True); mu,sd=A.reshape(-1,A.shape[2]).mean(0),A.reshape(-1,A.shape[2]).std(0)+1e-6; a,b=[(q-mu)/sd for q in (A,B)]
    ok,K=pickle.load(open(O+'armread_52.pkl','rb')); got={}
    got['block tally, no lessons']=tell('blocks of 8 looks, plain, no lessons',B[...,2],yb); got['b2']=tell('blocks of 8 looks, by likeness, no lessons',B[...,8],yb)
    from sklearn.linear_model import RidgeCV; from sklearn.ensemble import GradientBoostingRegressor as G, ExtraTreesRegressor as T
    P=[]
    for nm,m in (('learnt over lives: straight line',RidgeCV(np.logspace(0,5,11))),('learnt over lives: boosted trees',G(n_estimators=250,max_depth=3,learning_rate=.04,subsample=.6,random_state=0)),('learnt over lives: many trees',T(400,min_samples_leaf=8,max_features=.4,random_state=0,n_jobs=6))):
        m.fit(a.reshape(-1,a.shape[2]),L(ya).ravel()); p=m.predict(b.reshape(-1,b.shape[2])).reshape(-1,5); P.append(p); got[nm]=tell(nm,p,yb)
    got['mix']=tell('the three together',np.mean([p/p.std() for p in P],0),yb)
    best=max(('learnt over lives: straight line','learnt over lives: boosted trees','learnt over lives: many trees','mix'),key=lambda k:np.nanmean(got[k][ok]))
    for ch,k in ((c,q) for c in ('b3','b2') for q in K if q.startswith(c)): d=(K[k]-got[best])[ok]; print(f'{k} minus the strongest rival ({best}): {np.nanmean(d):+.3f}+-{np.nanstd(d)/ok.sum()**.5:.3f}')
    d=(K['b3: against nothing, in dots']-K['b2: against nothing, length'])[ok]; print(f'b3 minus b2, life by life: {np.nanmean(d):+.3f}+-{np.nanstd(d)/ok.sum()**.5:.3f}')
    d=(K['b2: against nothing, length']-K['tally by likeness'])[ok]; print(f'b2 minus tally by likeness: {np.nanmean(d):+.3f}+-{np.nanstd(d)/ok.sum()**.5:.3f}')
