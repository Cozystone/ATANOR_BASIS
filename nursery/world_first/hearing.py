"""A rival that may also hear (found missing by an auditor, 12-28): per movement, the mean of each sound channel in the looks it was made, taught over the 384 lives of seed 51, read on seed 52.  My own rewrite, not the auditor's code."""
import pickle,numpy as np; from shallow import feats,tell,O; from sklearn.ensemble import HistGradientBoostingRegressor as H; from sklearn.linear_model import RidgeCV
def hear(x):
    s=x[1].astype(np.float32).mean(1)[:,4:16:2]; d=x[2]; m=s.mean(0); lag=np.array([s[d==i].mean(0) if (d==i).any() else m for i in range(5)])-m; q=np.sort(lag,1)[:,::-1]; late=np.array([s[-60:][d[-60:]==i].mean(0) if (d[-60:]==i).any() else m for i in range(5)])-m; return np.concatenate([lag,late,q[:,:2]],1)
def get(s): X=pickle.load(open(O+f'armprice_{s}.pkl','rb')); return np.stack([feats(x) for x in X]),np.stack([hear(x) for x in X]),np.stack([x[4][4] for x in X])
if __name__=='__main__':
    E1,S1,y1=get(51); E2,S2,y2=get(52); L=(np.log1p(y1)-np.log1p(y1).mean(1,keepdims=True)).ravel(); ok,K=pickle.load(open(O+'armread_52.pkl','rb')); b=K['b3: against nothing, in dots']; f=lambda a:a.reshape(-1,a.shape[2])
    for nm,a,c in (('eye only',E1,E2),('ear only',S1,S2),('eye and ear',np.concatenate([E1,S1],2),np.concatenate([E2,S2],2))):
        mu,sd=f(a).mean(0),f(a).std(0)+1e-6
        for k,ms in (('straight line',[RidgeCV(np.logspace(0,5,11))]),('trees',[H(max_iter=250,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=25,l2_regularization=1,random_state=s,max_features=.5) for s in range(6)])):
            p=np.mean([m.fit((f(a)-mu)/sd,L).predict((f(c)-mu)/sd).reshape(-1,5) for m in ms],0); g=tell(f'{nm}, {k}',p,y2); d=(b-g)[ok]; print(f'       b3 minus it {np.nanmean(d):+.3f}+-{np.nanstd(d)/ok.sum()**.5:.3f}')
