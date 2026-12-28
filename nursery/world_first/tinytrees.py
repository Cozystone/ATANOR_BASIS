"""A fairer brainless rival (12-28): my trees had been taught by 3 (exam) and 5 (hand) moments of each of the 16,000 lives, the tiny brains by 29.  Now by 25 of each, and their size chosen on 1,600 lives set aside.   python tinytrees.py"""
import time,pickle,numpy as np,tiny,tinyhand; from functools import partial; O=tiny.O; AT=range(40,233,8)
def rows(x): B,D=x; return np.stack([tinyhand.page(B[:t],D[:t])[D[t]] for t in AT]).astype(np.float32),np.array([[B[t+7,32:].astype(float).sum()-B[t-1,32:].astype(float).sum(),np.abs(B[t+7,32:].astype(float)-B[t-1,32:]).sum()] for t in AT])
if __name__=='__main__':
    import multiprocessing as mp; from sklearn.ensemble import HistGradientBoostingRegressor as G; t0=time.time(); q=np.load(O+'tiny_lives.npz')
    with mp.Pool(5) as p: r=p.map(rows,list(zip(q['B'],q['D'])),chunksize=200)
    X=np.concatenate([x[0] for x in r]); y=np.concatenate([x[1] for x in r]); k=np.repeat(np.arange(len(r))%10>0,len(AT)); print(X.shape,round(time.time()-t0),'s',flush=True)
    for c,nm in enumerate(('more pressed','changed')):
        best=None
        for leaves,it,lr in((16,300,.05),(48,500,.05),(128,500,.04),(48,1200,.03)):
            f=G(max_iter=it,learning_rate=lr,max_leaf_nodes=leaves,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=0,categorical_features=[0]).fit(X[k],y[k,c]); s=1-((f.predict(X[~k])-y[~k,c])**2).mean()/y[~k,c].var(); print(nm,leaves,it,'foreseen, lives aside %.3f'%s,round(time.time()-t0),'s',flush=True)
            if best is None or s>best[0]: best=(s,leaves,it,lr)
        _,l,it,lr=best; F=[G(max_iter=it,learning_rate=lr,max_leaf_nodes=l,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=i,categorical_features=[0]).fit(X,y[:,c]) for i in range(3)]; pickle.dump(F,open(O+f'tinytrees_{c}.pkl','wb'))
    z=np.load(O+'tinyask_91.npz'); F=pickle.load(open(O+'tinytrees_0.pkl','rb')); P=np.stack([sum(f.predict(tinyhand.page(b,d)) for f in F) for b,d in zip(z['B'],z['D'])]); s=tiny.score(P,z['Y']); tiny.say('trees taught by 25 moments of each of the same lives, seed 91',s); np.save(O+'tinytrees_91.npy',s)
