"""A rival without a brain for the five-minute lives: my page and auditor G's question (which past stretch explains my last strokes, and what did this name do there?), trees over it, every moment of the same 2,500 lives.   python treesm.py grow | says(B,D)"""
import sys,os,time,pickle,numpy as np,longbrain as L,manyread as M; L.S=300
from pagerecall import extra
CAT=[21,125+3,125+28+3]
def pages(B,D,procs=5):
    import multiprocessing as mp
    with mp.Pool(procs) as p: return np.stack([x[0] for x in p.imap(extra,list(zip(B,D)),chunksize=10)])
def says(B,D): f=pickle.load(open(L.O+'treesm.pkl','rb')); X=pages(B,D); return f.predict(X.reshape(-1,X.shape[-1])).reshape(X.shape[:2])
if __name__=='__main__':
    from sklearn.ensemble import HistGradientBoostingRegressor as G
    while not os.path.exists(L.O+'many_rear.npz'): time.sleep(20)
    time.sleep(15); t0=time.time(); B,D,W=M.load('rear'); X=pages(B,D); print(X.shape,round(time.time()-t0),'s',flush=True); y=M.target(B); f=G(max_iter=900,learning_rate=.03,max_leaf_nodes=255,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=0,categorical_features=CAT).fit(X.reshape(-1,X.shape[-1]),y.ravel()); pickle.dump(f,open(L.O+'treesm.pkl','wb')); del X; print('grown',round(time.time()-t0),'s',flush=True); B,D,W=M.load('practice'); P=says(B,D); np.save(L.O+'treesm_practice.npy',P); M.table({'trees':P},M.target(B),W)
