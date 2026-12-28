import sys,os,time,numpy as np,pickle; sys.path.insert(0,'D:/ATANOR-experiments/world-first'); sys.dont_write_bytecode=True
import longbrain as L
def extra(x):
    """the author's page, and one question more: which past stretch explains my last strokes, and what did this name do there?"""
    B,D=x; R,tot=L.page(x); b=B.astype(np.float32); e=b[7::8]; st=e[:-1]; en=e[1:]; a=D[8::8].astype(int); n=len(a); dj=(en-st)[:,:16]; ds=(en-st)[:,32:]; lv=en[:,32:].sum(1)
    q=(dj**2).sum(1); G=np.minimum(((dj[:,None]-dj[None])**2).sum(2)/(.5*(q[:,None]+q[None])+25),2); S=(a[:,None]==a[None])*1.      # stroke against stroke
    X=np.zeros((n,2*28+4),np.float32); pos=np.arange(n)
    for k in range(2,n):
        out=[]; same=a[:k]==a[k]; f=((st[:k,:16]-st[k,:16])**2).sum(1); near=np.exp(-(f-f.min())/(np.median(f)+1e-6)/.3)
        rec=np.exp(-(k-1-pos[:k])/3.); num=(G[:k,:k]*S[:k,:k]*rec[None]); den=(S[:k,:k]*rec[None])*1.
        np.fill_diagonal(num,0); np.fill_diagonal(den,0)
        Kn=np.exp(-np.abs(pos[:k,None]-pos[None,:k])/4.); ctx=(Kn@num.sum(1)+.3*1.0)/(Kn@den.sum(1)+.3)      # how badly the stretch round stroke i agrees with my last strokes
        for be in(4.,12.):
            w=same*near*np.exp(-be*(ctx-ctx.min()))+1e-12; u=w.sum(); mh=(w[:,None]*dj[:k]).sum(0)/u; j=int(np.abs(mh).argmax()); out+=[(w*tot[:k]).sum()/u,(w*lv[:k]).sum()/u,u,j,mh[j],st[k][j],*((w[:,None]*ds[:k]).sum(0)/u)]
        i=int(ctx.argmin()); X[k]=np.r_[out,k-i,ctx.min(),ctx[-1],(same*np.exp(-12*(ctx-ctx.min()))).sum()]
    return np.concatenate([R[:,:125],X],1),tot
if __name__=='__main__':
    import multiprocessing as mp; from sklearn.ensemble import HistGradientBoostingRegressor as H; t0=time.time(); N=int(sys.argv[1]); B,D,C=L.load(('rear','rear3')); i=np.r_[:N//2,4000:4000+N//2]; B,D=B[i],D[i]
    with mp.Pool(4) as p:
        r=p.map(extra,list(zip(B,D)),chunksize=20); print('pages',time.time()-t0,flush=True); te=[]
        for nm in('practice','practice3'): b,d,c=L.load((nm,)); te.append((np.stack([x[0] for x in p.map(extra,list(zip(b,d)),chunksize=20)]),c))
    X=np.concatenate([x[0] for x in r]); y=np.concatenate([x[1] for x in r]); np.savez('te.npz',a=te[0][0],b=te[1][0]); out={}
    for nm,cols,cat in(('author page',slice(0,125),[21]),('with recall',slice(0,185),[21,125+3,125+28+3])):
        f=H(max_iter=900,learning_rate=.03,max_leaf_nodes=255,min_samples_leaf=40,l2_regularization=1,max_features=.3,random_state=0,categorical_features=cat).fit(X[:,cols],y); print(nm,round(time.time()-t0),'s',flush=True)
        for w,(x,c) in zip(('back','third'),te):
            b=L.load(('practice' if w=='back' else 'practice3',))[0]; s=b[:,7::8,32:].astype(float).sum(2); Y=s[:,1:]-s[:,:-1]; P=f.predict(x[...,cols].reshape(-1,x[...,cols].shape[-1])).reshape(Y.shape); out[nm,w]=P; print(nm,w); L.table({nm:P},Y,c)
    pickle.dump(out,open('trees2.pkl','wb'))

