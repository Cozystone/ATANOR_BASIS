"""Which of two movements will press its skin more?  python askread.py SEED CHILD...    (ask_SEED.pkl; rivals taught on ask_81 and more if there)
Truth: how much the skin feels, all 22 places, in the eighth look of going on with a movement, from the same moment.  Only pairs that differ by more than GAP count.  Chance .50.
Rivals: get every sense the child gets.  Untaught: what was felt after each movement in this life, plain, by likeness of what it sees and of how its joints stand.  Taught: trees over 384 other lives, with the exam's own answers, on counts, joints, skin now, and the look itself made small."""
import sys,os,pickle,numpy as np; O='D:/ATANOR-experiments/world-first/out/'; GAP=20.
def load(s): return pickle.load(open(O+f'ask_{s}.pkl','rb'))
def truth(X): return np.stack([x[4][:5].sum(1) for x in X])
def counts(x):
    e,a,d,_,tc,_,_,_=x; b=a[:,:,64:118].astype(np.float32); skin=b[:,:,32:].mean(1); J=b[:,-1,:16]; S=skin.sum(1); z=e.astype(np.float32).reshape(240,8,8,8,8,3).mean((2,4)).reshape(240,-1); ts=np.arange(0,240,8); D=d[ts]; end=S[ts+7]; beg=np.r_[0,ts[1:]-1]
    fz=((z[beg]-z[-1])**2).sum(1); fj=((J[beg]-J[-1])**2).sum(1); W=[np.ones(30)]+[np.exp(-(f-f.min())/(np.median(f)+1e-6)/.3)+1e-6 for f in(fz,fj)]; mj=np.array([(J[ts+7]-J[beg])[D==i].mean(0) if (D==i).any() else np.zeros(16) for i in range(5)]); T=np.array([[(w*end)[D==i].sum()/w[D==i].sum() if (D==i).any() else end.mean() for i in range(5)] for w in W]); U=np.array([[(w*(end-S[beg]))[D==i].sum()/w[D==i].sum() if (D==i).any() else 0 for i in range(5)] for w in W])
    j=np.abs(mj).argmax(1); R=[np.r_[T[:,i],U[:,i],j[i],mj[i,j[i]],J[-1,j[i]],np.abs(mj[i]).max(),(D==i).sum(),J[-1],skin[-1],z[-1]/8] for i in range(5)]; return T,U,np.array(R)
def score(P,Y):
    pr=[]
    for p,y in zip(P,Y): q=[.5 if p[a]==p[b] else float((p[a]>p[b])==(y[a]>y[b])) for a in range(5) for b in range(a) if abs(y[a]-y[b])>GAP]; pr.append(np.mean(q) if q else np.nan)
    return np.array(pr)
def tell(k,P,Y): s=score(P,Y); print(f'{k:46s} {np.nanmean(s):.3f}+-{np.nanstd(s)/np.isfinite(s).sum()**.5:.3f}',flush=True); return s
def main():
    X=load(sys.argv[1]); Y=truth(X); n=len(X); d=np.abs(Y[:,:,None]-Y[:,None])[:,*np.triu_indices(5,1)]; print(n,'lives | pairs that differ by more than the gap %.2f, lives asked %.2f | movements that shift a thing %.2f'%((d>GAP).mean(),(d>GAP).any(1).mean(),np.stack([x[5]>.5 for x in X]).mean()))
    C=[counts(x) for x in X]; K={}; K['lot']=tell('by lot',np.random.default_rng(0).random((n,5)),Y)
    for i,nm in enumerate(('plain','by likeness of the look','by likeness of its joints')): K['felt '+nm]=tell('felt after it, '+nm,np.stack([c[0][i] for c in C]),Y); K['more '+nm]=tell('how much more was felt, '+nm,np.stack([c[1][i] for c in C]),Y)
    tr=[s for s in(82,81) if os.path.exists(O+f'ask_{s}.pkl') and str(s)!=sys.argv[1]]
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    f=lambda C:np.concatenate([c[2] for c in C]); L=lambda Y:(Y-Y.mean(1,keepdims=True)).ravel()
    if tr: XT=sum((load(s) for s in tr),[]); CT=[counts(x) for x in XT]; YT=truth(XT); parts=[(slice(None),CT,YT,C)]
    else: h=np.arange(n)%2==0; parts=[(~h,None,None,None),(h,None,None,None)]
    P=np.zeros((n,5))
    for sel,ct,yt,cq in parts:
        if ct is None: ct=[c for c,q in zip(C,sel) if not q]; yt=Y[~sel]; cq=[c for c,q in zip(C,sel) if q]
        P[sel]=np.mean([H(max_iter=250,learning_rate=.04,max_leaf_nodes=12,min_samples_leaf=30,l2_regularization=1,max_features=.3,random_state=s,categorical_features=[6]).fit(f(ct),L(yt)).predict(f(cq)).reshape(-1,5) for s in range(4)],0)
    K['taught']=tell('taught trees, all senses'+('' if tr else ' (half on half)'),P,Y)
    hid=np.array([[x[7][i][0]*2+(x[7][i][1]>0) for i in range(5)] for x in X]); Q=np.zeros((n,5)); h=np.arange(n)%2
    for a in(0,1):
        M=Y[h!=a]-Y[h!=a].mean(1,keepdims=True); g=hid[h!=a]; q=np.array([M[g==c].sum()/((g==c).sum()+3) for c in range(32)]); Q[h==a]=q[hid[h==a]]
    K['joint']=tell('knowing only which joint and way (hidden)',Q,Y)
    if len(sys.argv)>2:
        import torch; from feeling import Feeling; torch.cuda.set_per_process_memory_fraction(.25)
        for ch,shut in ((c,s) for c in sys.argv[2:] for s in(0,1)):
            m=Feeling().cuda(); m.load_state_dict(torch.load(O+ch+'.pt',weights_only=True)); m.eval(); A=[]
            with torch.no_grad():
                for b in range(0,n,32):
                    o=X[b:b+32]; N=len(o); t=lambda i:torch.from_numpy(np.stack([x[i] for x in o])).cuda(); e,a=t(0).transpose(0,1),t(1).transpose(0,1); f5=t(3).long(); d=f5[torch.arange(N)[:,None],t(2).long()].transpose(0,1)
                    with torch.autocast('cuda',torch.bfloat16): v,w=[torch.cat(z) for z in zip(*[m.sense(e[k:k+10],a[k:k+10],e[k-1] if k else None) for k in range(0,240,10)])]; v=v*(1-shut); h_,_=m.live(v,w,m.fresh(N,'cuda'),did=d); r=m.lay(m.start(N,'cuda'),h_,v,d,*((w,) if m.whole else ())); A.append(m.touch(h_[-1],f5,r)[:,:5].cpu())
            nm=ch+(' eyes shut' if shut else ''); K[nm]=tell(f'{nm}: what it foresees to feel',torch.cat(A).numpy(),Y); best=max((k for k in K if k[:4] in('felt','more')),key=lambda k:np.nanmean(K[k])); 
            for k in((ch,) if shut else (best,'taught')): q=K[nm]-K[k]; print(f'      minus {k}: {np.nanmean(q):+.3f}+-{np.nanstd(q)/np.isfinite(q).sum()**.5:.3f}')
    pickle.dump(K,open(O+f'askread_{sys.argv[1]}.pkl','wb'))
if __name__=='__main__': main()
