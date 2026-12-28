"""Does a hand moved by a brain's own foresight live differently from a restless one?  (12-28, small and quick, before any big child is given its hand.)
Each life: 10 strokes of 8 looks at random, the same for every hand; then 20 strokes chosen.  Same body, same things, same start.
 lot    a movement by lot
 count  the movement after which, in this life so far, its feeling changed most (plain average): no brain
 like   the same, but strokes begun with its joints and skin standing as now count most: no brain
 trees  trees taught by the same 16,000 lives as the brains how much a movement will change its feeling, from all a page can tell: no brain, the strongest rival I can build
 brain  the movement from which the tiny brain foresees its feeling will change most, all 22 places taken by size.  Given by me: that it goes where its own doing will be felt most.  Nothing is paid
 cut    the same brain, but the names of its doings that reach it are drawn by lot
Written down of every chosen stroke: did it shift a thing by more than 5 mm against doing nothing; what was felt; which movement.  At the end the exam of tiny.py is asked of the brain about the life it lived.
brain1 to brain4: four births; cut: birth 1.  python tinyhand.py SEED LIVES"""
import sys,time,pickle,os,numpy as np,tiny; HANDS=('lot','count','like','trees','cut','brain1','brain2','brain3','brain4'); O=tiny.O
def page(B,D):      # tiny.tallies, and beside it how large the change of feeling was after each movement, plain and by likeness
    b=B.astype(np.float32); n=len(D)//8; e=np.arange(1,n)*8; c=np.abs(b[e+7,32:]-b[e-1,32:]).sum(1); f=((b[e-1,:16]-b[-1,:16])**2).sum(1); w=np.exp(-(f-f.min())/(np.median(f)+1e-6)/.3)+1e-6; d=D[e]; z=np.array([[(v*c)[d==j].sum()/v[d==j].sum() if (d==j).any() else c.mean() for j in range(5)] for v in(np.ones(n-1),w)]); return np.concatenate([tiny.tallies(B,D)[2],z.T],1)
def past(x): B,D=x; return [(page(B[:t],D[:t])[D[t]],np.abs(B[t+7,32:].astype(float)-B[t-1,32:]).sum()) for t in(80,120,160,200,232)]
def go(x):
    import torch,toddler as T; torch.set_num_threads(1); seeds,s0=x; sh=T.Shapes(s0,eyes=False); N=[]; F=pickle.load(open(O+os.environ.get('TREES','tinyhand_trees.pkl'),'rb')); R=[]
    for b in(1,2,3,4): m=tiny.net(dev='cpu'); m.load_state_dict(torch.load(O+f'tiny_{b}.pt',weights_only=True,map_location='cpu')); N.append(m.eval())
    def says(B,D,m):      # change foreseen in each place, for the five
        with torch.no_grad(): return m(torch.from_numpy(np.array(B,np.uint8))[None],torch.tensor(D)[None],torch.tensor([len(D)-1]))[0,0].numpy()
    for sd in seeds:
        for h,hand in enumerate(HANDS):
            if os.environ.get('TREES') and hand!='trees': continue      # the fairer rival alone, in the same lives
            w=T.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**9+sd); q=np.random.default_rng(sd*10+h); B,D,L=[],[],[]; use,mv,ft=[],[],[]
            for k in range(30):
                if k<10 or hand=='lot': a=int((g if k<10 else q).integers(5))
                elif hand=='count':
                    C=[[np.abs(B[8*i+7][32:]-B[8*i-1][32:]).sum() for i in range(1,k) if D[8*i]==j] for j in range(5)]; C=np.array([np.mean(c) if c else np.inf for c in C]); a=int(q.choice(np.flatnonzero(C==C.max())))
                elif hand=='like':
                    e=np.arange(1,k)*8; b_=np.array(B,np.float32); z=(((b_[e-1]-b_[-1])/64)**2); f=z[:,:16].sum(1)/(z[:,:16].sum(1).mean()+1e-6)+z[:,32:].sum(1)/(z[:,32:].sum(1).mean()+1e-6); W=np.exp(-(f-f.min())*2)+1e-6; c=np.abs(b_[e+7,32:]-b_[e-1,32:]).sum(1); d_=np.array(D)[e]; C=np.array([(W*c)[d_==j].sum()/W[d_==j].sum() if (d_==j).any() else np.inf for j in range(5)]); a=int(q.choice(np.flatnonzero(C==C.max())))
                elif hand=='trees': X=page(np.array(B,np.uint8),np.array(D)); a=int(sum(t.predict(X) for t in F).argmax())
                else: a=int(np.abs(says(B,L if hand=='cut' else D,N[0 if hand=='cut' else int(hand[-1])-1])).sum(1).argmax())
                if k>=10:
                    st=w.save(); [w.look(None,False) for _ in range(8)]; still=w.things().copy(); w.load(st)
                for _ in range(8): o=w.look(a,False); B.append(tiny.feel(o)); D.append(a)
                L+=[int(q.integers(5))]*8
                if k>=10: mv.append(np.linalg.norm(w.things()-still,axis=1).max()>.005); use.append(a); ft.append(np.abs(B[-1][32:]-B[-9][32:]).sum())
            st=w.save(); Y=[]
            for i in range(5):
                w.load(st)
                for _ in range(8): o=w.look(i,False)
                Y.append(tiny.feel(o)[32:].sum())
            n=np.bincount(use,minlength=5)/20; p=says(B,D,N[int(hand[-1])-1 if hand[-1].isdigit() else 0]).sum(1); R.append((sd,h,np.mean(mv),np.mean(ft),n.max(),(n>=.1).sum(),tiny.score([p],[np.array(Y)])[0],np.mean([a==b for a,b in zip(use[1:],use[:-1])])))
    return R
if __name__=='__main__':
    import multiprocessing as mp; seed,n=map(int,sys.argv[1:3]); t=time.time(); H=len(HANDS)
    with mp.Pool(5) as p:
        if not os.path.exists(O+'tinyhand_trees.pkl'):
            from sklearn.ensemble import HistGradientBoostingRegressor as G; q=np.load(O+'tiny_lives.npz'); r=sum(p.map(past,list(zip(q['B'],q['D'])),chunksize=200),[]); X,y=np.stack([x[0] for x in r]),np.array([x[1] for x in r]); k=np.arange(len(y))%10>0
            F=[G(max_iter=300,learning_rate=.05,max_leaf_nodes=16,min_samples_leaf=30,l2_regularization=1,max_features=.3,random_state=i,categorical_features=[0]).fit(X[k],y[k]) for i in range(3)]; print('trees foresee of the change, lives aside: %.3f'%(1-((np.mean([f.predict(X[~k]) for f in F],0)-y[~k])**2).mean()/y[~k].var()),round(time.time()-t),'s',flush=True); pickle.dump(F,open(O+'tinyhand_trees.pkl','wb'))
        R=np.array(sum(p.imap_unordered(go,[([seed*100000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),max(n//4,1)))]),[]))
    if os.environ.get('TREES'):
        R=R[np.argsort(R[:,0])]; K=np.load(O+f'tinyhand_{seed}.npy'); assert (K[:,0,0]==R[:,0]).all(); np.save(O+f'tinyhand_{seed}_fair.npy',R)
        for c,nm in enumerate(('things shifted','felt change','most used','in use','exam','same again')): d=[K[:,5+i,c+2]-R[:,c+2] for i in range(4)]; print(f'{nm:16s} fair trees {np.nanmean(R[:,c+2]):.3f} | brains minus it',', '.join(f'{np.nanmean(x):+.3f} ({np.nanmean(x)/(np.nanstd(x)/np.isfinite(x).sum()**.5):.1f})' for x in d))
        sys.exit()
    print(n,'lives',round(time.time()-t),'s'); R=R[np.lexsort((R[:,1],R[:,0]))].reshape(n,H,8); C=('things shifted','felt change','share of its most used movement','movements used at least 1 in 10','exam after the life','same movement again'); np.save(O+f'tinyhand_{seed}.npy',R); f=lambda x:(np.nanmean(x),np.nanstd(x)/np.isfinite(x).sum()**.5)
    for c,nm in enumerate(C): print(nm); [print(f'   {h:8s} {f(R[:,i,c+2])[0]:8.3f}+-{f(R[:,i,c+2])[1]:.3f}'+(' | minus '+', '.join('%s %+.3f (%.1f)'%(HANDS[j],f(R[:,i,c+2]-R[:,j,c+2])[0],f(R[:,i,c+2]-R[:,j,c+2])[0]/(f(R[:,i,c+2]-R[:,j,c+2])[1]+1e-9)) for j in range(5)) if i>4 else '')) for i,h in enumerate(HANDS)]
