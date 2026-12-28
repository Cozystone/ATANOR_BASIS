"""A tiny brain that only feels (12-28): 2.6 million links, joints and skin, no eyes.  An auditor's find, built again by me in other code to see whether it stands.  It learns only by foreseeing its own skin eight looks on, over 16,000 short lives, the names of its movements drawn anew in each; the exam's answers are never shown.
python tiny.py ask SEED N | grow BIRTH [STEPS] | read SEED BIRTH..."""
import sys,time,os,numpy as np; O='D:/ATANOR-experiments/world-first/out/'; GAP=20.
def feel(o): return np.r_[o[2][-1,:32],o[2][:,32:54].astype(float).mean(0)]
def one(x):      # the exam of toddler.ask, without drawing
    import toddler as T; seeds,s0=x; sh=T.Shapes(s0,eyes=False); R=[]
    for sd in seeds:
        w=T.Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**9+sd); B=np.empty((240,54)); D=np.empty(240,int); a=0
        for t in range(240):
            if t%8==0: a=int(g.integers(5))
            B[t]=feel(w.look(a,False)); D[t]=a
        st=w.save(); Y=[]
        for i in range(5):
            w.load(st)
            for k in range(8): o=w.look(i,False)
            Y.append(feel(o)[32:].sum())
        R.append((B.astype(np.uint8),D,np.array(Y)))
    return R
def score(P,Y):      # each life counts once: of its pairs that differ by more than GAP, how many are told right
    r=np.full(len(Y),np.nan)
    for n,(p,y) in enumerate(zip(P,Y)):
        q=[.5 if p[a]==p[b] else float((p[a]>p[b])==(y[a]>y[b])) for a in range(5) for b in range(a) if abs(y[a]-y[b])>GAP]
        if q: r[n]=np.mean(q)
    return r
def say(k,s): print(f'{k:62s} {np.nanmean(s):.3f}+-{np.nanstd(s)/np.isfinite(s).sum()**.5:.3f}',flush=True)
def minus(k,a,b): d=a-b; print(f'      {k:56s} {np.nanmean(d):+.3f}+-{np.nanstd(d)/np.isfinite(d).sum()**.5:.3f}',flush=True)
def tallies(B,D):      # what a page of counting says at the end of these looks, for each of the five; and all it could tell a tree
    n=len(D)//8; b=B.astype(np.float32); S=b[:,32:].sum(1); J=b[:,:32]; e=np.arange(n)*8+7; f=np.r_[0,e[:-1]]; m=D[e]; f_=((J[f,:16]-J[-1,:16])**2).sum(1); w=np.exp(-(f_-f_.min())/(np.median(f_)+1e-6)/.3)+1e-6; T,U,R=np.empty((2,5)),np.empty((2,5)),[]
    for i in range(5):
        k=m==i
        for q,W in enumerate((np.ones(n),w)): T[q,i]=(W*S[e])[k].sum()/W[k].sum() if k.any() else S[e].mean(); U[q,i]=(W*(S[e]-S[f]))[k].sum()/W[k].sum() if k.any() else 0
        mj=(J[e,:16]-J[f,:16])[k].mean(0) if k.any() else np.zeros(16); j=int(np.abs(mj).argmax()); pl=(b[e,32:]-b[f,32:])[k].mean(0) if k.any() else np.zeros(22); R.append(np.r_[j,T[:,i],U[:,i],mj[j],J[-1,j],k.sum(),J[-1],b[-1,32:],pl])
    return T,U,np.array(R)
def past(x): B,D=x; return [(tallies(B[:t],D[:t])[2][D[t]],B[t+7,32:].astype(float).sum()-B[t-1,32:].astype(float).sum()) for t in(120,176,232)]
def net(H=384,dev='cuda'):
    import torch,torch.nn as nn
    class M(nn.Module):
        def __init__(s): super().__init__(); s.i=nn.Sequential(nn.Linear(108,H),nn.GELU(),nn.Linear(H,H)); s.did=nn.Embedding(5,H); s.g=nn.GRU(H,H,2,batch_first=True); s.will=nn.Embedding(5,2*H); s.o=nn.Sequential(nn.LayerNorm(H),nn.Linear(H,2*H),nn.GELU(),nn.Linear(2*H,22))
        def forward(s,b,d,at):
            b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); p=torch.cat([b[:,:1],b[:,:-1]],1); h=s.g(s.i(torch.cat([b,4*(b-p)],-1))+s.did(d))[0][:,at]; g,c=s.will.weight.chunk(2,-1); return s.o(h[:,:,None]*(1+g)+c)
    return M().to(dev)
if __name__=='__main__':
    t0=time.time(); do=sys.argv[1]
    if do=='ask':
        import multiprocessing as mp; seed,n=int(sys.argv[2]),int(sys.argv[3])
        with mp.Pool(6) as p: X=sum(p.map(one,[([seed*100000+i for i in k],seed*1000+q) for q,k in enumerate(np.array_split(np.arange(n),42))],chunksize=1),[])
        np.savez(O+f'tinyask_{seed}.npz',B=np.stack([x[0] for x in X]),D=np.stack([x[1] for x in X]),Y=np.stack([x[2] for x in X])); print('asked',n,round(time.time()-t0),'s')
    elif do=='grow':
        import torch,torch.nn as nn; birth=int(sys.argv[2]); N=int(sys.argv[3]) if len(sys.argv)>3 else 2500; torch.manual_seed(birth); m=net(); z=np.load(O+'tiny_lives.npz'); B,D=torch.from_numpy(z['B']).cuda(),torch.from_numpy(z['D']).cuda().long(); at=torch.arange(7,239,8).cuda(); opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=.02,betas=(.9,.98)); s=0
        for u in range(N):
            for g in opt.param_groups: g['lr']=1e-3*min(1,(u+1)/300)*(.5+.5*np.cos(np.pi*u/N))
            i=torch.randint(len(B),(256,)).cuda(); b=B[i]; d=torch.argsort(torch.rand(256,5).cuda(),1).gather(1,D[i]); w=d[:,at+1]
            with torch.autocast('cuda',torch.bfloat16): p=m(b,d,at)
            p=p.float().gather(2,w[:,:,None,None].expand(-1,-1,1,22))[:,:,0]; x=(b[:,at+8,32:].float()-b[:,at,32:].float())/64; l=(p-x).square().mean()/(x.square().mean()+1e-3); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); s+=l.item()
            if (u+1)%(N//5)==0: print('birth',birth,u+1,'foreseen %.3f'%(1-s/(N//5)),round(time.time()-t0),'s',flush=True); s=0
        torch.save(m.state_dict(),O+f'tiny_{birth}.pt')
    else:
        import torch,multiprocessing as mp; from sklearn.ensemble import HistGradientBoostingRegressor as H; seed=sys.argv[2]; z=np.load(O+f'tinyask_{seed}.npz'); B,D,Y=z['B'],z['D'],z['Y']; n=len(B); C=[tallies(b,d) for b,d in zip(B,D)]; print(n,'lives'); K={}
        for i,k in enumerate(('plain','by likeness of its joints')): K['felt after it, '+k]=score(np.stack([c[0][i] for c in C]),Y); K['how much more was felt, '+k]=score(np.stack([c[1][i] for c in C]),Y)
        [say(k,v) for k,v in K.items()]; best=max(K,key=lambda k:np.nanmean(K[k])); F=np.concatenate([c[2] for c in C])
        def trees(X,y): return np.mean([H(max_iter=300,learning_rate=.05,max_leaf_nodes=16,min_samples_leaf=30,l2_regularization=1,max_features=.3,random_state=s,categorical_features=[0]).fit(X,y).predict(F).reshape(-1,5) for s in range(3)],0)
        q=np.load(O+'tiny_lives.npz')
        with mp.Pool(6) as p: r=sum(p.map(past,list(zip(q['B'],q['D'])),chunksize=200),[])
        K['trees 1']=score(trees(np.stack([x[0] for x in r]),np.array([x[1] for x in r])),Y); say('trees taught by the same 16,000 lives, no answers shown',K['trees 1'])
        A=[np.load(O+f'tinyask_{s}.npz') for s in(81,82)]; XT=np.concatenate([tallies(b,d)[2] for a in A for b,d in zip(a['B'],a['D'])]); yt=np.concatenate([a['Y']-a['Y'].mean(1,keepdims=True) for a in A]).ravel(); K['trees 2']=score(trees(XT,yt),Y); say("trees shown the exam's own answers, 1,920 lives",K['trees 2'])
        for birth in sys.argv[3:]:
            m=net(); m.load_state_dict(torch.load(O+f'tiny_{birth}.pt',weights_only=True)); m.eval(); g=torch.Generator().manual_seed(1)
            def ask(off=0):
                P=[]
                with torch.no_grad():
                    for i in range(0,n,128):
                        b,d=torch.from_numpy(B[i:i+128]).cuda(),torch.from_numpy(D[i:i+128]).cuda().long(); p=0
                        if off: d=torch.randint(5,(len(d),30),generator=g).cuda().repeat_interleave(8,1)      # the names of what it did are drawn by lot at every stroke: nothing can be bound
                        for _ in range(4): o=torch.argsort(torch.rand(len(d),5,generator=g),1).cuda(); p=p+m(b,o.gather(1,d),torch.tensor([239]).cuda())[:,0].float().sum(-1).gather(1,o)
                        P.append(p.cpu())
                return score(torch.cat(P).numpy(),Y)
            s=ask(); say(f'tiny brain, birth {birth}',s); [minus('minus '+k,s,K[k]) for k in(best,'trees 1','trees 2')]; say('      the names of its doings drawn by lot',ask(1))
