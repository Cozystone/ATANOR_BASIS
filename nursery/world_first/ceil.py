"""What could anyone reach?  (12-28)  The wanted-moment exam was given lines without its ceiling ever being priced.  Here an old hand sits it: somebody who has already seen, in this very world and with this very body, from many other moments, where each of the five movements leads when held as long.  python ceil.py draw SEED N FORKS | read SEED"""
import sys,pickle,numpy as np,multiprocessing as mp; from worlds import KEPT; from bodies import Body; O='D:/ATANOR-experiments/world-first/out/'
def fork(w,hold):
    st=w.ale.cloneState(include_rng=True); tail=w.tail.copy(); R=[]
    for i in range(5):
        w.ale.restoreState(st); w.tail=tail.copy()
        for _ in range(hold): e=w.move(i)[0]
        R.append(e)
    w.ale.restoreState(st); w.tail=tail.copy(); return np.stack(R)
def one(x):
    seed,forks,hold=x; g=np.random.default_rng(seed)
    for _ in range(20):      # a body whose five movements never part here is drawn again, as the exam does
        w=Body([KEPT[seed%len(KEPT)]],int(g.integers(1<<30)),True); w.left=10**9; w.rest=.1; N,L,T=[],[],[]
        for i in range(forks+6):
            for _ in range(12): e=w.move(w.now)[0]; w.next()
            r=fork(w,hold); N.append(e); L.append(r); q=r.astype(int); T.append(min((np.abs(q[i]-q[j]).max(2)>40).sum() for i in range(5) for j in range(i))>=6)
            if i==11 and not any(T): break
        if len(N)==forks+6 and any(T[-6:]): break
    return np.stack(N),np.stack(L),np.array(T),w.name,w.real.copy()
if __name__=='__main__':
    if sys.argv[1]=='draw':
        S,n,k=map(int,sys.argv[2:5])
        with mp.Pool(12) as p: X=p.map(one,[(S*100000+i,k,16) for i in range(n)],chunksize=1)
        pickle.dump(X,open(O+f'ceil_{S}.pkl','wb')); print(len(X),'worlds and bodies; exam moments',sum(int(x[2][-6:].sum()) for x in X))
    else:
        import torch,torch.nn.functional as F; from strokes import Strokes; torch.cuda.set_per_process_memory_fraction(.2); m=Strokes().cuda(); m.load_state_dict(torch.load(O+'s5.pt',weights_only=True)); m.eval(); X=pickle.load(open(O+f'ceil_{sys.argv[2]}.pkl','rb')); R={}; by={}
        def eye(x):
            with torch.no_grad(),torch.autocast('cuda',torch.bfloat16): x=torch.from_numpy(x).cuda().float()/127.5-1; return s8(x),x
        def s8(x): f=m.eye.net[:9](torch.cat([x,x*0],3).permute(0,3,1,2)); return torch.cat([F.adaptive_avg_pool2d(f,4).flatten(1),m.eye.net[9:](f)],1).float()
        for N,L,T,nm,_ in X:
            if len(N)<max(len(x[0]) for x in X): continue
            K=len(N)-6; I=torch.arange(5,device='cuda'); fn,pn=eye(N); fe,pe=eye(L.reshape(-1,64,64,3)); fe=fe.view(len(N),5,-1); P=lambda z:F.avg_pool2d(z.permute(0,3,1,2),4).flatten(1); pn=P(pn); pe=P(pe).view(len(N),5,-1); te=torch.from_numpy(T[-6:]).cuda()
            if not te.any(): continue
            for how,(a,b) in {'eye':(fn,fe),'dots':(pn,pe)}.items():
                for k in sorted({min(15,K),min(30,K),K}):
                    d=b-a[:,None]; tr=d[K-k:K]; mu=tr.mean((0,1)); sd=tr.std((0,1))+.05*tr.std(); z=lambda q:(q-mu)/sd
                    M=F.normalize(z(tr).mean(0),dim=-1); s=torch.einsum('nwd,jd->nwj',z(d[K:]),M); r=(s.argmax(1)==I)[te].float().mean(1); R.setdefault(f'{how} table {k}',[]).append(r)
                    A=lambda i:torch.cat([z(d[i]),((b[i]-b[K-k:K].mean((0,1)))/(b[K-k:K].std((0,1))+.05*b.std())),((a[i][:,None]-a[K-k:K].mean(0))/(a[K-k:K].std(0)+.05*a.std())).expand(-1,5,-1)],2)
                    U=A(slice(K-k,K)).flatten(0,1); V=A(slice(K,K+6)).flatten(0,1); G=torch.exp(-torch.cdist(U,U)**2/(2*U.shape[1])); H=torch.exp(-torch.cdist(V,U)**2/(2*U.shape[1])); Y=torch.eye(5,device='cuda').repeat(k,1)-.2; s=(H@torch.linalg.solve(G+.1*torch.eye(len(U),device='cuda'),Y)).view(6,5,5); r=(s.argmax(1)==I)[te].float().mean(1); R.setdefault(f'{how} old hand {k}',[]).append(r)
            # nobody can part what one and the same movement would part as well: how alike are the ends
            by.setdefault(nm,[]).append(max(((R[q][-1].mean().item(),q) for q in R if q.endswith(str(K))))[0])
        for q,v in R.items(): v=torch.cat(v); print(f'{q:18s} {v.mean():.3f}  ({len(v)} moments)')
        print({k:round(float(np.mean(v)),2) for k,v in sorted(by.items(),key=lambda z:-np.mean(z[1]))})
