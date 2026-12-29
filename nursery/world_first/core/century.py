"""One unbroken life of the two-line core, a hundred years long at the being's own tempo (.132 s a look), many lives side by side.
   x <- tanh(W x);  W <- W + eps (e I - x x') W          nothing comes in, no tremble, no reset
Keeps: least and most liveliness over any 200 looks (26 s), fewest live directions over any 10,000 looks (22 min), largest wire ever.
python century.py YEARS LIVES N [same|any]      any = each life draws its own constants, a hundredfold apart"""
import numpy as np, numba as nb, sys, time
@nb.njit(nogil=True)
def live(T,N,seed,eps,e,out,w=.2):
    np.random.seed(seed); x=np.empty(N); y=np.empty(N); q=np.empty(N); W=np.zeros((N,N)); C=np.zeros((N,N))
    for i in range(N):
        x[i]=1e-3*np.random.randn(); 
        for j in range(N): W[i,j]=(1. if i==j else 0.)+w*np.random.randn()
    lo=9.; hi=0.; fewest=1e9; big=0.; s=0.; tot=0.; pinned=0; warm=int(60./(eps*e))
    for t in range(-warm,T):
        for i in range(N):
            a=0.
            for j in range(N): a+=W[i,j]*x[j]
            y[i]=np.tanh(a)
        for j in range(N):
            a=0.
            for i in range(N): a+=y[i]*W[i,j]
            q[j]=a
        for i in range(N):
            for j in range(N): W[i,j]+=eps*(e*W[i,j]-y[i]*q[j])
            x[i]=y[i]
        if t<0: continue
        m=0.
        for i in range(N): m+=x[i]*x[i]; pinned+= abs(x[i])>.95
        m/=N; s+=m; tot+=m
        for i in range(N):
            for j in range(N): C[i,j]+=x[i]*x[j]
        if t%200==199: s/=200; lo=min(lo,s); hi=max(hi,s); s=0.
        if t%10000==9999:
            tr=0.; f=0.
            for i in range(N):
                tr+=C[i,i]
                for j in range(N): f+=C[i,j]*C[i,j]; big=max(big,abs(W[i,j])); C[i,j]=0. if False else C[i,j]
            fewest=min(fewest,tr*tr/f)
            for i in range(N):
                for j in range(N): C[i,j]=0.
            if not (tr>0): break
    out[:]=np.array([tot/T,lo,hi,fewest,big,pinned/(T*N),t+1])
@nb.njit(parallel=True)
def many(T,Ns,seeds,eps,e,O):
    for k in nb.prange(len(Ns)): live(T,Ns[k],seeds[k],eps[k],e[k],O[k])
if __name__=='__main__':
    years,B,N=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); anyc=len(sys.argv)>4 and sys.argv[4]=='any'
    nb.set_num_threads(int(sys.argv[5]) if len(sys.argv)>5 else 24)
    T=int(years*365.25*86400/.132); g=np.random.default_rng(7)
    eps=np.exp(g.uniform(np.log(.001),np.log(.1),B)) if anyc else np.full(B,.01); e=g.uniform(.05,.5,B) if anyc else np.full(B,.25); Ns=g.choice([2,3,4,6,8],B) if anyc else np.full(B,N)
    O=np.zeros((B,7)); many(20000,Ns[:1],np.arange(1),eps[:1],e[:1],O[:1].copy()); t0=time.time()
    many(T,Ns,np.arange(B)+100,eps,e,O)
    print(f'{years} years = {T:,} looks each, {B} lives, {time.time()-t0:.0f} s',flush=True)
    for k in range(B): o=O[k]; print(f'  N {Ns[k]} eps {eps[k]:.4f} set {e[k]:.3f} | mean {o[0]:.4f} | any 26 s: {o[1]:.3f}..{o[2]:.3f} | fewest live directions {o[3]:.2f} | largest wire {o[4]:.2f} | pinned {o[5]:.5f} | lived {o[6]/T:.0%}')
