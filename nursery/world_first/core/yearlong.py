"""The core that learns (many2.py) living for years without a break.  Five familiar tunes come back now and then, and half of all it hears is brand new and never comes again.
Asked again and again along the way, on a copy that is thrown away:
   does it still foresee the familiar ones; how much of a brand-new one does it foresee without learning (has it drawn anything general from its life);
   how many looks does it need to learn a brand-new one (does it grow stiff with age); does anything ever overheat, go out or break.
   python yearlong.py DAYS LIVES THREADS [N]"""
import numpy as np, numba as nb, sys, time, math
DT=.132
@nb.njit(fastmath={'reassoc','contract','arcp','nsz'},inline='always')
def look(W,P,C,x,s,ear,learn,lam,eps,e,soft,spark,a,Px,v,N,M):
    n=0.
    for i in range(N):
        t=0.
        for j in range(N): t+=W[i,j]*x[j]
        a[i]=t; n+=t*t
    g=math.sqrt((1+e/soft)/(1+n/N/soft)); n*=g*g; wrong=0.
    for i in range(N): a[i]*=g; v[i]=0.
    if ear:
        for m in range(M):
            t=s[m]
            for j in range(N): t-=C[m,j]*a[j]
            wrong+=t*t
            for j in range(N): v[j]+=C[m,j]*t
        if learn:
            den=lam
            for i in range(N):
                t=0.
                for j in range(N): t+=P[i,j]*x[j]
                Px[i]=t; den+=t*x[i]
            for i in range(N):
                t=v[i]/den
                for j in range(N): W[i,j]+=t*Px[j]
            il=1/lam
            for i in range(N):
                t=Px[i]/den
                for j in range(N): P[i,j]=(P[i,j]-t*Px[j])*il
    elif learn:
        t=1+eps*max(-1.,1-n/(N*e))
        for i in range(N):
            for j in range(N): W[i,j]*=t
    for i in range(N): x[i]=a[i]+v[i]+spark*np.random.normal()
    return wrong/M/e
@nb.njit
def sym(P,N):
    for i in range(N):
        for j in range(i): t=.5*(P[i,j]+P[j,i]); P[i,j]=t; P[j,i]=t
@nb.njit
def newtune(M):
    """3 pure tones mixed over the channels: 3 rhythms, 6 M weights, set to the level"""
    q=np.empty(3+6*M); r=0.
    for j in range(3): q[j]=2*math.pi*math.exp(np.random.uniform(math.log(1/24),math.log(1/5)))
    for j in range(6*M): q[3+j]=np.random.normal(); r+=q[3+j]**2
    q[3:]*=.5/math.sqrt(r/2/M); return q
@nb.njit(inline='always')
def tune(q,t,s,M):
    for m in range(M): s[m]=0.
    for j in range(3):
        c=math.cos(q[j]*t); d=math.sin(q[j]*t)
        for m in range(M): s[m]+=q[3+2*(j*M+m)]*c+q[4+2*(j*M+m)]*d
@nb.njit(fastmath={'reassoc','contract','arcp','nsz'})
def exam(W,P,C,x,q,par,N,M):
    """wrong at 2-6 s, and likeness when it has to go on by itself for 6 s"""
    lam,eps,e,soft,spark=par; W=W.copy(); x=x.copy(); a=np.empty(N); Px=np.empty(N); v=np.empty(N); s=np.empty(M); r=0.; t0=np.random.uniform(0,1e4)
    for t in range(92):
        tune(q,t0+t,s,M); w=look(W,P,C,x,s,True,False,lam,eps,e,soft,spark,a,Px,v,N,M)
        if 15<=t<46: r+=w/31
    A=B=D=0.
    for t in range(92,138):
        look(W,P,C,x,s,False,False,lam,eps,e,soft,spark,a,Px,v,N,M); tune(q,t0+t,s,M)
        for m in range(M):
            h=0.
            for j in range(N): h+=C[m,j]*a[j]
            A+=h*s[m]; B+=h*h; D+=s[m]*s[m]
    return r,A/math.sqrt(B*D+1e-300)
@nb.njit(fastmath={'reassoc','contract','arcp','nsz'})
def quick(W,P,C,x,par,N,M):
    """a brand-new tune: looks until it is foreseen (wrong < .05 over the last 20 looks); and how well it goes on by itself after 3 minutes of it"""
    lam,eps,e,soft,spark=par; W=W.copy(); P=P.copy(); x=x.copy(); a=np.empty(N); Px=np.empty(N); v=np.empty(N); s=np.empty(M); q=newtune(M); t0=np.random.uniform(0,1e4); r=1.; got=1400
    for t in range(1400):
        tune(q,t0+t,s,M); w=look(W,P,C,x,s,True,True,lam,eps,e,soft,spark,a,Px,v,N,M); r+=(min(w,9.)-r)/20
        if got==1400 and t>20 and r<.05: got=t
    a1,b1=exam(W,P,C,x,q,par,N,M); return float(got),b1
@nb.njit(parallel=True,fastmath={'reassoc','contract','arcp','nsz'})
def live(looks,marks,W0,C0,pars,seed,N,M,out):
    L=pars.shape[0]; K=5
    for l in nb.prange(L):
        np.random.seed(seed+l); par=(pars[l,0],pars[l,1],pars[l,2],pars[l,3],pars[l,4]); lam,eps,e,soft,spark=par; W=W0[l].copy(); C=C0[l].copy(); P=np.eye(N)/(1e-2*N*e); x=np.empty(N)
        for i in range(N): x[i]=.5*np.random.normal()
        a=np.empty(N); Px=np.empty(N); v=np.empty(N); s=np.empty(M); known=[newtune(M) for _ in range(K)]; seen=np.zeros(K); mk=0; t=0; lo=9.; hi=0.; big=0.; sure=0.; broke=0.; last=newtune(M); n=0
        while t<looks and broke==0:
            j=np.random.randint(0,2*K) if n>=K else n; n+=1; q=known[j] if j<K else newtune(M)
            if j<K: seen[j]=t
            else: last=q
            t0=np.random.uniform(0,1e4)
            for k in range(1400): tune(q,t0+k,s,M); look(W,P,C,x,s,True,True,lam,eps,e,soft,spark,a,Px,v,N,M)
            sym(P,N); m=0.
            for k in range(400):
                look(W,P,C,x,s,False,True,lam,eps,e,soft,spark,a,Px,v,N,M)
                if k>=200:
                    for i in range(N): m+=x[i]*x[i]/N/200
            t+=1800
            if not (m<1e9): broke=float(t); break
            lo=min(lo,m); hi=max(hi,m); big=max(big,np.abs(W).max()); sure=max(sure,np.abs(P).max())
            if mk<marks.shape[0] and t>=marks[mk]:
                r=np.zeros((4,K));
                for i in range(K): r[0,i],r[1,i]=exam(W,P,C,x,known[i],par,N,M)
                z=np.zeros((4,8))
                for i in range(8): z[0,i],z[1,i]=exam(W,P,C,x,newtune(M),par,N,M); z[2,i],z[3,i]=quick(W,P,C,x,par,N,M)
                y=exam(W,P,C,x,last,par,N,M)
                out[l,mk,0]=r[0].mean(); out[l,mk,1]=r[1].mean(); out[l,mk,2]=z[0].mean(); out[l,mk,3]=np.median(z[2]); out[l,mk,4]=z[3].mean(); out[l,mk,5]=lo; out[l,mk,6]=hi; out[l,mk,7]=big; out[l,mk,8]=sure; out[l,mk,9]=y[0]; out[l,mk,10]=y[1]; out[l,mk,12]=r[1].min(); out[l,mk,13]=z[1].mean(); mk+=1; lo=9.; hi=0.
        out[l,:,11]=broke
def grown(B,N,seed):
    import torch; from core import Core
    c=Core(B,N,seed=seed,eps=.3/N,w=.2 if N<=32 else 1/N**.5)
    for t in range(max(6000,160*N)): c.look()
    W=(c.W/torch.linalg.svdvals(c.W).mean(1)[:,None,None]).double().cpu().numpy(); return np.ascontiguousarray(W)
if __name__=='__main__':
    days,lives,th=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]); N=int(sys.argv[4]) if len(sys.argv)>4 else 64; M=4; nb.set_num_threads(th); looks=int(days*86400/DT)
    marks=np.array([d for d in (.02,.25,1,7,30,90,180,365,730,1095) if d<=days+1e-9]); W0=grown(lives,N,40); r=np.random.default_rng(3); C0=np.stack([np.linalg.qr(r.normal(size=(N,M)))[0].T for _ in range(lives)]).copy()
    kinds=[(1-1e-6,1e-3),(1-1e-5,1e-3),(1.,1e-3),(1-1e-6,1e-5)]; pars=np.array([(kinds[l%len(kinds)][0],1e-3,.25,1.,kinds[l%len(kinds)][1]) for l in range(lives)]); out=np.full((lives,len(marks),14),np.nan)
    live(2000,marks[:0],W0,C0,pars,1,N,M,out[:,:0].copy()); t=time.time(); live(looks,(marks*86400/DT).astype(np.int64),W0,C0,pars,1,N,M,out); print(f'{days} days = {looks:,} looks each, {lives} lives, {time.time()-t:.0f} s')
    for k,(lam,sp) in enumerate(kinds):
        o=out[np.arange(lives)%len(kinds)==k]
        print(f'forgets 1/{0 if lam==1 else 1/(1-lam):.0f} per look, tremble {sp:g}: broke in {(o[:,0,11]>0).sum()} of {len(o)} lives {[round(v*DT/86400,2) for v in o[:,0,11] if v>0]}')
        for m,d in enumerate(marks):
            v=o[:,m]; f=lambda i:f'{np.nanmean(v[:,i]):.2f}'
            print(f'   day {d:<6g} familiar: wrong {f(0)} goes on {f(1)} (worst tune {np.nanmin(v[:,12]):.2f}) | brand new, never heard: wrong {f(2)} goes on {f(13)}, learnt in {np.nanmean(v[:,3]):.0f} looks, then goes on {f(4)} | last new one: wrong {f(9)} goes on {f(10)} | level {np.nanmin(v[:,5]):.3f}..{np.nanmax(v[:,6]):.3f} | biggest wire {np.nanmax(v[:,7]):.1f}, biggest sureness {np.nanmax(v[:,8]):.3g}',flush=True)
