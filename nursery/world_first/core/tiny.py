"""The core in a handful of bits: two cells, four wires, whole numbers only, no chance anywhere.  Being finite, EVERY state it could ever be in is walked:
from each of them, where does it end, and is that end a healthy loop?   python tiny.py [scan|full X M S E T kind]
   y  = W x / S, rounded, held within -X..X ; if both cells fall silent, one gets a push of 1            (the spark)
   D  = E W - y (y'W)                                                                                    (the same second line as the core)
   kind 0: every wire moves one notch toward D when |D| > T ;  kind 1: only the wire that is most off moves one notch"""
import numpy as np, numba as nb, sys, time
@nb.njit(inline='always')
def rd(a,s): return (2*a+s)//(2*s) if a>=0 else -((-2*a+s)//(2*s))
@nb.njit(inline='always')
def cl(a,m): return m if a>m else (-m if a<-m else a)
@nb.njit(inline='always')
def nxt(x0,x1,a,b,c,d,X,M,S,E,T,kind):
    y0=cl(rd(a*x0+b*x1,S),X); y1=cl(rd(c*x0+d*x1,S),X)
    if y0==0 and y1==0: y0=1
    q0=y0*a+y1*c; q1=y0*b+y1*d
    A=E*a-y0*q0; B=E*b-y0*q1; C=E*c-y1*q0; D=E*d-y1*q1
    if kind==0:
        if abs(A)>T: a=cl(a+(1 if A>0 else -1),M)
        if abs(B)>T: b=cl(b+(1 if B>0 else -1),M)
        if abs(C)>T: c=cl(c+(1 if C>0 else -1),M)
        if abs(D)>T: d=cl(d+(1 if D>0 else -1),M)
    else:
        m=max(abs(A),abs(B),abs(C),abs(D))
        if m>T:
            if abs(A)==m: a=cl(a+(1 if A>0 else -1),M)
            elif abs(D)==m: d=cl(d+(1 if D>0 else -1),M)
            elif abs(B)==m: b=cl(b+(1 if B>0 else -1),M)
            else: c=cl(c+(1 if C>0 else -1),M)
    if a==0 and b==0 and c==0 and d==0: a=1
    return y0,y1,a,b,c,d
@nb.njit
def dec(s,X,M):
    p=2*M+1; r=2*X+1; d=s%p-M; s//=p; c=s%p-M; s//=p; b=s%p-M; s//=p; a=s%p-M; s//=p; return s//r-X,s%r-X,a,b,c,d
@nb.njit
def enc(x0,x1,a,b,c,d,X,M):
    p=2*M+1; r=2*X+1; return ((((( (x0+X)*r+x1+X)*p+a+M)*p+b+M)*p+c+M)*p+d+M)
@nb.njit
def walk(X,M,S,E,T,kind,cap):
    """every state: which end it falls into, and after how many looks"""
    n=(2*X+1)**2*(2*M+1)**4; end=np.zeros(n,nb.uint32); far=np.zeros(n,nb.uint16); path=np.empty(1<<22,nb.int64)
    info=np.zeros((cap,8)); k=0; worst=0
    for s0 in range(n):
        if end[s0]: continue
        L=0; s=s0
        while end[s]==0:
            end[s]=0xFFFFFFFF; path[L]=s; L+=1
            x=dec(s,X,M); y=nxt(x[0],x[1],x[2],x[3],x[4],x[5],X,M,S,E,T,kind); s=enc(y[0],y[1],y[2],y[3],y[4],y[5],X,M)
        if end[s]==0xFFFFFFFF:                                    # a new ring of states
            i=L-1
            while path[i]!=s: i-=1
            k+=1
            if k>=cap: return end[:1],far[:1],info,k,-1,n
            lev=0.; top=0; quiet=0; w0=-1; moved=0; dirs=0; m0=0.; m1=0.; m01=0.
            for j in range(i,L):
                x=dec(path[j],X,M); e=x[0]**2+x[1]**2; lev+=e; top=max(top,e); quiet+=(e<=1); w=path[j]%(2*M+1)**4; moved+=(w!=w0) if w0>=0 else 0; w0=w
                m0+=x[0]**2; m1+=x[1]**2; m01+=x[0]*x[1]; end[path[j]]=k; far[path[j]]=0
            ln=L-i; tr=(m0+m1)/ln; det=(m0*m1-m01**2)/ln**2; low=tr/2-np.sqrt(max(0.,tr*tr/4-det))
            info[k,0]=ln; info[k,1]=lev/ln/2; info[k,2]=top/2; info[k,3]=quiet/ln; info[k,4]=moved/max(1,ln-1); info[k,5]=low; info[k,6]=ln; L=i; base=0; who=k
        else: who=end[s]; base=far[s]
        for j in range(L-1,-1,-1):
            base=min(65535,base+1); end[path[j]]=who; far[path[j]]=base; info[who,6]+=1
        worst=max(worst,base)
    return end,far,info,k,worst,n
def tell(p,show=0,cap=2_000_000):
    X,M,S,E,T,kind=p; t=time.time(); end,far,I,k,worst,n=walk(X,M,S,E,T,kind,cap)
    if worst<0: print(p,'more ends than',cap); return None
    I=I[1:k+1]; w=I[:,6]/n; e=I[:,1]/E; good=(e>.5)&(e<1.6)&(I[:,3]<.2)&(I[:,0]>2)&(I[:,5]>.1*E)
    r=dict(p=p,states=n,ends=k,healthy=float(w[good].sum()),all_good=bool(good.all()),level=(float((w*e).sum()),float(e.min()),float(e.max())),longest=int(I[:,0].max()),rewriting=float((w*I[:,4]).sum()),worst=int(worst),sec=time.time()-t)
    print(f'x +-{X} w +-{M}/{S} E {E} T {T} kind {kind} | states {n:,} ends {k:,} | healthy ends hold {r["healthy"]:.4%} of all states{" ALL" if r["all_good"] else ""} | level/set {r["level"][0]:.2f} ({r["level"][1]:.2f}..{r["level"][2]:.2f}) | ring lengths {I[:,0].min():.0f}..{r["longest"]} | looks in which a wire changes {r["rewriting"]:.0%} | farthest {worst} looks | {r["sec"]:.0f} s',flush=True)
    if show:
        o=np.argsort(-w)[:show]
        for i in o: print(f'    holds {w[i]:.3%}: {I[i,0]:.0f} looks round, level/set {e[i]:.2f}, top {I[i,2]/E:.2f}, silent {I[i,3]:.0%}, wires change {I[i,4]:.0%}, weaker direction {I[i,5]/E:.2f}, healthy {bool(good[i])}')
        bad=np.where(~good)[0]
        for i in bad[np.argsort(-w[bad])][:show]: print(f'    BAD holds {w[i]:.4%}: {I[i,0]:.0f} looks round, level/set {e[i]:.2f}, silent {I[i,3]:.0%}, weaker direction {I[i,5]/E:.2f}')
    return r
if __name__=='__main__':
    if sys.argv[1]=='scan':
        best=[]
        for X,M in ((3,3),(3,5),(4,5),(5,5),(7,5),(5,7)):
            for S in range(max(2,M//2),M+1):
                for f in (.2,.3,.4):
                    E=max(1,round(f*X*X))
                    for T in (0,E,2*E,4*E):
                        for kind in (0,1):
                            r=tell((X,M,S,E,T,kind));
                            if r: best.append(r)
        print('\nBEST'); best.sort(key=lambda r:(-r['all_good'],-r['healthy'],r['states']))
        for r in best[:25]: print(r['p'],f"states {r['states']:,} healthy {r['healthy']:.4%} all {r['all_good']} level {r['level'][0]:.2f} ({r['level'][1]:.2f}..{r['level'][2]:.2f}) rewriting {r['rewriting']:.0%} worst {r['worst']} longest {r['longest']}")
    else: tell(tuple(int(v) for v in sys.argv[2:8]),show=8)
