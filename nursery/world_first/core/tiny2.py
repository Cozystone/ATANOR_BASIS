"""The core in a handful of bits, second try.  In tiny.py a third of all states never came back: once a direction of the wires is gone, the second line (which only multiplies the wires) can never bring it back.
The real core has a spark on the wires against exactly that.  Here the spark is a clock of R beats, no chance: every Q-th look one wire is nudged by one notch, wires in turn, up in one round and down in the next.
Every state it could ever be in, clock included, is walked.   python tiny2.py scan | full X M S E T Q
   y = W x / S rounded, held within -X..X ; both silent -> one gets a push of 1
   D = E W - y (y'W) ; every wire moves one notch toward D when |D| > T ; every Q-th look one wire is nudged"""
import numpy as np, numba as nb, sys, time
from tiny import rd,cl,dec,enc
@nb.njit(inline='always')
def nxt(x0,x1,a,b,c,d,r,X,M,S,E,T,Q):
    y0=cl(rd(a*x0+b*x1,S),X); y1=cl(rd(c*x0+d*x1,S),X)
    if y0==0 and y1==0: y0=1
    q0=y0*a+y1*c; q1=y0*b+y1*d
    A=E*a-y0*q0; B=E*b-y0*q1; C=E*c-y1*q0; D=E*d-y1*q1
    if abs(A)>T: a=cl(a+(1 if A>0 else -1),M)
    if abs(B)>T: b=cl(b+(1 if B>0 else -1),M)
    if abs(C)>T: c=cl(c+(1 if C>0 else -1),M)
    if abs(D)>T: d=cl(d+(1 if D>0 else -1),M)
    if r%Q==0:
        k=r//Q; g=1 if k<4 else -1; k%=4
        if k==0: a=cl(a+g,M)
        elif k==1: b=cl(b+g,M)
        elif k==2: d=cl(d+g,M)
        else: c=cl(c-g,M)
    r+=1
    if r==8*Q: r=0
    return y0,y1,a,b,c,d,r
@nb.njit
def walk(X,M,S,E,T,Q,cap):
    R=8*Q; n1=(2*X+1)**2*(2*M+1)**4; n=n1*R; end=np.zeros(n,nb.uint32); far=np.zeros(n,nb.uint16); path=np.empty(1<<22,nb.int64); info=np.zeros((cap,8)); k=0; worst=0
    for s0 in range(n):
        if end[s0]: continue
        L=0; s=s0
        while end[s]==0:
            end[s]=0xFFFFFFFF; path[L]=s; L+=1; x=dec(s//R,X,M); y=nxt(x[0],x[1],x[2],x[3],x[4],x[5],s%R,X,M,S,E,T,Q); s=enc(y[0],y[1],y[2],y[3],y[4],y[5],X,M)*R+y[6]
        if end[s]==0xFFFFFFFF:
            i=L-1
            while path[i]!=s: i-=1
            k+=1
            if k>=cap: return end[:1],far[:1],info,k,-1,n
            lev=0.; top=0; quiet=0; m0=0.; m1=0.; m01=0.; big=0
            for j in range(i,L):
                x=dec(path[j]//R,X,M); e=x[0]**2+x[1]**2; lev+=e; top=max(top,e); quiet+=(e<=1); m0+=x[0]**2; m1+=x[1]**2; m01+=x[0]*x[1]; big+=max(abs(x[2]),abs(x[3]),abs(x[4]),abs(x[5]))==M; end[path[j]]=k; far[path[j]]=0
            ln=L-i; tr=(m0+m1)/ln; det=(m0*m1-m01**2)/ln**2; low=tr/2-np.sqrt(max(0.,tr*tr/4-det))
            info[k,0]=ln; info[k,1]=lev/ln/2; info[k,2]=top/2; info[k,3]=quiet/ln; info[k,4]=big/ln; info[k,5]=low; info[k,6]=ln; L=i; base=0; who=k
        else: who=end[s]; base=far[s]
        for j in range(L-1,-1,-1):
            base=min(65535,base+1); end[path[j]]=who; far[path[j]]=base; info[who,6]+=1
        worst=max(worst,base)
    return end,far,info,k,worst,n
def tell(p,show=0,cap=400_000):
    X,M,S,E,T,Q=p; t=time.time(); end,far,I,k,worst,n=walk(X,M,S,E,T,Q,cap)
    if worst<0: return None
    I=I[1:k+1]; w=I[:,6]/n; e=I[:,1]/E; good=(e>.5)&(e<1.6)&(I[:,3]<.2)&(I[:,0]>2)&(I[:,5]>.1*E)
    r=dict(p=p,states=n,ends=k,healthy=float(w[good].sum()),all_good=bool(good.all()),lo=float(e.min()),hi=float(e.max()),lev=float((w*e).sum()),quiet=float(I[:,3].max()),low=float((I[:,5]/E).min()),worst=int(worst),long=int(I[:,0].max()),rail=float((w*I[:,4]).sum()))
    print(f'x +-{X} w +-{M}/{S} E {E} T {T} Q {Q} | states {n:,} ends {k:,} | healthy {r["healthy"]:.4%}{" ALL" if r["all_good"] else ""} | level/set {r["lev"]:.2f} ({r["lo"]:.2f}..{r["hi"]:.2f}) | weaker direction at least {r["low"]:.2f} | silent at most {r["quiet"]:.0%} | wires at the rail {r["rail"]:.0%} | farthest {worst} looks | longest ring {r["long"]} | {time.time()-t:.0f} s',flush=True)
    if show:
        for i in np.argsort(-w)[:show]: print(f'    holds {w[i]:.3%}: {I[i,0]:.0f} looks round, level/set {e[i]:.2f}, top {I[i,2]/E:.2f}, silent {I[i,3]:.0%}, weaker direction {I[i,5]/E:.2f}, healthy {bool(good[i])}')
        bad=np.where(~good)[0]
        for i in bad[np.argsort(-w[bad])][:show]: print(f'    BAD holds {w[i]:.4%}: {I[i,0]:.0f} looks round, level/set {e[i]:.2f}, silent {I[i,3]:.0%}, weaker direction {I[i,5]/E:.2f}')
    return r
if __name__=='__main__':
    if sys.argv[1]=='scan':
        import itertools
        me,of=int(sys.argv[2]),int(sys.argv[3]); jobs=[(X,M,S,max(1,round(f*X*X)),T,Q) for (X,M),f,Q in itertools.product(((3,3),(3,4),(3,5),(4,5)),(.25,.35,.45),(1,2,3,5)) for S in range(max(2,M//2),M+1) for T in (0,)]
        for i,p in enumerate(jobs):
            if i%of==me: tell(p)
    else: tell(tuple(int(v) for v in sys.argv[2:8]),show=6)
