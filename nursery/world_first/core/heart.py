"""The smallest loop: one cell that feeds itself.  Three numbers: how lively it is now (x), how tired it is (r), how strongly it
answers itself (G).  Nothing comes in from outside.
   x <- tanh(G x - b r)          what it did makes it do the next; tiredness pulls the other way
   r <- r + (x - r)/tr           tiredness follows what it does
   ln G <- ln G + eps (e - x^2)  too quiet: answers itself more strongly; too lively: less.  (integral control, as in the body)
Family: heart pacemaker cells, FitzHugh-Nagumo, spinal cord of the chick embryo (Tabak 2000), homeostatic scaling (Turrigiano 1998)."""
import numpy as np, numba as nb, sys, time
@nb.njit(cache=True)
def burn(T,x,r,l,b,tr,eps,e,push,p0,p1,rec,every):
    # push: a constant shove from outside between looks p0 and p1
    lo=hi=l; m=0.; mx=0.; quiet=0; longest=0; k=0; beats=0; last=x
    for t in range(T):
        xn=np.tanh(np.exp(l)*x-b*r+(push if p0<=t<p1 else 0.))
        r+=(x-r)/tr; l+=eps*(e-x*x); 
        if xn>0 and x<=0: beats+=1
        x=xn; m+=x*x; mx=max(mx,abs(x)); lo=min(lo,l); hi=max(hi,l)
        if abs(x)<1e-3: quiet+=1; longest=max(longest,quiet)
        else: quiet=0
        if t%every==0 and k<len(rec): rec[k,0]=x; rec[k,1]=r; rec[k,2]=l; k+=1
    return x,r,l,m/T,mx,lo,hi,longest,beats
if __name__=='__main__':
    print('one cell, from a spark of 1e-30; b=1')
    for tr,eps,e in ((10,.01,.1),(10,.01,.25),(10,.05,.25),(30,.01,.25),(10,.01,.5),(3,.01,.25),(10,.001,.25)):
        rec=np.zeros((1,3)); T=2_000_000
        for l0 in (-3.,0.,3.):
            x,r,l,m,mx,lo,hi,q,bt=burn(T,1e-30,0.,l0,1.,tr,eps,e,0.,0,0,rec,10**9)
            print(f'tr {tr:3d} eps {eps:.3f} set {e:.2f} start gain {np.exp(l0):6.2f} | mean square {m:.4f} most {mx:.3f} gain now {np.exp(l):.3f} (from {np.exp(lo):.3f} to {np.exp(hi):.3g}) longest quiet {q} one beat every {T/max(bt,1):.1f} looks')
