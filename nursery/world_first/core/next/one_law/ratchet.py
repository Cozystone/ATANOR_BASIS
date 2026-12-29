"""The short proof in numbers : ONE place, its state x always the same.  d = habit of the right limb, five other limbs without habit, tremble .35, bar .6, gain .1.
drift by the formula  gain (1-(1-P)^(T-1)) (E[a | answered] - d)   against the plain simulation of single visits ; and how many visits until the place is passed 95 times in 100."""
import numpy as np
r=np.random.default_rng(1); sg=.35; th=.6; g=.1; n=400000
def tries(d,n): a=r.normal(0,sg,(n,6)); a[:,0]+=d; h=np.abs(a); return a, (h[:,0]>th)&(h[:,0]>=h[:,1:].max(1))
print(' d     P(one look)  E[a|answered]-d | drift T=1,2,3 by the formula | drift T=1,2,3 simulated')
for d in (0,.1,.2,.4,.6,.8,1.,1.25,1.5):
    a,ok=tries(d,n); P=ok.mean(); up=a[ok,0].mean()-d; F=[g*(1-(1-P)**(T-1))*up for T in (1,2,3)]; Q=[]
    for T in (1,2,3):
        a=np.empty((n,T)); ok=np.empty((n,T),bool)
        for t in range(T): x,o=tries(d,n); a[:,t]=x[:,0]; ok[:,t]=o
        first=np.where(ok.any(1),ok.argmax(1),T-1); Q.append(g*(a[np.arange(n),first].mean()-d))
    print('%.2f   %.3f        %+.3f          | %+.4f %+.4f %+.4f      | %+.4f %+.4f %+.4f'%(d,P,up,*F,*Q))
for T in (1,2,3,4,6):
    V=[]
    for k in range(400):
        d=np.zeros(6); v=0; w=[]
        while v<6000:
            v+=1; hit=False
            for t in range(T):
                q=np.sqrt((d*d).sum()); a=d*min(1,1.5/max(q,1e-9))+sg*r.normal(size=6); h=np.abs(a)
                if h[0]>th and h[0]>=h[1:].max(): hit=True; break
            d+=g*(a-d); w.append(hit)
            if len(w)>=40 and np.mean(w[-40:])>=.95: break
        V.append(v)
    V=np.array(V); print('T=%d : visits until a place is passed 95 of 100 times : middle %d, slowest tenth %d, never within 6000 visits : %d of 400'%(T,np.median(V),np.quantile(V,.9),(V>=6000).sum()))
