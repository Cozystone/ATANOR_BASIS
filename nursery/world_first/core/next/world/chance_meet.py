# how often does a hand that goes some other way meet a thing by chance?  hand = another tune of the same loudness, or white strokes
import numpy as np
rng=np.random.default_rng(2001); TAU=2*np.pi
def way(J):
    f=TAU*np.exp(np.log(1/24.)+rng.random(J)*(np.log(1/5.)-np.log(1/24.))); c=rng.normal(size=(J,4)); s=rng.normal(size=(J,4)); p=.5/np.sqrt((c**2+s**2).sum()/8); return f,c*p,s*p
def go(q,T):
    t=np.arange(T)[:,None]; f,c,s=q; return np.cos(t*f)@c+np.sin(t*f)@s
T=4000; JJ=[1,2,3,4,6,8]
for tau in (1,2,3,4,6,8):
    for thr in (1.5,2.0,3.0):
        n=0; looks=0; long=0; L=[]
        for rep in range(150):
            A=go(way(JJ[rep%6]),T); H=go(way(JJ[rng.integers(6)]),T)
            p=(A**2).sum(1); e=((A-H)**2).sum(1); a=b=1.; run=0
            for t in range(T):
                a+=(p[t]-a)/tau; b+=(e[t]-b)/tau
                if a>thr*b: run+=1
                elif run: L.append(run); run=0
            looks+=T
        L=np.array(L); print('tau %d a>%.1fe : meetings per 1000 looks per thing %.2f, longest %s, share lasting 12+ %.3f 24+ %.3f'%(tau,thr,1000*len(L)/looks,L.max() if len(L) else 0,(L>=12).mean() if len(L) else 0,(L>=24).mean() if len(L) else 0))
