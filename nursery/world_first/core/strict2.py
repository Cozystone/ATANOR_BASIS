"""Step 2, the one strict reading.  Fixed before looking, 2026-12-29 09:08 Korean time, on births never used while choosing (1001-1008, 32 lives each, 256 lives):
one unbroken life of a 64-cell loop hears eight tunes once each, 200 s apiece.
  A  goes on by itself: mean over the eight >= .60, and no birth below .50           (chosen on birth 0: .74)
  B  a tune it never heard: goes on <= .30 ; and A - B >= .35
  C  after an hour of its own running, at least nine tenths of A is left
  D  in every single life the level stays within .15 .. .40 (set .25) and nothing breaks
  E  the oldest tune keeps at least eight tenths of the newest one's"""
import many, many2
from melody import inside
from many2 import *
if __name__=='__main__':
    K,M,B,N=8,4,32,64; R=[]
    for seed in range(1001,1009):
        S=tunes('chord',B,K+4,M,1500,seed); c=Sure(B,N,M,'grown',seed=seed); new=exam(c,S)
        for k in range(K):
            for t in range(1500): c.look(S[k,t])
            for t in range(300): c.look(None)
        a=exam(c,S); lo,hi=9.,0.
        for t in range(27000):
            c.look(None)
            if t%200==199: m=(c.x*c.x).mean(1); lo=min(lo,m.min().item()); hi=max(hi,m.max().item())
        b=exam(c,S); R.append((a[:K,3].mean(),a[K:,3].mean(),b[:K,3].mean(),lo,hi,a[0,3],a[K-1,3],new[:,3].mean(),a[:K,1].mean(),a[K:,1].mean()))
        print(seed,' '.join(f'{float(x):.3f}' for x in R[-1]),flush=True)
    R=torch.tensor([[float(x) for x in r] for r in R]); m=R.mean(0)
    print(f'goes on: heard {m[0]:.3f} (births {R[:,0].min():.2f}..{R[:,0].max():.2f}), never heard {m[1]:.3f}, newborn {m[7]:.3f}, after an hour {m[2]:.3f}; first tune {m[5]:.2f}, last {m[6]:.2f}; wrong: heard {m[8]:.3f}, never heard {m[9]:.3f}; level {R[:,3].min():.3f}..{R[:,4].max():.3f}')
    print('A',bool(m[0]>=.6 and R[:,0].min()>=.5),'B',bool(m[1]<=.3 and m[0]-m[1]>=.35),'C',bool(m[2]>=.9*m[0]),'D',bool(R[:,3].min()>=.15 and R[:,4].max()<=.4 and torch.isfinite(R).all()),'E',bool(m[5]>=.8*m[6]))
