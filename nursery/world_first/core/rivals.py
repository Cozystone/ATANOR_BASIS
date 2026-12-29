"""The same exam as strict2.py for four insides with the same way of learning: grown before birth by the bare core; a plain random turn; the usual random reservoir; and a TAPE (what was heard is only shifted along, 16 looks per sense) - the mindless one."""
import many, many2, sys
from melody import inside
from many2 import *
def run(kind,seeds,K=8,M=4,B=32,N=64,**kw):
    R=[]
    for seed in seeds:
        S=tunes('chord',B,K+4,M,1500,seed); c=Sure(B,N,M,kind,seed=seed,**kw); new=exam(c,S)
        for k in range(K):
            for t in range(1500): c.look(S[k,t])
            for t in range(300): c.look(None)
        a=exam(c,S); lo,hi=9.,0.
        for t in range(27000):
            c.look(None)
            if t%200==199: m=(c.x*c.x).mean(1); lo=min(lo,m.min().item()); hi=max(hi,m.max().item())
        b=exam(c,S); R.append((a[:K,3].mean(),a[K:,3].mean(),b[:K,3].mean(),lo,hi,a[0,3],a[K-1,3],new[:,3].mean(),a[:K,1].mean(),a[K:,1].mean(),b[K:,3].mean()))
    R=torch.tensor([[float(x) for x in r] for r in R]); m=R.mean(0)
    print(f'{kind:6s} N {N} heard {K} | goes on: heard {m[0]:.3f} ({R[:,0].min():.2f}..{R[:,0].max():.2f}), never heard {m[1]:.3f}, newborn {m[7]:.3f}, after an hour alone {m[2]:.3f} (never heard {m[10]:.3f}); first tune {m[5]:.2f}, last {m[6]:.2f} | wrong: heard {m[8]:.3f}, never heard {m[9]:.3f} | level {R[:,3].min():.3f}..{R[:,4].max():.3f}',flush=True)
if __name__=='__main__':
    for K in (8,12):
        for kind in ('grown','turn','usual','tape'): run(kind,range(1101,1104),K=K)
