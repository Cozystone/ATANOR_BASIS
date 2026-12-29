"""The fair question for many2: after eight tunes heard once each, how does it do on a NINTH it never heard?  (the general part) against the eight (general part + memory of just that tune)"""
from many2 import *
def run(what,N,K,kind,hear=1500,B=32,M=4,seed=0,**kw):
    S=tunes(what,B,K+4,M,max(hear,200),seed+1); c=Sure(B,N,M,kind,seed=seed,**kw); base=exam(c,S)
    for k in range(K):
        for t in range(hear): c.look(S[k,t])
        for t in range(300): c.look(None)
    a=exam(c,S); o,n=a[:K],a[K:]; f=lambda v:' '.join(f'{x:.2f}' for x in v)
    print(f'{what} N {N} {kind} hears {K} | newborn: wrong {base[:,1].mean():.2f}, goes on {base[:,3].mean():.2f} | heard once: wrong 0-2 s {o[:,0].mean():.2f}, 2-6 s {o[:,1].mean():.3f}, goes on {o[:,3].mean():.2f} [{f(o[:,3])}] | NEVER heard: wrong 0-2 s {n[:,0].mean():.2f}, 2-6 s {n[:,1].mean():.3f}, goes on {n[:,3].mean():.2f} [{f(n[:,3])}]',flush=True)
if __name__=='__main__':
    for K in (2,4,8,12,16): run('chord',64,K,'grown')
    for K in (8,16,32): run('chord',128,K,'grown')
