"""Melodies: 8 notes of 3 looks each (3.2 s), out of 4 pitches, over and over.  Harder than mixed tones: the same note is followed by different ones in different tunes.
Fair question as before: heard once each, against never heard."""
import many2, many
from many2 import *
def inside(kind,B,N,seed):
    if kind!='grown': return old(kind,B,N,seed)
    c=Core(B,N,seed=seed,eps=.3/N,w=1/N**.5)
    for t in range(max(6000,160*N)): c.look()
    W=c.W.to(F); return W/torch.linalg.svdvals(W).mean(1)[:,None,None]
old=many.inside; many.inside=inside
if __name__=='__main__':
    from ninth import run
    for N,K in ((64,2),(64,4),(128,4),(256,4),(256,8),(256,16)):
        for kind in ('grown','usual'): run('melody',N,K,kind,B=16)
