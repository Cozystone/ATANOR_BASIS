"""As many.py, with one change in how the wires learn: a direction already much lived in is corrected little, a strange one much
   k = P x_old / (lam + x_old' P x_old) ;  W <- W + (x - p) k' ;  P <- (P - k x_old' P)/lam          (Gauss; recursive least squares; FORCE, Sussillo & Abbott 2009; close to OWM, Zeng 2019)
P is one more table of the size of the wires: how sure it is in each direction.  No places, no copies, no list of what was heard.
And the squash is a soft one, so that the shared level has something to lean on (hard limit + integral control swings for ever)."""
from many import *
class Sure(Loop):
    def __init__(c,*a,lam=1.,delta=1e-2,soft=1.,**k):
        super().__init__(*a,**k); c.lam,c.soft=lam,soft; c.P=(torch.eye(c.N,device=dev,dtype=F)/(delta*c.N*c.e)).expand(c.B,c.N,c.N).clone()
    def squash(c,a): return a if not c.soft else a*(math.sqrt(1+c.e/c.soft)/torch.sqrt(1+(a*a).mean(1,keepdim=True)/c.soft))
    def look(c,s=None,learn=True):
        a=torch.einsum('bij,bj->bi',c.W,c.x); p=c.squash(a); said=torch.einsum('bmn,bn->bm',c.C,p); y=p
        if s is not None:
            v=torch.einsum('bmn,bm->bn',c.C,s-said); y=p+v
            if learn:
                Px=torch.einsum('bij,bj->bi',c.P,c.x); k=Px/(c.lam+(c.x*Px).sum(1,keepdim=True)); c.W=c.W+v[:,:,None]*k[:,None,:]; c.P=(c.P-k[:,:,None]*Px[:,None,:])/c.lam
        elif learn and c.eps: c.W=c.W*(1+c.eps*(1-(p*p).mean(1)/c.e))[:,None,None]
        c.x=y+c.spark*torch.randn(c.B,c.N,generator=c.g,device=dev,dtype=F); return said
    def copy(c): d=object.__new__(Sure); d.__dict__.update({k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.__dict__.items()}); return d
def life(what,N,K,HEAR,kind,B=32,M=4,seed=0,hour=True,**kw):
    S=tunes(what,B,K,M,max(HEAR,200),seed+1); fmt=lambda v:' '.join(f'{x:.2f}' for x in v); c=Sure(B,N,M,kind,seed=seed,**kw); base=exam(c,S); t0=time.time()
    for k in range(K):
        for t in range(HEAR): c.look(S[k,t])
        for t in range(300): c.look(None)
        if k==0: first=exam(c,S)[0]
    a=exam(c,S); txt=''
    if hour:
        for t in range(27000): c.look(None)
        b=exam(c,S); L=(c.x*c.x).mean(1); txt=f' | an hour of its own running: wrong {b[:,1].mean():.2f}, goes on {b[:,3].mean():.2f} [{fmt(b[:,3])}], level {L.min():.3f}..{L.max():.3f}'
    print(f'{what} N {N} K {K} {kind} {kw} | wrong at 2-6 s: never heard {base[:,1].mean():.2f}, first just after {first[1]:.2f}, all in order [{fmt(a[:,1])}] | goes on by itself: never {base[:,3].mean():.2f}, first just after {first[3]:.2f}, all [{fmt(a[:,3])}]{txt} | biggest wire {torch.linalg.matrix_norm(c.W,2).max():.1f} | {time.time()-t0:.0f} s',flush=True); return c,S
if __name__=='__main__':
    for kind in ('grown','usual'):
        for kw in (dict(),dict(lam=.9999),dict(soft=0.),dict(delta=1e-4)): life('chord',64,8,1500,kind,**kw)
    life('melody',256,8,1500,'grown'); life('melody',256,8,1500,'usual')
