"""As world3, but the way back is different.  Before: "what I keep doing when that is felt, that feeling calls up again" (V) - it confirms itself, so an old habit never dies.
Now the loop learns what its own doing brings about (G: s ~ G p, corrected by the world every time) and the answer of the world goes back to the very place that caused it (kappa G' s).
When the string moves to another limb the world itself refutes the old G.  No reward, nothing is called good."""
from world import *
import itertools, sys
class Cause(Life):
    def __init__(c,B,kappa=.5,rls=0.,**kw):
        super().__init__(B,**kw); c.kappa=kappa; c.G=torch.zeros(B,c.M,c.N,device=dev,dtype=F); c.rls=rls
        if rls: c.P=(torch.eye(c.N,device=dev,dtype=F)*10/c.e).expand(B,c.N,c.N).clone()
    def look(c,tie,own,perm,wind=.02,learn=True):
        m=c.x[:,::2]; dq=.5*(m-c.q); c.q=c.q+dq
        f=torch.where(tie>=0,torch.gather(dq,1,tie.clamp_min(0)),0*c.th)*c.pull+wind*c.r(c.B,c.M)
        for k in range(4): c.vel=c.vel+.25*(-c.om**2*c.th-2*c.ze*c.om*c.vel+f); c.th=c.th+.25*c.vel
        s=c.vel*2; s=torch.where(own[:,None]>0,s,s[perm]); s=torch.tanh(s)
        p=torch.einsum('bij,bj->bi',c.W,c.x); err=s-torch.einsum('bmn,bn->bm',c.G,p)
        y=torch.tanh(p+c.kappa*torch.einsum('bmn,bm->bn',c.G,s))+c.spark*c.r(c.B,c.N)
        if learn:
            if c.rls: Pp=torch.einsum('bij,bj->bi',c.P,p); k=Pp/(c.rls+(p*Pp).sum(1,keepdim=True)); c.G=c.G+err[:,:,None]*k[:,None,:]; c.P=(c.P-k[:,:,None]*Pp[:,None,:])/c.rls
            else: c.G=c.G+c.eta*(err/((p*p).sum(1,keepdim=True)+.1*c.N*c.e))[:,:,None]*p[:,None,:]
        up=c.eps*(1-(y*y).mean(1)/c.e); up=up.clamp_min(-.1)[:,None,None]; D=up*c.W
        if c.free: z=y/math.sqrt(c.e); D=D+c.free*(c.W-z[:,:,None]*torch.einsum('bi,bij->bj',z,c.W)[:,None,:])
        c.W=c.W+D; c.x=y; return dq.abs(),s
if __name__=='__main__':
    import world3
    for e,free,kw in itertools.product((.04,.015),(0.,1e-4,1e-3),(dict(eta=.03),dict(eta=.3),dict(rls=.99),dict(rls=.999))):
        for kappa in (.1,.3,1.): world3.story(dict(e=e,eps=.01,free=free,kappa=kappa,**kw),B=192,cls=Cause)
