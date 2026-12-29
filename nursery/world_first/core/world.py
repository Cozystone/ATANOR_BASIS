"""The core put into a body and a world, with no reward and nobody telling it what is good.
Three limbs, two cells each (a limb's own little loop).  A mobile hangs on one limb by a string; its swing is felt (s).  Lines:
   x <- tanh( W x + V s )                         own doing + what the world sends back
   W <- W + eps (e - |x|^2/N) W + free (e I - x x') W        one shared level; a little of every direction kept alive
   V <- V + eta (x - V s) s' / |s|^2               what I keep doing when that is felt, that feeling will call up again  (circular reaction, Baldwin 1894, Piaget)
Asked: does its doing gather in the limb that moves the world?  Twin: feels the swing of ANOTHER life's mobile."""
import torch, math, sys
from core import dev,F,DT
class Life:
    def __init__(c,B,L=3,M=1,seed=0,e=.25,eps=.01,free=3e-4,eta=.01,spark=1e-3,per=(8,20),mob=(8,20),pull=1.,keep=0.):
        c.g=torch.Generator(dev).manual_seed(seed); c.B,c.L,c.M,c.e,c.eps,c.free,c.eta,c.spark,c.pull=B,L,M,e,eps,free,eta,spark,pull; N=c.N=2*L
        u=lambda a,b,*n:torch.exp(torch.empty(*n,device=dev,dtype=F).uniform_(math.log(a),math.log(b),generator=c.g))
        th=2*math.pi/u(*per,B,L); W=torch.zeros(B,N,N,device=dev,dtype=F)
        for l in range(L): a,b=2*l,2*l+1; W[:,a,a]=W[:,b,b]=torch.cos(th[:,l]); W[:,a,b]=-torch.sin(th[:,l]); W[:,b,a]=torch.sin(th[:,l])
        c.W=W*1.1+.02*c.r(B,N,N); c.V=torch.zeros(B,N,M,device=dev,dtype=F); c.x=.3*c.r(B,N)
        c.om=2*math.pi/u(*mob,B,M); c.ze=u(.03,.15,B,M); c.th=torch.zeros(B,M,device=dev,dtype=F); c.vel=torch.zeros(B,M,device=dev,dtype=F); c.q=torch.zeros(B,L,device=dev,dtype=F)
        c.on=torch.ones(B,device=dev,dtype=F)
    def r(c,*n): return torch.randn(*n,generator=c.g,device=dev,dtype=F)
    def look(c,tie,own,perm,wind=.02,learn=True):
        """tie (B,M): the limb each mobile hangs on (-1 none); own (B): 1 feels its own mobile, 0 another life's (perm)"""
        m=c.x[:,::2]; dq=.5*(m-c.q); c.q=c.q+dq                                     # the limb follows what is meant, a little late
        f=torch.where(tie>=0,torch.gather(dq,1,tie.clamp_min(0)),0*c.th)*c.pull+wind*c.r(c.B,c.M)
        for k in range(4): c.vel=c.vel+.25*(-c.om**2*c.th-2*c.ze*c.om*c.vel+f); c.th=c.th+.25*c.vel
        s=c.vel*2; s=torch.where(own[:,None]>0,s,s[perm]); s=torch.tanh(s)
        y=torch.tanh(torch.einsum('bij,bj->bi',c.W,c.x)+torch.einsum('bij,bj->bi',c.V,s))+c.spark*c.r(c.B,c.N)
        q=c.eps*(c.e-(y*y).mean(1))[:,None,None]; D=q*c.W
        if c.free: D=D+c.free*(c.e*c.W-y[:,:,None]*torch.einsum('bi,bij->bj',y,c.W)[:,None,:])
        if learn: c.V=c.V+c.eta*(y-torch.einsum('bij,bj->bi',c.V,s))[:,:,None]*s[:,None,:]
        c.W=c.W+D; c.x=y; return dq.abs(),s
if __name__=='__main__':
    B=512; perm=torch.arange(B,device=dev).roll(7)
    for kw in (dict(),dict(eta=.003),dict(eta=.03),dict(free=0.),dict(free=1e-3),dict(eps=.03),dict(eta=0.),dict(pull=2.)):
        c=Life(B,**kw); g=torch.Generator(dev).manual_seed(1); lim=torch.stack([torch.randperm(3,generator=torch.Generator().manual_seed(i)) for i in range(B)]).to(dev); own=(torch.arange(B,device=dev)%2==0).to(F)
        none=torch.full((B,1),-1,device=dev); out=[]
        for name,tie,T in (('free',none,450),('first limb',lim[:,:1],1800),('second limb',lim[:,1:2],1800),('cut',none,1800),('first again',lim[:,:1],1800)):
            H=[]
            for t in range(T): a,s=c.look(tie,own,perm); H.append(a)
            H=torch.stack(H); k=T//4; w=lambda A:A.mean(0)
            sh=lambda A,j:(torch.gather(w(A),1,lim[:,j:j+1])[:,0]/w(A).sum(1)); early,late=H[:k],H[-k:]
            j={'first limb':0,'second limb':1,'first again':0}.get(name,None)
            if j is None: out.append(f'{name}: amount {w(late).mean():.3f}')
            else: e1,e2=sh(early,j),sh(late,j); o=own>0; out.append(f'{name}: share {e1[o].mean():.2f}->{e2[o].mean():.2f} (twin {e1[~o].mean():.2f}->{e2[~o].mean():.2f})')
        print(kw,'|',' | '.join(out),flush=True)
