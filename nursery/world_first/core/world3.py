"""As world2, with the two rates written per beat of the set level, so that a thrifty core does not also become a slow one:
   W <- W + eps (1 - |x|^2/(N e)) W + free (I - x x'/e) W"""
from world import *
import itertools, sys
class Thrift(Life):
    def look(c,tie,own,perm,wind=.02,learn=True):
        m=c.x[:,::2]; dq=.5*(m-c.q); c.q=c.q+dq
        f=torch.where(tie>=0,torch.gather(dq,1,tie.clamp_min(0)),0*c.th)*c.pull+wind*c.r(c.B,c.M)
        for k in range(4): c.vel=c.vel+.25*(-c.om**2*c.th-2*c.ze*c.om*c.vel+f); c.th=c.th+.25*c.vel
        s=c.vel*2; s=torch.where(own[:,None]>0,s,s[perm]); s=torch.tanh(s)
        y=torch.tanh(torch.einsum('bij,bj->bi',c.W,c.x)+torch.einsum('bij,bj->bi',c.V,s))+c.spark*c.r(c.B,c.N)
        up=c.eps*(1-(y*y).mean(1)/c.e); up=up.clamp_min(-.1)[:,None,None]; D=up*c.W
        if c.free: z=y/math.sqrt(c.e); D=D+c.free*(c.W-z[:,:,None]*torch.einsum('bi,bij->bj',z,c.W)[:,None,:])
        if learn: c.V=c.V+c.eta*(y-torch.einsum('bij,bj->bi',c.V,s))[:,:,None]*s[:,None,:]
        c.W=c.W+D; c.x=y; return dq.abs(),s
def story(kw,B=384,seed=0,show=True,T=1350,cls=Thrift):
    c=cls(B,seed=seed,**kw); perm=torch.arange(B,device=dev).roll(7); own=(torch.arange(B,device=dev)%2==0).to(F); o=own>0
    lim=torch.stack([torch.randperm(3,generator=torch.Generator().manual_seed(seed*1000+i)) for i in range(B)]).to(dev); none=torch.full((B,1),-1,device=dev); txt=[]; score=[]
    for name,j,T in (('free',None,900),('first',0,T),('second',1,T),('first again',0,T),('cut',None,T)):
        H=[]
        for t in range(T): a,s=c.look(none if j is None else lim[:,j:j+1],own,perm); H.append(a)
        H=torch.stack(H); A=[H[i*T//3:(i+1)*T//3].mean(0) for i in range(3)]
        if j is None: v=[a.sum(1) for a in A]; txt.append(f'{name}: amount {v[0][o].mean():.2f}>{v[1][o].mean():.2f}>{v[2][o].mean():.2f} (twin {v[2][~o].mean():.2f})')
        else: v=[torch.gather(a,1,lim[:,j:j+1])[:,0]/a.sum(1).clamp_min(1e-12) for a in A]; txt.append(f'{name}: '+'>'.join(f'{x[o].mean():.2f}' for x in v)+' (twin '+'>'.join(f'{x[~o].mean():.2f}' for x in v)+')'); score.append((v[2][o].mean()-v[2][~o].mean()).item())
    if show: print(' '.join(f'{k} {v:g}' for k,v in kw.items()),'| gain over twin',' '.join(f'{x:+.2f}' for x in score),'|',' | '.join(txt),flush=True)
    return score
if __name__=='__main__':
    for e,eps,free,eta in itertools.product((.04,.08),(.003,.01),(.0003,.001,.003),(.003,.01,.03)): story(dict(e=e,eps=eps,free=free,eta=eta))
