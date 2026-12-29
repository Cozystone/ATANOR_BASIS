"""The same core and world as world.py; only how much there is to spend (e) and how slowly it evens itself out (free) are turned."""
from world import *
def story(kw,B=384,seed=0,show=True,phases=(('free',None,900),('first',0,1350),('second',1,1350),('first again',0,1350),('cut',None,1350))):
    c=Life(B,seed=seed,**kw); perm=torch.arange(B,device=dev).roll(7); own=(torch.arange(B,device=dev)%2==0).to(F); o=own>0
    lim=torch.stack([torch.randperm(3,generator=torch.Generator().manual_seed(seed*1000+i)) for i in range(B)]).to(dev); none=torch.full((B,1),-1,device=dev); out={}; txt=[]
    for name,j,T in phases:
        H=[]
        for t in range(T): a,s=c.look(none if j is None else lim[:,j:j+1],own,perm); H.append(a)
        H=torch.stack(H); A=[H[i*T//3:(i+1)*T//3].mean(0) for i in range(3)]
        if j is None: v=[a.sum(1) for a in A]; txt.append(f'{name}: amount {v[0][o].mean():.2f}>{v[1][o].mean():.2f}>{v[2][o].mean():.2f}')
        else: v=[torch.gather(a,1,lim[:,j:j+1])[:,0]/a.sum(1).clamp_min(1e-12) for a in A]; txt.append(f'{name}: '+'>'.join(f'{x[o].mean():.2f}' for x in v)+' (twin '+'>'.join(f'{x[~o].mean():.2f}' for x in v)+')')
        out[name]=v
    if show: print(kw,'|',' | '.join(txt),flush=True)
    return out
if __name__=='__main__':
    for e in (.25,.1,.04,.015):
        for free in (3e-4,1e-3,3e-3): story(dict(e=e,free=free))
    for eta in (.003,.03): story(dict(e=.04,free=1e-3,eta=eta))
    for eps in (.003,.03): story(dict(e=.04,free=1e-3,eps=eps))
