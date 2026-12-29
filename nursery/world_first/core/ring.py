"""The core, in three lines, the same for one cell or many:
   x <- tanh( W (x + u) - r )            what it did (and what comes in, u) makes what it does next; tiredness pulls back
   r <- r + (x - r)/tr                   tiredness
   W <- W + eps (e I - x x') W           too quiet: wires grow; too lively: they shrink; two cells doing the same: pushed apart
Why it can neither die nor overheat: sum the last line over a long time.  As long as W stays finite, the average of x x' must be e I:
every direction is alive, at the set level, whatever comes in.  (integral control, one per pair of cells)
Family: integral feedback / homeostatic scaling (Turrigiano 1998), anti-Hebbian decorrelation (Foldiak 1990), EASI (Cardoso & Laheld 1996),
inhibitory plasticity (Vogels 2011), half-centre rhythm (Brown 1911), gain clamping in a laser."""
import torch, sys
dev='cuda'; F=torch.float64
def new(B,N,seed=0,spark=1e-3,w=.2,g0=1.):
    g=torch.Generator(dev).manual_seed(seed); f=lambda *s:torch.randn(*s,generator=g,device=dev,dtype=F)
    return dict(x=spark*f(B,N),r=torch.zeros(B,N,device=dev,dtype=F),W=g0*(torch.eye(N,device=dev,dtype=F)+w*f(B,N,N)))
def look(s,tr=10.,eps=.01,e=.25,u=None,law='white',al=1.):
    x,r,W=s['x'],s['r'],s['W']; h=x if u is None else x+u
    y=x+al*(torch.tanh((W@h[:,:,None])[:,:,0]-r)-x); s['r']=r+(x-r)/tr
    if law=='white': s['W']=W+eps*(e*W-y[:,:,None]*(y[:,None,:]@W))
    elif law=='cell': s['W']=W+eps*(e-y*y)[:,:,None]*W              # each cell keeps only its own level
    elif law=='hebb': s['W']=W+eps*(e*W-y[:,:,None]*(y[:,None,:]@W))+.0*W
    s['x']=y; return s
def lyap(s,T,**k):
    a={i:v.clone() for i,v in s.items()}; c={i:v.clone() for i,v in s.items()}; d0=1e-6; c['x']=c['x']+d0*torch.nn.functional.normalize(torch.randn_like(c['x']),dim=1); L=0.
    for t in range(T):
        a=look(a,**k); c=look(c,**k); d=sum(((c[i]-a[i])**2).flatten(1).sum(1) for i in s).sqrt().clamp_min(1e-300); q=d0/d; L=L-torch.log(q)
        for i in s: c[i]=a[i]+(c[i]-a[i])*q.view(-1,*[1]*(a[i].dim()-1))
    return torch.exp(L/T)
def report(s,T=4000,**k):
    R=[]
    for t in range(T): s=look(s,**k); R.append(s['x'])
    X=torch.stack(R,1); B,_,N=X.shape; m=(X**2).mean(2)[:, :T//200*200].view(B,-1,200).mean(2)
    C=X.transpose(1,2)@X/T; ev=torch.linalg.eigvalsh(C.cpu()); live=(ev.sum(1)**2)/(ev**2).sum(1)
    Z=X/X.norm(dim=2,keepdim=True).clamp_min(1e-12); a=Z[:,-60:]; best=torch.stack([(a*Z[:,-60-j:-j]).sum(2).mean(1) for j in range(300,3500,3)],1).max(1)[0]
    return X,dict(level=m.mean().item(),lo=m.min().item(),hi=m.max().item(),pinned=(X.abs()>.95).double().mean().item(),live=live.mean().item(),livemin=live.min().item(),again=best.mean().item(),W=torch.linalg.svdvals(s['W'].cpu()).mean().item())
if __name__=='__main__':
    B=128
    for law in ('white','cell'):
        print(law,'| N | level (least..most over 200 looks) | pinned | live directions (least) | best likeness of the last 60 looks to anything earlier | wires | one deed brings')
        for N in (1,2,3,4,6,8,16,32):
            s=new(B,N)
            for t in range(20000): s=look(s,law=law)
            X,q=report(s,law=law); ly=lyap(s,1500,law=law)
            print(f'  {N:3d} | {q["level"]:.3f} ({q["lo"]:.3f}..{q["hi"]:.3f}) | {q["pinned"]:.3f} | {q["live"]:.2f} ({q["livemin"]:.2f}) | {q["again"]:.3f} | {q["W"]:.2f} | {ly.mean():.4f} ({ly.min():.4f}..{ly.max():.4f})',flush=True)
