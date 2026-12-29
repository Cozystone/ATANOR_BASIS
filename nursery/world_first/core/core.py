"""The core: a loop whose state writes its wires and whose wires make its state.  Two lines and a spark.
   x <- tanh( W (x + u) ) + spark
   W <- ( I + eps (e I - x x') + eta (z p' - p z') ) W + spark
Staying alive is stretching and shrinking (the symmetric part: e I - x x').  Learning is turning (the antisymmetric part: from what it
would have done by itself, p, towards what really came, z).  Turning never changes how strong a wire is, so the two do not fight.
u: what comes in from outside (nothing, if nothing comes).
Family: self-tuned critical anti-Hebbian networks (Magnasco, Piro & Cecchi 2009; the first line's twin), EASI (Cardoso & Laheld 1996),
learning on the rotation group (Fiori; unitary networks, Arjovsky 2016), integral feedback."""
import torch
dev='cuda' if torch.cuda.is_available() else 'cpu'; F=torch.float64; DT=.132
class Core:
    def __init__(s,B,N,seed=0,e=.25,eps=.01,eta=0.,spark=1e-6,w=.2):
        s.g=torch.Generator(dev).manual_seed(seed); s.B,s.N,s.e,s.eps,s.eta,s.spark=B,N,e,eps,eta,spark
        s.x=1e-3*s.r(B,N); s.W=torch.eye(N,device=dev,dtype=F)+w*s.r(B,N,N)
    def r(s,*n): return torch.randn(*n,generator=s.g,device=dev,dtype=F)
    def copy(s): c=object.__new__(Core); c.__dict__=dict(s.__dict__); c.x=s.x.clone(); c.W=s.W.clone(); return c
    def look(s,u=None,z=None,mask=None):
        """u: a shove from outside, through the wires.  z, mask: what the world puts on some of the cells in place of the loop's own doing."""
        p=torch.tanh(torch.einsum('bij,bj->bi',s.W,s.x if u is None else s.x+u)); y=p
        if z is not None: y=torch.where(mask,z,p) if mask is not None else z
        if s.spark: y=y+s.spark*s.r(s.B,s.N)
        q=torch.einsum('bi,bij->bj',y,s.W); D=s.eps*(s.e*s.W-y[:,:,None]*q[:,None,:])
        if s.eta and z is not None: D=D+s.eta*(y[:,:,None]*torch.einsum('bi,bij->bj',p,s.W)[:,None,:]-p[:,:,None]*q[:,None,:])
        s.W=s.W+D+(s.spark*s.r(s.B,s.N,s.N) if s.spark else 0.); s.x=y; return p
    def go(s,T,u=None):
        R=[]
        for t in range(T): s.look(None if u is None else u(t)); R.append(s.x)
        return torch.stack(R,1)
def level(X,w=200): B,T,N=X.shape; return (X[:, :T//w*w]**2).mean(2).view(B,-1,w).mean(2)
def back(X,e=.25,w=50):  # seconds until the level stays within a fifth of its set place for good
    m=level(X,w); ok=(m-e).abs()<.2*e+.02; bad=(~ok).flip(1).to(F); last=ok.shape[1]-bad.argmax(1); return torch.where(ok.all(1),0*last,last)*w*DT
def alive(X): C=(X.transpose(1,2)@X).cpu(); v=torch.linalg.eigvalsh(torch.nan_to_num(C)); return (v.sum(1)**2)/(v**2).sum(1).clamp_min(1e-300)
