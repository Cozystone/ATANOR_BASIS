"""A child that feels its own body (12-28).  Born with, as people are: where its joints stand and how they turn, and where on its skin it is pressed and how hard.  It enters the running thought beside sight and sound, and it is foreseen like them: where my joints will be and what I will feel, one, four and eight looks on, if I go on with this movement.
Given by the designer: that there is such a sense, its 54 channels, the three distances, that its own feeling is a thing to foresee.  Learnt: what any of it means, and that something seen can be something felt."""
import torch,torch.nn as nn,torch.nn.functional as F; from retina import Where; from cere import Z
FAR=(1,4,8); NB=54
class Skin(nn.Module):
    def __init__(s,o): super().__init__(); s.net=nn.Sequential(nn.Linear(3*NB,512),nn.GELU(),nn.Linear(512,o),nn.LayerNorm(o))
    def forward(s,b): return s.net(torch.cat([b[...,-1,:],b.mean(-2),b[...,-1,:]-b[...,0,:]],-1))
class Feeling(Where):
    def __init__(s,o=512): super().__init__(); s.o=o; s.skin=Skin(2*o); s.feel=nn.ModuleList(nn.Sequential(nn.Linear(s.H+256,768),nn.GELU(),nn.Linear(768,NB)) for _ in FAR); [(nn.init.zeros_(f[2].weight),nn.init.zeros_(f[2].bias)) for f in s.feel]
    def split(s,a):
        if a.shape[-1]==64: n=a.new_zeros(*a.shape[:-1],64); n[...,:32]=128; a=torch.cat([a,n],-1)      # real scenes: no body
        return a[...,:64],a[...,64:64+NB].float()/64
    def sense(s,eye,ear,was=None): e,b=s.split(ear); v,h=super().sense(eye,e,was); return v,torch.cat([h.float(),s.skin(b).float()],-1)
    def live(s,v,a,h,shut=None,deaf=None,did=None):
        a,b=a[...,:s.o],a[...,s.o:]
        if shut is not None: v=v*(~shut)[...,None]
        if deaf is not None: a=a*(~deaf)[...,None]
        x=torch.cat([v,a],2)+b; x=x if did is None else x+s.did(did); x,l=s.low(x,h[:1]); y,u=s.high(s.mid(x),h[1:]); return s.norm(x+y),torch.cat([l,u])
    def marks(s,v,a): return super().marks(v,a[...,:s.o])
    def body(s,ear): b=s.split(ear)[1]; return torch.cat([b[...,-1,:32],b.mean(-2)[...,32:]],-1)      # how the joints stand and turn at the end of a look; what the skin felt during it
    def touch(s,y,five,tr,k=2):
        """how much more the skin will be pressed after eight looks of each movement, all places together; the last: doing nothing"""
        return torch.stack([s.feel[k](s.about(y,w,tr).float())[...,32:].sum(-1) for w in(*five.T,torch.full_like(five[:,0],18))],1)
def feels(m,y,a,d,w,new,P):
    """y: thoughts bent by the movement about to be made (w).  Asked only where that movement really went on for k looks in the same stay."""
    T=len(y); b=m.body(a)[:,:P].float(); L=0; got=[]
    for f,k in zip(m.feel,FAR):
        on=torch.ones(T-k,P,dtype=torch.bool,device=y.device)
        for j in range(k): on&=(d[1+j:T-k+1+j,:P]==w[:T-k,:P])&~new[j:T-k+j,:P]
        x=(b[k:]-b[:-k])[on]; p=f(y[:T-k,:P][on].float()).float()
        for c in(slice(0,16),slice(16,32),slice(32,NB)): r=(p[:,c]-x[:,c]).square().mean()/(x[:,c].square().mean()+1e-3); L=L+r/3; got.append(1-r.detach())
    return L,torch.stack(got)
