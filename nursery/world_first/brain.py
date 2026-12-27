"""World first (12-27, plan B as the main line).  One mind that sees and hears real scenes without a break and learns only by foreseeing what comes: an eighth of a second, half a second and two seconds on, in sight and in sound.  No food, no names, no right answers, nothing learnt elsewhere: every weight starts from chance.
Given by the designer: an eye that also gets what has just changed (the two ways of an infant's eye), an ear with a cochlea-like scale, the three distances, that now and then the eyes are shut or the ears covered for a stretch, and the size.  Foresight is picking the moment that really came out of many others lived meanwhile, so nothing has to be painted dot by dot."""
import torch, torch.nn as nn, torch.nn.functional as F
AHEAD=(1,4,16); Z=256
class Eye(nn.Module):
    def __init__(s,o,c=48):
        super().__init__(); L=[]; a=6
        for b in (c,2*c,4*c,6*c): L+=[nn.Conv2d(a,b,4 if a==6 else 3,2,1),nn.GroupNorm(8,b),nn.GELU()]; a=b
        s.net=nn.Sequential(*L,nn.Flatten(),nn.Linear(6*c*16,o),nn.LayerNorm(o))
    def forward(s,x): return s.net(x)
class Ear(nn.Module):
    def __init__(s,o): super().__init__(); s.net=nn.Sequential(nn.Conv1d(64,192,3,1,1),nn.GELU(),nn.Conv1d(192,192,4,2,1),nn.GELU(),nn.Flatten(),nn.Linear(192*5,o),nn.LayerNorm(o))
    def forward(s,x): return s.net(x.transpose(1,2))
class Mind(nn.Module):
    def __init__(s,H=int(__import__("os").environ.get("SIZE",1024)),o=512):
        super().__init__(); s.H=H; s.eye,s.ear=Eye(o),Ear(o); s.low=nn.GRU(2*o,H); s.high=nn.GRU(H,H); s.norm=nn.LayerNorm(H); s.mid=nn.LayerNorm(H)
        s.fore=nn.ModuleList(nn.Sequential(nn.Linear(H,512),nn.GELU(),nn.Linear(512,Z)) for _ in range(2*len(AHEAD))); s.is_eye,s.is_ear=nn.Linear(o,Z),nn.Linear(o,Z); s.warm=nn.Parameter(torch.tensor([2.3]*2*len(AHEAD)))
    def fresh(s,n,dev): return torch.zeros(2,n,s.H,device=dev)
    def sense(s,eye,ear,was=None):      # eye T n 64 64 3 bytes, ear T n 10 64 bytes; was: the look before the first
        x=eye.float()/127.5-1; T,n=x.shape[:2]; p=torch.cat([(x[:1] if was is None else was.float()[None]/127.5-1),x[:-1]]); x=torch.cat([x,x-p],4).flatten(0,1).permute(0,3,1,2)
        return s.eye(x).view(T,n,-1),s.ear(ear.float().flatten(0,1)/64-2).view(T,n,-1)
    def live(s,v,a,h,shut=None,deaf=None):
        if shut is not None: v=v*(~shut)[...,None]
        if deaf is not None: a=a*(~deaf)[...,None]
        x,l=s.low(torch.cat([v,a],2),h[:1]); y,u=s.high(s.mid(x),h[1:]); return s.norm(x+y),torch.cat([l,u])
    def ahead(s,h,j): return F.normalize(s.fore[j](h).float(),dim=-1)
    def marks(s,v,a): return F.normalize(s.is_eye(v).float(),dim=-1),F.normalize(s.is_ear(a).float(),dim=-1)
def guess(m,h,v,a,g=None,n=768,within=True):
    """how well each foresight picks what really came: out of n moments (other scenes, other times), and, since 17:28, also out of the forty moments of its own stretch, the one just gone by among them (the first childhood got by with knowing which scene it was in)"""
    T,B=h.shape[:2]; E=m.marks(v,a); out,hit,own=[],[],[]
    for i,k in enumerate(AHEAD):
        q=torch.randperm((T-k)*B,device=h.device)[:n]; t,b=q//B,q%B; H_=h[t,b]; lab=torch.arange(len(q),device=h.device); L2=(torch.arange(T-k,device=h.device)+k)[:,None].expand(T-k,B)
        for w in (0,1):
            j=2*i+w; c=m.warm[j].clamp(max=4.6).exp(); l=m.ahead(H_,j)@E[w][t+k,b].T*c; x=(F.cross_entropy(l,lab)+F.cross_entropy(l.T,lab))/2; hit.append((l.argmax(1)==lab).float().mean())
            if within: z=torch.einsum('tbz,sbz->tbs',m.ahead(h[:T-k],j),E[w])*c; x=x+F.cross_entropy(z.flatten(0,1),L2.flatten()); own.append((z.argmax(2)==L2).float().mean())
            out.append(x)
    return torch.stack(out),torch.stack(hit+own)
