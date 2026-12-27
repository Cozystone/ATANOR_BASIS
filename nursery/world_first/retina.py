"""The eye taught by the dots themselves (plan B, 12-28).  Until now the child foresaw only its own summary of a picture, and that summary was free to throw away whatever does not tell one scene from another: the size of what its movements do was gone behind the eye.  Here it also foresees, dot by dot on a coarse retina (16x16, three colours), how the next look will differ from this one.  The retina is not learnt, so nothing can be thrown away unseen.
Given by the designer: that retina, and a small painter that turns the foresight into it.  No reward, no right answer from outside: only what came.
own(): what a movement does, against doing nothing: how far the two foreseen pictures stand apart."""
import torch,torch.nn as nn,torch.nn.functional as F; from cere import Cere
class Retina(Cere):
    def __init__(s): super().__init__(); s.brush=nn.Linear(s.H,96*4*4); s.paint=nn.Sequential(nn.GELU(),nn.ConvTranspose2d(96,64,4,2,1),nn.GELU(),nn.ConvTranspose2d(64,32,4,2,1),nn.GELU(),nn.Conv2d(32,3,3,1,1))
    def dots(s,e): x=e.float().permute(0,1,4,2,3).flatten(0,1)/32; return F.avg_pool2d(x,4).reshape(*e.shape[:2],-1)
    def shape(s,z): z=z[...,:s.H]; return s.paint(s.brush(z).view(-1,96,4,4)).view(*z.shape[:-1],-1)
    def effect(s,y,five,tr):
        """y: now (lives x H); five: names of its movements -> how much each would change things, against doing nothing"""
        q=lambda w: s.shape(s.about(y,w,tr)).float(); n=q(torch.full_like(five[:,0],18)); return torch.stack([(q(five[:,j])-n).square().sum(1) for j in range(five.shape[1])],1)
class Where(Cere):
    """The third form (12-28 08:12).  Painting a whole look out of one list of 512 numbers was too slow: after 500 stretches still worse than copying the look before.  An infant's eye has two ways, what it is and where it is.  The way of 'where' is made here: a map of 16x16 places made of the look now and what has just changed, never squeezed into a list.  What the child is about to do bends that map, and from it comes how each place will change.
    Given by the designer: this second way, its map, that a movement bends it everywhere alike.  Learnt: everything in it, from what came."""
    def __init__(s,c=64):
        super().__init__(); s.map=nn.Sequential(nn.Conv2d(6,c//2,5,2,2),nn.GroupNorm(8,c//2),nn.GELU(),nn.Conv2d(c//2,c,5,2,2),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,c,3,1,1),nn.GroupNorm(8,c),nn.GELU()); s.bend=nn.Linear(s.H+256,2*c); s.a=nn.Sequential(nn.Conv2d(c,c,5,1,2),nn.GroupNorm(8,c),nn.GELU()); s.bend2=nn.Linear(s.H+256,2*c); s.b=nn.Sequential(nn.Conv2d(c,c,5,1,2),nn.GroupNorm(8,c),nn.GELU(),nn.Conv2d(c,3,3,1,1)); nn.init.zeros_(s.b[3].weight); nn.init.zeros_(s.b[3].bias)
    def dots(s,e): x=e.float().permute(0,1,4,2,3).flatten(0,1)/32; return F.avg_pool2d(x,4).reshape(*e.shape[:2],-1)
    def places(s,e,last):
        """e: looks x lives x 64 x 64 x 3; last: the look before the first (or None)"""
        x=e.float()/64-2; p=torch.cat([x[:1] if last is None else last[None].float()/64-2,x[:-1]]); return s.map(torch.cat([x,(x-p)*2],-1).flatten(0,1).permute(0,3,1,2))
    def shape(s,z,M):
        """z: n x (H+256), M: n maps -> how each dot will change"""
        g,b=s.bend(z).chunk(2,-1); M=M*(1+g[...,None,None])+b[...,None,None]; M=s.a(M); g,b=s.bend2(z).chunk(2,-1); return s.b(M*(1+g[...,None,None])+b[...,None,None]).flatten(1)
    def effect(s,y,five,tr,e,last):
        M=s.places(e[None],last); q=lambda w:s.shape(s.about(y,w,tr),M).float(); n=q(torch.full_like(five[:,0],18)); return torch.stack([(q(five[:,j])-n).square().sum(1) for j in range(five.shape[1])],1)
def where(m,y,e,new,P,last=None,na=704,ns=192):
    """of the arm's lives and the scenes, some of the looks drawn by lot, to spare the work"""
    T,B=y.shape[:2]; d=m.dots(e); x=(d[1:]-d[:-1]).flatten(0,1); ok=~new.flatten(); ok[:B]=False; arm=(torch.arange(B,device=y.device)<P)[None].expand(T-1,B).flatten(); pick=lambda g,n:(g.nonzero()[:,0])[torch.randint(0,int(g.sum()),(n,),device=y.device)]; i=torch.cat([pick(ok&arm,na),pick(ok&~arm,ns)]); t,b=i//B,i%B; M=m.places(e[t,b][None],e[t-1,b]); p=m.shape(y[t,b],M).float(); x,arm=x[i],arm[i]; er=(p-x).square().mean(1); s=x.square().mean(1); L=0; got=[]
    for g in (arm,~arm): r=er[g].mean()/(s[g].mean()+1e-4); L=L+r; got.append(1-r.detach())
    return L,torch.stack(got)
def scene(m,y,e,new,P):
    """The second form (12-28 08:05).  Asked only for the difference, the child painted nothing: after 1,000 stretches .6 in 100 of the change was foreseen, its picture a three-hundredth of the real size.  To say what will differ one must first know what is where.  So it paints the whole next look; and the dots that will really change count as much, all together, as all the rest."""
    p=m.shape(y[:-1]).float(); d=m.dots(e); x=d[1:]; dv=(x-d[:-1]).square(); er=(p-x).square(); L=0; got=[]
    for a,b in ((0,P),(P,e.shape[1])):
        on=~new[:,a:b]; X,D,E=x[:,a:b][on],dv[:,a:b][on],er[:,a:b][on]; hot=(D>.09).float(); L=L+E.mean()/(X.var()+1e-4)+(E*hot).sum()/(D*hot).sum().clamp(min=1); got.append(1-((E*hot).sum()/(D*hot).sum().clamp(min=1)).detach())
    return L,torch.stack(got)
def seen(m,y,e,new,P):
    """held against what came; the arm's lives and the real scenes each on their own scale; looks where the world itself was changed are left out"""
    p=m.shape(y[:-1]).float(); d=m.dots(e); x=d[1:]-d[:-1]; er=(p-x).square().mean(2); s=x.square().mean(2); L=0; got=[]
    for a,b in ((0,P),(P,e.shape[1])): on=~new[:,a:b]; s0=s[:,a:b][on].mean()+1e-4; L=L+((er[:,a:b][on]/s0+.01).sqrt()-.1).mean(); got.append(1-er[:,a:b][on].mean().detach()/s0)
    return L,torch.stack(got)
