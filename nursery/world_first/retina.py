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
def seen(m,y,e,new,P):
    """held against what came; the arm's lives and the real scenes each on their own scale; looks where the world itself was changed are left out"""
    p=m.shape(y[:-1]).float(); d=m.dots(e); x=d[1:]-d[:-1]; er=(p-x).square().mean(2); s=x.square().mean(2); L=0; got=[]
    for a,b in ((0,P),(P,e.shape[1])): on=~new[:,a:b]; s0=s[:,a:b][on].mean()+1e-4; L=L+((er[:,a:b][on]/s0+.01).sqrt()-.1).mean(); got.append(1-er[:,a:b][on].mean().detach()/s0)
    return L,torch.stack(got)
