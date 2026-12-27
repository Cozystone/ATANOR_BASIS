"""Foreseeing what will change, beside foreseeing what will be (12-27).  The scene a look on is nearly the scene now, whatever the hand does (two outcomes of two movements are .97 alike to the child's eye), so the old lesson hardly asks what the hand brings about.  This one asks: of all the changes of the last eighty looks, and of those met by the other lives, which one comes next?  Still foresight and nothing else.  Designer-given: that change is a thing to foresee.
First version (21:10-21:17) broke both children: where nothing changed it divided by almost nothing and the push ran to 2e9.  Now still looks are left out and the eye is not touched by this lesson."""
import torch, torch.nn as nn, torch.nn.functional as F; from hands import Handed; from recall import Recalling; from brain import Z
class Change:
    def grow(s,o=512): s.alter=nn.Sequential(nn.Linear(s.H,512),nn.GELU(),nn.Linear(512,Z)); s.turn=nn.Linear(o,Z,bias=False); s.keen=nn.Parameter(torch.tensor(2.3)); return s
    def coming(s,z): return F.normalize(s.alter(z).float(),dim=-1)
    def came(s,dv): x=s.turn(dv.detach().float()/8).float(); return x/(x.square().sum(-1,keepdim=True)+.01).sqrt()      # the eye itself is not rewritten by this lesson
    def lesson(s,z,v,n=768):
        T,B=z.shape[:2]; p=s.coming(z[:-1]); dv=(v[1:]-v[:-1]).detach(); live=dv.norm(dim=2)>.5; c=s.came(dv); k=s.keen.clamp(max=4.6).exp(); a=torch.einsum('tbz,sbz->tbs',p,c)*k; L=torch.arange(T-1,device=z.device)[:,None].expand(T-1,B); a=a.masked_fill(~live.T[None],-1e4); i=live.flatten().nonzero()[:,0]; i=i[torch.randperm(len(i),device=z.device)[:n]]; q=p.flatten(0,1)[i]@c.flatten(0,1)[i].T*k; w=torch.arange(len(i),device=z.device)
        return F.cross_entropy(a.flatten(0,1)[live.flatten()],L.flatten()[live.flatten()])+(F.cross_entropy(q,w)+F.cross_entropy(q.T,w))/2,(a.argmax(2)==L)[:,:64][live[:,:64]].float().mean()
class ChHanded(Change,Handed):
    def __init__(s): Handed.__init__(s); s.grow()
class ChRecalling(Change,Recalling):
    def __init__(s): Recalling.__init__(s); s.grow()
