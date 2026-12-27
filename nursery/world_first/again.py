"""Seeing it again (12-27).  When people recall, what was seen comes back in the same areas that saw it.  Until now a recalled trace could only nudge foresight through a small side door (what it stores says .70 of the hand, what it foresees .62).  Now each trace also keeps the change as the eye gave it, and what is recalled comes back in that code, straight into the change it foresees.
Given by the designer: that recall comes back in the eye's own code and reaches foresight.  Learnt: which moments to call up, how sharply, which channels to trust, how much to lean on them beside its own expectation."""
import torch, torch.nn as nn, torch.nn.functional as F; from change import ChRecalling; from recall import KEEP
class Again(ChRecalling):
    def __init__(s): super().__init__(); s.mix=nn.Parameter(torch.full((s.heads,),1/s.heads)); s.lean=nn.Parameter(torch.tensor(.5)); s.heat=nn.Parameter(torch.zeros(s.heads))
    def start(s,n,dev): return dict(super().start(n,dev),c=torch.zeros(KEEP,n,512,device=dev))
    def lay(s,mem,y,v,did): r=super().lay(mem,y,v,did); r['c']=torch.cat([mem['c'],(v-torch.cat([mem['x'],v[:-1]])).detach().float()]); return r      # the eye's own code, not rewritten from here
    def keep(s,m): return dict(super().keep(m),c=m['c'][-KEEP:].detach())
    def seen(s,m,y,w):
        T,B=y.shape[:2]; N=len(m['k']); q=(s.qy(s.kn(y))+s.qa(s.act(w))).float(); f=lambda x:x.view(len(x),B,s.heads,-1).permute(1,2,0,3); at=torch.arange(N,device=y.device)[None]; now=torch.arange(N-T,N,device=y.device)[:,None]
        a=(f(q)@f(m['k'].float()).transpose(-1,-2))/(s.d/s.heads)**.5*s.heat.exp()[None,:,None,None]-((now-at).clamp(min=0).float()[None]*s.age.exp()[:,None,None])[None]; a=a.masked_fill(((at>now)[None]|(~m['on'].T)[:,None])[:,None],-1e4).softmax(-1); a=torch.einsum('bhtn,h->btn',a,s.mix.float()); return torch.einsum('btn,nbc->tbc',a,m['c'].float())
    def about(s,y,w,m=None):
        z=super().about(y,w,m); c=y.new_zeros(*y.shape[:-1],512) if m is None else s.seen(m,y if y.ndim==3 else y[None],w if y.ndim==3 else w[None]); c=c[0] if m is not None and y.ndim==2 else c; return torch.cat([z.float(),c.float()],-1)
    def ahead(s,z,j): return super().ahead(z[...,:s.H],j)
    def coming(s,z): return F.normalize(F.normalize(s.alter(z[...,:s.H]).float(),dim=-1)+s.lean*s.turn(z[...,s.H:]/8).float(),dim=-1)
