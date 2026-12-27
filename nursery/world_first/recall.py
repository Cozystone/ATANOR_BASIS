"""The mind of step two with a memory of its own doings (12-27).  Each look it lays down one trace: where things stood and which movement was made -> what came of it.  About to move, it calls up traces of like moments and like movements and lets them bend what it foresees.  It keeps the last 256 looks (34 s) and no more; older ones are gone.
Given by the designer: that there is such a place, its size, that a movement calls up the same movement at birth (the two share their names), that fresh traces may weigh more.  What to call up, and what to make of it, is learnt, by foresight alone.  At birth it says nothing (its voice starts at zero), so it begins as the very mind it was put into."""
import torch, torch.nn as nn, torch.nn.functional as F; from hands import Handed
KEEP=256
class Recalling(Handed):
    def __init__(s,H=int(__import__("os").environ.get("SIZE",1024)),o=512,d=512,heads=8):
        super().__init__(H,o); s.d,s.heads=d,heads; s.act=nn.Embedding(19,64); s.kn=nn.LayerNorm(H); s.ky,s.ka=nn.Linear(H,d),nn.Linear(64,d,bias=False); s.qy,s.qa=nn.Linear(H,d),nn.Linear(64,d,bias=False); s.val=nn.Sequential(nn.LayerNorm(2*o),nn.Linear(2*o,d)); s.age=nn.Parameter(torch.linspace(-6,-2,heads)); s.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d+0,H),nn.GELU(),nn.Linear(H,2*H)); nn.init.zeros_(s.out[3].weight); nn.init.zeros_(s.out[3].bias)
        with torch.no_grad(): s.qa.weight.copy_(s.ka.weight); s.ky.weight*=.3; s.qy.weight.copy_(s.ky.weight)
    def start(s,n,dev): return dict(k=torch.zeros(KEEP,n,s.d,device=dev),v=torch.zeros(KEEP,n,s.d,device=dev),on=torch.zeros(KEEP,n,dtype=torch.bool,device=dev),y=torch.zeros(1,n,s.H,device=dev),x=torch.zeros(1,n,512,device=dev))
    def lay(s,mem,y,v,did):
        """traces of this stretch behind the kept ones: before it (y a look ago) + the movement made -> what is seen now and a look ago"""
        b=torch.cat([mem['y'],y[:-1]]); u=torch.cat([mem['x'],v[:-1]]); k=s.ky(s.kn(b))+s.ka(s.act(did)); w=s.val(torch.cat([v-u,v],2)); T=len(y); return dict(k=torch.cat([mem['k'],k]),v=torch.cat([mem['v'],w]),on=torch.cat([mem['on'],torch.ones(T,y.shape[1],dtype=torch.bool,device=y.device)]),y=y[-1:],x=v[-1:])
    def keep(s,m): return dict(k=m['k'][-KEEP:].detach().float(),v=m['v'][-KEEP:].detach().float(),on=m['on'][-KEEP:],y=m['y'].detach().float(),x=m['x'].detach().float())
    def call(s,m,y,w):
        """y: the last len(y) looks of what m holds; each may call up only what had happened by then"""
        T,B=y.shape[:2]; N=len(m['k']); q=s.qy(s.kn(y))+s.qa(s.act(w)); f=lambda x:x.view(len(x),B,s.heads,-1).permute(1,2,0,3); at=torch.arange(N,device=y.device)[None]; now=torch.arange(N-T,N,device=y.device)[:,None]; old=(now-at).clamp(min=0).float()
        bias=(-old[None]*s.age.exp()[:,None,None])[None].expand(B,-1,-1,-1); no=(at>now)[None]|(~m['on'].T)[:,None]; no=no.expand(B,T,N) if no.shape[0]!=B else no; bias=bias.masked_fill(no[:,None],-1e4)
        r=F.scaled_dot_product_attention(f(q),f(m['k']),f(m['v']),attn_mask=bias.to(q.dtype)).permute(2,0,1,3).reshape(T,B,s.d); return s.out(r).chunk(2,-1)
    def about(s,y,w,m=None):
        z=super().about(y,w)
        if m is None: return z
        g,b=s.call(m,y if y.ndim==3 else y[None],w if y.ndim==3 else w[None]); 
        if y.ndim==2: g,b=g[0],b[0]
        return z*(1+g)+b
