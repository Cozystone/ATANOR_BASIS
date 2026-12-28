"""One net, one rule, no organs (12-29).  Every layer has links that change while it lives, all by the same rule: what these links make of what is active now is compared with what should have come, and the error is laid over the same links (the delta rule; Widrow and Hoff 1960; as a whole net: fast weight programmers, Schmidhuber 1991, Schlag 2021; DeltaNet, Yang 2024).
No places, no copies, no count, no clock, nothing thrown out: everything ever met lies overlaid in the same links, called back by likeness to what is active now.  Nobody told it to remember, to notice that its body changed, or to go back.  Given by me: the rule and the size.
 one   the delta rule: like things overwrite one another, unlike ones lie side by side
 lay   the same net, but each new trace is simply laid on, with a fading
 still the same net, its links not changing (the twin: what is left when it cannot change)"""
import os,torch,torch.nn as nn,torch.nn.functional as F
class Layer(nn.Module):
    def __init__(s,h,heads,rule): super().__init__(); s.n,s.d,s.rule=heads,h//heads,rule; s.ln=nn.LayerNorm(h); s.kqv=nn.Linear(h,3*h,bias=False); s.b=nn.Linear(h,2*heads); s.o=nn.Linear(h,h); s.m=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,4*h),nn.GELU(),nn.Linear(4*h,h)); nn.init.constant_(s.b.bias[heads:],3.)
    def start(s,B,dev): return torch.zeros(B,s.n,s.d,s.d,device=dev)
    def step(s,x,S):      # x: lives x h, one moment
        y=s.ln(x); k,q,v=[z.view(-1,s.n,s.d).float() for z in s.kqv(y).chunk(3,-1)]; b,f=s.b(y).float().sigmoid().chunk(2,-1); k,q=F.normalize(k,dim=-1),F.normalize(q,dim=-1); S=s.lay(S,k,v,b,f); x=x+s.o((S@q[...,None])[...,0].flatten(1)); return x+s.m(x),S
    def lay(s,S,k,v,b,f):
        if s.rule=='still': return S
        if s.rule=='one': return S+((b[...,None]*(v-(S@k[...,None])[...,0]))[...,None])*k[...,None,:]
        return f[...,None,None]*S+(b[...,None]*v)[...,None]*k[...,None,:]
    def forward(s,X,S=None):
        B,T,h=X.shape; y=s.ln(X); k,q,v=[z.view(B,T,s.n,s.d).float() for z in s.kqv(y).chunk(3,-1)]; b,f=s.b(y).float().sigmoid().chunk(2,-1); k,q=F.normalize(k,dim=-1),F.normalize(q,dim=-1); S=s.start(B,X.device) if S is None else S; R=[]
        for t in range(T): S=s.lay(S,k[:,t],v[:,t],b[:,t],f[:,t]); R.append(S@q[:,t,:,:,None])
        X=X+s.o(torch.stack(R,1)[...,0].flatten(2)); return X+s.m(X)
class One(nn.Module):
    """a stroke is two moments: how I stand and which name I am about to do; then what came of it"""
    def __init__(s,rule='one',h=int(os.environ.get('WIDE','248')),deep=int(os.environ.get('DEEP','3')),heads=int(os.environ.get('HEADS','4'))):
        super().__init__(); s.q=nn.Sequential(nn.Linear(108,h),nn.GELU(),nn.Linear(h,h)); s.names=nn.Parameter(torch.randn(32,h)*.7); s.c=nn.Sequential(nn.Linear(92,h),nn.GELU(),nn.Linear(h,h)); s.kind=nn.Parameter(torch.zeros(2,h)); s.t=nn.ModuleList(Layer(h,heads,rule) for _ in range(deep)); s.o=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,38)); s.look=0
    def feel(s,b):
        b=b.float()/64; b=torch.cat([b[...,:32]-2,b[...,32:]],-1); e=b[:,7:-1:8]; w=b[:,15::8]; x=torch.cat([b[:,7::8,:16]*4,b[:,7::8,32:]],-1); return s.q(torch.cat([e,4*(e-b[:,6:-2:8])],-1))+s.kind[0],s.c(torch.cat([x[:,1:]-x[:,:-1],w],-1))+s.kind[1]
    def forward(s,b,d):
        q,c=s.feel(b); a=s.names[d[:,8::8]]; z=torch.stack([q+a,c+a],2).flatten(1,2)
        for l in s.t: z=l(z)
        return s.o(z[:,::2]).float()
