"""Can one small loop, in one unbroken life, take in many things one after another and keep them all in the same wires?
The loop is the core (grown by its own level-keeping before birth, so that nothing that runs round in it is lost).  Then it gets an ear:
   p = T(W x)                      what it is about to do or hear, by itself
   x = p + C'(s - C p)             ear open: what is really heard sets its own doing right.   ear shut: x = p, it runs on by itself
   W <- W + eta (x - p) x_old'/|x_old|^2       the wires learn from what had to be set right     (delta rule, Widrow & Hoff 1960)
   W <- W (1 + eps (1 - |p|^2/(N e)))          ear shut only: one shared level
How the inside was made is compared: grown by the core's own law / a plain tape (each cell hands on to the next) / random wires as usual in reservoirs."""
import torch, math, sys, time
from core import Core,dev
F=torch.float64
def inside(kind,B,N,seed):
    g=torch.Generator(dev).manual_seed(seed)
    if kind=='grown':
        c=Core(B,N,seed=seed)
        for t in range(6000): c.look()
        W=c.W.to(F); return W/torch.linalg.svdvals(W).mean(1)[:,None,None]
    if kind=='tape': return torch.roll(torch.eye(N,device=dev,dtype=F),1,0).expand(B,N,N).clone()
    G=torch.randn(B,N,N,generator=g,device=dev,dtype=F)
    if kind=='turn': return torch.linalg.qr(G)[0]
    return .95*G/torch.linalg.eigvals(G).abs().amax(1)[:,None,None]
class Loop:
    def __init__(c,B,N,M,kind='grown',seed=0,eta=.5,eps=1e-3,e=.25,spark=1e-5):
        c.B,c.N,c.M,c.eta,c.eps,c.e,c.spark=B,N,M,eta,eps,e,spark; c.g=torch.Generator(dev).manual_seed(seed+77); c.W=inside(kind,B,N,seed)
        if kind=='tape': C=torch.zeros(B,M,N,device=dev,dtype=F); C[:,torch.arange(M),torch.arange(M)*(N//M)]=1.
        else: C=torch.linalg.qr(torch.randn(B,N,M,generator=c.g,device=dev,dtype=F))[0].transpose(1,2)
        c.C=C; c.x=math.sqrt(e)*torch.randn(B,N,generator=c.g,device=dev,dtype=F)
    def squash(c,a): n=(a*a).mean(1,keepdim=True).sqrt(); L=math.sqrt(4*c.e); return a*torch.where(n>L,L/n,torch.ones_like(n))
    def look(c,s=None,learn=True):
        """returns what it said it would hear"""
        p=c.squash(torch.einsum('bij,bj->bi',c.W,c.x)); said=torch.einsum('bmn,bn->bm',c.C,p); y=p
        if s is not None:
            v=torch.einsum('bmn,bm->bn',c.C,s-said); y=p+v
            if learn: c.W=c.W+c.eta*(v/((c.x*c.x).sum(1,keepdim=True)+1e-3*c.N*c.e))[:,:,None]*c.x[:,None,:]
        elif learn and c.eps: c.W=c.W*(1+c.eps*(1-(p*p).mean(1)/c.e))[:,None,None]
        c.x=y+c.spark*torch.randn(c.B,c.N,generator=c.g,device=dev,dtype=F); return said
    def copy(c):
        d=object.__new__(Loop); d.__dict__.update({k:(v.clone() if torch.is_tensor(v) else v) for k,v in c.__dict__.items()}); return d
def tunes(kind,B,K,M,T,seed):
    """K things to hear for each life, (K,T,B,M), each channel at the core's level.  chord: 3 pure tones mixed over the channels.  melody: 8 notes of 3 looks, over and over"""
    g=torch.Generator(dev).manual_seed(seed+5); t=torch.arange(T,device=dev,dtype=F)
    if kind=='chord':
        f=torch.exp(torch.empty(K,B,3,device=dev,dtype=F).uniform_(math.log(1/24),math.log(1/5),generator=g)); a=torch.randn(K,B,3,M,2,generator=g,device=dev,dtype=F)
        w=2*math.pi*f[...,None]*t; S=torch.einsum('kbjt,kbjm->ktbm',torch.cos(w),a[...,0])+torch.einsum('kbjt,kbjm->ktbm',torch.sin(w),a[...,1])
    else:
        n=torch.randint(0,M,(K,B,8),generator=g,device=dev); at=(torch.arange(T,device=dev)//3)%8; S=torch.nn.functional.one_hot(n[:,:,at],M).to(F).permute(0,2,1,3); S=S-1/M
    return S/S.pow(2).mean((1,3),keepdim=True).sqrt()*.5
def exam(c,S,lead=0):
    """each tune comes again out of nowhere, nothing is learnt meanwhile: how wrong is it (share of what there is to foresee) in the 1st 2 s, 2-6 s, later;
    and with the ear shut after 12 s, how well does it go on by itself for 6 s (likeness with how the tune really goes on)"""
    out=[]
    for k in range(S.shape[0]):
        d=c.copy(); E=[]
        for t in range(92): E.append((S[k,t]-d.look(S[k,t],learn=False)).pow(2).mean(1)/.25)
        E=torch.stack(E); G=[]
        for t in range(92,138): d.eps=0; G.append((d.look(None,learn=False)*S[k,t]).sum(1));
        n=[];
        G=torch.stack(G).sum(0); A=S[k,92:138].pow(2).sum((0,2));
        d2=c.copy()
        for t in range(92): d2.look(S[k,t],learn=False)
        H=torch.stack([d2.look(None,learn=False) for t in range(46)]); like=(H*S[k,92:138]).sum((0,2))/(H.pow(2).sum((0,2))*A).sqrt().clamp_min(1e-9)
        out.append([E[:15].mean().item(),E[15:46].mean().item(),E[46:].mean().item(),like.mean().item()])
    return torch.tensor(out)
if __name__=='__main__':
    B,K,M=32,8,4; what=sys.argv[1]; N=int(sys.argv[2]); HEAR=int(sys.argv[3]) if len(sys.argv)>3 else 1500
    S=tunes(what,B,K,M,max(HEAR,200),1); fmt=lambda v:' '.join(f'{x:.2f}' for x in v)
    for kind in ('grown','turn','tape','usual'):
        for eta in (.1,.5):
            c=Loop(B,N,M,kind,eta=eta); base=exam(c,S); t0=time.time(); hist=[]
            for k in range(K):
                for t in range(HEAR): c.look(S[k,t])
                for t in range(300): c.look(None)
                if k==0: first=exam(c,S)[0]
            a=exam(c,S); level=(c.x*c.x).mean().item()
            for t in range(27000): c.look(None)
            b=exam(c,S); L=(c.x*c.x).mean(1)
            print(f'{what} N {N} {kind:5s} eta {eta} | wrong at 2-6 s: never heard {base[:,1].mean():.2f}, first tune just after {first[1]:.2f}, all eight in order [{fmt(a[:,1])}] | later than 6 s [{fmt(a[:,2])}] | goes on by itself: never heard {base[:,3].mean():.2f}, first just after {first[3]:.2f}, all [{fmt(a[:,3])}] | after an hour of its own running: wrong {b[:,1].mean():.2f}, goes on {b[:,3].mean():.2f}, level {L.min():.3f}..{L.max():.3f} | {time.time()-t0:.0f} s',flush=True)
