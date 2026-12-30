"""A bench whose things have no last grade.  A wind tunnel for growing, no child's home.  (Family: the "combination lock" of hard-exploration work, here without an end, without points and with a fall that is not to the bottom.)
Six spots in a ring, a hand at one of them, maybe something in the hand.  Doings: 0 left, 1 right, 2 take or lay down or change over, 3 use what is in the hand on what lies here, 4 rest.
Raw stuff (four kinds) grows in empty spots.  Raw stuff used on a thing of grade g: the right one makes a thing of grade g+1 that nobody has seen before ; a wrong one knocks it down three grades.  Things crumble, about once in LAST looks.
Which raw stuff is right is drawn anew for every grade and kind.  HINT: how much of the answer can be read off the look of the thing, by a law that holds at every grade (0: nothing, every stone is learnt by trying ; 1: who grasps the law needs no more trying).
SHUFFLED: the same looks and the same doings, only the law in the looks tells nothing true (na's twin: climbing there is trying, not grasping).
NOISE: one spot more, that flickers and means nothing (the trap for whoever runs after surprise)."""
import torch
class Place:
    def __init__(s,n=512,spots=6,D=16,seed=0,hint=0.,last=3000,noise=False,top=2000,dev='cuda',fall=3,shuffled=False):
        s.n,s.S,s.D,s.last,s.fall,s.top,s.dev=n,spots,D,last,fall,top,dev; g=torch.Generator().manual_seed(seed); s.g=torch.Generator(dev).manual_seed(seed+1); s.noise=noise
        s.right=torch.stack([torch.randperm(4,generator=g) for _ in range(top)]).to(dev); s.out=torch.stack([torch.randperm(4,generator=g) for _ in range(top)]).to(dev)      # which raw stuff each kind wants at each grade ; what kind it becomes
        A=torch.linalg.qr(torch.randn(D,D,generator=g))[0]; L=torch.randn(top+1,4,D,generator=g); L=L@A[:,4:]@A[:,4:].T if hint>0 else L; L=L/L.norm(dim=-1,keepdim=True)
        if hint>0: h=A[:,:4].T[s.right.cpu() if not shuffled else torch.stack([torch.randperm(4,generator=g) for _ in range(top)])]; L[:top]=(1-hint)**.5*L[:top]+hint**.5*h; L=L/L.norm(dim=-1,keepdim=True)
        s.look=L.to(dev)*D**.5; s.gr=torch.full((n,spots),-1,device=dev); s.ki=torch.zeros((n,spots),dtype=torch.long,device=dev); s.hg=torch.full((n,),-1,device=dev); s.hk=torch.zeros(n,dtype=torch.long,device=dev); s.p=torch.randint(spots,(n,),generator=s.g,device=dev); s.i=torch.arange(n,device=dev); s.t=0; s.seen=torch.zeros(top+1,dtype=torch.long,device=dev); s.first={}; s.grow(1.)
    def r(s,*k): return torch.rand(*k,generator=s.g,device=s.dev)
    def grow(s,p): m=(s.gr<0)&(s.r(s.n,s.S)<p); s.gr[m]=0; s.ki=torch.where(m,torch.randint(4,s.ki.shape,generator=s.g,device=s.dev),s.ki)
    def of(s,g,k): return s.look[g.clamp(min=0),k]*(g>=0).unsqueeze(-1)
    def see(s):      # the ring as seen from the hand, then the hand: a look and "is there anything"
        o=(s.p[:,None]+torch.arange(s.S,device=s.dev))%s.S; g,k=s.gr.gather(1,o),s.ki.gather(1,o); g=torch.cat([g,s.hg[:,None]],1); k=torch.cat([k,s.hk[:,None]],1); x=torch.cat([s.of(g,k),(g>=0).float().unsqueeze(-1)],-1)
        if s.noise: x=torch.cat([x,torch.cat([torch.randn(s.n,1,s.D,generator=s.g,device=s.dev),torch.ones(s.n,1,1,device=s.dev)],-1)],1)
        return x.flatten(1)
    def here(s): return s.of(s.gr[s.i,s.p],s.ki[s.i,s.p])      # what lies under the hand: the look that can be called up again
    def do(s,a):
        i,p=s.i,s.p; s.p=torch.where(a==0,(p-1)%s.S,torch.where(a==1,(p+1)%s.S,p)); g,k,hg,hk=s.gr[i,p],s.ki[i,p],s.hg.clone(),s.hk.clone(); sw=a==2
        s.gr[i,p]=torch.where(sw,hg,g); s.ki[i,p]=torch.where(sw,hk,k); s.hg=torch.where(sw,g,hg); s.hk=torch.where(sw,k,hk)
        u=(a==3)&(hg==0)&(g>=0); ok=u&(s.right[g.clamp(0,s.top-1),k]==hk); bad=u&~ok; ng=torch.where(ok,(g+1).clamp(max=s.top-1),torch.where(bad,(g-s.fall).clamp(min=0),g)); nk=torch.where(ok,s.out[g.clamp(0,s.top-1),k],torch.where(bad,torch.randint(4,(s.n,),generator=s.g,device=s.dev),k))
        s.gr[i,p]=torch.where(u,ng,s.gr[i,p]); s.ki[i,p]=torch.where(u,nk,s.ki[i,p]); s.hg=torch.where(u,-1,s.hg); s.made=torch.where(ok,ng,-1); s.t+=1
        s.gr=torch.where(s.r(s.n,s.S)<1/s.last,-1,s.gr); s.hg=torch.where(s.r(s.n)<1/s.last,-1,s.hg); s.grow(.1); m=s.made[ok]; s.seen.index_add_(0,m,torch.ones_like(m))
    KEEP=('gr','ki','hg','hk','p')
    def state(s): return {k:getattr(s,k).clone() for k in s.KEEP}|{'dice':s.g.get_state(),'t':s.t}
    def back(s,o): [setattr(s,k,o[k].clone()) for k in s.KEEP]; s.g.set_state(o['dice']); s.t=o['t']
    def present(s): return torch.cat([s.gr,s.hg[:,None]],1),torch.cat([s.ki,s.hk[:,None]],1)      # for the ruler only, never for the being
    def best(s): return torch.maximum(s.gr.max(1)[0],s.hg)
if __name__=='__main__':
    import time; dev='cuda' if torch.cuda.is_available() else 'cpu'
    for d in ('dice',):
        P=Place(2048,dev=dev); t=time.time(); M=[]
        for u in range(20000): P.do(torch.randint(5,(2048,),device=dev)); (u%2000==1999) and M.append(P.best().float())
        print(d,f'{20000*2048/(time.time()-t)/1e6:.1f} M doings/s | highest thing at hand, mean over lives, every 2,000 doings:',' '.join(f'{x.mean():.2f}' for x in M),'| highest ever made',int(P.seen.nonzero().max()),'| made of each grade',P.seen[:14].tolist())
