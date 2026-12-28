"""The one tissue of research/designs/BLUEPRINT.md. Nothing in it is called memory, hand or judgement.
lines   70: 16 joints, 16 speeds, 22 places of skin, 16 movements about to be made; each fits itself slowly to its own mean and spread
cells   two branches, one message each: a line (its upper or lower side) or the lingering of another cell. Lit = product less its own threshold, which moves so that a cell is lit about one look in ten. Each lingers for its own time
foresee one cell a line, hears the lines straight and the lit cells, foresees by how much its line will change by the next look
mend    w += e*p*a/(1+sum p a a); p is how loose a cell's links still are: used links stiffen, time loosens them again. The error goes nowhere else
grow    the least useful cells fall, new ones hear a useful cell's lingering
Links start at nought. Nothing is learnt before birth. `run` lives many lives side by side, one look after another, and answers one second ahead by running on from what it foresaw."""
import numpy as np,torch,time
ARM=np.r_[[0]*2,[1]*7,[2]*7]; SK=None
def arms(): return np.r_[ARM,ARM,[1]*11,[2]*11,ARM]      # which arm a line belongs to (0 neck)
class Cfg(dict):
    __getattr__=dict.__getitem__
BASE=Cfg(N=20000,rec=.5,rec2=.1,near=.5,tri=.5,lit=.1,tlo=1.,thi=450.,pc=1e-4,pl=.03,loose=27273.,looseL=2000.,fade=0.,slow=4500.,grow=0.,amax=4.,eta=.01,noise=1.,ups=0)
def wire(g,N,c,L):      # by lot, with two leanings: same arm, and neighbours of neighbours
    A=arms(); by=[np.where(A==k)[0] for k in range(3)]; s1=np.zeros((L,N),np.int64); s2=np.zeros((L,N),np.int64)
    for l in range(L):
        def line(n,arm=None):
            x=g.integers(0,70,n)
            if arm is not None: m=(g.random(n)<c.near); x=np.where(m,np.array([by[a][g.integers(len(by[a]))] for a in arm]) if n<3 else pick(g,by,arm),x)
            return x
        first=line(N); isrec=g.random(N)<c.rec; src=g.integers(0,N,N); a1=A[first]; second=line(N,a1); sg1,sg2=g.integers(0,2,N),g.integers(0,2,N)
        t=g.random(N)<c.tri; friend=np.where(g.random(N)<.5,first[src],second[src]); arm_src=A[first[src]]; other=line(N,arm_src); sec=np.where(isrec,np.where(t,friend,other),second); r2=g.random(N)<c.rec2
        s1[l]=np.where(isrec,140+src,first+70*sg1); s2[l]=np.where(r2,140+g.integers(0,N,N),sec+70*sg2)
    return s1,s2
def pick(g,by,arm):
    n=len(arm); o=np.zeros(n,np.int64)
    for k in range(3): m=arm==k; o[m]=by[k][g.integers(0,len(by[k]),m.sum())]
    return o
class Tissue:
    def __init__(s,L,c,seed=0,dev='cpu'):
        s.c,s.L,s.dev=c,L,dev; g=s.g=np.random.default_rng(seed); N=c.N; f=lambda x:torch.as_tensor(x,device=dev); s.N=N
        if N: a,b=wire(g,N,c,L); s.s1,s.s2=f(a),f(b)
        s.tau=f(np.exp(g.uniform(np.log(c.tlo),np.log(c.thi),(L,max(N,1))))).float(); z=lambda *k:torch.zeros(*k,device=dev)
        s.th=z(L,N)+1.; s.h=z(L,N)+.1; s.W=z(L,N,70); s.p=z(L,N)+c.pc; s.D=z(L,71,70); s.pd=z(L,71)+c.pl; s.m=z(L,70); s.v=z(L,70)+1.; s.n=0; s.dv=z(L,70)+1.; s.er=z(L,70)+1.; s.U=z(L,N); s.age=z(L,N)
    def norm(s,x): return ((x-s.m)/(s.v.sqrt()+1e-3)).clamp(-4,4)
    def light(s,z,h):      # which cells are lit by these lines and lingerings
        if not s.N: return z.new_zeros(s.L,0),None
        S=torch.cat([z.clamp(min=0),(-z).clamp(min=0),h],1); q=S.gather(1,s.s1)*S.gather(1,s.s2); return (q/s.th-1).clamp(0,s.c.amax),q
    def foresee(s,z,a):
        zi=torch.cat([z,torch.ones_like(z[:,:1])],1); y=torch.einsum('li,lio->lo',zi,s.D)
        if s.N: y=y+torch.einsum('ln,lno->lo',a,s.W)
        return zi,y
    def step(s,x,learn=True):      # x: the 70 lines now (movement line = the one about to be made). Call `told` with what came
        s.n+=1; c=s.c; k=max(1./s.n,1./c.slow)
        s.x=x; s.z=s.norm(x) if s.n>1 else torch.zeros_like(x); s.a,s.q=s.light(s.z,s.h); s.zi,s.y=s.foresee(s.z,s.a); return x+s.y*s.dv.sqrt()
    def told(s,xn):
        c=s.c; k=max(1./s.n,1./c.slow); d=xn-s.x; sc=s.dv.sqrt(); e=(d/(sc+1e-6)).clamp(-8,8)-s.y
        den=1+(s.pd*s.zi**2).sum(1)+((s.p*s.a**2).sum(1) if s.N else 0); gl=s.pd*s.zi/den[:,None]; s.D+=gl[...,None]*e[:,None]; s.pd=s.pd-gl*s.zi*s.pd; s.pd+=(c.pl-s.pd)/c.looseL
        if s.N:
            gc=s.p*s.a/den[:,None]; s.W+=gc[...,None]*e[:,None]; s.p=s.p-gc*s.a*s.p; s.p+=(c.pc-s.p)/c.loose
            on=(s.q>s.th).float(); eta=torch.clamp(2./(s.age+10),min=c.eta); s.th=(s.th*torch.exp(eta*(on-c.lit))).clamp(1e-4,1e4); s.h=s.h+(s.a-s.h)/s.tau; s.age+=1
        s.er+=(e*e-s.er)*max(1./s.n,1/500.); s.m+=(s.x-s.m)*k; s.v+=((s.x-s.m)**2-s.v)*k; s.dv+=(d*d-s.dv)*k; s.dv.clamp_(min=1e-10); return e
    def ahead(s,x,um):      # run on from now, told the movements to come: um [L,H,16], the first is the one already in x
        h=s.h; x=x.clone(); out=[]
        for j in range(um.shape[1]):
            x[:,54:]=um[:,j]; z=s.norm(x); a,_=s.light(z,h); _,y=s.foresee(z,a); x=x+y.clamp(-8,8)*s.dv.sqrt(); out.append(x[:,:54].clone())
            if s.N: h=h+(a-h)/s.tau
        return out
def run(Z,c,seed=0,dev='cpu',H=8,every=4,start=0,said=None):      # Z [L,T,70] feelings after look t and the movement made during it
    L,T,_=Z.shape; X=torch.cat([Z[:,:-1,:54],Z[:,1:,54:]],-1); t=Tissue(L,c,seed,dev); P=[]; when=[]; E1=[]; t0=time.time()
    for i in range(T-1-H):
        x=X[:,i].to(dev); t.step(x)
        if i>=start and i%every==0: P.append(t.ahead(x,Z[:,i+1:i+1+H,54:].to(dev))[-1].cpu()); when.append(i)
        e=t.told(X[:,i+1].to(dev)); E1.append((e*e).mean(1).cpu() if i%50==0 else None)
        if said and i%said==0 and i: print(i,'%.0f s'%(time.time()-t0),'one look ahead, error left (1 = says no change)',np.round([(t.er[:,a:b].mean()).item() for a,b in((0,16),(16,32),(32,54),(54,70))],3),flush=True)
    return torch.stack(P,1),np.array(when),t
def score(P,when,Z,sd,H=8):      # squared error left and squared change, joints / speeds / skin, in the spreads every rival was marked by
    w=torch.as_tensor(when); now=Z[:,w,:54]; then=Z[:,w+H,:54]; sd=torch.as_tensor(sd[:54]).float(); Y=(then-now)/sd; E=(P-then)/sd; g=lambda x:torch.stack([(x[...,a:b]**2).sum(-1) for a,b in((0,16),(16,32),(32,54))],-1); return g(E),g(Y)
def share(E,Q,m): m=torch.as_tensor(np.array(m)).float()[...,None]; return (1-(E*m).sum(1)/((Q*m).sum(1)+1e-9)).numpy()
