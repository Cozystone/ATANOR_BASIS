"""First model of a geared loop.  No clock inside: the inside turns only as far as the being has moved.
   a : own movement (one number per limb: how far its crank is turned at this look)
   x : the inside, wheels on the shafts of the limbs, each with its own gear ratio
   K : the teeth, learnt
   foretold change of what is felt  =  K ( R(a) x - x )          -> no movement, no inside or no teeth: nothing
   own movement next                =  governor * the movement that would have brought the change just felt (least squares through the same teeth)
   teeth                            <- the same mismatch, least squares on what the inside has turned
World: toys with a crank.  A toy hangs on one limb; its sound changes only as far as it is cranked."""
import numpy as np, sys
TAU=2*np.pi
class Toy:
    def __init__(s,r):
        s.f=TAU*np.exp(np.log(1/24)+r.random(3)*np.log(24/5)); s.c=r.normal(size=(3,4)); s.s=r.normal(size=(3,4)); p=.5/np.sqrt(((s.c**2).sum()+(s.s**2).sum())/8); s.c*=p; s.s*=p; s.th=100*r.random()
    def at(s,t): return np.cos(s.f*t)@s.c+np.sin(s.f*t)@s.s
    def turn(s,d): u=s.at(s.th); s.th+=d; return s.at(s.th)-u
class Gear:
    def __init__(s,seed,L=3,n=16,leak=.03,a0=.5,rho=1e-3,c=3.,spark=.02,lam=1e-5,p0=1e4,fly=.1,doubt=0.,gate=1):
        s.r=r=np.random.default_rng(seed); s.L,s.n=L,n; s.w=np.exp(np.log(.15)+(np.arange(n)+r.random((L,n)))/n*np.log(1.6/.15)); s.x=np.zeros((L,n),complex)
        s.C=(r.normal(size=(L,n,4))+1j*r.normal(size=(L,n,4)))/np.sqrt(2); s.D=2*L*n; s.K=np.zeros((4,s.D)); s.P=np.eye(s.D)*p0; s.leak,s.a0,s.rho,s.c,s.spark,s.lam=leak,a0,rho,c,spark,lam; s.fly=fly; s.doubt=doubt; s.gate=gate; s.used=np.full(L,1e-4); s.a=np.zeros(L)
    def flat(s,x): return np.concatenate([x.real.ravel(),x.imag.ravel()])
    def look(s,world,learn=True,open_=True,cut=None):
        a=s.a.copy()
        if cut=='move': a[:]=0
        if cut=='inside': s.x[:]=0
        K=s.K*0 if cut=='teeth' else s.K
        turned=s.x*np.exp(1j*s.w*a[:,None]); z=s.flat(turned-s.x); fore=K@z
        f=world(a) if open_ else fore
        e=f-fore
        D=np.stack([K@s.flat(np.where(np.arange(s.L)[:,None]==l,1j*s.w*turned,0)) for l in range(s.L)],1)            # 4 x L : what each limb's turning would change
        q=s.P@z; k=1/(1+z@q); A=D.T@D+s.rho*(1+s.doubt*(z@q))*np.eye(s.L);   # where the teeth are not sure of this place, go on by the flywheel
        back=np.linalg.solve(A,D.T@(e+D@a)); real=a+np.linalg.solve(A,D.T@e)
        if learn and open_:
            s.K+=np.outer(e,q)*k; s.P-=np.outer(q,q)*k; s.P/=1-s.lam*min(1,np.abs(a).sum())
        s.used=s.used+s.gate*(real**2-s.used) if s.gate else s.used; share=s.used/(s.used.sum()+1e-12) if s.gate else np.ones(s.L)                                                # a limb's wheels take in only what came while that limb turned
        s.x=s.x*np.exp(1j*s.w*real[:,None])*np.exp(-s.leak*np.abs(real))[:,None]+np.exp(.5j*s.w*real[:,None])*(s.C@f)*share[:,None]
        g=np.sqrt((1+s.c)/(1+s.c*(back@back)/s.a0**2)); s.a=(1-s.fly)*real+s.fly*g*back+s.spark*s.r.normal(size=s.L)   # a flywheel: friction for every limb, power only for what came back through the teeth
        return f,fore,a,back
if __name__=='__main__':
    seed=int(sys.argv[1]); T=int(sys.argv[2]); kw={k:float(v) for k,v in (q.split('=') for q in sys.argv[3:])}
    if 'n' in kw: kw['n']=int(kw['n'])
    r=np.random.default_rng(seed+1000); toy=Toy(r); lim=int(r.integers(3)); G=Gear(seed,**kw); print('toy on limb',lim)
    se=sf=0; mv=np.zeros(3); tot=0.
    for t in range(1,T+1):
        f,p,a,b=G.look(lambda a: toy.turn(a[lim])); se+=((f-p)**2).sum(); sf+=(f**2).sum(); mv+=np.abs(a); tot+=a[lim]
        if t%(T//12)==0: print(f't {t} = {t*.132:.0f} s | wrong {se/(sf+1e-300):.4f} | moved {np.round(mv/(T//12),3)} | turned in all {tot:.1f} | inside {np.sqrt((abs(G.x)**2).sum()):.2f} teeth {np.abs(G.K).max():.2f}'); se=sf=0; mv[:]=0
