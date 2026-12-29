"""One shaft.  Everything the being has turns on it, and it has no clock.
   v = u + b.a      how far its own time goes on at this look: what others turned (u) + what I turned (b.a : only the limbs that are in gear count)
   x                the inside: wheels of many sizes, all on the shaft
   K                teeth: what is felt to change when the shaft turns
   felt change foretold = K ( R(v) x - x )
   the same teeth backwards: the mismatch says how far the shaft really turned (dv) ; from the shaft the limbs in gear are carried along
   friction for every limb, power only from the shaft
"""
import numpy as np, sys
from proto1 import Toy, TAU
class Shaft:
    def __init__(s,seed,L=3,n=24,leak=.1,a0=.5,rho=.01,c=3.,spark=.02,fly=.1,lam=1e-5,p0=1e4,doubt=.1,blam=.02,ufr=.1,b0=.6):
        s.r=r=np.random.default_rng(seed); s.L,s.n=L,n; s.w=np.exp(np.log(.15)+(np.arange(n)+r.random(n))/n*np.log(1.6/.15)); s.x=np.zeros(n,complex); s.C=(r.normal(size=(n,4))+1j*r.normal(size=(n,4)))/np.sqrt(2)
        s.D=2*n; s.K=np.zeros((4,s.D)); s.P=np.eye(s.D)*p0; s.a=np.zeros(L); s.u=0.; s.b=np.full(L,b0); s.B=np.eye(L)*4
        s.__dict__.update(leak=leak,a0=a0,rho=rho,c=c,spark=spark,fly=fly,lam=lam,doubt=doubt,blam=blam,ufr=ufr)
    def flat(s,x): return np.concatenate([x.real,x.imag])
    def look(s,world,learn=True,open_=True,cut=None):
        a=s.a.copy()
        if cut=='move': a[:]=0
        if cut=='inside': s.x[:]=0
        K=s.K*0 if cut=='teeth' else s.K
        v0=s.u+s.b@a; tx=s.x*np.exp(1j*s.w*v0); z=s.flat(tx-s.x); fore=K@z; f=world(a) if open_ else fore; e=f-fore
        D=K@s.flat(1j*s.w*tx); q=s.P@z; un=z@q; dv=(D@e)/(D@D+s.rho*(1+s.doubt*un)); grip=(D@D)/(D@D+s.rho*(1+s.doubt*un)); v=v0+dv
        # whose turning was it?  the limbs' share is learnt, the rest is not mine
        if learn:
            h=s.B@a; m=1/(s.blam**0*1+a@h/.0025); s.b=s.b+(h/.0025)*m*dv*grip; s.B=(s.B-np.outer(h,h)/.0025*m)/(1-s.blam*min(1,a@a/s.a0**2)); s.B=np.minimum(s.B,4) if np.trace(s.B)>12 else s.B
        s.u=(1-s.ufr)*(s.u+(v-s.u-s.b@a))
        if learn and open_:
            z=s.flat(s.x*np.exp(1j*s.w*v)-s.x); q=s.P@z; k=1/(1+z@q); s.K+=np.outer(f-s.K@z,q)*k; s.P-=np.outer(q,q)*k; s.P/=1-s.lam*min(1,abs(v))
        s.x=s.x*np.exp(1j*s.w*v-s.leak*abs(v))+np.exp(.5j*s.w*v)*(s.C@f)
        g=np.sqrt((1+s.c)/(1+s.c*(v/s.a0)**2)); s.a=(1-s.fly)*a+s.fly*g*grip*v*s.b/(s.b@s.b+.05)+s.spark*s.r.normal(size=s.L)
        return f,fore,a,v
def run(q):
    seed,kw,T,show=q; r=np.random.default_rng(seed+1000); toy=Toy(r); lim=int(r.integers(3)); G=Shaft(seed,**kw); se=sf=0; mv=np.zeros(3); tot=0; n=0; out=[]
    for t in range(1,T+1):
        f,p,a,v=G.look(lambda a: toy.turn(a[lim])); se+=((f-p)**2).sum(); sf+=(f**2).sum(); mv+=np.abs(a); tot+=a[lim]; n+=1
        if t%(T//6)==0:
            if show: print(f't {t} = {t*.132:.0f} s | toy on limb {lim} | wrong {se/(sf+1e-300):.4f} | moved {np.round(mv/n,3)} | steady {tot/n:+.2f} | in gear {np.round(G.b,2)} not mine {G.u:+.3f} | inside {np.sqrt((abs(G.x)**2).sum()):.2f} teeth {np.abs(G.K).max():.2f}')
            last=(se/(sf+1e-300),mv[lim]/n,np.delete(mv,lim).mean()/n,abs(tot)/n,G.b[lim],np.abs(np.delete(G.b,lim)).max()); se=sf=0; mv[:]=0; tot=0; n=0
    return last
if __name__=='__main__':
    kw={k:float(v) for k,v in (q.split('=') for q in sys.argv[2:])}
    if 'n' in kw: kw['n']=int(kw['n'])
    for sd in range(1,int(sys.argv[1])+1): run((sd,kw,9000,True)); print()
