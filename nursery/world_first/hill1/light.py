"""The light world of hill 1 (blueprint v3, 12-29): thousands of short lives at once on the graphics card.  Every life has a body of its own that nobody has had before: sixteen joints shared out over two to seven limbs (never as 7, 7 and 2, which is how the robot is made), each with its own rest, reach, way round, sluggishness, axes and lengths, and a skin.
In a life there are two to five mobiles.  Each has a bell of its own pitch and hangs by a string on a limb of its own.  They come and go without a word: now one is there, now another, now none.  When one is brought it mostly tinkles by itself for about a second.  Sometimes it is there and rings by itself with no string (it plays what another life is ringing just then), sometimes its string has been moved to another limb.  Now and then the wind rings it too, and other sounds come and go.
So whoever hears a bell and moves the limb it once hung on need not search; and whoever goes on because it rings, though it is not its own doing, tires for nothing.
The body tires.  All sixteen joints going all out use its strength up in about ten seconds, and rest brings it back with a time of forty seconds (what is known of human muscle: phosphocreatine); a tired body moves less far.
What the child is given: how its joints stand (16) and move (16), its skin (22), its ear (16 bands), how much strength is left (1), whether its ears are stopped (1; never in its own life), the movement it just meant (16).  Never which limb is tied, nor when that changes, nor what was its own doing.
Rulers for us, never used in the rearing: which part of the mobile's movement comes from the string alone, and how the ear would have sounded had the child kept still since a marked moment (mark).
Joints and mobile are springs with drag, solved exactly over each look.  How far the tied point is from the mobile is taken from the limb's true shape up to second order around its rest."""
import math,itertools,torch
DT=.132; SUB=4; H=DT/SUB; NJ=16; NS=22; NE=16; NO=3*NJ+NS+NE+2; STOP=NO-NJ-1; FEEL=2*NJ+NS+NE+1; EAR=slice(2*NJ+NS,2*NJ+NS+NE); REST=40.; SPEND=1/(10*1.06); ML=7; NM=5; LIMBS=(2,3,4,5,6,7)      # seconds; strength a second for every radian a second of the mean joint; at most so many limbs and mobiles
def shares():
    T=[]
    for L in LIMBS: T.append([sum(([i]*k for i,k in enumerate(c)),[]) for c in itertools.product(range(2,9),repeat=L) if sum(c)==NJ and sorted(c)!=[2,7,7]])
    return T
def turn(v,a,th):      # turn the arrows v about the axes a by the angles th
    c,s=torch.cos(th)[...,None],torch.sin(th)[...,None]; return v*c+torch.linalg.cross(a,v,dim=-1)*s+a*(a*v).sum(-1,keepdim=True)*(1-c)
def spring(w,z):      # x'=w v, v'=w(F-x)-2zw v, exactly: what x and v are after each quarter of a look, from x, v and the four pulls.  -> (...,8,6)
    A=torch.zeros(*w.shape,2,2,device=w.device); A[...,0,1]=w; A[...,1,0]=-w; A[...,1,1]=-2*z*w; P=torch.matrix_exp(A*H); b=torch.stack([torch.zeros_like(w),w],-1)[...,None]; G=torch.linalg.solve(A,(P-torch.eye(2,device=w.device))@b); y=torch.eye(2,device=w.device).expand(*w.shape,2,2); y=torch.cat([y,torch.zeros(*w.shape,2,4,device=w.device)],-1); R=[]
    for k in range(SUB): y=P@y; y[...,:,2+k:3+k]+=G; R.append(y)
    R=torch.stack(R,-3); return torch.cat([R[...,0,:],R[...,1,:]],-2)
OFF=[(0,0)]+[(i,s) for i in range(8) for s in (1,-1)]+[((i,j),0) for i in range(8) for j in range(i)]
class Light:
    def __init__(s,B,seed,dev='cuda',loud=1.,wind=1.):
        s.B,s.dev,s.loud,s.wind=B,dev,loud,wind; s.T1,s.T2,s.T0,s.again,s.shift,s.long,s.calm=(8,60),(5,20),(3,12),.10,.07,.07,None; s.g=torch.Generator(dev).manual_seed(seed); S=shares(); s.tab=torch.tensor(sum(S,[]),device=dev); n=[len(x) for x in S]; s.wt=torch.cat([torch.full((k,),1./k) for k in n]).to(dev); z=lambda *k,t=torch.float32: torch.zeros(B,*k,device=dev,dtype=t); s.i=torch.arange(B,device=dev); s.e8=torch.arange(8,device=dev); s.eb=torch.arange(NE,device=dev).float()
        for k,d in dict(q0=16,amp=16,sg=16,cr=16,cn=16,q=16,qd=16,u=16,ss=NS,st=NS,sk=NS,tone=NE,hear=NE).items(): setattr(s,k,z(d))
        for k in 'x v xw vw wamp samp sb slack dref G me al go E mine F xs vs Fs tamp nz'.split(): setattr(s,k,z())
        for k in 'left nth nl nm typ cur kind since age pal tink'.split(): setattr(s,k,z(t=torch.long))
        s.limb=z(16,t=torch.long); s.sj=z(NS,t=torch.long); s.won=z(t=torch.bool); s.son=z(t=torch.bool); s.ax=z(16,3); s.of=z(16,3); s.Fi=z(8,t=torch.long); s.Fm=z(8,t=torch.bool); s.g1=z(8); s.g2=z(8,8); s.J=z(16,4,4); s.M=z(8,6); s.part_=z(16); s.home=z(16)
        s.met=z(NM,t=torch.bool); s.ml=z(NM,t=torch.long); s.md=z(NM); s.mr=z(NM,3); s.ma=z(NM); s.mt=z(NM,NE); s.mM=z(NM,8,6); s.mg=z(NM)      # the mobiles: met before; which limb; how far down it; which way; how far off; bell; swing; how strongly the string pulls
        h=.25; E=torch.zeros(len(OFF),8)
        for r,(i,k) in enumerate(OFF):
            if r==0: continue
            if k: E[r,i]=k*h
            else: E[r,i[0]]=h; E[r,i[1]]=h
        s.off=E.to(dev); s.h=h; s.born(s.i)
    def r(s,*k,lo=0.,hi=1.): return torch.rand(*k,device=s.dev,generator=s.g)*(hi-lo)+lo
    def n(s,*k): return torch.randn(*k,device=s.dev,generator=s.g)
    def ri(s,k,*z): return torch.randint(0,k,z,device=s.dev,generator=s.g)
    def born(s,i):      # new bodies and new mobiles for the lives i
        k=len(i); r=s.r; L=s.tab[torch.multinomial(s.wt,k,replacement=True,generator=s.g)]; s.limb[i]=L; nl=L.max(1).values+1; s.nl[i]=nl; s.q0[i]=r(k,16,lo=-1.2,hi=1.2); s.amp[i]=r(k,16,lo=.15,hi=.45); s.sg[i]=(r(k,16)<.5)*2.-1; same=torch.zeros(k,16,device=s.dev); same[:,1:]=(L[:,1:]==L[:,:-1]).float(); c=same*r(k,16,lo=-.35,hi=.35); s.cr[i]=c; s.cn[i]=1/torch.sqrt(1+c**2)
        w,z=r(k,16,lo=8,hi=25),r(k,16,lo=.7,hi=1.2); A=torch.zeros(k,16,2,2,device=s.dev); A[...,0,1]=1; A[...,1,0]=-w**2; A[...,1,1]=-2*z*w; s.J[i]=torch.stack([torch.matrix_exp(A*H*(j+1)).flatten(2) for j in range(SUB)],-1)      # joint, (from stand and speed to stand and speed), quarter
        s.q[i]=s.q0[i]+.3*s.amp[i]*s.n(k,16); s.sj[i]=s.ri(16,k,NS); s.ss[i]=(r(k,NS)<.5)*2.-1; s.st[i]=r(k,NS,lo=.3,hi=1.2); s.sk[i]=r(k,NS,lo=.5,hi=3)*(r(k,NS)<.6)
        a=torch.nn.functional.one_hot(s.ri(3,k,16),3)+.25*s.n(k,16,3); s.ax[i]=a/a.norm(dim=-1,keepdim=True); o=s.n(k,16,3)*.5+torch.tensor([0.,0.,-1.],device=s.dev); s.of[i]=o/o.norm(dim=-1,keepdim=True)*r(k,16,1,lo=.02,hi=.14)
        e=torch.arange(ML,device=s.dev); s.ml[i]=(r(k,ML)+(e<nl[:,None])*2).argsort(1,descending=True)[:,:NM]; s.nm[i]=torch.minimum(2+s.ri(4,k),nl); s.met[i]=False; s.md[i]=r(k,NM,lo=.5,hi=1.3).clamp(max=1); d=s.n(k,NM,3); s.mr[i]=d/d.norm(dim=-1,keepdim=True); s.ma[i]=r(k,NM,lo=.3,hi=.8); c=1.3+3.1*r(k,NM).argsort(1)+r(k,NM,lo=-.9,hi=.9); s.mt[i]=torch.exp(-.5*((s.eb-c[...,None])/r(k,NM,1,lo=.5,hi=1.))**2); s.mM[i]=spring(2*math.pi*torch.exp(r(k,NM,lo=math.log(.5),hi=math.log(2.5))),torch.exp(r(k,NM,lo=math.log(.05),hi=math.log(.6)))); s.mg[i]=r(k,NM,lo=.8,hi=1.3); s.wamp[i]=r(k,lo=.3,hi=1.2); s.nz[i]=r(k)**2 if s.calm is None else float(s.calm)      # how much goes on around it: most homes are quiet, some are loud
        for x in (s.x,s.v,s.xw,s.vw,s.age,s.qd,s.u,s.nth,s.since,s.kind,s.hear,s.G,s.part_,s.home,s.F,s.typ,s.tink,s.tone): x[i]=0
        s.cur[i]=-1; s.E[i]=r(k,lo=.5,hi=1); s.won[i]=False; s.son[i]=False; s.left[i]=torch.where(r(k)<.4,s.secs(k,3,15),0); s.M[i]=s.mM[i,0]
    def secs(s,k,lo,hi): return (torch.exp(s.r(k,lo=math.log(lo),hi=math.log(hi)))/DT).long()
    def away(s,i,D,c):      # how far the tied point is from the mobile when the limb's joints stand D off their rest; D: lives x cases x 8
        k,S=D.shape[:2]; Fi=s.Fi[i]; a=s.ax[i].gather(1,Fi[...,None].expand(-1,-1,3)); o=s.of[i].gather(1,Fi[...,None].expand(-1,-1,3)); m=s.Fm[i]; th=(s.q0[i].gather(1,Fi)[:,None]+D)*m[:,None]; v=torch.zeros(k,S,3,device=s.dev)
        for j in range(7,-1,-1): v=turn(v+(o[:,j]*m[:,j,None])[:,None],a[:,j][:,None].expand(-1,S,-1),th[...,j])
        return (v-(v[:,:1]+(s.mr[i,c]*s.ma[i,c][:,None])[:,None])).norm(dim=-1)      # case 0 is the rest
    def tie(s,i,c):      # tie the string of mobile c to its limb, as that limb stands now
        k=len(i); l=s.ml[i,c]; L=s.limb[i]; a=(L<l[:,None]).sum(1); n=(L==l[:,None]).sum(1); m=torch.minimum((n*s.md[i,c]).round().clamp(min=2).long(),n); s.Fi[i]=(a[:,None]+s.e8).clamp(max=15); s.Fm[i]=s.e8<m[:,None]; s.part_[i]=(L==l[:,None]).float(); d=s.away(i,s.off[None].expand(k,-1,-1),c); h=s.h; d0=d[:,:1]; up,dn=d[:,1:17:2],d[:,2:18:2]; g=(up-dn)/(2*h); G2=torch.diag_embed((up+dn-2*d0)/h**2); c_=17
        for x in range(8):
            for y in range(x): G2[:,x,y]=G2[:,y,x]=(d[:,c_]-up[:,x]-up[:,y]+d0[:,0])/h**2; c_+=1
        mm=s.Fm[i].float(); g=g*mm; G2=G2*mm[:,:,None]*mm[:,None]; am=s.amp[i].gather(1,s.Fi[i]); D=am[:,None]*s.r(k,48,8,lo=-1,hi=1); f=lambda D: (D*g[:,None]).sum(-1)+.5*((D@G2)*D).sum(-1); sd=f(D).std(1).clamp(min=.002); s.g1[i]=g; s.g2[i]=G2; now=f((s.q[i]-s.q0[i]).gather(1,s.Fi[i])[:,None])[:,0]; s.slack[i]=sd*s.r(k,lo=.3,hi=1.5); s.dref[i]=now; s.G[i]=s.mg[i,c]/sd
    def turnover(s):      # whoever's time is up: another mobile comes, or the same one changes, or there is none
        i=(s.left<=0).nonzero()[:,0]; k=len(i)
        if k:
            old,c0=s.typ[i],s.cur[i]; r=s.r(k); gap=old==0; t=torch.where(gap,torch.where(r<.75,1,2),torch.where(r<.25,0,torch.where(r<.80,1,2))); e=torch.arange(NM,device=s.dev); there=e<s.nm[i][:,None]; oth=there&(e!=c0[:,None]); stay=(~gap)&(s.r(k)<s.again); c=torch.where(stay,c0,((s.r(k,NM)+.01)*oth).argmax(1)); s.set(i,t,c)
        w=((s.typ==2)&(s.typ[s.pal]!=1)).nonzero()[:,0]
        if len(w): c=(s.typ==1).nonzero()[:,0]; s.pal[w]=c[s.ri(len(c),len(w))] if len(c) else w
    def set(s,i,t,c,move=None,call=None,secs=None):
        """from now on: t 0 nothing there, 1 mobile c on its string, 2 mobile c ringing by itself; move: its string has gone to another limb; call: it tinkles by itself as it is brought"""
        k=len(i); c0=s.cur[i]; new=(c!=c0)|(s.typ[i]==0); met=s.met[i,c]; move=(t==1)&met&(s.r(k)<s.shift) if move is None else move; call=(t>0)&new&(s.r(k)<.8) if call is None else call; e=torch.arange(ML,device=s.dev); l=((s.r(k,ML)+.01)*((e<s.nl[i][:,None])&(e!=s.ml[i,c][:,None]))).argmax(1); was=s.ml[i,c]; s.ml[i,c]=torch.where(move,l,was)
        j=i[new]
        for x in (s.x,s.v,s.xw,s.vw,s.xs,s.vs): x[j]=0
        s.typ[i]=t; s.cur[i]=torch.where(t>0,c,torch.full_like(c,-1)); s.tone[i]=s.mt[i,c]*(t>0)[:,None]; s.M[i]=s.mM[i,c]; s.G[i]=0; s.F[i]=0; s.Fs[i]=0; s.part_[i]=0; s.tink[i]=torch.where(call,s.ri(5,k)+7,0); s.tamp[i]=s.r(k,lo=1.,hi=2.5); s.kind[i]=torch.where(t==1,torch.where(met,torch.where(move,3,2),1),torch.where(t==2,4,5)); s.nth[i]+=1; s.since[i]=0; s.home[i]=(s.limb[i]==was[:,None])*(met&(t>0)).float()[:,None]      # home: where this mobile has hung before (our ruler)
        j=t==1; ij,cj=i[j],c[j]
        if len(ij): s.tie(ij,cj); s.met[ij,cj]=True
        j=(t==2).nonzero()[:,0]
        if len(j): q=(s.typ==1).nonzero()[:,0]; s.pal[i[j]]=q[s.ri(len(q),len(j))] if len(q) else i[j]
        if secs is None: s.left[i]=torch.where(s.r(k)<s.long,s.secs(k,30,120),torch.where(t==1,s.secs(k,*s.T1),torch.where(t==2,s.secs(k,*s.T2),s.secs(k,*s.T0))))      # mostly short stays, now and then a long one
        else: s.left[i]=int(secs/DT)
    def feel(s,N=None):
        N=s.n(s.B,48) if N is None else N; sk=torch.relu(s.ss*((s.q-s.q0)/s.amp).gather(1,s.sj)-s.st)*s.sk; return torch.cat([s.q+.004*N[:,:16],s.qd*.25+.01*N[:,16:32],torch.log1p(10*sk),s.hear+.02*N[:,32:48],s.E[:,None],torch.zeros(s.B,1,device=s.dev),s.u],1)
    def start(s): return s.feel()
    def aim(s,u): return s.q0+s.amp*s.E[:,None]*(s.sg*u+s.cr*torch.nn.functional.pad(u[:,:-1],(1,0)))*s.cn      # where each joint is told to go
    def pull(s,Q): D=(Q-s.q0[...,None]).gather(1,s.Fi[...,None].expand(-1,-1,SUB)); d=(s.g1[:,None]@D)[:,0]+.5*((s.g2@D)*D).sum(1); return s.G[:,None]*(torch.relu(d-s.dref[:,None]+s.slack[:,None])-s.slack[:,None])
    def sound(s,A): return .5*torch.log1p(8*A[:,None]*s.tone)+.5*torch.log1p(8*(s.son*s.samp)[:,None]*torch.exp(-1.02*(s.eb-s.sb[:,None])**2))
    def mark(s,m): s.xs=torch.where(m,s.x,s.xs); s.vs=torch.where(m,s.v,s.vs); s.Fs=torch.where(m,s.F,s.Fs)      # from here on, side by side: had it kept still
    def step(s,u,turn=True,own=None,ruler=False):
        """one look (.132 s).  u: sixteen meant movements, each a posture between -1 and 1.  own: if given, the loudness heard is this one and not what the string does (the yoked twin)"""
        if turn: s.turnover()
        N=s.n(s.B,52); R=s.r(s.B,4); u=u.clamp(-1,1); s.u=u; want=s.aim(u); J=s.J; d=s.qd[...,None]; e=(s.q-want)[...,None]; Q=want[...,None]+J[:,:,0]*e+J[:,:,1]*d; V=J[:,:,2]*e+J[:,:,3]*d; F=s.pull(Q)
        f=R[:,0]; s.won=torch.where(s.won,f>.09,f<.009*s.nz); f=R[:,1]; new=(~s.son)&(f<.02*s.nz); s.son=torch.where(s.son,f>.10,new); s.sb=torch.where(new,R[:,2]*16-.5,s.sb); s.samp=torch.where(new,.2+1.3*R[:,3],s.samp); K=N[:,48:]*(s.won*s.wamp*s.wind*1.5*(s.typ>0)+(s.tink>0)*s.tamp)[:,None]; c=[torch.cat([s.x[:,None],s.v[:,None],F],1),torch.cat([s.xw[:,None],s.vw[:,None],K],1)]
        if ruler: c.append(torch.cat([s.xs[:,None],s.vs[:,None],s.Fs[:,None].expand(-1,SUB)*(s.G>0)[:,None]],1))
        y=s.M@torch.stack(c,2); s.x,s.xw=y[:,3,:2].unbind(1); s.v,s.vw=y[:,7,:2].unbind(1); v=y[:,4:]; s.me=v[...,0].abs().mean(1); s.al=v[...,:2].sum(-1).abs().mean(1); al=torch.where((s.typ==2)&(s.tink<=0),s.al[s.pal],s.al) if own is None else own; s.hear=s.sound(al)
        s.F=F[:,-1]
        if ruler: s.xs,s.vs=y[:,3,2],y[:,7,2]; s.mine=(s.hear-s.sound(v[...,1:].sum(-1).abs().mean(1))).abs().sum(1)*(s.typ==1)      # what the ear truly has from what the child did since the mark
        s.q=Q[...,-1]; s.qd=V[...,-1]; s.go=V.abs().mean(-1); ef=s.go.mean(1); s.E=(s.E+DT*((1-s.E)/REST-SPEND*ef)).clamp(0,1); s.left=s.left-1; s.tink=s.tink-1; s.age=s.age+1; s.since=s.since+1
        return s.feel(N[:,:48]),torch.tanh(s.loud*s.me),ef
    def part(s): return s.part_      # which joints the string hangs on (never told to the child)
