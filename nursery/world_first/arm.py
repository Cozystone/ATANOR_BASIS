"""Plan B's world (12-28): a table, loose things, and a body the child can see: a company's arm, its shape and strength untouched (SO-ARM100, The Robot Studio, Apache-2.0, from google-deepmind/mujoco_menagerie 0b8773ab), all six joints with the gripper.
The eye stands across the table (measured on 12-24: from behind the shoulder the arm hid a thing in up to 78 of 100 postures, from here in none).  64x64, 7.5 looks a second, as before.  Sound is made from the physics: motors hum by how fast they turn, things knock by how suddenly they are pushed, small ones higher.  MuJoCo has no sound of its own; this one is mine.
As in the game worlds, a stay gives five movements under names drawn anew: here a movement turns one joint one way.  A joint left alone drifts slowly back to how the body rests (first made without this: joints turned to their end and stuck, and only 22 movements in 100 did anything).  Which joint, which way, how fast, must be found out by trying.  A stay lasts 30 to 90 s, then other things in other colours.  No goal, no score, nothing told.
python arm.py SEED LIVES     the price: does a movement do something against doing nothing, and can one life know which (as matter.py)"""
import sys,os,time,numpy as np,multiprocessing as mp
HOME='D:/ATANOR-experiments/robot_models/menagerie_so100/trs_so_arm100/so_arm100.xml'; NT=5; STEP=33      # 33 steps of .004 s: a look
def build(g):
    import mujoco; s=mujoco.MjSpec.from_file(HOME); s.option.timestep=.004; s.option.cone=mujoco.mjtCone.mjCONE_PYRAMIDAL; s.option.impratio=1; [s.delete(k) for k in list(s.keys)]; w=s.worldbody; G=mujoco.mjtGeom; v=s.visual; v.global_.offwidth=v.global_.offheight=512; v.quality.shadowsize=0; v.quality.offsamples=2
    w.add_light(pos=[0,0,2],dir=[0,0,-1],diffuse=[.7]*3,ambient=[.3]*3); w.add_geom(name='floor',type=G.mjGEOM_PLANE,size=[1,1,.1]); w.add_camera(name='eye',pos=[0,-.72,.5],xyaxes=[1,0,0,0,.72,.69],fovy=48)
    for i,(p,z) in enumerate((([0,-.52,.02],[.36,.01,.02]),([-.36,-.24,.02],[.01,.29,.02]),([.36,-.24,.02],[.01,.29,.02]))): w.add_geom(name=f'wall{i}',type=G.mjGEOM_BOX,size=z,pos=p)
    for i in range(NT):
        r=g.uniform(.015,.032); b=w.add_body(name=f'thing{i}',pos=[0,-.3,.05]); b.add_freejoint(); b.add_geom(name=f'thing{i}',type=(G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER,G.mjGEOM_CAPSULE)[g.integers(4)],size=[r,r*g.uniform(.6,1.4),r*g.uniform(.6,1.4)],density=300,friction=[1,.02,.002])
    return s.compile()
class Shapes:
    """a few sets of things for each helper process, each with its own painter; a life moves between them"""
    def __init__(s,seed,k=3):
        import mujoco; g=np.random.default_rng(seed); s.m=[build(g) for _ in range(k)]; s.r=[mujoco.Renderer(m,64,64) for m in s.m]
class Arm:
    def __init__(s,shapes,seed): import mujoco; s.mj=mujoco; s.sh=shapes; s.g=np.random.default_rng(seed); s.go()
    def go(s):
        g=s.g; k=g.integers(len(s.sh.m)); s.m,s.r=s.sh.m[k],s.sh.r[k]; s.d=s.mj.MjData(s.m); m,d=s.m,s.d; s.look0=g.uniform(.1,1,(1+3+NT,3)); s.lo,s.hi=m.actuator_ctrlrange.T; n=g.integers(2,NT+1); s.there=g.permutation(NT)<n
        d.qpos[:6]=np.clip([g.uniform(-.8,.8),g.uniform(-2.4,-1.4),g.uniform(1.2,2.),g.uniform(.4,1.2),g.uniform(-1.5,1.5),g.uniform(0,1)],s.lo,s.hi); d.ctrl[:]=d.qpos[:6]
        s.ease=d.ctrl.copy()
        for i in range(NT): d.qpos[6+7*i:9+7*i]=[g.uniform(-.24,.24),g.uniform(-.44,-.2),.06] if s.there[i] else [5+i,5,.05]
        for _ in range(60): s.mj.mj_step(m,d)
        a=g.permutation(12)[:5]; s.real=np.stack([a//2,(a%2)*2-1],1); s.pace=g.uniform(.08,.22,6); s.name5=g.choice(18,5,replace=False); s.left=int(g.integers(225,676)); s.size=np.array([m.geom(f'thing{i}').size[0] for i in range(NT)]); s.name='arm'
        s.gid=[m.geom('floor').id]+[m.geom(f'wall{i}').id for i in range(3)]+[m.geom(f'thing{i}').id for i in range(NT)]; s.rest=g.random()*.4; s.hold=0; s.next()
    def next(s):
        if s.hold<=0: s.now=5 if s.g.random()<s.rest else int(s.g.integers(5)); s.hold=int(np.exp(s.g.random()*np.log(17)))
        s.hold-=1; return s.now
    def save(s): return [x.copy() for x in (s.d.qpos,s.d.qvel,s.d.ctrl,s.d.qacc_warmstart)]
    def load(s,o):
        for a,b in zip((s.d.qpos,s.d.qvel,s.d.ctrl,s.d.qacc_warmstart),o): a[:]=b
    def look(s,i):
        """one look with the i-th movement; None: no push, the arm stays where it is"""
        d,m=s.d,s.m
        if i is not None: j,w=s.real[i]; d.ctrl[j]=np.clip(d.ctrl[j]+w*s.pace[j],s.lo[j],s.hi[j])
        d.ctrl[:]+=.05*(s.ease-d.ctrl)      # muscles let go: a joint left alone drifts back to how this body rests
        E=np.zeros((10,64)); v=d.qvel[6:].reshape(NT,6)[:,:3].copy()
        for t in range(10):
            s.mj.mj_step(m,d,4 if t<3 else 3); u=d.qvel[6:].reshape(NT,6)[:,:3]; k=np.linalg.norm(u-v-[0,0,0],axis=1)*s.there; v=u.copy(); E[t,4:16:2]+=np.abs(d.qvel[:6])*.6; f=(20+38*(1-(s.size-.015)/.017)).astype(int).clip(20,58); np.add.at(E[t],f,k*6); np.add.at(E[t],f+2,k*3)
        for g_,c in zip(s.gid,s.look0): m.geom_rgba[g_,:3]=c
        s.mj.mj_kinematics(m,d); s.mj.mj_comPos(m,d); s.r.update_scene(d,'eye'); return s.r.render().copy(),np.clip(np.log1p(E*20)*50,0,255).astype(np.uint8)
    def move(s,i):
        n=18 if i==5 else int(s.name5[i]); o=s.look(None if i==5 else int(i)); s.left-=1      # 5: it lets go and does nothing; that has a name of its own (18), so that it can know what comes when it does nothing
        if s.left<=0: s.go()
        return o[0],o[1],n
def work(c,n,seed):
    sh=Shapes(seed,4); w=[Arm(sh,seed+1+i) for i in range(n)]; name=lambda x:18 if x.now==5 else x.name5[x.now]
    while True:
        T=c.recv()
        if T is None: return
        M,E,A,D,N=np.empty((T,n,5),int),np.empty((T,n,64,64,3),np.uint8),np.empty((T,n,10,64),np.uint8),np.empty((T,n),int),np.empty((T,n),int)
        for t in range(T):
            for i,x in enumerate(w): M[t,i]=x.name5; E[t,i],A[t,i],D[t,i]=x.move(x.now); x.next(); N[t,i]=name(x)
        c.send((E,A,D,N,M))
class ManyArms:
    def __init__(s,n,seed,procs=14):
        s.c=[]; at=0
        for k in np.array_split(np.arange(n),procs): a,b=mp.Pipe(); mp.Process(target=work,args=(b,len(k),seed*100000+at*100),daemon=True).start(); s.c.append(a); at+=len(k)
    def stretch(s,T): [c.send(T) for c in s.c]; o=[c.recv() for c in s.c]; return [np.concatenate([x[i] for x in o],1) for i in range(5)]
def pair(x):
    """whose doing: two movements it has tried, from one moment, one look each held 4 looks long before; as bodies.one"""
    seeds,s0=x; sh=Shapes(s0); O=[]
    for s in seeds:
        g=np.random.default_rng(s)
        while True:
            w=Arm(sh,int(g.integers(1<<30))); w.left=10**9; w.rest=.1; w.hold=0; E,A,D=[],[],[]
            for _ in range(240): w.next(); f,e,n=w.move(w.now); E.append(f); A.append(e); D.append(n)
            i,j=g.choice(5,2,replace=False)
            if min(D.count(int(w.name5[i])),D.count(int(w.name5[j])))<6: continue
            st=w.save(); a=w.look(int(i))[0]; w.load(st); b=w.look(int(j))[0]
            if (np.abs(a.astype(int)-b).max(2)>40).sum()>=6: O.append((np.stack(E),np.stack(A),np.array(D),int(w.name5[i]),int(w.name5[j]),a,b,'arm')); break
    return O
def price(x):
    seeds,s0=x; sh=Shapes(s0); O=[]
    for s in seeds:
        w=Arm(sh,s); w.left=10**9; g=np.random.default_rng(s+1); E,D,F,S=[],[],[],[]; a=0
        for t in range(241):
            if t in (120,150,180,210,240):
                st=w.save(); r=[]
                for i in (0,1,2,3,4,None):
                    w.load(st)
                    for _ in range(8): f=w.look(i)[0]
                    r.append(f.astype(np.int16))
                w.load(st); F.append([(np.abs(r[i]-r[5]).max(2)>40).sum() for i in range(5)])
            if t%8==0: a=int(g.integers(5))
            f,e=w.look(a); E.append(f); S.append(e); D.append(a)
        O.append((np.stack(E[:240]),np.stack(S[:240]),np.array(D[:240]),w.name5.copy(),np.array(F,float),'arm'))
    return O
def tallies(X,groups=16):
    last=np.stack([x[4][4] for x in X]); before=np.stack([x[4][:4].mean(0) for x in X]); n=len(X); nm=np.arange(n)%groups; ok=(last.max(1)>=6)&(last.max(1)>last.min(1)); print(n,'lives | movements that end up different from doing nothing: %.2f | moments asked %d'%((last>=6).mean(),ok.sum())); P1=[];P2=[]
    for e,_,d,f5,F,_n in X:
        z=e.astype(np.float32).reshape(240,32,2,32,2,3).mean((2,4)).reshape(240,-1); dd=d[1:]; mu=np.abs(z[1:]-z[:-1]).mean(1); far=((z[:-1]-z[-1])**2).sum(1); W=np.exp(-(far-far.min())/(np.median(far)+1e-6)/.3)+1e-6; P1.append([mu[dd==i].mean() if (dd==i).any() else 0 for i in range(5)]); P2.append([(W[dd==i]*mu[dd==i]).sum()/W[dd==i].sum() if (dd==i).any() else 0 for i in range(5)])
    for k,P in (('by lot',np.random.default_rng(3).random((n,5))),('tally of how much moved',P1),('the same, by likeness to now',P2),('forked at four moments before',before),('the truth',last)):
        P=np.asarray(P,float)+np.random.default_rng(0).random((n,5))*1e-9; g=last[np.arange(n),P.argmax(1)]/np.maximum(last.mean(1),1e-9); pr=np.array([np.mean([(P[i,a]>P[i,b])==(last[i,a]>last[i,b]) for a in range(5) for b in range(a) if last[i,a]!=last[i,b]] or [np.nan]) for i in range(n)]); se=lambda v:np.nanstd(v[ok])/ok.sum()**.5; print(f'   {k:32s} effect {g[ok].mean():.2f}+-{se(g):.2f} | pairs {np.nanmean(pr[ok]):.3f}+-{se(pr):.3f}',flush=True)
if __name__=='__main__':
    seed,n=int(sys.argv[1]),int(sys.argv[2]); t0=time.time(); jobs=[([seed*100000+i for i in k],seed*1000+j) for j,k in enumerate(np.array_split(np.arange(n),24))]
    with mp.Pool(8) as p: X=sum(p.map(price,jobs,chunksize=1),[])
    print('%.0f looks a second'%(n*481/(time.time()-t0))); tallies(X)
    from PIL import Image; k=[np.concatenate(list(x[0][[10,60,110,160,210,239]]),1) for x in X[:3]]; Image.fromarray(np.concatenate(k)).resize((1536,768),0).save('D:/ATANOR-experiments/world-first/out/arm_life.png')
