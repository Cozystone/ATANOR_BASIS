"""The next body and its table (plan B, 12-28): ToddlerBot 2XC (Stanford, MIT, mujoco_menagerie 0b8773ab), seated, two arms of seven joints, a neck, its own eye in its own head.
Its surfaces are thinned to be drawn fast; joints, weights and strengths are its own.  Legs taken off (it sits).  Given by me: where the eye sits, how it sits, the table and what lies there."""
import numpy as np,os,sys,time
R='D:/ATANOR-experiments/robot_models/menagerie_two_arms/toddlerbot_2xc/'; O='D:/ATANOR-experiments/world-first/out/'; NF=int(os.environ.get('NF','4')); NA=int(os.environ.get('NA','7')); NT=NF+NA; DT=.004; STEP=33
ARM=['shoulder_pitch','shoulder_roll','shoulder_yaw_drive','elbow_roll','elbow_yaw_drive','wrist_pitch_drive','wrist_roll']; MOT=[f'{q}_{a}' for q in('left','right') for a in ARM]+['neck_yaw_drive','neck_pitch_act']
def thin(grid=.004):
    f=O+'toddler_thin.npz'
    if os.path.exists(f): return np.load(f)
    import mujoco; m=mujoco.MjSpec.from_file(R+'toddlerbot_2xc_pos.xml').compile(); D={}
    for i in range(m.nmesh):
        v=m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]]; F=m.mesh_face[m.mesh_faceadr[i]:][:m.mesh_facenum[i]]; k,inv=np.unique(np.floor(v/grid).astype(int),axis=0,return_inverse=True); inv=inv.ravel(); c=np.zeros((len(k),3)); np.add.at(c,inv,v); c/=np.bincount(inv)[:,None]; q=inv[F]; q=q[(q[:,0]!=q[:,1])&(q[:,1]!=q[:,2])&(q[:,0]!=q[:,2])]; q=q[np.unique(np.sort(q,1),axis=0,return_index=True)[1]]; D[m.mesh(i).name+'|v']=c; D[m.mesh(i).name+'|f']=q; D[m.mesh(i).name+'|p']=np.r_[m.mesh_pos[i],m.mesh_quat[i]]
    np.savez_compressed(f,**D); return np.load(f)
REST=dict(shoulder_pitch=-1.17,shoulder_roll=.05,shoulder_yaw_drive=.47,elbow_roll=-.31,elbow_yaw_drive=0,wrist_pitch_drive=-.93,wrist_roll=-.22); MIRROR=dict(shoulder_pitch=-1,shoulder_roll=1,shoulder_yaw_drive=-1,elbow_roll=1,elbow_yaw_drive=-1,wrist_pitch_drive=-1,wrist_roll=1); POSE={**{'left_'+k:v for k,v in REST.items()},**{'right_'+k:v*MIRROR[k] for k,v in REST.items()}}
V=lambda k,d:float(os.environ.get(k,d))
LONG=int(os.environ.get('LONG','0'))      # LONG=4: the restless hand goes on with a movement for 4 to 32 looks (.5 to 4 s) instead of 1 to 16; as a reach does
def build(g,top=V('TOP',.285),near=(V('NEAR',.09),V('FAR',.21)),wide=V('WIDE',.1)):
    import mujoco; G=mujoco.mjtGeom; s=mujoco.MjSpec.from_file(R+'toddlerbot_2xc_pos.xml'); m=s.compile(); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); mujoco.mj_forward(m,d); H=d.body('head').xmat.reshape(3,3).copy(); z=d.body('torso').xpos.copy(); hc={m.actuator(i).name:float(d.ctrl[i]) for i in range(m.nu)}
    s=mujoco.MjSpec.from_file(R+'toddlerbot_2xc_pos.xml'); [s.delete(k) for k in list(s.keys)]; T=thin(); w=s.worldbody
    for e in s.meshes:
        n=e.name or os.path.splitext(os.path.basename(e.file))[0]; e.name=n; e.file=''; e.scale=[1,1,1]; e.refpos=[0,0,0]; e.refquat=[1,0,0,0]; P=T[n+'|p']; Q=np.zeros(9); mujoco.mju_quat2Mat(Q,P[3:]); e.uservert=(T[n+'|v']@Q.reshape(3,3).T+P[:3]).astype(np.float32).ravel(); e.userface=T[n+'|f'].astype(np.int32).ravel(); e.inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for b in list(s.bodies):
        if b.name in('left_hip_pitch_link','right_hip_pitch_link'): s.delete(b)
    [s.delete(j) for j in list(s.joints) if j.name=='torso_freejoint']; s.body('torso').pos=z; s.option.timestep=DT; s.option.cone=mujoco.mjtCone.mjCONE_PYRAMIDAL; s.option.impratio=1; v=s.visual; v.global_.offwidth=v.global_.offheight=512; v.quality.shadowsize=0; v.quality.offsamples=2; v.map.znear=.004
    w.add_light(pos=[.3,.2,1.5],dir=[-.1,-.1,-1],diffuse=[.6]*3,ambient=[.4]*3); x0,x1=z[0]+near[0]-.03,z[0]+near[1]+.05; w.add_geom(name='table',type=G.mjGEOM_BOX,size=[(x1-x0)/2,wide+.03,.01],pos=[(x0+x1)/2,0,top-.01]); w.add_geom(name='floor',type=G.mjGEOM_PLANE,size=[3,3,.1])
    for i,(p,q) in enumerate((([x1,0,top+.02],[.005,wide+.03,.03]),([(x0+x1)/2,wide+.03,top+.02],[(x1-x0)/2,.005,.03]),([(x0+x1)/2,-wide-.03,top+.02],[(x1-x0)/2,.005,.03]),([x0,0,top+.005],[.004,wide+.03,.015]))): w.add_geom(name=f'rim{i}',type=G.mjGEOM_BOX,size=q,pos=p)
    for i in range(NF): r=g.uniform(.012,.024); b=w.add_body(name=f'thing{i}',pos=[z[0]+.15,0,top+.1*i+.1]); b.add_freejoint(); b.add_geom(name=f'thing{i}',type=(G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER,G.mjGEOM_CAPSULE)[g.integers(4)],size=[r,r*g.uniform(.6,1.4),r*g.uniform(.6,1.4)],density=300,friction=[.8,.01,.001],condim=4)
    H_=mujoco.mjtJoint.mjJNT_HINGE; S_=mujoco.mjtJoint.mjJNT_SLIDE      # a play board: things that stay in reach.  0 rocks and comes back, 1 slides along a rail, 2 turns about a post
    for i in range(NF,NT):
        k=(i-NF)%3; r=g.uniform(.010,.017); h=g.uniform(.03,.07); b=w.add_body(name=f'thing{i}',pos=[z[0]+.15,.03*i,top]); q=dict(name=f'thing{i}',density=200,friction=[.8,.01,.001],condim=4,contype=4,conaffinity=2); T_=(G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER)[g.integers(3)]; bar=dict(type=G.mjGEOM_CAPSULE,density=100,contype=4,conaffinity=2)
        if k==0:
            for ax in([1,0,0],[0,1,0]): b.add_joint(type=H_,axis=ax,range=[-1.1,1.1],limited=True,stiffness=g.uniform(.01,.04),damping=g.uniform(.0003,.0015),armature=2e-5)
            b.add_geom(size=[.004,0,0],fromto=[0,0,.008,0,0,h],**bar); b.add_geom(type=T_,size=[r]*3,pos=[0,0,h],**q)
        elif k==1: a=g.uniform(0,np.pi); b.add_joint(type=S_,axis=[np.cos(a),np.sin(a),0],range=[-.04,.04],limited=True,damping=g.uniform(.05,.4),frictionloss=.02,armature=.002); b.add_geom(type=T_,size=[r*1.2]*3,pos=[0,0,h*.6],**q)
        else:
            L=g.uniform(.022,.034); b.add_joint(type=H_,axis=[0,0,1],damping=g.uniform(.00005,.0004),frictionloss=.0003,armature=2e-5); b.add_geom(size=[.004,0,0],fromto=[-L,0,h*.7,L,0,h*.7],**bar); b.add_geom(type=T_,size=[r*.8]*3,pos=[L,0,h*.7],**q); b.add_geom(type=G.mjGEOM_SPHERE,size=[r*.6]*3,pos=[-L,0,h*.7],density=200,contype=4,conaffinity=2)
    f=np.array([.72,0,-.69]); x=np.cross(f,[0,0,1]); x/=np.linalg.norm(x); q=np.zeros(4); mujoco.mju_mat2Quat(q,(H.T@np.stack([x,np.cross(x,f),-f],1)).ravel()); s.body('head').add_camera(name='own',pos=(H.T@np.array([.045,0,.02])).tolist(),quat=q.tolist(),fovy=85); w.add_camera(name='out',pos=[z[0]+.62,-.42,z[2]+.32],xyaxes=[.56,.83,0,-.36,.24,.9],fovy=45)
    for e in s.geoms:      # its arms, trunk and head can touch the table and the things (arm against arm, arm against trunk: the maker's own list)
        if e.name and e.name.endswith('_collision') and any(k in e.name for k in('shoulder','elbow','wrist','hand')): e.contype=2; e.conaffinity=5; e.condim=4; e.friction=[.8,.01,.001]
    m=s.compile(); return m,hc,z,(x0,x1,top,wide)
PART=['shoulder_yaw_link','elbow_roll_link','elbow_yaw_link','wrist_pitch_link']
class Shapes:
    def __init__(s,seed,k=3,eyes=True,**kw):
        import mujoco; g=np.random.default_rng(seed); s.b=[build(g,**kw) for _ in range(k)]; s.r=[mujoco.Renderer(b[0],64,64) if eyes else None for b in s.b]
class Toddler:
    """a stay: five movements under names drawn anew, each one joint one way (arms and neck); other things, other colours.  Sees from its own head; hears motors and knocks; feels how its joints stand and turn, and where it is touched and how hard.  Nothing told."""
    def __init__(s,shapes,seed): import mujoco; s.mj=mujoco; s.sh=shapes; s.g=np.random.default_rng(seed); s.go()
    def go(s):
        g=s.g; k=g.integers(len(s.sh.b)); s.m,hc,z,s.box=s.sh.b[k]; s.r=s.sh.r[k]; m=s.m; s.d=d=s.mj.MjData(m); x0,x1,top,wide=s.box; s.aid=[m.actuator(n).id for n in MOT]; jid=[m.actuator_trnid[a,0] for a in s.aid]; s.qa,s.va=m.jnt_qposadr[jid],m.jnt_dofadr[jid]; s.lo,s.hi=m.jnt_range[jid].T
        c=np.array([hc[m.actuator(i).name] for i in range(m.nu)]); [c.__setitem__(m.actuator(q).id,v) for q,v in POSE.items()]; s.rest_=c.copy(); c[s.aid]=np.clip(c[s.aid]+g.normal(0,.12,16),s.lo,s.hi); d.ctrl[:]=c; s.ease=c.copy(); s.there=np.r_[g.permutation(NF)<g.integers(1,NF+1),g.permutation(NA)<g.integers(min(4,NA),NA+1)]; s.tq=[m.jnt_qposadr[m.body(f'thing{i}').jntadr[0]] for i in range(NF)]; s.tv=np.array([m.jnt_dofadr[m.body(f'thing{i}').jntadr[0]] for i in range(NF)],int); s.tb=[m.body(f'thing{i}').id for i in range(NT)]; s.tg=[m.geom(f'thing{i}').id for i in range(NT)]; m.body_pos[s.tb[NF:]]=[5,5,0]
        for i,q in enumerate(s.tq): d.qpos[q:q+3]=[5+i,5,.05]
        up=c.copy(); up[m.actuator('left_shoulder_pitch').id]-=.9; up[m.actuator('right_shoulder_pitch').id]+=.9; hi=m.geom_pos[:,2].copy(); fix=[m.geom(k).id for k in('table','rim0','rim1','rim2','rim3')]; m.geom_pos[fix,2]-=1; d.ctrl[:]=up      # the table is brought once its arms are up
        for _ in range(12): s.mj.mj_step(m,d,20)
        m.geom_pos[fix,2]=hi[fix]; d.ctrl[:]=c
        for _ in range(12): s.mj.mj_step(m,d,20)
        for i,q in enumerate(s.tq):
            if s.there[i]: d.qpos[q:q+3]=[g.uniform(x0+.03,x1-.03),g.uniform(-wide,wide),top+.03+.03*i]; d.qvel[s.tv[i]:s.tv[i]+6]=0
        for i in range(NF,NT):
            if s.there[i]: hand=d.xpos[m.body(('left' if g.random()<.5 else 'right')+'_hand').id]; m.body_pos[s.tb[i]]=[np.clip(hand[0]+g.normal(0,.035),x0+.02,x1-.02),np.clip(hand[1]+g.normal(0,.04),-wide,wide),top]
        for _ in range(8): s.mj.mj_step(m,d,20)
        a=g.permutation(32)[:5]; s.real=np.stack([a//2,(a%2)*2-1],1); s.pace=g.uniform(.06,.16,16); s.name5=g.choice(18,5,replace=False); s.left=int(g.integers(225,676)); s.name='toddler'; s.rest=g.random()*.3; s.hold=0; s.size=np.array([m.geom(f'thing{i}').size[0] for i in range(NT)])
        s.bp=m.body_pos[s.tb[NF:]].copy(); s.at=s.things().copy(); s.sp=np.zeros((NT,3)); s.look0=g.uniform(.1,1,(NT+2,3)); s.gid=list(s.tg)+[m.geom('table').id,m.geom('floor').id]; s.part={}
        for b in range(m.nbody):
            n=m.body(b).name; h=0 if n.startswith('left') else 1
            if n.endswith('hand'): s.part[b]=(h*10+4,True)
            elif n in('torso','head'): s.part[b]=(20+(n=='head'),False)
            else:
                for i,p in enumerate(PART):
                    if n.endswith(p): s.part[b]=(h*10+i,False)
        s.next()
    def next(s):
        if s.hold<=0: s.now=5 if s.g.random()<s.rest else int(s.g.integers(5)); s.hold=int(LONG*np.exp(s.g.random()*np.log(33/LONG))) if LONG else int(np.exp(s.g.random()*np.log(17)))
        s.hold-=1; return s.now
    def save(s): return [x.copy() for x in (s.d.qpos,s.d.qvel,s.d.ctrl,s.d.qacc_warmstart)]+[s.at.copy(),s.sp.copy()]
    def load(s,o):
        for a,b in zip((s.d.qpos,s.d.qvel,s.d.ctrl,s.d.qacc_warmstart,s.at,s.sp),o): a[:]=b
    def things(s): return s.d.geom_xpos[s.tg]*s.there[:,None]
    def felt(s):
        """22 places of the skin: upper arm, elbow, forearm, wrist and the six sides of each hand; trunk, head.  The table, things, and its own other hand are felt alike: by how hard they press"""
        d,m=s.d,s.m; t=np.zeros(22); f=np.zeros(6)
        for i in range(d.ncon):
            c=d.contact[i]; bs=(m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2])
            for b in bs:
                if b in s.part:
                    s.mj.mj_contactForce(m,d,i,f); k,hand=s.part[b]; n=np.linalg.norm(f[:3])
                    if hand: q=d.xmat[b].reshape(3,3).T@(c.pos-d.xpos[b]-0)/np.array([.037,.025,.01]); ax=int(np.abs(q).argmax()); k+=ax*2+(q[ax]>0)
                    t[k]+=n
        return t
    def look(s,i,draw=True):
        d,m=s.d,s.m; m.body_pos[s.tb[NF:]]=s.bp      # several lives share a model: each puts its own play board back
        if i is not None: j,w=s.real[i]; a=s.aid[j]; d.ctrl[a]=np.clip(d.ctrl[a]+w*s.pace[j],s.lo[j],s.hi[j])
        d.ctrl[:]+=.05*(s.ease-d.ctrl); E=np.zeros((10,64)); B=np.zeros((10,64)); f=(20+38*(1-(s.size-.012)/.012)).astype(int).clip(20,58)
        for t in range(10):
            s.mj.mj_step(m,d,4 if t<3 else 3); n=4 if t<3 else 3; y=s.things(); u=(y-s.at)/(n*DT); k=np.linalg.norm(u-s.sp,axis=1); s.at[:]=y; s.sp[:]=u; q=d.qvel[s.va]; E[t,2:18]+=np.abs(q)*.4; np.add.at(E[t],f,k*4); np.add.at(E[t],f+2,k*2)
            if t in(1,4,7,9) or t==0: tc=s.felt()
            B[t,:16]=d.qpos[s.qa]; B[t,16:32]=q; B[t,32:54]=tc
        ear=np.clip(np.log1p(E*20)*50,0,255).astype(np.uint8); b=np.empty((10,64),np.uint8); b[:,:16]=np.clip(128+B[:,:16]*40,0,255); b[:,16:32]=np.clip(128+np.arcsinh(B[:,16:32]*4)*30,0,255); b[:,32:]=np.clip(np.log1p(B[:,32:]*10)*50,0,255)
        if not draw: return None,ear,b
        for c,g_ in zip(s.look0,s.gid): m.geom_rgba[g_,:3]=c
        s.mj.mj_kinematics(m,d); s.mj.mj_comPos(m,d); s.mj.mj_camlight(m,d); s.r.update_scene(d,'own'); return s.r.render().copy(),ear,b
def price(x):
    """at looks 120, 180, 240 of a restless life: each of its movements held 8 looks, against doing nothing; how far the things end up from where they would have been, how many dots differ, whether its own two hands touched"""
    seeds,s0=x; sh=Shapes(s0,2); R=[]
    for sd in seeds:
        w=Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(sd+1); a=0; mv=[]; tch=[]; p=w.things().copy()
        for t in range(241):
            if t in(120,180,240):
                st=w.save(); q=[]; e=[]
                for i in(0,1,2,3,4,None):
                    w.load(st)
                    for k in range(8): o=w.look(i,k==7)
                    q.append(w.things().copy()); e.append(o[0].astype(np.int16))
                w.load(st); R.append([(int(w.real[i][0]),int(w.real[i][1]),float(np.linalg.norm(q[i]-q[5],axis=1).max()*100),int((np.abs(e[i]-e[5]).max(2)>40).sum())) for i in range(5)]+[sd])
            if t%8==0:
                if t: n=w.things().copy(); mv.append(np.linalg.norm(n-p,axis=1).max()*100); p=n
                a=int(g.integers(5))
            o=w.look(a,False); tch.append([(o[2][:,36:42]>0).any() or (o[2][:,46:52]>0).any(),(o[2][:,32:54]>0).any()]); 
        R.append(('life',np.mean(np.array(mv)>.5),*np.mean(tch,0),float(np.isfinite(w.d.qpos).all()),int((w.things()[:NF][w.there[:NF]][:,2]<w.box[2]-.03).sum())))
    return R
    
def both(o): return np.concatenate([o[1],o[2]],1)      # what it hears and what it feels, side by side: 10 x 128
def move(w,i): n=18 if i==5 else int(w.name5[i]); o=w.look(None if i==5 else int(i)); w.left-=1; (w.left<=0) and w.go(); return o[0],both(o),n
def work(c,n,seed):
    sh=Shapes(seed,4); w=[Toddler(sh,seed+1+i) for i in range(n)]; name=lambda x:18 if x.now==5 else x.name5[x.now]
    while True:
        T=c.recv()
        if T is None: return
        M,E,A,D,N=np.empty((T,n,5),int),np.empty((T,n,64,64,3),np.uint8),np.empty((T,n,10,128),np.uint8),np.empty((T,n),int),np.empty((T,n),int)
        for t in range(T):
            for i,x in enumerate(w): M[t,i]=x.name5; E[t,i],A[t,i],D[t,i]=move(x,x.now); x.next(); N[t,i]=name(x)
        c.send((E,A,D,N,M))
class ManyToddlers:
    def __init__(s,n,seed,procs=int(os.environ.get('HANDS_ON','22'))):
        import multiprocessing as mp; s.c=[]; at=0
        for k in np.array_split(np.arange(n),procs): a,b=mp.Pipe(); mp.Process(target=work,args=(b,len(k),seed*100000+at*100),daemon=True).start(); s.c.append(a); at+=len(k)
    def stretch(s,T): [c.send(T) for c in s.c]; o=[c.recv() for c in s.c]; return [np.concatenate([x[i] for x in o],1) for i in range(5)]
def pair(x):
    seeds,s0=x; sh=Shapes(s0); O_=[]
    for sd in seeds:
        g=np.random.default_rng(sd)
        while True:
            w=Toddler(sh,int(g.integers(1<<30))); w.left=10**9; w.rest=.1; w.hold=0; E,A,D=[],[],[]
            for _ in range(240): w.next(); f,e,n=move(w,w.now); E.append(f); A.append(e); D.append(n)
            i,j=g.choice(5,2,replace=False)
            if min(D.count(int(w.name5[i])),D.count(int(w.name5[j])))<6: continue
            st=w.save(); a=w.look(int(i))[0]; w.load(st); b=w.look(int(j))[0]
            if (np.abs(a.astype(int)-b).max(2)>40).sum()>=6: O_.append((np.stack(E),np.stack(A),np.array(D),int(w.name5[i]),int(w.name5[j]),a,b,'toddler')); break
    return O_
def ask(x):
    """the exam: after 240 looks of a restless life (every movement 8 looks), from that very moment each movement and doing nothing, 8 looks.  Kept: all it saw, heard, felt; and of each of the six, what the skin felt at the end (22 places, coded as the child feels it), how far a thing was shifted from where it would have been, how many dots differ.  hidden: joint and way of each movement"""
    seeds,s0=x; sh=Shapes(s0); O_=[]
    for sd in seeds:
        w=Toddler(sh,sd); w.left=10**9; g=np.random.default_rng(10**9+sd); E,A,D=[],[],[]; a=0
        for t in range(240):
            if t%8==0: a=int(g.integers(5))
            o=w.look(a); E.append(o[0]); A.append(both(o)); D.append(a)
        st=w.save(); tc,q,e=[],[],[]
        for i in(0,1,2,3,4,None):
            w.load(st)
            for k in range(8): o=w.look(i,k==7)
            tc.append(o[2][:,32:54].astype(float).mean(0)); q.append(w.things().copy()); e.append(o[0].astype(np.int16))
        O_.append((np.stack(E),np.stack(A),np.array(D),w.name5.copy(),np.stack(tc),np.array([np.linalg.norm(q[i]-q[5],axis=1).max()*100 for i in range(5)]),np.array([(np.abs(e[i]-e[5]).max(2)>40).sum() for i in range(5)]),w.real.copy()))
    return O_
if __name__=='__main__':
    import mujoco; from PIL import Image; sh=Shapes(1,3); w=[Toddler(sh,i) for i in(3,4,5)]; rows=[]
    for x in w: x.left=10**9
    r=[mujoco.Renderer(b[0],256,256) for b in sh.b]
    for x in w:
        o=[]; q=r[[b[0] for b in sh.b].index(x.m)]; g=np.random.default_rng(0)
        for t in range(97):
            if t%8==0: a=int(g.integers(5))
            f=x.look(a)
            if t in(0,48,96):
                for c in('out','own'): q.update_scene(x.d,c); o.append(q.render().copy())
                o.append(f[0].repeat(4,0).repeat(4,1))
        rows.append(np.concatenate(o,1)); print('hands',x.d.body('left_hand').xpos.round(3),x.d.body('right_hand').xpos.round(3),[(MOT[j],int(v)) for j,v in x.real])
    Image.fromarray(np.concatenate(rows)).save(O+'toddler2.png'); x=w[0]; t=time.time()
    for _ in range(200): x.look(0)
    print('ms a look, all senses',(time.time()-t)*5)
