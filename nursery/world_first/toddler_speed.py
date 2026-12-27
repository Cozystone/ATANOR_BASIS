"""How fast can the seated toddler live, with its legs taken off the reckoning, and how often are its own hands in view while it moves by lot?  (first person, 64x64, 7.5 looks a second)"""
import numpy as np,time,multiprocessing as mp,sys
H='D:/ATANOR-experiments/robot_models/menagerie_two_arms/toddlerbot_2xc/toddlerbot_2xc_pos.xml'
def build(legs,dt,seed=1):
    import mujoco; G=mujoco.mjtGeom; s=mujoco.MjSpec.from_file(H); m=s.compile(); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); mujoco.mj_forward(m,d); R=d.body('head').xmat.reshape(3,3).copy(); z=d.body('torso').xpos.copy(); hq={m.joint(i).name:float(d.qpos[m.jnt_qposadr[i]]) for i in range(1,m.njnt)}; hc={m.actuator(i).name:float(d.ctrl[i]) for i in range(m.nu)}
    s=mujoco.MjSpec.from_file(H); [s.delete(k) for k in list(s.keys)]; w=s.worldbody; s.option.timestep=dt; [s.delete(j) for j in list(s.joints) if j.name=='torso_freejoint']; s.body('torso').pos=z; v=s.visual; v.global_.offwidth=v.global_.offheight=256; v.quality.shadowsize=0; v.map.znear=.005
    if not legs:
        for b in list(s.bodies):
            if b.name in('left_hip_pitch_link','right_hip_pitch_link') or (b.name and 'hip' in b.name and 'pelvis' in (b.parent.name or '')): s.delete(b)
    w.add_light(pos=[.3,.2,1.5],dir=[-.1,-.1,-1],diffuse=[.7]*3,ambient=[.35]*3); top=z[2]-.10; w.add_geom(name='table',type=G.mjGEOM_BOX,size=[.17,.28,.01],pos=[z[0]+.26,0,top],rgba=[.85,.65,.4,1]); w.add_geom(type=G.mjGEOM_PLANE,size=[3,3,.1]); g=np.random.default_rng(seed)
    for i in range(5): r=g.uniform(.012,.025); b=w.add_body(name=f'thing{i}',pos=[z[0]+g.uniform(.14,.3),g.uniform(-.15,.15),top+.05]); b.add_freejoint(); b.add_geom(type=[G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER][i%3],size=[r,r,r],rgba=[*g.uniform(.1,1,3),1],density=300)
    f=np.array([.72,0,-.69]); x=np.cross(f,[0,0,1]); x/=np.linalg.norm(x); q=np.zeros(4); mujoco.mju_mat2Quat(q,(R.T@np.stack([x,np.cross(x,f),-f],1)).ravel()); s.body('head').add_camera(name='own',pos=(R.T@np.array([.045,0,.02])).tolist(),quat=q.tolist(),fovy=85); m=s.compile(); d=mujoco.MjData(m)
    for i in range(m.njnt):
        if m.joint(i).name in hq: d.qpos[m.jnt_qposadr[i]]=hq[m.joint(i).name]
    for i in range(m.nu): d.ctrl[i]=hc[m.actuator(i).name]
    mujoco.mj_forward(m,d); return m,d
def run(x):
    import mujoco; seed,legs,dt=x; m,d=build(legs,dt,seed); g=np.random.default_rng(seed); r=mujoco.Renderer(m,64,64); sg=mujoco.Renderer(m,64,64); sg.enable_segmentation_rendering(); ease=d.ctrl.copy(); lo,hi=m.actuator_ctrlrange.T; A=[i for i in range(m.nu) if any(k in m.actuator(i).name for k in('shoulder','elbow','wrist','neck'))]; L=[i for i in A if 'left' in m.actuator(i).name]; hand=lambda s:{i for i in range(m.ngeom) if m.body(m.geom_bodyid[i]).name==s+'_hand'}; hl,hr=hand('left'),hand('right'); seen=np.zeros(3); mv=0; n=240; tp=tr=0; tabs=[m.body(f'thing{i}').id for i in range(5)]; bad=0
    for t in range(n):
        if t%8==0: j=A[g.integers(len(A))]; k=g.choice([-1,1])
        d.ctrl[:]+=.03*(ease-d.ctrl); d.ctrl[j]=np.clip(d.ctrl[j]+k*.18,lo[j],hi[j]); q=d.xpos[tabs].copy(); a=time.time(); mujoco.mj_step(m,d,int(round(.1333/dt))); b=time.time(); r.update_scene(d,'own'); r.render(); tr+=time.time()-b; tp+=b-a; mv+=(np.linalg.norm(d.xpos[tabs]-q,axis=1)>.002).any(); bad+=not np.isfinite(d.qpos).all() or np.abs(d.qvel).max()>200
        sg.update_scene(d,'own'); ids=set(np.unique(sg.render()[...,0])); l,h=bool(ids&hl),bool(ids&hr); seen+=(l,h,l and h)
    return seen/n,mv/n,tp/n*1e3,tr/n*1e3,bad/n,m.nv
if __name__=='__main__':
    for legs,dt in ((True,.002),(False,.002),(False,.004)):
        with mp.Pool(6) as p: R=p.map(run,[(s,legs,dt) for s in range(12)],chunksize=2)
        print('legs' if legs else 'no legs','step',dt,'degrees of freedom',R[0][5],'| left hand in view %.2f right %.2f both %.2f'%tuple(np.mean([r[0] for r in R],0)),'| a thing moves %.2f | physics %.1f ms picture %.1f ms | broken looks %.3f'%tuple(np.mean([r[1:5] for r in R],0)),flush=True)
