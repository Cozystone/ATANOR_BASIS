"""Plan B with a company's arm, unchanged (SO-ARM100, The Robot Studio, Apache-2.0, from google-deepmind/mujoco_menagerie): all six joints, gripper too.  How it looks to an eye above its own shoulder, and how many looks a second."""
import numpy as np,time,multiprocessing as mp
HOME='D:/ATANOR-experiments/robot_models/menagerie_so100/trs_so_arm100/so_arm100.xml'
def build(g):
    import mujoco; s=mujoco.MjSpec.from_file(HOME); w=s.worldbody; c=lambda:[*g.uniform(.1,1,3),1.]; G=mujoco.mjtGeom; s.visual.global_.offwidth=480; s.visual.global_.offheight=480; s.visual.quality.shadowsize=0
    w.add_light(pos=[0,0,2],dir=[0,0,-1],diffuse=[.7]*3,ambient=[.3]*3); w.add_geom(type=G.mjGEOM_PLANE,size=[1,1,.1],rgba=c()); w.add_camera(name='eye',pos=[0,-.72,.5],xyaxes=[1,0,0,0,.72,.69],fovy=48)
    for p,z in (([0,-.52,.04],[.36,.01,.02]),([-.36,-.24,.04],[.01,.29,.04]),([.36,-.24,.04],[.01,.29,.04])): w.add_geom(type=G.mjGEOM_BOX,size=z,pos=p,rgba=c())
    for i in range(5):
        r=g.uniform(.015,.032); b=w.add_body(pos=[g.uniform(-.24,.24),g.uniform(-.42,-.2),.05]); b.add_freejoint(); t=(G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER,G.mjGEOM_CAPSULE)[g.integers(4)]; b.add_geom(type=t,size=[r,r,r],rgba=c(),density=300)
    m=s.compile(); return m,mujoco.MjData(m)
def run(x):
    s,size=x; import mujoco; g=np.random.default_rng(s); W=[(*build(g),) for _ in range(4)]; W=[(m,d,mujoco.Renderer(m,size,size)) for m,d in W]; tp=tr=0; F=[]; t0=time.time(); n=240
    lo,hi=W[0][0].actuator_ctrlrange.T
    for m,d,r in W: d.qpos[:6]=[0,-1.6,1.4,.8,0,.3]; d.ctrl[:]=d.qpos[:6]
    for k in range(n):
        m,d,r=W[k%4]; d.ctrl[:]=np.clip(d.ctrl+g.uniform(-.25,.25,6),lo,hi); a=time.time(); mujoco.mj_step(m,d,int(round(8/60/m.opt.timestep))); b=time.time(); r.update_scene(d,'eye'); f=r.render(); tr+=time.time()-b; tp+=b-a
        if k>n-5: F.append(f.copy())
    return n/(time.time()-t0),tp/n*1e3,tr/n*1e3,np.stack(F),W[0][0].opt.timestep,W[0][0].nu
if __name__=='__main__':
    from PIL import Image
    with mp.Pool(8) as p: R=p.map(run,[(i,64) for i in range(8)])
    print('8 processes: %.0f looks a second in all | physics %.1f ms, picture %.1f ms a look | step %.4f s, %d motors'%(sum(r[0] for r in R),np.mean([r[1] for r in R]),np.mean([r[2] for r in R]),*R[0][4:]))
    big=run((0,400)); a=np.concatenate(list(big[3]),1); b=np.concatenate(list(R[0][3]),1).repeat(400//64,0).repeat(400//64,1); b=np.pad(b,((0,0),(0,a.shape[1]-b.shape[1]),(0,0))); Image.fromarray(np.concatenate([a,b])).save('D:/ATANOR-experiments/world-first/out/plan_b_arm.png')
