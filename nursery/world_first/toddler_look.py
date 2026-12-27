"""First look from inside: ToddlerBot (2xc, MIT licence, from google-deepmind/mujoco_menagerie 0b8773ab), sat still at a table; its own head carries the eye."""
import mujoco,numpy as np,time
from PIL import Image
H='D:/ATANOR-experiments/robot_models/menagerie_two_arms/toddlerbot_2xc/toddlerbot_2xc_pos.xml'; G=mujoco.mjtGeom
s=mujoco.MjSpec.from_file(H); m=s.compile(); d=mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m,d,0); mujoco.mj_forward(m,d); R=d.body('head').xmat.reshape(3,3).copy(); p0=d.body('head').xpos.copy(); home=d.qpos.copy(); hc=d.ctrl.copy(); z0=d.body('torso').xpos.copy(); print('torso',z0,'head',p0)
s=mujoco.MjSpec.from_file(H); [s.delete(k) for k in list(s.keys)]; w=s.worldbody
for j in s.joints:
    if j.name=='torso_freejoint': s.delete(j); break
s.body('torso').pos=z0; s.visual.global_.offwidth=s.visual.global_.offheight=512; s.visual.map.znear=.005; w.add_light(pos=[.3,.2,1.5],dir=[-.1,-.1,-1],diffuse=[.7]*3,ambient=[.35]*3)
w.add_texture if False else None
top=z0[2]-.10; w.add_geom(type=G.mjGEOM_BOX,size=[.17,.28,.01],pos=[z0[0]+.26,0,top],rgba=[.85,.65,.4,1]); w.add_geom(type=G.mjGEOM_PLANE,size=[3,3,.1],rgba=[.4,.5,.45,1]); w.add_geom(type=G.mjGEOM_BOX,size=[.02,3,1],pos=[1.6,0,1],rgba=[.75,.8,.9,1])
g=np.random.default_rng(1)
for i in range(5):
    r=g.uniform(.012,.025); b=w.add_body(pos=[z0[0]+g.uniform(.14,.3),g.uniform(-.15,.15),top+.05]); b.add_freejoint(); b.add_geom(type=[G.mjGEOM_SPHERE,G.mjGEOM_BOX,G.mjGEOM_CYLINDER][i%3],size=[r,r,r],rgba=[*g.uniform(.1,1,3),1],density=300)
f=np.array([.80,0,-.60]); x=np.cross(f,[0,0,1]); x/=np.linalg.norm(x); C=np.stack([x,np.cross(x,f),-f],1); L=R.T@C; q=np.zeros(4); mujoco.mju_mat2Quat(q,L.ravel()); s.body('head').add_camera(name='own',pos=(R.T@np.array([.045,0,.02])).tolist(),quat=q.tolist(),fovy=85)
w.add_camera(name='out',pos=[z0[0]+.75,-.55,z0[2]+.35],xyaxes=[.6,.8,0,-.32,.24,.92],fovy=50)
m=s.compile(); d=mujoco.MjData(m); d.qpos[:len(home)-7]=home[7:]; d.ctrl[:]=hc; mujoco.mj_forward(m,d); r=mujoco.Renderer(m,384,384); act={m.actuator(i).name:i for i in range(m.nu)}; print(list(act)); F=[]
def show():
    o=[]
    for c in ('out','own'): r.update_scene(d,c); o.append(r.render().copy())
    e=o[1].reshape(64,6,64,6,3).mean((1,3)).astype(np.uint8); return np.concatenate([*o,e.repeat(6,0).repeat(6,1)],1)
for _ in range(200): mujoco.mj_step(m,d)
F.append(show())
arm=[i for n,i in act.items() if any(k in n for k in('shoulder','elbow','wrist'))]
for t in range(2):
    for i in arm:
        n=m.actuator(i).name; lo,hi=m.actuator_ctrlrange[i]
        if 'shoulder_pitch' in n: d.ctrl[i]=hc[i]+(-1 if 'left' in n else 1)*(.55+.25*t)
        if 'elbow_roll' in n: d.ctrl[i]=hc[i]-(.5+.4*t)
    for _ in range(500): mujoco.mj_step(m,d)
    F.append(show())
    print('hands',d.body('left_hand').xpos.round(3),d.body('right_hand').xpos.round(3),'table top',round(top+.01,3))
Image.fromarray(np.concatenate(F)).save('out/toddler.png'); r.close(); r=mujoco.Renderer(m,64,64); t=time.time()
for _ in range(60): mujoco.mj_step(m,d,66)
a=time.time()
for _ in range(60): r.update_scene(d,'own'); r.render()
print('a look: physics %.1f ms, picture %.1f ms (one process, beside two rearings)'%((a-t)/60*1e3,(time.time()-a)/60*1e3))
