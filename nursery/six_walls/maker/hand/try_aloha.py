import mujoco, numpy as np, time, cv2
P = 'D:/ATANOR-experiments/robot_models/menagerie_two_arms/aloha/scene.xml'
s = mujoco.MjSpec.from_file(P); w = s.worldbody
for i, x in enumerate((-.12, 0., .12)):
    b = w.add_body(name=f'thing{i}', pos=[x, 0, .03]); b.add_freejoint(); b.add_geom(name=f'thing{i}', type=mujoco.mjtGeom.mjGEOM_BOX, size=[.025] * 3, rgba=[.8, .2 + .3 * i, .2, 1], mass=.05, friction=[1, .02, .002])
m = s.compile(); d = mujoco.MjData(m); print('dt', m.opt.timestep, 'nv', m.nv, 'nu', m.nu, 'keys', [m.key(i).name for i in range(m.nkey)], 'cams', [m.camera(i).name for i in range(m.ncam)], 'ngeom', m.ngeom)
print('act', [(m.actuator(i).name, m.actuator_ctrlrange[i].round(2).tolist()) for i in range(m.nu)])
from mujoco import MjData
k = m.key(0) if m.nkey else None; q = d.qpos.copy(); 
if m.nkey: print('key q', m.key_qpos[0][:16].round(3), 'ctrl', m.key_ctrl[0].round(3)); d.qpos[:16] = m.key_qpos[0][:16]; d.ctrl[:] = m.key_ctrl[0]
mujoco.mj_forward(m, d); t = time.time(); 
for _ in range(2000): mujoco.mj_step(m, d)
print('steps a second, one thread', round(2000 / (time.time() - t)))
R = mujoco.Renderer(m, 240, 320); out = []
for c in ('overhead_cam', 'teleoperator_pov', 'collaborator_pov'):
    t = time.time(); 
    for _ in range(5): R.update_scene(d, c); x = R.render()
    print(c, 'ms a picture', round((time.time() - t) / 5 * 1000, 2)); out.append(x.copy())
cv2.imwrite('aloha.png', np.hstack(out)[..., ::-1])
print('left hand', d.site('left/gripper').xpos.round(3) if 'left/gripper' in [m.site(i).name for i in range(m.nsite)] else [m.site(i).name for i in range(m.nsite)])
