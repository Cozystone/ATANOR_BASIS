import sys, os, time; sys.path[:0] = ['WORK/nursery/body']
import mujoco, numpy as np, table as T, cv2
m, d = T.table(seed=1); print('bodies', m.nbody, 'joints', [m.joint(i).name for i in range(m.njnt)], 'actuators', [m.actuator(i).name for i in range(m.nu)], 'cameras', [m.camera(i).name for i in range(m.ncam)])
H, W = 120, 360; R = mujoco.Renderer(m, H, W); out = []
for q in ((0, -1.8), (-.8, -1.35), (.8, -1.35), (0, -1.25)):
    d.joint('Rotation').qpos[0], d.joint('Pitch').qpos[0] = q; mujoco.mj_forward(m, d); t = time.time(); R.update_scene(d, 'head'); x = R.render(); out.append(x.copy())
print('a picture takes ms', round((time.time() - t) * 1000, 2)); print('things at', [d.body(f'thing{i}').xpos.round(3).tolist() for i in range(3)]); cv2.imwrite('table.png', cv2.resize(np.vstack(out), None, fx=2, fy=2, interpolation=0)[..., ::-1])
