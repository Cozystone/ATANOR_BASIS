import mujoco, numpy as np, table as T, sys
from PIL import Image
out = []; rng = np.random.default_rng(0); P = [(y, p) for y in np.linspace(-.9, .9, 9) for p in (-1.8, -1.45, -1.25)]
for eye in ((0, .2, .42), (0, .1, .6), (.18, .15, .45), (.25, .05, .5), (.3, -.05, .5), (.35, -.1, .42), (0, -.75, .4), (.2, -.7, .4)):
    m, d = T.table(eye=eye); R = mujoco.Renderer(m, 80, 240); R.enable_segmentation_rendering(); vis = np.zeros((len(P), 3)); full = None; g = [m.geom(f'thing{i}').id for i in range(3)]
    arm = [i for i in range(m.ngeom) if m.geom_bodyid[i] and i not in g]; keep = m.geom_group[arm].copy(); hand = 0
    def count(): R.update_scene(d, 'head'); q = R.render(); return np.array([(q[..., 0] == i).sum() for i in g]), q
    m.geom_group[arm] = 5; mujoco.mj_forward(m, d); full, _ = count(); m.geom_group[arm] = keep
    jaw = [i for i in range(m.ngeom) if 'Jaw' in m.body(m.geom_bodyid[i]).name]
    for k, (y, p) in enumerate(P):
        d.joint('Rotation').qpos[0], d.joint('Pitch').qpos[0] = y, p; mujoco.mj_forward(m, d); c, q = count(); vis[k] = c / np.maximum(full, 1); hand += (np.isin(q[..., 0], jaw)).sum() > 60
    print('eye', eye, 'thing size', full.tolist(), 'seen share', vis.mean(0).round(2).tolist(), 'any thing under half', round(float((vis < .5).any(1).mean()), 2), 'own hand in view', round(hand / len(P), 2), flush=True); R.close()
m, d = T.table(eye=(.3, -.05, .5)); R = mujoco.Renderer(m, 160, 480); rows = []
for a in ((0, -1.8), (-.77, -1.5), (-.77, -1.22), (.69, -1.5)):
    d.ctrl[:] = a
    for _ in range(300): mujoco.mj_step(m, d)
    v = []
    for c in ('head', 'wrist'): R.update_scene(d, c); v.append(R.render().copy())
    rows.append(np.hstack(v))
Image.fromarray(np.vstack(rows)).save('eyes.png')
