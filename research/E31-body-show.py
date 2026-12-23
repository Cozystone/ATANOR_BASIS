"""By hand, only to see that the table works: turn over each thing and come down on it. The infant is never given this."""
import mujoco, numpy as np, table as T, time
from PIL import Image
hit = []; n = 0; t0 = time.time()
for seed in range(8):
    m, d = T.table(seed=seed)
    if seed == 0: print('joints', [m.joint(i).name for i in range(m.njnt)], 'motors', [m.actuator(i).name for i in range(m.nu)])
    R = mujoco.Renderer(m, 360, 480) if seed == 0 else None; F = []
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0, -.2, .08]; cam.distance, cam.azimuth, cam.elevation = .85, 60, -28; up = mujoco.MjvCamera(); up.lookat[:] = [0, -.24, 0]; up.distance, up.azimuth, up.elevation = .6, 90, -80
    for i in range(3):
        x = d.body(f'thing{i}').xpos; yaw = np.arctan2(x[0], -(x[1] + .0452)); got = -1
        for ph, (a, b, k) in enumerate(((yaw, -1.8, 200), (yaw, -1.2, 200), (yaw, -1.8, 120))):
            s = d.ctrl.copy()
            for q in range(k):
                d.ctrl[:] = s + (np.array([a, b]) - s) * min(1, q / (k * .6)); mujoco.mj_step(m, d); n += 1
                if ph == 1 and got < 0: got = T.touched(m, d)
                if R and q % 12 == 0:
                    v = []
                    for c in (cam, up): R.update_scene(d, c); v.append(R.render().copy())
                    F.append(Image.fromarray(np.hstack(v)))
            if ph == 0: turned = float(d.joint('Rotation').qpos[0])
        hit.append(got == i)
        if seed == 0: print('thing', i, 'asked yaw', round(float(yaw), 2), 'reached', round(turned, 2), 'touched', got, 'held joints', [round(float(d.joint(j).qpos[0]), 2) for j in T.HELD])
    if R: F[0].save('arm.gif', save_all=True, append_images=F[1:], duration=48, loop=0); F[25].save('arm.png'); R.close()
print('touched the right thing', sum(hit), 'of', len(hit), '; steps a second in one thread', int(n / (time.time() - t0)))
