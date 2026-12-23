"""Draw the arm once in every posture (its picture and how far each dot is), so that thousands of infants can look at once: a posture is looked up, the things are laid in by distance. Table, light and arm are the simulator's own drawing.   python bake.py -> baked.pt"""
import mujoco, numpy as np, torch, table as T, time
H, W, NY, NP = 40, 120, 121, 61; YAW, PIT = np.linspace(-1.2, 1.2, NY), np.linspace(-2.2, -1.1, NP)
def scene():
    m, d = T.table(); hide = [i for i in range(m.ngeom) if m.geom(i).name.startswith('thing')]; m.geom_group[hide] = 5; return m, d
if __name__ == '__main__':
    m, d = scene(); k = 3; R = mujoco.Renderer(m, H * k, W * k); D = mujoco.Renderer(m, H * k, W * k); D.enable_depth_rendering(); rgb, far = np.zeros((NY, NP, H, W, 3), np.uint8), np.zeros((NY, NP, H, W), np.float32); t = time.time()
    for a, y in enumerate(YAW):
        for b, p in enumerate(PIT):
            d.joint('Rotation').qpos[0], d.joint('Pitch').qpos[0] = y, p; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d); R.update_scene(d, 'head'); D.update_scene(d, 'head')
            rgb[a, b] = R.render().reshape(H, k, W, k, 3).mean((1, 3)).round(); far[a, b] = D.render().reshape(H, k, W, k).min((1, 3))
    c = d.camera('head'); torch.save(dict(rgb=torch.from_numpy(rgb), far=torch.from_numpy(far), yaw=torch.tensor(YAW), pitch=torch.tensor(PIT), cam=torch.tensor(c.xpos), axes=torch.tensor(c.xmat.reshape(3, 3)), fovy=T.FOVY), T.os.environ.get('BAKED', 'baked.pt')); print('baked', NY * NP, 'postures in', round(time.time() - t, 1), 's;', round((rgb.nbytes + far.nbytes) / 1e6), 'MB')
    rng = np.random.default_rng(1); e, b0 = [], []; mean = rgb.reshape(-1, H, W, 3).mean(0)
    for _ in range(200):      # postures between the baked ones
        y, p = rng.uniform(-1.2, 1.2), rng.uniform(-2.2, -1.1); d.joint('Rotation').qpos[0], d.joint('Pitch').qpos[0] = y, p; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_camlight(m, d); R.update_scene(d, 'head'); q = R.render().reshape(H, k, W, k, 3).mean((1, 3)); g = rgb[np.abs(YAW - y).argmin(), np.abs(PIT - p).argmin()]; e.append(((q - g) ** 2).mean()); b0.append(((q - mean) ** 2).mean())
    print('mistake against drawing afresh: share of what varies', round(float(np.mean(e) / np.mean(b0)), 4), ', average dot off by', round(float(np.sqrt(np.mean(e))), 2), 'of 255')
