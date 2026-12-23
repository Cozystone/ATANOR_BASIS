"""What the eye across the table is shown, for thousands of infants at once: the arm out of its baked postures, the things laid in where the physics has them, nearer hides farther. A thing's eight measures become colour, size, tallness, lean, stripes, as in picture.py.   python sight.py: check and speed"""
import torch, pathlib, os
class Sight:
    def __init__(s, dev='cuda'):
        b = torch.load(pathlib.Path(__file__).parent / os.environ.get('BAKED', 'baked.pt'), weights_only=True); s.dev = dev; s.rgb, s.far = b['rgb'].to(dev), b['far'].to(dev); s.y0, s.y1, s.p0, s.p1 = (float(b[k][i]) for k in ('yaw', 'pitch') for i in (0, -1)); s.NY, s.NP, s.H, s.W = s.far.shape
        s.cam, s.ax = b['cam'].float().to(dev), b['axes'].float().to(dev); s.f = s.H / 2 / torch.tan(torch.deg2rad(torch.tensor(b['fovy'] / 2))).item(); v, u = torch.meshgrid(torch.arange(s.H, device=dev) + .5, torch.arange(s.W, device=dev) + .5, indexing='ij'); s.u, s.v = u, v
    @torch.no_grad()
    def __call__(s, look, pos, yaw, pitch, g=None, wander=True, real=float(os.environ.get('HALF', .022))):
        """look n x 3 x 8 (all zero: no thing), pos n x 3 x 3 metres, yaw/pitch n -> n x H x W x 3, 0..255"""
        i = ((yaw - s.y0) / (s.y1 - s.y0) * (s.NY - 1)).round().long().clamp(0, s.NY - 1); j = ((pitch - s.p0) / (s.p1 - s.p0) * (s.NP - 1)).round().long().clamp(0, s.NP - 1); img, far = s.rgb[i, j].float(), s.far[i, j].clone()
        q = torch.sigmoid(look * 2.6); blank = look.abs().sum(2) == 0; e = (pos - s.cam) @ s.ax; z = -e[..., 2]; cu, cv = s.W / 2 + s.f * e[..., 0] / z, s.H / 2 - s.f * e[..., 1] / z
        for t in (z.masked_fill(blank, 0)).argsort(1, descending=True).unbind(1):      # farthest first
            k = torch.arange(len(t), device=s.dev); a = q[k, t]; f = lambda m: a[:, m, None, None]; d_ = z[k, t][:, None, None]; r = s.f * real / d_ * (.75 + .6 * f(3)); X, Y = s.u - cu[k, t][:, None, None], s.v - cv[k, t][:, None, None]
            lean = (f(5) - .5) * 2.4; X, Y = X * lean.cos() + Y * lean.sin(), -X * lean.sin() + Y * lean.cos(); tall = torch.exp((f(4) - .5) * 1.1); d = (((X * tall).abs() / r).clamp(min=1e-4) ** 2.8 + ((Y / tall).abs() / r).clamp(min=1e-4) ** 2.8) ** (1 / 2.8); m = torch.sigmoid((1 - d) * r * 1.6) * (~blank[k, t])[:, None, None] * (far > d_ - real)
            Yn = Y / r * 5.4; stripe = 1 - (.25 + .6 * f(6)) * (.5 + .5 * torch.sin(Yn * (.8 + 1.5 * f(7)))); img = img * (1 - m[..., None]) + 255 * (.12 + .88 * a[:, None, None, :3]) * stripe[..., None] * m[..., None]
        return img * (1 + .08 * (torch.rand(len(look), 1, 1, 1, generator=g, device=s.dev) * 2 - 1) if wander else 1.)
if __name__ == '__main__':
    import time, mujoco, numpy as np, table as T; from PIL import Image
    torch.cuda.set_per_process_memory_fraction(.12); S = Sight(); g = torch.Generator(device='cuda').manual_seed(1); F = torch.nn.functional; L = F.normalize(torch.randn(8, 3, 8, generator=g, device='cuda'), dim=-1); rows = []; hits = []
    for n in range(6):      # are the things laid where the simulator itself would draw them? compare centres of red/blue/yellow bodies
        m, d = T.table(seed=n); y, p = [(0, -1.8), (-.7, -1.4), (.6, -1.3), (.1, -1.3), (-.9, -1.8), (.8, -1.5)][n]; d.joint('Rotation').qpos[0], d.joint('Pitch').qpos[0] = y, p; mujoco.mj_forward(m, d); P = torch.tensor(np.array([d.body(f'thing{i}').xpos for i in range(3)]), dtype=torch.float32, device='cuda')[None]
        R = mujoco.Renderer(m, 40, 120); R.enable_segmentation_rendering(); R.update_scene(d, 'head'); q = R.render()[..., 0]; R.disable_segmentation_rendering(); R.update_scene(d, 'head'); real_ = R.render(); w = torch.full((1,), 1., device='cuda'); e = (P[0] - S.cam) @ S.ax; cu, cv = 60 + S.f * e[:, 0] / -e[:, 2], 20 - S.f * e[:, 1] / -e[:, 2]
        for i in range(3):
            a = np.argwhere(q == m.geom(f'thing{i}').id)
            if len(a) > 20: hits.append(np.hypot(a[:, 1].mean() + .5 - float(cu[i]), a[:, 0].mean() + .5 - float(cv[i])))
        o = S(L[n:n + 1], P, w * y, w * p, wander=False)[0].clamp(0, 255).byte().cpu().numpy(); rows.append(np.hstack([real_, np.full((40, 4, 3), 255, np.uint8), o])); R.close()
    Image.fromarray(np.vstack(rows)).resize((244 * 4, 240 * 4), 0).save('sight.png'); print('things laid off by (dots)', round(float(np.mean(hits)), 2), 'at most', round(float(np.max(hits)), 2), 'of 120 across')
    N = 1024; look = F.normalize(torch.randn(N, 3, 8, device='cuda'), dim=-1); P = P.expand(N, 3, 3); y = torch.rand(N, device='cuda') - .5; S(look, P, y, y - 1.6, g); torch.cuda.synchronize(); t = time.time()
    for _ in range(64): S(look, P, y, y - 1.6, g)
    torch.cuda.synchronize(); q = time.time() - t; print('1024 infants, 64 beats:', round(q, 2), 's =', int(N * 64 / q), 'pictures a second')
