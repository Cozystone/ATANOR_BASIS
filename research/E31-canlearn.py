"""A ruler, never used to rear anyone: if somebody TOLD this same small eye what stands left / middle / right, could it learn to hand it over, and how fast? Its own glances of its own lives; only the eye's 108 thousand weights learn. Half of the lives teach, the other half are asked.   python canlearn.py BRAIN SECONDS"""
import sys, time, torch, numpy as np, armed as R, flock as N
Y = R.Y; DEV = R.DEV; f, sec = sys.argv[1], float(sys.argv[2]); n = 448; F = torch.nn.functional; R.WORTH = [.0, .25, .06]; T, A = [], []; W0 = R.World
class W(W0):
    def step(s, a): T.append(np.argsort(s.at, 1).copy()); A.append(s.things().copy()); return super().step(a)
R.World = W; p = {k: v.to(DEV)[None].float() for k, v in torch.load(f, weights_only=True, map_location='cpu').items() if k != 'eye'}; Z = R.live('corr', p, n, torch.Generator(device=DEV).manual_seed(3), 991, act=True); X, ctx, keep = Z[11][0], Z[14][0], Z[-1][0]; S = R.SIGHT
true = F.normalize(torch.randn(n, 3, 8, generator=torch.Generator(device=DEV).manual_seed(992), device=DEV), dim=2); o = torch.tensor(np.stack(T), device=DEV).long(); y = true[torch.arange(n, device=DEV)[None, :, None], o]; pos = torch.tensor(np.stack(A), dtype=torch.float32, device=DEV); u = (pos - S.cam) @ S.ax; spot = torch.stack([.5 - S.f * u[..., 0] / u[..., 2] / 120, .5 + S.f * u[..., 1] / u[..., 2] / 40], 3)
met = (((X[:, :, :, None] - spot[:, :, None]) * torch.tensor([120., 40.], device=DEV)).norm(dim=4) < 8).any(2); met = met.gather(2, o); m0 = y[:, :n // 2].mean((0, 1)); names = [k for k in p if k.startswith('eye') and k not in ('eyeA_mid', 'eyeA_var')]
def out(q, b, l):
    s = Y.start(q, ctx[b, l][None])
    for j in range(R.GL): s = Y.tick(q, Y.seen(q, keep[b, l, j][None], X[b, l, j][None]), s)
    return N.lin(q, 'eye_out', s)[0]
def ask(q, sc):
    b, l = torch.meshgrid(torch.arange(4, 64, 6, device=DEV), torch.arange(n // 2, n, device=DEV), indexing='ij'); b, l = b.flatten(), l.flatten()
    with torch.no_grad(): r = torch.cat([out(q, x, z) for x, z in zip(b.split(1024), l.split(1024))]).view(-1, 3, 8) * sc
    t = y[b, l]; g = lambda m, c=slice(None): float(1 - (r - t)[m][:, c].square().sum() / (t - m0)[m][:, c].square().sum()); k = met[b, l]; return f"looked at this beat: all {g(k):.2f} colour {g(k, slice(0, 3)):.2f} size {g(k, slice(3, 4)):.2f} shape {g(k, slice(4, 8)):.2f} | not looked at {g(~k):.2f} | every place {g(k | True):.2f} (looked at {float(k.float().mean()):.2f})"
q = {**p, **{k: p[k].clone().requires_grad_() for k in names}}; opt = torch.optim.Adam([q[k] for k in names], 1e-3); t0 = time.time(); step = 0; marks = [sec / 8, sec / 3, sec]
while marks:
    b, l = torch.randint(2, 64, (512,), device=DEV), torch.randint(0, n // 2, (512,), device=DEV); loss = (out(q, b, l).view(-1, 3, 8) - y[b, l]).square().mean() * 8; opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_([q[k] for k in names], 1.); opt.step(); step += 1
    if time.time() - t0 > marks[0]: print(f'{f[-22:]} told {step} times ({step * 512 / 64 / 1000:.1f} thousand lives, seen again and again) {ask(q, 1.)}', flush=True); marks.pop(0)
