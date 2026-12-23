"""Could the infant have seen it at all? Every glance it truly made: how far from the nearest thing it fell, and how much of that thing's looks (8 measures; colour = first 3) can be told from what the founder's eye handed over in that very glance. Fitted on half of the lives, scored on the others (curved reader).   python eyesight.py BRAIN..."""
import sys, torch, numpy as np, armed as R
DEV = R.DEV; n = 384; R.WORTH = [.0, .25, .06]; T = []; W0 = R.World
class W(W0):
    def step(s, a): T.append(s.things().copy()); return super().step(a)
import os; from sight import Sight; SHAKE = os.environ.get('SHAKE', '0') == '1'; ALT = {}; turn = [0]; WHO = []
class Shown(Sight):      # a caregiver takes one thing at a time and gently shakes it, four beats each, in turn: whichever, never saying which is good
    def __call__(s, look, pos, *a, **k):
        w = (torch.arange(len(look), device=DEV) + turn[0] // 4) % 3; turn[0] += 1; WHO.append(w); q = pos.clone(); q[torch.arange(len(look), device=DEV), w, 0] += .02; q[torch.arange(len(look), device=DEV), w, 2] += .02; st = k.get('g') or (a[2] if len(a) > 2 else None); ALT['b'] = super().__call__(look, q, a[0], a[1], None, wander=False); ALT['a'] = super().__call__(look, pos, a[0], a[1], None, wander=False); ALT['n'] = 0; return super().__call__(look, pos, *a, **k)
E0 = R.RetinaGPU
class Eye(E0):
    def look(s, rgb, t=None): ALT['n'] += 1; return super().look(ALT['b' if SHAKE and ALT['n'] % 2 else 'a'], t)
R.RetinaGPU = Eye; R.SIGHT = Shown(DEV); R.World = W; F = torch.nn.functional; D2 = torch.tensor([120., 40.], device=DEV)
def told(X, y, life):
    a, b = life < n // 2, life >= n // 2
    if int(a.sum()) < 400 or int(b.sum()) < 200: return None
    ia, ib = a.nonzero()[:, 0][:3500], b.nonzero()[:, 0][:1500]; mu, sd = X[ia].mean(0), X[ia].std(0) + 2e-2; A, B = (X[ia] - mu) / sd, (X[ib] - mu) / sd; d = torch.cdist(A, A).square(); s = d.median() * .7; K = (-d / s).exp(); best = None
    for lam in (.03, .3): c = torch.linalg.solve(K + lam * torch.eye(len(K), device=DEV), y[ia] - y[ia].mean(0)); p = (-torch.cdist(B, A).square() / s).exp() @ c + y[ia].mean(0); r = 1 - (p - y[ib]).square().sum(0) / (y[ib] - y[ia].mean(0)).square().sum(0); best = r if best is None or r.mean() > best.mean() else best
    return best
for f in sys.argv[1:]:
    T.clear(); WHO.clear(); turn[0] = 0; p = {k: v.to(DEV)[None] for k, v in torch.load(f, weights_only=True, map_location='cpu').items() if k != 'eye'}; Z = R.live('corr', p, n, torch.Generator(device=DEV).manual_seed(3), 991, act=True); X, keep = Z[11][0], Z[-1][0]; S = R.SIGHT
    true = F.normalize(torch.randn(n, 3, 8, generator=torch.Generator(device=DEV).manual_seed(992), device=DEV), dim=2); pos = torch.tensor(np.stack(T), dtype=torch.float32, device=DEV); u = (pos - S.cam) @ S.ax; spot = torch.stack([.5 - S.f * u[..., 0] / u[..., 2] / 120, .5 + S.f * u[..., 1] / u[..., 2] / 40], 3)
    off = (X[:, :, :, None] - spot[:, :, None]) * D2; dist = off.norm(dim=4); near, who = dist.min(3); beat = torch.arange(64, device=DEV)[:, None, None].expand_as(near); life = torch.arange(n, device=DEV)[None, :, None].expand_as(near); seen = (dist < 8).any(2).float().cumsum(0).clamp(max=1)
    print(f"{'SHAKEN' if SHAKE else 'as it is'} {f[-14:]:14s} glances within 5 dots {float((near < 5).float().mean()):.2f}, 10 {float((near < 10).float().mean()):.2f}, 20 {float((near < 20).float().mean()):.2f} | things looked at in one beat {float((dist < 8).any(2).float().sum(2).mean()):.2f} of 3, by beat 8 {float(seen[8].sum(1).mean()):.2f} | glances on the one shown {float((dist.gather(3, torch.stack(WHO)[:, :, None, None].expand(*dist.shape[:3], 1))[..., 0] < 10).float().mean()):.2f}", flush=True)
    for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40)):
        q = ((near >= lo) & (near < hi) & (beat >= 2)).nonzero(); q = q[torch.randperm(len(q), device=DEV)[:9000]]; b, l, g = q.unbind(1); x = torch.cat([keep[b, l, g].float() / 255 * 1., off[b, l, g, who[b, l, g]] / 10], 1); r = told(x, true[l, who[b, l, g]], l); print(f'   {lo}-{hi} dots off:', 'too few' if r is None else f'all {float(r.mean()):.2f} colour {float(r[:3].mean()):.2f} size {float(r[3]):.2f} shape {float(r[4:].mean()):.2f}', flush=True)
