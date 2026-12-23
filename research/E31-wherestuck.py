"""Arm infants, second world: where does telling food apart break? Straight-line readers (ridge, fitted on half the lives, scored on the others; share of spread explained, or right out of 3).
eye: how the thing now standing left / middle / right looks, from what the eye hands the brain (three slots together).   touch: how the thing just touched looked, from the brain a beat later.   memory: how the food looks, from the brain, once food was had.   choice: among the three real looks, which is closest to the remembered one (chance .33)
python wherestuck.py CHECKPOINT"""
import sys, torch, numpy as np, armed as R, flock as N
f = sys.argv[1]; p = {k: v.to(R.DEV)[None] for k, v in torch.load(f, weights_only=True, map_location='cpu').items() if k != 'eye'}; n = 512; DEV = R.DEV; T, Y_, S = [], [], []
import os; from sight import Sight; Zm, Re = float(os.environ.get('ZOOM', 1)), float(os.environ.get('REAL', .022))
class Near(Sight):      # trial only: the things drawn nearer (ZOOM) or larger (REAL); the arm behind them is not redrawn
    def __init__(s, *a): super().__init__(*a); s.f *= Zm
    def __call__(s, *a, **k): return super().__call__(*a, **{**k, 'real': Re})
R.SIGHT = Near(R.DEV); R.WORTH = [.0, .25, .06]; W0 = R.World; keep = {}
class W(W0):
    def __init__(s, *a, **k): super().__init__(*a, **k); keep['w'] = s
    def step(s, a): o = np.argsort(s.at, 1); T.append(o.copy()); r = super().step(a); S.append(r[1].copy()); return r
R.World = W; f0 = R.fwd; H = []
def fw(*a): r = f0(*a); H.append(r[0][0].float().clone()); return r
R.fwd = fw; Z = R.live('corr', p, n, torch.Generator(device=DEV).manual_seed(3), 991, act=True); w = keep['w']
gl = torch.Generator(device=DEV).manual_seed(992); true = torch.nn.functional.normalize(torch.randn(n, 3, R.D, generator=gl, device=DEV), dim=2); i = torch.arange(n, device=DEV); T, S = torch.tensor(np.stack(T), device=DEV), torch.tensor(np.stack(S), device=DEV).long(); H = torch.stack(H); look = Z[0][0].flatten(2); food = torch.tensor(w.food, device=DEV); half = i < n // 2
def fit(X, Y, m, lam=30.):      # X beats x n x P, Y beats x n x Q, m beats x n
    a, b = m & half, m & ~half; mu, sd = X[a].mean(0), X[a].std(0) + 1e-4; A = lambda q: torch.cat([(X[q] - mu) / sd, torch.ones(int(q.sum()), 1, device=DEV)], 1); B = A(a); M = torch.linalg.solve(B.T @ B + lam * torch.eye(B.shape[1], device=DEV), B.T @ (Y[a] - Y[a].mean(0))); P = A(b) @ M; y = Y[b] - Y[a].mean(0); return float(1 - (P - y).square().sum() / y.square().sum()), P + Y[a].mean(0), b
bt = torch.arange(64, device=DEV)[:, None].expand(64, n); late = bt >= 2; r = []
for s in range(3): r.append(fit(look, true[i, T[:, :, s]], late)[0])
r2 = [fit(torch.cat([H, look], 2), true[i, T[:, :, s]], late, 300.)[0] for s in range(3)]
hit = S >= 0; X1 = H[1:]; m1 = hit[:-1]; t, P, b = fit(X1, true[i, S[:-1].clamp(min=0)], m1, 300.)
had = (hit & (S == food)).cumsum(0) > 0; m2 = torch.cat([torch.zeros(1, n, dtype=torch.bool, device=DEV), had[:-1]]) & (bt >= 8); e, P, b = fit(H, true[i, food].expand(64, n, R.D), m2, 300.); who = (P[:, None] - true[bt.new_tensor(0).expand(1)].new_zeros(1)).squeeze() if False else None
ids = i.expand(64, n)[b]; d = (true[ids] - P[:, None]).square().sum(2).argmin(1); print(f'zoom {Zm} half-size {Re} {f[-14:]:14s} eye L/M/R', *(f'{x:.2f}' for x in r), '| eye+brain', *(f'{x:.2f}' for x in r2), f'| just touched {t:.2f} | food remembered {e:.2f}, picks it out of three {float((d == food[ids]).float().mean()):.2f} | gaze on things {N.NEAR}', flush=True)
