import numpy as np
rng = np.random.default_rng(0)
def world(rho, lives, T):
    u = np.empty((lives, T)); th = rng.uniform(-1, 1, lives)
    for t in range(T):
        real = rng.random(lives) < rho
        u[:, t] = np.where(real, th, rng.uniform(-1, 1, lives))     # u = x*y ; x is a fair sign, so predicting y = predicting u's mean
        sw = rng.random(lives) < 1 / 8
        th = np.where(sw, rng.uniform(-1, 1, lives), th)
    return u
C = np.linspace(0.3, 1.0, 15); A = np.linspace(0.0, 0.8, 17)
def run(u, c, a):            # c, a: scalars or per-life-per-tick arrays (lives, T)
    m = np.zeros(len(u)); err = np.empty_like(u)
    for t in range(u.shape[1]):
        ct = c if np.isscalar(c) else c[:, t]; at = a if np.isscalar(a) else a[:, t]
        err[:, t] = (u[:, t] - m) ** 2
        m = ct * m + at * u[:, t]
    return err
RH = np.linspace(0, 1, 11); best = []
for r in RH:                 # best (c, a) per reliability, long lives
    u = world(r, 400, 600); g = [(run(u, c, a)[:, 100:].mean(), c, a) for c in C for a in A]
    best.append(min(g)[1:])
best = np.array(best)
import sys
print("| reliabilities | life per world | fixed loss | gain knowing rho | gain estimating rho | sd across individuals | ratio |")
for pair in ((0.3, 0.7), (0.2, 0.8), (0.1, 0.9)):
  for T in (128, 256, 512, 1024):
    U = {r: world(r, 3000, T) for r in pair}
    grid = [(np.mean([run(U[r], c, a).mean() for r in U]), c, a) for c in C for a in A]
    _, c0, a0 = min(grid)
    out = {}
    prior = np.mean([r * r for r in pair])
    for r, u in U.items():
        fixed = run(u, c0, a0).mean(1)
        i = np.argmin(abs(RH - r)); known = run(u, *best[i]).mean(1)
        lag = np.cumsum(np.concatenate([np.zeros((len(u), 1)), u[:, 1:] * u[:, :-1]], 1), 1)
        n = np.arange(u.shape[1])[None, :]
        s = (lag + 16 * (7 / 8) * prior / 3) / (n + 16)
        rh = np.sqrt(np.clip(s * 3 * 8 / 7, 0, 1))
        idx = np.clip(np.rint(rh * 10).astype(int), 0, 10)
        out[r] = (fixed, known, run(u, best[idx, 0], best[idx, 1]).mean(1))
    d = sum(out[r][0] - out[r][2] for r in out) / 2
    k = sum(out[r][0] - out[r][1] for r in out) / 2
    tot = sum(out[r][0] for r in out) / 2
    print(f"| {pair[0]} / {pair[1]} | {T} | {tot.mean():.4f} | {k.mean():.4f} | {d.mean():.4f} | {d.std():.4f} | {d.mean() / d.std():.2f} |", flush=True)
