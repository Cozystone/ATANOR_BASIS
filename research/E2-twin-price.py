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
for T in (128, 1024):
    U = {r: world(r, 4000, T) for r in (0.3, 0.7)}
    grid = [(np.mean([run(U[r], c, a).mean() for r in U]), c, a) for c in C for a in A]
    _, c0, a0 = min(grid)
    out = {}
    for r, u in U.items():
        fixed = run(u, c0, a0).mean(1)
        i = np.argmin(abs(RH - r)); known = run(u, *best[i]).mean(1)
        lag = np.cumsum(np.concatenate([np.zeros((len(u), 1)), u[:, 1:] * u[:, :-1]], 1), 1)   # lag products seen so far
        n = np.arange(u.shape[1])[None, :]
        s = (lag + 16 * (7 / 8) * 0.29 / 3) / (n + 16)                                        # prior = middle of the two worlds
        rh = np.sqrt(np.clip(s * 3 * 8 / 7, 0, 1))
        idx = np.clip(np.rint(rh * 10).astype(int), 0, 10)
        adapt = run(u, best[idx, 0], best[idx, 1]).mean(1)
        out[r] = (fixed, known, adapt)
        print(f"T={T} rho={r}: fixed {fixed.mean():.4f}  knows rho {known.mean():.4f}  estimates rho online {adapt.mean():.4f}")
    d = sum(out[r][0] - out[r][2] for r in out) / 2          # per individual: one life in each world, as in the design
    k = sum(out[r][0] - out[r][1] for r in out) / 2
    tot = sum(out[r][0] for r in out) / 2
    print(f"T={T}: gain of online estimate over fixed {d.mean():.4f} (sd across individuals' data {d.std():.4f}); ceiling (knows rho) {k.mean():.4f}; fixed loss {tot.mean():.4f}; fixed (c,a)=({c0:.2f},{a0:.2f})")
