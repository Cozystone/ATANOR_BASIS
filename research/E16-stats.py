import sys, numpy as np
from pathlib import Path
from due_order import events
out = Path(sys.argv[1]); n = 2048
ix = np.random.default_rng(15).integers(n, size=(4000, n))
V, tot = {}, {}
for arm in ('base', 'gen1', 'manual', 'off', 'loop', 'on'):
    z = np.load(out / f'color_{arm}.npz'); l, y = z['log'], z['y']
    i, t, v, r = events(l)
    def counts(mask): return [np.bincount(i[mask], a, minlength=n) for a in (r[mask].any(1), None)]
    q = np.column_stack([*counts(t >= 0), *counts(v[:, 0, 2] < .3), y, ((l[:, :, 2] < .3) & (l[:, :, 5] == 0)).sum(1)])
    tot[arm] = q
    def read(s):
        a, b, c, d, e, f = np.moveaxis(s, -1, 0)
        return np.stack([a / b, c / d, e / n, f / n], -1)
    V[arm] = read(q[ix].sum(1))
    p = read(q.sum(0)); alive = [l[:, k, 0].mean() for k in (0, 96, 192, 288)] + [y.mean()]
    print(f"{arm:7s} reach {100*p[0]:.2f}%  hungry reach {100*p[1]:.2f}%  survival {100*p[2]:.2f}%  hungry meals {int(q[:,5].sum())}  alive at 96/192/288/384 {[round(100*a,1) for a in alive[1:]]}")
for a, b in (('on', 'off'), ('on', 'loop'), ('on', 'gen1'), ('on', 'manual'), ('on', 'base'), ('off', 'base'), ('loop', 'off')):
    d = V[a] - V[b]; lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
    print(f"{a}-{b}: reach {100*d[:,0].mean():+.2f} [{100*lo[0]:.2f}, {100*hi[0]:.2f}]  hungry reach {100*d[:,1].mean():+.2f} [{100*lo[1]:.2f}, {100*hi[1]:.2f}]  survival {100*d[:,2].mean():+.2f} [{100*lo[2]:.2f}, {100*hi[2]:.2f}]")
on, off = tot['on'][:, 4], tot['off'][:, 4]
print('on vs off survival: rescued', int(((on > 0) & (off == 0)).sum()), 'lost', int(((on == 0) & (off > 0)).sum()))
