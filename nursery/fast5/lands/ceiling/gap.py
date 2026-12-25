"""The gap between the lawless land (hands stay) and the lawful one, room by room; the belly is set back to .5 at every door."""
import sys, numpy as np
from land4 import *
N = int(sys.argv[1]); q = np.tile(np.array(NEVER), N); n = len(q); L, LH = world(q, 707), world(q, 707, lawless='rule'); sage = dict(crit=1, beta=.2, M=300, mv=3); f = lambda x: ' '.join('%+.2f' % v for v in x)
md = lambda w: (w, 16., 0., 0., 1., 0., 0., 0., 0., 1.)
for nm, keep, m in (('learns the land', (1, 1, 1, 0, 0), md(0.)), ('one room only', (3, 1, 1, 0, 0), md(0.)), ('one room only + warms up .5', (3, 1, 1, 0, 0), md(.5)), ('hands only + warms up .5', (0, 1, 1, 0, 0), md(.5)), ('learns the land + warms up .5', (1, 1, 1, 0, 0), md(.5))):
    a, b = (live(W, keep=keep, mod=m, **sage)[0].reshape(n, 16, 8).sum(2) for W in (L, LH)); d = b - a; g = d[:, 8:].mean(1) - d[:, 1:3].mean(1); w = a[:, 1:3].mean(1) - a[:, 8:].mean(1)
    print(f'{nm:30s} LH-L by room {f(d.mean(0))} | rooms 2-3 {d[:, 1:3].mean():+.2f} rooms 9-16 {d[:, 8:].mean():+.2f} growth {g.mean():+.2f}+-{g.std() / n ** .5:.2f} | W lawful rooms 2-3 {a[:, 1:3].mean():.2f} 9-16 {a[:, 8:].mean():.2f} fall {w.mean():+.2f}+-{w.std() / n ** .5:.2f} | W lawless-but-hands 2-3 {b[:, 1:3].mean():.2f} 9-16 {b[:, 8:].mean():.2f}', flush=True)
