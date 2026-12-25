"""Which way of choosing errs least: by expected pay, by the chance of being right, with a reward for what an act would tell (beta)."""
import time, numpy as np
from land import *
q = np.tile(np.arange(18), 150); W = world(q, 12); f = lambda x: ' '.join('%.2f' % v for v in x.reshape(len(q), 16, 8).sum(2).mean(0))
for who, kw in (('learns', {}), ('keeps_hands', HANDS), ('forgets_all', FORGETS), ('told', TOLD)):
    for crit, beta in ((0, 0.), (1, 0.), (1, .03), (1, .1), (1, .2), (1, .4)):
        w, _, _ = live(W, M=300, mv=3, crit=crit, beta=beta, **kw); m = w.reshape(len(q), 16, 8).sum(2); se = m[:, 8:].mean(1).std() / len(q) ** .5
        print(f'{who:12s} crit {crit} beta {beta:.2f} | {f(w)} | rooms 1-16 {m.mean():.3f} rooms 9-16 {m[:, 8:].mean():.3f} +- {se:.3f}', flush=True)
