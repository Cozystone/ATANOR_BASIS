"""Do more directions or more moves change the ceiling?  taste lands only, the same lives for all"""
import numpy as np, time
from land import *
q = np.tile(np.arange(12, 18), 200); W = world(q, 606); n = len(q); R = {}
for M, mv in ((150, 2), (600, 4), (2400, 10)):
    t = time.time(); w = live(W, M=M, mv=mv, crit=1, beta=.2)[0].reshape(n, 16, 8); R[M] = w.sum(2)[:, 8:].mean(1); print(f'directions {M} moves {mv}: rooms 9-16 W {R[M].mean():.3f} +-{R[M].std() / n ** .5:.3f} F {w[:, 8:, 0].mean():.3f} | rooms 1-16', ' '.join('%.2f' % x for x in w.sum(2).mean(0)), 'sec %.0f' % (time.time() - t), flush=True)
for a, b in ((150, 2400), (600, 2400)): d = R[a] - R[b]; print(f'{a} against {b} directions, same lives: {d.mean():+.3f} +-{d.std() / n ** .5:.3f}')
