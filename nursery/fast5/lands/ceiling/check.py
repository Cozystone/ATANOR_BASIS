"""Is the reckoner right?  (1) the six orders of a new room against brute force over many directions; (2) more directions, more moves; (3) speed."""
import time, numpy as np
from land import *
t0 = time.time()
# 1. brute force: rooms with random allowed orders, true direction inside; compare the chance of each order of the next room
g = np.random.default_rng(5); D = unit(g.standard_normal((4_000_000, 8))); worst = []
for trial in range(6):
    K = 5; X = unit(g.standard_normal((K + 1, 3, 8))); tr = unit(g.standard_normal(8)); keep = np.ones(len(D), bool); mask = np.zeros(K + 1, np.int64)
    for k in range(K):
        z = X[k] @ tr; h = LUT[int(z[0] > z[1]) * 4 + int(z[0] > z[2]) * 2 + int(z[1] > z[2])]; m = 1 << int(h)
        for x in range(6):
            if g.random() < .35: m |= 1 << x
        mask[k] = m; Z = D @ X[k].T; H = LUT[(Z[:, 0] > Z[:, 1]) * 4 + (Z[:, 0] > Z[:, 2]) * 2 + (Z[:, 1] > Z[:, 2])]; keep &= ((m >> H) & 1) == 1
    Z = D[keep] @ X[K].T; H = LUT[(Z[:, 0] > Z[:, 1]) * 4 + (Z[:, 0] > Z[:, 2]) * 2 + (Z[:, 1] > Z[:, 2])]; true = np.bincount(H, minlength=6) / keep.sum()
    M = 20000; t = g.standard_normal((M, 8)); z = np.zeros((M, 3 * (K + 1)))
    for k in range(K + 1):
        if k and not onward(t, z, X, mask, k, M, 4): print('lost'); break
        z[:, 3 * k:3 * k + 3] = t @ X[k].T
    Z = z[:, 3 * K:]; H = LUT[(Z[:, 0] > Z[:, 1]) * 4 + (Z[:, 0] > Z[:, 2]) * 2 + (Z[:, 1] > Z[:, 2])]; est = np.bincount(H, minlength=6) / M; worst.append(abs(est - true).max())
    print('directions left', int(keep.sum()), 'brute', np.round(true, 3), 'moved', np.round(est, 3), flush=True)
p = np.zeros(6); closed(X[0], p); Z = D @ X[0].T; H = LUT[(Z[:, 0] > Z[:, 1]) * 4 + (Z[:, 0] > Z[:, 2]) * 2 + (Z[:, 1] > Z[:, 2])]; print('no room seen: closed form', np.round(p, 4), 'brute', np.round(np.bincount(H, minlength=6) / len(D), 4), '| worst difference above', max(worst)); print('sec', time.time() - t0, flush=True)
# 2.
q = np.tile(np.arange(18), 60); W = world(q, 11); f = lambda x: ' '.join('%.2f' % v for v in x.reshape(len(q), 16, 8).sum(2).mean(0))
for M, mv in ((150, 2), (600, 4), (2400, 8)): t1 = time.time(); w, _, _ = live(W, M=M, mv=mv); print(f'M {M} moves {mv}', f(w), f'mean {w.mean() * 8:.3f}', 'sec %.1f' % (time.time() - t1), flush=True)
for nm, kw in FIVE.items(): t1 = time.time(); w, _, _ = live(W, M=300, mv=3, **kw); print(f'{nm:12s}', f(w), 'sec %.1f' % (time.time() - t1), flush=True)
