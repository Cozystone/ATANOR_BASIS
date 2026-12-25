"""Everything of point 1 by kind and room, from ceiling.npz"""
import numpy as np
from land import NEVER, name
z = np.load('ceiling.npz'); q = z['q']; five = ('told', 'learns', 'forgets_all', 'keeps_hands', 'keeps_rule'); f = lambda x: ' '.join('%.2f' % v for v in x)
with open('bykind.txt', 'w') as o:
    for k in range(18):
        for nm in five: m = z[nm][q == k].reshape(-1, 16, 8); w = m.sum(2); n = len(w); print(f'q{k:2d} {name(k):21s}{"NEVER" if k in NEVER else "     "} {nm:12s} W {f(w.mean(0))} (+-{(w.std(0) / n ** .5).max():.3f}) F {f(m[:, :, 0].mean(0))} (+-{(m[:, :, 0].std(0) / n ** .5).max():.3f})', file=o)
print('kind | told 9-16 | learns 1, 2, 4, 9-16 | forgets all 1-16 | keeps hands 1, 9-16 | keeps rule 1, 9-16 | F learns 9-16 | F keeps hands 9-16')
big = 0
for k in range(18):
    g = {nm: z[nm][q == k].reshape(-1, 16, 8) for nm in five}; W = {a: b.sum(2) for a, b in g.items()}; big = max(big, W['learns'][:, 0].std() / 1200 ** .5); L = W['learns'].mean(0)
    print(f"q{k:2d} {name(k)}{'*' if k in NEVER else ''} | {W['told'][:, 8:].mean():.2f} | {L[0]:.2f} {L[1]:.2f} {L[3]:.2f} {L[8:].mean():.2f} | {W['forgets_all'].mean():.2f} | {W['keeps_hands'][:, 0].mean():.2f} {W['keeps_hands'][:, 8:].mean():.2f} | {W['keeps_rule'][:, 0].mean():.2f} {W['keeps_rule'][:, 8:].mean():.2f} | {g['learns'][:, 8:, 0].mean():.2f} | {g['keeps_hands'][:, 8:, 0].mean():.2f}")
print('largest chance error of W(1) of a kind', round(big, 3))
nv = np.isin(q, NEVER); a = z['learns'][nv].reshape(-1, 16, 8).sum(2); b = z['keeps_hands'][nv].reshape(-1, 16, 8).sum(2); fa, fb = a[:, 0] - a[:, 8:].mean(1), b[:, 0] - b[:, 8:].mean(1); print('never lived: fall learns %.3f +-%.3f, hands only %.3f +-%.3f' % (fa.mean(), fa.std() / len(fa) ** .5, fb.mean(), fb.std() / len(fb) ** .5), '| one life: spread of the fall %.2f, of W(9-16) learns %.2f hands only %.2f' % (fa.std(), a[:, 8:].mean(1).std(), b[:, 8:].mean(1).std()))
tn = np.isin(q, [12, 17]); 
for nm in five: m = z[nm][tn].reshape(-1, 16, 8)[:, :, 0]; print('never lived taste lands F', nm, f(m.mean(0)), '9-16 %.3f +-%.3f' % (m[:, 8:].mean(), m[:, 8:].mean(1).std() / len(m) ** .5))
