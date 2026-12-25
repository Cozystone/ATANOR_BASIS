"""Point 1: the true ceiling, exam form (doors every 8 s, 128 s, belly held at .2).  python ceiling.py LIVES_A_KIND"""
import sys, time, numpy as np
from land import *
N = int(sys.argv[1]); q = np.tile(np.arange(18), N); W = world(q, 101); best = dict(crit=1, beta=.2); out = {}
for nm, kw in FIVE.items():
    t0 = time.time(); w, b, _ = live(W, M=600, mv=4, **best, **kw); out[nm] = w; print(nm, 'sec %.0f' % (time.time() - t0), flush=True)
for eps in (0., .01, .1):
    t0 = time.time(); w, b, _ = live(W, M=600, mv=4, prior=childhood(eps), **best); out[f'child{eps}'] = w; print('childhood prior', eps, 'sec %.0f' % (time.time() - t0), flush=True)
np.savez_compressed('ceiling.npz', q=q, **out)
never = np.isin(q, NEVER)
def show(nm, sel):
    m = out[nm][sel].reshape(sel.sum(), 16, 8); w, f = m.sum(2), m[:, :, 0]; se = lambda x: x.std(0) / len(x) ** .5
    print(f'  {nm:12s} W', ' '.join('%.2f' % x for x in w.mean(0)), f'(+-{se(w).max():.3f}) | 9-16 {w[:, 8:].mean():.3f} +-{se(w[:, 8:].mean(1)):.3f} | F', ' '.join('%.2f' % x for x in f.mean(0)), f'(+-{se(f).max():.3f}) 9-16 {f[:, 8:].mean():.3f} +-{se(f[:, 8:].mean(1)):.3f}', flush=True)
for ttl, sel in (('six never lived', never), ('twelve lived', ~never), ('all eighteen', never | True)):
    print(ttl, sel.sum(), 'lives')
    for nm in out: show(nm, sel)
print('by kind: W room 1 -> rooms 9-16 (+- of the latter) and F rooms 9-16;  half = the first room k at which W(k..) stays within .15 of rooms 9-16')
for k in range(18):
    sel = q == k; s = f'q{k:2d} {name(k):22s}' + ('NEVER ' if k in NEVER else '      ')
    for nm in ('told', 'learns', 'forgets_all', 'keeps_hands', 'keeps_rule', 'child0.0', 'child0.01'):
        m = out[nm][sel].reshape(N, 16, 8); w = m.sum(2); late = w[:, 8:].mean(1); s += f'| {nm} {w[:, 0].mean():.2f}>{late.mean():.2f}+-{late.std() / N ** .5:.2f} F{m[:, 8:, 0].mean():.2f} '
    print(s, flush=True)
print('learns, room by room, by kind')
for k in range(18): print(f'q{k:2d} {name(k):22s}' + ('NEVER ' if k in NEVER else '      ') + ' '.join('%.2f' % x for x in out['learns'][q == k].reshape(N, 16, 8).sum(2).mean(0)), '| F', ' '.join('%.2f' % x for x in out['learns'][q == k].reshape(N, 16, 8)[:, :, 0].mean(0)), flush=True)
