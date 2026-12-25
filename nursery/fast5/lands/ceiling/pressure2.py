"""A gentle start: the belly sinks by .05 a second in the first G seconds, by the drain from then on (exam form, nobody holds the belly)."""
import sys, numpy as np
from land3 import *
N = int(sys.argv[1]); q = np.tile(np.arange(18), N); n = len(q); W = world(q, 404); best = dict(crit=1, beta=.2); who = lambda b: (1 - (1 - b) ** 2)
BE = dict(told={**best, **TOLD}, learns=dict(M=300, mv=3, **best), one_room=dict(M=300, mv=3, keep=(3, 1, 1, 0, 0), **best), keeps_hands={**best, **HANDS}, forgets_all={**best, **FORGETS}, habit_thing=dict(sage=False, keep=(0, 1, 1, 0, 0), habit=(0, 0, 2, 1, 0, 1)))
for G in (0, 16, 32):
    for dr in ((.08, .095) if G == 0 else (.08, .095, .11, .125)):
        keep = {}; s = f'gentle for {G:2d} s, then drain {dr:.3f} |'
        for nm, kw in BE.items():
            w, b, e = live(W, drain=dr, floor=0., mod=(0., 8., 0., 0., 1., 0., 0., 0., float(G)), **kw); h = who(b).mean(1); al = b[:, -1] > 0; keep[nm] = (h, al); med = np.median(np.where(al, 999, e)); s += f' {nm} alive {al.mean():.2f} whole {h.mean():.3f} half dead by {"-" if med == 999 else int(med)} |'
        d = lambda a, b: f'{(keep[a][0] - keep[b][0]).mean():+.3f}+-{(keep[a][0] - keep[b][0]).std() / n ** .5:.3f}'
        print(s, 'learning pays: against hands only', d('learns', 'keeps_hands'), 'forgets all', d('learns', 'forgets_all'), 'habit', d('learns', 'habit_thing'), 'one room', d('learns', 'one_room'), flush=True)
