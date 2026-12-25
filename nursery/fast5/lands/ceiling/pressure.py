"""Point 4: nobody holds the belly.  python pressure.py LIVES_A_KIND"""
import sys, numpy as np
from land import *
N = int(sys.argv[1]); q = np.tile(np.arange(18), N); n = len(q); never = np.isin(q, NEVER); best = dict(crit=1, beta=.2)
rnd = dict(sage=False, mod=(1., 1e12, 0., 0., 1., 0., 0., 0.)); hab = dict(sage=False, keep=(0, 1, 1, 0, 0), habit=(0, 0, 3, 1, 0, 1))
BE = dict(told={**best, **TOLD}, learns=dict(M=300, mv=3, **best), keeps_rule=dict(M=300, mv=3, **best, **RULE), keeps_hands={**best, **HANDS}, forgets_all={**best, **FORGETS}, habit_thing=hab, newborn=rnd)
who = lambda b: (1 - (1 - b) ** 2)
for form in ('exam', 'childhood'):
    W = world(q, 404 + (form == 'childhood'), child=form == 'childhood')
    print(f'{form} form, {n} lives, all eighteen kinds alike, belly starts at .5 and is not held; dead = wholeness 0')
    for dr in (.05, .065, .08, .095, .11):
        print(f'drain {dr:.3f} | breaks even at {(dr + .075) / .225:.3f} right if every miss is a wrong place, at {dr / .15:.3f} if every miss is a rest', flush=True); keep = {}
        for nm, kw in BE.items():
            w, b, e = live(W, drain=dr, floor=0., **kw); h = who(b).mean(1); al = e == W['T']; al = b[:, -1] > 0; keep[nm] = (h, al); med = np.median(np.where(al, 999, e)); r = (w == 0).sum(1) / np.maximum((w < 2).sum(1), 1)
            print(f'   {nm:12s} alive {al.mean():.3f}+-{(al.mean() * (1 - al.mean()) / n) ** .5:.3f} (never lived {al[never].mean():.3f}) | wholeness {h.mean():.3f}+-{h.std() / n ** .5:.3f} (never lived {h[never].mean():.3f}) | alive at 16 s {(b[:, 15] > 0).mean():.2f} 32 s {(b[:, 31] > 0).mean():.2f} 64 s {(b[:, 63] > 0).mean():.2f} | half are dead by {"-" if med == 999 else int(med)} s | right share while alive {((w == 0).sum() / (w < 2).sum()):.3f}', flush=True)
        d = lambda a, b: f'{(keep[a][0] - keep[b][0]).mean():+.3f}+-{(keep[a][0] - keep[b][0]).std() / n ** .5:.3f} alive {keep[a][1].mean() - keep[b][1].mean():+.3f}'
        print('   what learning the land pays: against keeping only the hands', d('learns', 'keeps_hands'), '| against forgetting all', d('learns', 'forgets_all'), '| against the habit', d('learns', 'habit_thing'), flush=True)
