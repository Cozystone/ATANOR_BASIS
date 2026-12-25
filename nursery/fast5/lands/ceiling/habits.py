"""Point 2: cheap habits that keep nothing from room to room but the notebook of the hands (exam form, all eighteen kinds alike)."""
import sys, numpy as np, itertools
from land import *
N = int(sys.argv[1]); q = np.tile(np.arange(18), N); W = world(q, 202); never = np.isin(q, NEVER); n = len(q)
def line(nm, w):
    m = w.reshape(n, 16, 8); x = m.sum(2); g = lambda s: ' '.join('%.2f' % v for v in x[s].mean(0)); late = x[:, 8:].mean(1)
    by = ' '.join('%.2f' % late[(q // 6 == wo) & ((q // 2 % 3 > 0) == sg)].mean() for wo in range(3) for sg in (False, True))
    print(f'{nm:62s} | {x[:, 0].mean():.2f} > {late.mean():.2f} +-{late.std() / n ** .5:.2f} (never lived {x[never][:, 0].mean():.2f} > {late[never].mean():.2f}) F {m[:, 0, 0].mean():.2f} > {m[:, 8:, 0].mean():.2f} | rooms 9-16 thing, thing+sign, place, place+sign, taste, taste+sign: {by}', flush=True); return late
print('W room 1 > rooms 9-16')
w, _, _ = live(W, sage=False, habit=(0, 0, 0, 0, 0, 1), tell=(0, 0, 0, 1)); line('nothing remembered at all, hands given', w)
for hd, tell, keep in (('hands given', (0, 0, 0, 1), (0, 1, 1, 0, 0)), ('notebook kept', (0, 0, 0, 0), (0, 1, 1, 0, 0)), ('notebook torn up at doors', (0, 0, 0, 0), (0, 0, 1, 0, 0))):
    for key, ctx, m, back in [(k, 0, m, 0) for k in (0, 1) for m in (1, 2, 3)] + ([(k, c, m, b) for k in (0, 1) for c in (1, 2) for m in (1, 2, 3, 6) for b in (0, 1)] + [(k, 3, 6, 1) for k in (0, 1)] if hd == 'hands given' else [(k, c, m, 1) for k in (0, 1) for c in (1, 2) for m in (3, 6)]):
        w, _, _ = live(W, sage=False, tell=tell, keep=keep, habit=(key, ctx, m, back, 0, 1)); line(f"{hd}: same {('thing', 'place')[key]}, {('no sign', 'lamp', 'bell', 'lamp and bell')[ctx]}, {m} remembered{', falls back on what fed' if back else ''}", w)
for nm, kw in (('best forgetful one: reasons within the room, hands given', dict(tell=(0, 0, 0, 1), keep=(0, 1, 1, 0, 0))), ('best forgetful one: reasons within the room, keeps the hands', HANDS), ('best forgetful one, hands forgotten too', FORGETS), ('learns the land', dict(M=300, mv=3))):
    w, _, _ = live(W, crit=1, beta=.2, **kw); line(nm, w)
# the most that foreseeing the door could give: habits that do or do not clear their head at a door
for key in (1,):
    for m in (1, 2, 3):
        a, b = (live(W, sage=False, tell=(0, 0, 0, 1), habit=(key, 0, m, 0, 0, c))[0].reshape(n, 16, 8).sum(2) for c in (0, 1)); d = a[:, 8:].mean(1) - b[:, 8:].mean(1); print(f"clears its head at the door or not, same {('thing', 'place')[key]}, {m} remembered: W(1) {a[:, 0].mean():.2f} {b[:, 0].mean():.2f}, rooms 9-16 not clearing {a[:, 8:].mean():.2f} clearing {b[:, 8:].mean():.2f}, difference {d.mean():+.3f} +-{d.std() / n ** .5:.3f}")
