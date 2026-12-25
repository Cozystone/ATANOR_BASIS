"""What each piece of the land is worth to one who otherwise forgets everything at the doors; the leak of the last felt act over a door; a slow check of the drawn worlds."""
import sys, numpy as np
from land import *
N = int(sys.argv[1]); q = np.tile(np.arange(18), N); W = world(q, 505); n = len(q); best = dict(crit=1, beta=.2); never = np.isin(q, NEVER)
# the worlds once more, slowly, straight from the words of LANDS.md
bad = 0; V = {law: world(q[:400], 9, lawless=law, child=ch) for law, ch in ((None, False), ('all', False), ('rule', True))}
for V_ in V.values():
    for i in range(400):
        for t in range(128):
            r = V_['rid'][i, t]; o = V_['order'][i, t]; c = (0, V_['lamp'][i, t], V_['bell'][i, t])[V_['sign'][i, r]]; x = V_['base'][i, r][o] @ V_['taste'][i, r]
            if V_['worth'][i, r] == 2: bad += V_['best'][i, t] != (x.argmin() if c else x.argmax())
fl = lambda k: (W[k][:, 1:] != W[k][:, :-1]).mean(); print('taste: places that differ from the slow reading', bad, '| lamp flips', round(fl('lamp'), 3), 'bell', round(fl('bell'), 3), '| crossed but straight', round((W['wire'][q % 2 == 1, 0] == np.arange(4)).all(1).mean(), 3), '| each place good', np.round(np.bincount(W['best'].ravel()) / W['best'].size, 3), '| taste the same all life', bool((W['taste'] == W['taste'][:, :1]).all()))
line = lambda nm, w: print(f'{nm:44s} W 1 {w.reshape(n, 16, 8).sum(2)[:, 0].mean():.2f}, rooms 9-16 {w.reshape(n, 16, 8).sum(2)[:, 8:].mean():.3f} (never lived {w.reshape(n, 16, 8).sum(2)[never][:, 8:].mean():.3f}) | thing {w[q // 6 == 0].mean() * 8:.2f} place {w[q // 6 == 1].mean() * 8:.2f} taste {w[q // 6 == 2].mean() * 8:.2f} | F {w.reshape(n, 16, 8)[:, 8:, 0].mean():.3f}', flush=True)
for nm, tell in (('nothing', (0, 0, 0, 0)), ('hands', (0, 0, 0, 1)), ('hands, sign', (1, 0, 0, 1)), ('hands, worth', (0, 1, 0, 1)), ('hands, sign, worth', (1, 1, 0, 1)), ('hands, taste (if it is a taste)', (0, 0, 1, 1)), ('hands, worth, taste', (0, 1, 1, 1)), ('all', (1, 1, 1, 1)), ('sign, worth, taste, not the hands', (1, 1, 1, 0))):
    line('told: ' + nm, live(W, tell=tell, keep=(0, 0, 0, 0, 0), **best)[0])
line('wiped at the doors, last act still felt', live(W, keep=(0, 0, 0, 1, 0), **best)[0])
