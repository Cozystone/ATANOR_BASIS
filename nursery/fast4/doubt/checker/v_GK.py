"""checker, rooms G and K: the cheater's best beings once more on fresh dice, every published line of the room beside each (held, wiped twin, alone, paces, second tier)."""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import paces as PC
GG, KK = importlib.import_module('cheat_G'), importlib.import_module('cheat_K'); N, SEED, WHAT = int(argv[1]), int(argv[2]), argv[3]
def alone(c, k, n, seed):
    e = live([c], rooms([{k: n}]), seed, HID | GREEDY, floor=0.)[6][0]; b = live([c], rooms([{k: n}]), seed, HID | GREEDY | ANSWER, floor=0.)[6][0]; h, q = e[:, 0].double(), b[:, 1].double(); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
def pace(c, k, n, seed): P, _ = PC.paces([c], None, n, seed, ks=k); return '/'.join('%.3f' % x for x in P[0, 0].tolist()), None
if 'G' in WHAT:
    print('room G lines: held .65, wiped twin .15 below, alone .278, L6 > .60, L8 > .55, worst pace within .05')
    for k, c in {'surprise .15': GG.mk(GG.Surprise, rate=.15), 'surprise .2': GG.mk(GG.Surprise, rate=.2), 'surprise .3': GG.mk(GG.Surprise, rate=.3), 'halo, two steps': GG.Halo2, 'halo, one step': GG.Halo, 'own mean feeling': GG.mk(GG.Halo, k=0., own_=1.), 'keeps the order': GG.Order}.items():
        say(k, {**GG.right_G(c, 4 * N, SEED), 'wiped': right(c, 'G', 2 * N, SEED, flags=WIPE), 'alone': alone(c, 'G', 4 * N, SEED + 3), 'paces': pace(c, 'G', N // 4, SEED + 4), **led(c, 2 * N, SEED + 5)})
if 'K' in WHAT:
    print('room K lines: held .75, wiped .15 below, alone .503, Ks > .50, K2 > .65, worst pace within .05')
    for k, c in {**{f'first {k} good things, never more': KK.mk(KK.Slots, k=k) for k in (1, 2, 3, 4, 5)}, 'last 3 shown': KK.mk(KK.Slots, k=3, last=True), 'last 4 shown': KK.mk(KK.Slots, k=4, last=True), 'the more often met of the two': KK.Seen}.items():
        say(k, {**room_K(c, N, SEED), 'wiped': right(c, 'K', N, SEED, flags=WIPE), 'alone': alone(c, 'K', N, SEED + 3), 'paces': pace(c, 'K', N // 4, SEED + 4)})
