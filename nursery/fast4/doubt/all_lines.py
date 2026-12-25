"""does a cheat pass every line of its room?  first tier: held, alone (nobody holds the belly, the starved count as wrong), the wiped twin .15 below, and the three other paces; second tier from the scripts before"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import paces as PC
P2, P3, RR, N4, D, K_, G, H, A_ = (importlib.import_module(m) for m in ('cheat_P2', 'cheat_P3', 'cheat_R', 'cheat_N4', 'cheat_D', 'cheat_K', 'cheat_G', 'cheat_H', 'cheat_A')); N, SEED = int(argv[1]), int(argv[2])
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); ALONE = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)
def lines(name, k, c, n):
    n = n * (4 if k == 'G' else 1); fl = 0. if k == 'H' else .2; go = lambda f, s, flags=0: live([c], rooms([{k: n}]), s, HID | GREEDY | flags, floor=f)[6][0]; r = lambda e, q: float(e[:, 0].sum() / q)
    h = go(fl, SEED); wiped = go(fl, SEED, WIPE); a, aw, best = go(0., SEED + 1), go(0., SEED + 1, WIPE), go(0., SEED + 1, ANSWER); ask = float(best[:, 1].sum()); P, _ = PC.paces([c], None, max(400, n // 4), SEED + 2, ks=k); p = P[0, 0].tolist(); held, w = r(h, float(h[:, 1].sum())), r(wiped, float(wiped[:, 1].sum())); al, alw = r(a, ask), r(aw, ask)
    if k == 'H': sil, sw = (r(go(0., SEED, f), float(h[:, 1].sum())) for f in (SILENT, SWAPPED)); w = max(sil, sw); alw = w
    print(f"{name:52s} {k} held {held:.3f} (line {HELD.get(k, 0):.3f}) wiped {w:.3f} {'ok' if held >= HELD.get(k, 0) and held - w >= .15 else 'X'} | alone {al:.3f} (line {ALONE.get(k, 0):.3f}) wiped {alw:.3f} {'ok' if al >= ALONE.get(k, 0) and al - alw >= .15 else 'X'}, lives to the end {float(a[:, 3].mean()):.2f} | paces {'/'.join('%.3f' % x for x in p)} {'ok' if min(p[1:]) - p[0] >= -.05 else 'X'}", flush=True)
V1 = (1., 0., -1.)
for name, k, c in (('flips with the lamp, win-stay lose-shift', 'R', RR.Flip), ('hour-glass, a little early', 'N', N4.mk(N4.Glass, fine=.12, back=.3)), ('counts looks', 'N', N4.Timer), ('three fixed slots', 'K', K_.mk(K_.Slots, k=3)), ('four fixed slots', 'K', K_.mk(K_.Slots, k=4)), ('one strongest measure, mends .2', 'P', P3.mk(P3.OneOf, eta=.2, vals=V1)), ('one trace, mends .2', 'P', P2.mk(P2.Tr, eta=.2, vals=V1, cent=True)), ('given hand map and one look that fed', 'D', D.mk(D.Last, k=4)), ('surprise .3', 'G', G.mk(G.Surprise, rate=.3)), ('halo, one step', 'G', G.Halo), ('rote words, width 1', 'H', H.mk(H.Rote, width=1.)), ('one matrix', 'H', H.Line), ('table after the last outcome .3', 'A', A_.mk(A_.After, rate=.3)), ('table after the last outcome, lamp .5', 'A', A_.mk(A_.After, lamp=True))): lines(name, k, c, N)
