"""numbers near a line, with more lives; the best look counter there can be; the clock when the body burns twice as fast from 24 s on"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import paces as PC
RR, N4, K_, all_ = importlib.import_module('cheat_R'), importlib.import_module('cheat_N4'), importlib.import_module('cheat_K'), None; N, SEED = int(argv[1]), int(argv[2])
def alone(c, k, n, seed):
    e = live([c], rooms([{k: n}]), seed, HID | GREEDY, floor=0.)[6][0]; b = live([c], rooms([{k: n}]), seed, HID | GREEDY | ANSWER, floor=0.)[6][0]; h, q = e[:, 0].double(), b[:, 1].double(); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
print('R alone (line .881): flips with the lamp', ' '.join('%.4f (%.4f)' % alone(RR.Flip, 'R', N, s) for s in (SEED, SEED + 1)), flush=True)
for k in (2, 3, 4): c = K_.mk(K_.Slots, k=k); P, _ = PC.paces([c], None, 800, SEED + 2, ks='K'); say(f'{k} fixed slots', {**room_K(c, 4000, SEED), 'alone (.503)': alone(c, 'K', 4000, SEED), 'paces': ('/'.join('%.3f' % x for x in P[0, 0].tolist()), None)})
# the best a look counter can do at uneven looks: told how many looks its ripening takes on the average, it goes at that count (times c)
g = torch.Generator().manual_seed(SEED); best = {}
for c in (.8, .85, .9, .95, 1., 1.05, 1.1):
    err_, w = [], []
    for tau in (5., 8., 11., 14., 17.):
        d = .25 * 8 ** torch.rand(200000, 60, generator=g); at = d.cumsum(1); k = max(1, round(tau / .8416 * c)); first = at[:, k - 1]; err_.append((first / tau - 1).abs()); w.append(torch.full((200000,), 40 / (tau + .5)))
    e, w = torch.cat(err_), torch.cat(w); o = e.argsort(); q = w[o].cumsum(0); best[c] = float(e[o][(q < q[-1] / 2).sum()])
print('look counter told its mean count, uneven looks, middle error by where it aims:', {k: round(v, 3) for k, v in best.items()}, flush=True)
print('clock (middle error 1 / 2 / 4 a second / uneven) with the body burning twice as fast from 24 s on; only waits begun after that')
o = torch.zeros(1, dtype=torch.int32)
def burn(b, f, n=1000): E.BURN[0] = (24., f); a = CK.clock([b], o, n, SEED)[0, :, 0].tolist(); E.BURN[0] = None; return '/'.join('%.3f' % x for x in a)
print('hour-glass          x2', burn(N4.mk(N4.Glass, fine=.12, back=.3), 2.), '| x.5', burn(N4.mk(N4.Glass, fine=.12, back=.3), .5), flush=True)
for b in range(4271, 4287): print(f'practice infant {b} x2', burn(infant(b), 2.), '| x.5', burn(infant(b), .5), '| x1', burn(infant(b), 1.), flush=True)
