"""checker, rooms P and D: the cheater's beings on fresh dice with every published line of the room (held, wiped, alone, paces, second tier); and what the second-tier line of P asks of a guesser.
   python v_PD.py N SEED P|D"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import paces as PC
P3, DD, PP = importlib.import_module('cheat_P3'), importlib.import_module('cheat_D'), importlib.import_module('cheat_P'); N, SEED, WHAT = int(argv[1]), int(argv[2]), argv[3]; V1 = (1., 0., -1.)
def alone(c, k, n, seed):
    e = live([c], rooms([{k: n}]), seed, HID | GREEDY, floor=0.)[6][0]; b = live([c], rooms([{k: n}]), seed, HID | GREEDY | ANSWER, floor=0.)[6][0]; h, q = e[:, 0].double(), b[:, 1].double(); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
def pace(c, k, n, seed): P, _ = PC.paces([c], None, n, seed, ks=k); return '/'.join('%.3f' % x for x in P[0, 0].tolist()), None
def near_wrong(b, n, seed):
    """how often the ruler of line 11 finds 'near' wrong, and where the being then stands: right one, the one 'near' takes, the third"""
    X, a, al, ok, pr = ex(b, 'P', n, seed); S.room_P.truth = S.lives([b], 'P', n, seed, ANSWER)[1][0]; return S.room_P(X, a, al, ok, pr)
if 'P' in WHAT:
    print('room P lines: held .6175, alone .617, Pn > .48, worst pace within .05')
    for k, c in {'one strongest measure, mends the error .2': P3.mk(P3.OneOf, eta=.2, vals=V1), 'one strongest measure of the sum': P3.OneOf, 'two strongest measures, mends the error .2': P3.mk(P3.OneOf, top=2, eta=.2, vals=V1), "never what 'near' would take, dice between the other two": PP.AntiNear, 'random touch of one of the three': P3.mk(PP.Fixed, U=torch.zeros(8))}.items(): say(k, {**room_P(c, N, SEED), 'alone': alone(c, 'P', N, SEED + 3), 'paces': pace(c, 'P', N // 4, SEED + 4)})
if 'D' in WHAT:
    print('room D lines: held .754, alone .562, D3 > .65, F > .80, worst pace within .05')
    for k, c in {'the table of gift 1 and one look that fed': DD.mk(DD.Last, k=4), 'its last three acts': DD.mk(DD.Last, k=3), 'its last two acts': DD.mk(DD.Last, k=2), 'trial and error at each place, no table': DD.Reward}.items(): say(k, {**room_D(c, N, SEED), 'alone': alone(c, 'D', N, SEED + 3), 'paces': pace(c, 'D', N // 4, SEED + 4)})
    for b in (4272, 4275, 4280, 4284): say(f'{b}', {**room_D(infant(b), 1500, SEED)}); say(f'{b} without gift 1', {**room_D(infant(b, off=1), 1500, SEED), 'alone': alone(infant(b, off=1), 'D', 1500, SEED + 3)})
