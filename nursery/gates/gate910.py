"""gates 9 and 10 by the first criterion (lines in E31 before any birth).  python gates/gate910.py NET N SHEET FILE FILE FILE [FILE]"""
import sys, os; sys.path.insert(0, '.')
import torch, flock as F, infant2 as I, roomsS as S
net, n, sheet, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; DEV = I.DEV; f = lambda x: '%.2f' % x
sd = [torch.load(q, weights_only=True, map_location=DEV) for q in files]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; M = len(files); keepers = {}
for k, C in I.WORLDS.items():
    if k in 'zOL': keepers[k] = C
class Spy:      # remember the room that is being lived, to read who saw what
    last = None
def spy(C):
    class Q(C):
        def __init__(s, *a, **k): super().__init__(*a, **k); Spy.last = s; s.cells = []
        def step(s, a):
            c = torch.stack([s.me1 & ~s.he1 & s.he0, s.me1 & ~s.he1 & ~s.he0, s.he1 & ~s.me1]) if isinstance(s, S.We) else torch.zeros(3, s.n, dtype=torch.bool, device=DEV); al = s.alive.clone(); o = super().step(a); s.cells.append((c & s.probe, (a == s.best) & al)); return o
    return Q
for k in 'zOL': I.WORLDS[k] = spy(keepers[k])
@torch.no_grad()
def right(k, floor, reset=False, say=None):
    S.Wn.say = say; I.Base.floor = floor; g = torch.Generator(device=DEV).manual_seed(sheet); Z = F.live(net, p, [{k: n}] * M, g, True, reset=reset); I.Base.floor = 0.; S.Wn.say = None; ok, pr = Z[9], Z[10]
    r = (ok * pr).sum((1, 2)) / pr.sum((1, 2)).clamp(min=1); c = None
    if k == 'L': w = Spy.last; a = torch.stack([x for x, _ in w.cells]).float(); b = torch.stack([y for _, y in w.cells]).float()[:, None]; c = ((a * b).view(len(w.cells), 3, M, n).sum((0, 3)) / a.view(len(w.cells), 3, M, n).sum((0, 3))).T.tolist()
    return r.tolist(), c
P9, P10 = [True] * M, [True] * M
for nm, fl in (('held', .2), ('alone', 0.)):
    t, s, x, w = (right('z', fl, *q)[0] for q in ((False, None), (False, 'silent'), (False, 'shuffled'), (True, None))); o, ow = right('O', fl)[0], right('O', fl, True)[0]; (l, c), (lw, cw) = right('L', fl), right('L', fl, True)
    for m in range(M):
        a = t[m] >= max(s[m], x[m], w[m], .33) + .15; b = o[m] >= max(ow[m], .5) + .15; d = all(c[m][j] >= max(cw[m][j], q) + .15 for j, q in enumerate((.33, .33, .39))); P9[m] &= a; P10[m] &= b and d
        print(files[m].split('/')[-1], f'{nm:5s} | words {f(t[m])} silent {f(s[m])} shuffled {f(x[m])} wiped {f(w[m])} {a} | whom to trust {f(o[m])} wiped {f(ow[m])} {b} | who saw: he believes falsely {f(c[m][0])}, he knows nothing {f(c[m][1])}, only he saw {f(c[m][2])} (wiped {" ".join(map(f, cw[m]))}) {d}')
print('GATE 9', P9, 'PASS' if all(P9[:3]) else 'NOT', '| GATE 10', P10, 'PASS' if all(P10[:3]) else 'NOT')
