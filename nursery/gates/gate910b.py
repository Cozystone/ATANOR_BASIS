"""gates 9 and 10 by the first criterion (lines in E31 before any judged birth).  python gates/gate910.py N SHEET GIFTS FILE FILE FILE [FILE]      lives are lived by plain_5 (fast9) in the plain rooms of roomsS.py"""
import sys; sys.path[:0] = ['fast9', '.']; ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']
import torch, anyroom as Y, roomsS as S, roomW
n, sheet, op, files = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; p = Y.J.load(files); M = len(files); f = lambda x: '%.2f' % x
@torch.no_grad()
def right(k, fl, reset=False, say=None):
    S.Wn.say = say; c = torch.zeros(4, 2, M, device=Y.DEV)
    def watch(t, ws, acts):      # after the step: was it right, by what the two had seen
        w = ws[0]
        if k != 'L' or t % 4 != 3 or t < 8: return
        ok = (acts[0] == w.best) & w.lived
        for j, q in enumerate((~w.me1 & ~w.he1 & w.he0, ~w.me1 & ~w.he1 & ~w.he0, w.he1 & ~w.me1, w.me1 & ~w.he1)): c[j, 0] += (ok & q).view(M, n).sum(1); c[j, 1] += q.view(M, n).sum(1)
    r = Y.lives(p, [(k, n)], op, sheet, True, reset=reset, floors=(fl,), watch=watch)[k]; S.Wn.say = None; return r[0].tolist(), (c[:, 0] / c[:, 1].clamp(min=1)).T.tolist(), r[1].tolist()
P9, P10 = [True] * M, [True] * M
for nm, fl in (('held', .2), ('alone', 0.)):
    t, s, x, w = (right('y', fl, *q)[0] for q in ((False, None), (False, 'silent'), (False, 'shuffled'), (True, None))); o, ow = right('I', fl)[0], right('I', fl, True)[0]; (_, c, al), (_, cw, _) = right('L', fl), right('L', fl, True)
    for m in range(M):
        a = t[m] >= max(s[m], x[m], w[m], .33) + .15; b = o[m] >= max(ow[m], .5) + .15; d = min(c[m]) >= .65; P9[m] &= a; P10[m] &= b and d
        print(files[m].split('/')[-1], f'{nm:5s} | words {f(t[m])} silent {f(s[m])} shuffled {f(x[m])} wiped {f(w[m])} {a} | whom to trust {f(o[m])} wiped {f(ow[m])} {b} | neither saw, he believes falsely {f(c[m][0])}, he knows nothing {f(c[m][1])}, only he saw {f(c[m][2])}, only I saw {f(c[m][3])} (wiped {" ".join(map(f, cw[m]))}) {d}')
print('GATE 9', P9, 'PASS' if all(P9[:3]) else 'NOT', '| GATE 10', P10, 'PASS' if all(P10[:3]) else 'NOT')
