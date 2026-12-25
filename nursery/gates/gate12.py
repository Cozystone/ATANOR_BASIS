"""gate 12 by the first criterion (lines in E31 before any judged birth).  python gates/gate12.py N SHEET GIFTS FILE FILE FILE [FILE]"""
import sys; sys.path[:0] = ['fast9', '.']; ARG = sys.argv[1:]; sys.argv = sys.argv[:1] + ['-']
import torch, anyroom as Y, roomM as R, infant2 as I
n, sheet, op, files = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; p = Y.J.load(files); M = len(files); f = lambda x: '%.2f' % x
@torch.no_grad()
def live(fl, reset=False):
    W, H, keep = [], [], {}
    def watch(t, ws, acts): w = ws[0]; W.append(w.worked); H.append(I.whole(w.store)); keep['w'] = w
    Y.lives(p, [('m', n)], op, sheet, True, reset=reset, floors=(fl,), watch=watch); w = keep['w']; D = torch.stack(W).view(16, 4, M, n).amax(1); g = w.goal.view(M, n); on = (D == g) & (g >= 0); wh = torch.stack(H).view(64, M, n).mean((0, 2))
    return on[1:8].float().mean((0, 2)).tolist(), (D[1:8] >= 0).float().mean((0, 2)).tolist(), on[8:].float().mean((0, 2)).tolist(), wh.tolist(), w.alive.view(M, n).float().mean(1).tolist()
P = [True] * M
for nm, fl in (('held', .2), ('alone', 0.)):
    a, b = live(fl), live(fl, True); w = R.Wm(n, torch.Generator(device=Y.DEV).manual_seed(sheet), True); w.floor = fl; rest = 0
    for t in range(64): w.sense(); w.step(w.best if w.b == 2 else torch.full((n,), R.K, device=Y.DEV)); rest += I.whole(w.store).mean().item() / 64
    for m in range(M):
        ok = a[0][m] >= max(b[0][m], .54) + .15 and a[3][m] < rest; P[m] &= ok
        print(files[m].split('/')[-1], f'{nm:5s} | days 2-8, the day\'s work goes to the thing first taken up {f(a[0][m])} (wiped {f(b[0][m])}) | works at all {f(a[1][m])} | days 9-16 {f(a[2][m])} | wholeness {a[3][m]:.3f}, had it only eaten and rested {rest:.3f} | alive {f(a[4][m])} {ok}')
print('GATE 12', P, 'PASS' if all(P[:3]) else 'NOT')
