# room K, exam form: what a brain does when asked about a known pair and about a new one, and how much of the lamp-lit showing it touches.  python fast/t16.py FILE:OPTS ..
import sys, torch; sys.argv, A_ = sys.argv[:1], sys.argv[1:]
from engine import *
fs = [a.rsplit(':', 1) for a in A_]; th = load([f for f, _ in fs]); M = len(fs); o = torch.tensor([int(x) for _, x in fs], dtype=torch.int32, device=DEV); n = 2000
for hid, nm in ((HID | GREEDY, 'exam'), (GREEDY, 'lived')):
    for kind in 'KR':
        X, a, LP, V, R, mk, end, hand = live(th, rooms([{kind: n}] * M), 77, RECORD | hid, floor=.2, opts=o); al = (mk & 1) > 0; right = (mk & 2) > 0; pr = (mk & 4) > 0; look = X[..., :24].view(M, 64, n, 3, 8); there = look.abs().sum(4) > 1e-6; lamp = X[..., 33] > .5; aa = a.long(); rest = aa == 3
        for m in range(M):
            nam = fs[m][0].split('/')[-1][:-3]; f = lambda c, q: float((c & q).sum()) / max(1, int(q.sum()))
            if kind == 'K': q = pr[m] & al[m]; print(nm, 'K', nam, 'right', round(f(right[m], q), 3), '| rests when right to rest or not:', round(f(rest[m], q), 3), '| of its rests right', round(f(right[m], q & rest[m]), 3), '| of its touches right', round(f(right[m], q & ~rest[m]), 3), '| rests while shown', round(f(rest[m], ~pr[m] & al[m] & lamp[m]), 3))
            else: q = pr[m] & al[m]; print(nm, 'R', nam, 'right', round(f(right[m], q), 3), '| rests', round(f(rest[m], q), 3), 'lamp on', round(f(rest[m], q & lamp[m]), 3), 'off', round(f(rest[m], q & ~lamp[m]), 3))
