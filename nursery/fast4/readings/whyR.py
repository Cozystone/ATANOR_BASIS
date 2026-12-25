"""room R at one and at four looks a second: which questions are lost?   python tmp/whyR.py TAG U GIFTS N BIRTHS..      cells: lamp just switched or not x resting or touching is right"""
import sys; sys.path.insert(0, 'fast4'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
tag, u, g, n = ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3]); th = load([f'out/snap/{tag}_ADGHKNPR_{b}_u{u}.pt' for b in ARGS[4:]]); M = len(th); op = torch.full((M,), g, dtype=torch.int32, device=DEV)
f_ = lambda c, q: float((c & q).sum()) / max(1, int(q.sum()))
for nm, gap, T in (('1/s', 1., 64), ('4/s', .25, 256)):
    kw = dict(floor=.2, opts=op, gap=gap, span=64., T=T); X, a, _, _, R, mk, _, _ = live(th, rooms([{'R': n}] * M), 77, RECORD | HID | GREEDY, **kw)[:8]; X2, at, _, _, _, mt, _, _ = live(th, rooms([{'R': n}] * M), 77, RECORD | HID | ANSWER, **kw)[:8]
    pr = ((mk & 4) > 0) & ((mk & 1) > 0); ok = (mk & 2) > 0; lamp = X[..., 33] > .5; sw = torch.zeros_like(pr); sw[:, 1:] = lamp[:, 1:] != lamp[:, :-1]; rest = at == 3; back = torch.zeros_like(rest); back[:, 1:] = a[:, :-1] == 3; mine = a == 3
    c = {k: f_(ok, pr & (sw == s) & (rest == r)) for k, s, r in (('same lamp, rest', 0, 1), ('same lamp, touch', 0, 0), ('switched, rest', 1, 1), ('switched, touch', 1, 0))}
    thing = pr & ~rest & ~mine; print(nm, f"right {f_(ok, pr):.3f} |", ' '.join(f"{k} {v:.3f}" for k, v in c.items()), f"| rests {f_(mine, pr):.3f} (right would be {f_(rest, pr):.3f}) | as at the look before: rest again {f_(mine, pr & back):.3f}, touch again {f_(~mine, pr & ~back):.3f} | when it touches, the good one {f_(ok, thing):.3f} | rested at the look before {f_(back, pr):.3f}", flush=True)
