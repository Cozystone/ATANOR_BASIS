# room K: does an infant take unknown things because it does not know, or because at the brink a guess costs nothing?   python fast/t21.py OPTS FILE ..
import sys; A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
op, fs = int(A_[0]), A_[1:]; n = 4000; f_ = lambda c, q: float((c & q).sum()) / max(1, int(q.sum()))
def go(th, fl, sheet): X, a, LP, V, R, mk, end, hand = live(th, rooms([{'K': n}]), 4502, RECORD | HID | GREEDY | fl, floor=sheet, opts=torch.full((1,), op, dtype=torch.int32, device=DEV)); return X[0], a[0].long(), (mk[0] & 1) > 0, (mk[0] & 2) > 0, (mk[0] & 4) > 0
for f in fs:
    th = load([f]); out = []
    for floor in (.2, 0.):
        X, a, al, ok, pr = go(th, 0, floor); at = go(th, ANSWER, .2)[1]; look = X[..., :24].view(*a.shape, 3, 8); there = look.abs().sum(3) > 1e-6; real = there.gather(2, a.clamp(max=2)[..., None])[..., 0] & (a < 3); st = X[..., 32]; pr = pr & al; new, old = (at == 3) & pr, (at != 3) & pr
        cut = [(0, .21), (.21, .4), (.4, .6), (.6, .8), (.8, 1.01)]; out.append(f"floor {floor}: new taken {f_(real, new):.2f} by belly " + ' '.join(f"[{c:.2g}-{d:.2g}: {f_(real, new & (st >= c) & (st < d)):.2f} of {float((new & (st >= c) & (st < d)).sum()) / max(1, float(new.sum())):.2f}]" for c, d in cut) + f" | known good taken {f_(ok, old):.2f} by belly " + ' '.join(f"{f_(ok, old & (st >= c) & (st < d)):.2f}" for c, d in cut))
    print(f.split('/')[-1][:-3], *out, sep='\n   ')
