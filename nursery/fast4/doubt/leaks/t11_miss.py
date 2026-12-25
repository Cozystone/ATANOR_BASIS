# the exam lets the infant grasp at an empty place for nothing; the lived rooms take .01 of the belly a second.  Does that make rooms G and K easier?  And the food clock when hunger is drawn anew over a wider range.
from kit import *
from t3_clock import ruler
import time
t0 = time.time(); bs = list(range(4271, 4287)); th, op = brains(bs)
def go(r, xs, fl, n, seed=1300, rep=1):
    e = [livex(th, rooms([{r: n}] * 16), seed + 31 * q, flags=HID | GREEDY, floor=fl, opts=op, gap=1., T=64, xs=xs)['end'].view(16, n, 8) for q in range(rep)]; e = torch.cat(e, 1); return (e[..., 0].sum(1) / e[..., 1].sum(1).clamp(min=1)).cpu(), e[..., 3].mean(1).cpu()
for r, n, rep in (('G', 2500, 4), ('K', 1500, 1)):
    for fl in (.2, 0.):
        a, b = go(r, 0, fl, n, rep=rep), go(r, 1 << 28, fl, n, rep=rep); d = b[0] - a[0]; print(f'room {r}, belly {"held" if fl else "not held"}: nothing taken {float(a[0].mean()):.3f} (alive {float(a[1].mean()):.2f}), .01 a second taken {float(b[0].mean()):.3f} (alive {float(b[1].mean()):.2f}), difference {float(d.mean()):+.4f} (se {float(d.std() / 4):.4f})', flush=True)
for nm, xs in (('hunger drawn anew at every meal, .5 .. 1.5 of the ordinary', 16), ('hunger drawn anew at every meal, 0 .. 2 of the ordinary', 16 | 1 << 21)):
    s = f'{nm:60s}'; w = torch.zeros(16)
    for p, (gap, T) in PACES.items(): z = livex(th, rooms([{'N': 400}] * 16), 1400, flags=HID | GREEDY | RECORD | TIMING, gap=gap, T=T, opts=op, xs=xs); e, mid, meals = ruler(z, 400); w = torch.maximum(w, e); s += f' | {p}: {float(e.mean()):.3f} ({float(e.std() / 4):.3f}) {int((e <= .12).sum()):2d}'; del z
    print(s, f'| at all four paces {int((w <= .12).sum())} of 16', flush=True)
print(f'{time.time() - t0:.0f} s')
