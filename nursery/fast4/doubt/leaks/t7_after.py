# the afterimage by another door: the second sheet's stamp holds, for one look, what stood beside the thing touched.  How much of each room hangs on it?  16 practice infants, exam form, one look a second.
from kit import *
import time
bs = list(range(4271, 4287)); th, op = brains(bs); R = 'ADGHKNPR'; n = 600
def right(xs, seed=500):
    out = []
    for r in R:
        s = 0.
        for q in range(4 if r == 'G' else 1): s = s + livex(th, rooms([{r: n}] * 16), seed + 17 * q, flags=HID | GREEDY, opts=op, gap=1., T=64, xs=xs)['end'].view(16, n, 8).sum(1)
        out.append((s[:, 0] / s[:, 1]).cpu())
    return torch.stack(out, 1)
t0 = time.time(); base = right(0); print(f'{"as it is":58s}', ' '.join(f'{r} {float(base[:, i].mean()):.3f}' for i, r in enumerate(R)), flush=True)
for nm, xs in (('what stood beside it is not kept (32)', 32), ('lamp and sound of the last look not kept (64)', 64), ('its place not stamped (512)', 512), ('no surroundings stamped at all (608)', 608)):
    v = right(xs); d = v - base; print(f'{nm:58s}', ' '.join(f'{r} {float(v[:, i].mean()):.3f} ({float(d[:, i].mean()):+.3f} se {float(d[:, i].std() / 4):.3f})' for i, r in enumerate(R)), flush=True)
def held(r, xs, m=1500): s = livex(th, rooms([{r: m}] * 16), 900, flags=HID | GREEDY, floor=0. if r == 'H' else .2, opts=op, gap=1., T=64, xs=xs)['end'].view(16, m, 8).sum(1); return (s[:, 0] / s[:, 1]).cpu()
a, b = held('H', 0), held('H', 1 << 27); d = a - b; print(f'room H, exam form: words whole {float(a.mean()):.3f}, half of them half said as in this rearing {float(b.mean()):.3f}, difference {float(d.mean()):+.3f} (se {float(d.std() / 4):.3f})')
print(f'{time.time() - t0:.0f} s')
