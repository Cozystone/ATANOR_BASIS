# two twins of every practice infant, exam form, belly held, one look a second: everything wiped at every look (the record's twin), and only its own memory (core, both sheets) wiped while the designer's notebooks stay
from kit import *
import time
t0 = time.time(); bs = list(range(4271, 4287)); th, op = brains(bs); R = 'ADGHKNPR'; n = 600; LINE = dict(A=.883, D=.754, G=.65, H=0, K=.75, N=.84, P=.6175, R=.841)
def right(xs, fl=0, seed=1700):
    out = []
    for r in R:
        s = sum(livex(th, rooms([{r: n}] * 16), seed + 17 * q, flags=HID | GREEDY | fl, opts=op, gap=1., T=64, xs=xs)['end'].view(16, n, 8).sum(1) for q in range(4 if r == 'G' else 1)); out.append((s[:, 0] / s[:, 1].clamp(min=1)).cpu())
    return torch.stack(out, 1)
a, b, c = right(0), right(0, WIPE), right(1 << 29); f = lambda v: ' '.join(f'{r} {float(v[:, i].mean()):.3f} ({float(v[:, i].std() / 4):.3f})' for i, r in enumerate(R))
print('as it is                              ', f(a)); print('everything wiped                      ', f(b)); print('own memory wiped, the notebooks stay  ', f(c)); print('   highest of the 16                  ', ' '.join(f'{r} {float(c[:, i].max()):.3f}' for i, r in enumerate(R))); print(f'{time.time() - t0:.0f} s')
