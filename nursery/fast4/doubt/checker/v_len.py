"""checker: can the length of the last look be reckoned from two inputs in a row?  Own code, judge slow5 with the mended bite, uneven looks, infants of two arms.
d = (W(belly now) - W(belly a look ago)) / feeling, W(s) = 1 - (1 - s)^2, feeling = x[50] / 10.   Also with the bite whole (the old rule) for room N.
   python v_len.py N SEED"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED = int(argv[1]), int(argv[2]); W = lambda s: 1 - (1 - s) ** 2
def go(room, by, op=18352385, bs=(4272, 4274)):
    E.BS.BY[0] = by; p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt') for b in bs]); last = {}; tot = can = right_ = 0
    def spy(w, c, d, on, a, e, r, h, ask, look, store, felt, el):
        nonlocal tot, can, right_
        al = w.alive & on
        if 's' in last:
            f = felt[:, 16].double() / 10; dW = W(store.double()) - W(last['s'].double()); ok = last['al']; usable = ok & (f.abs() > 1e-4); est = dW / torch.where(f == 0, 1., f); tot += int(ok.sum()); can += int(usable.sum()); right_ += int((usable & ((est - last['d']).abs() < .01 * last['d'])).sum())
        last.update(s=store.clone(), d=d.double().clone(), al=al.clone())
    j = S5.judge if not by else (lambda *q, **k: S5.judge(*q, **k)); judge_ = E.BS.judge; judge_(p, room, N, SEED, op, 'u', spy=spy); return can / tot, right_ / max(1, can)
print('uneven looks: share of the looks at which the length of the last look can be reckoned | of those, right to 1 %')
for by, nm in ((True, 'bite felt by the second (as judged)'), (False, 'bite felt whole (old rule), room N only')):
    print(nm, '|', ' '.join(f'{r} {x[0]:.2f}/{x[1]:.3f}' for r in ('ADGHKNPR' if by else 'N') for x in [go(r, by)]), flush=True)
