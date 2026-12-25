# whose clock is it?  (a) after every meal the belly empties at a rate drawn anew (.5 .. 1.5 of the ordinary); the food ripens as ever.  A clock in the core does not care; a clock read off the belly runs with the rate.
# (b) the belly shown as it stood after the last meal, until the next one: nothing outside the core tells the time.
from kit import *
from t3_clock import ruler
import numpy as np
bs = list(range(4271, 4287)); th, op = brains(bs); n = 400
print('(b) middle error of the first touch, mean over 16 infants (se), infants within .12 | middle of the first touch | meals')
for nm, xs in (('as it is', 0), ('belly shown as it stood after the last meal', 4096), ('.. and gates told 1 always', 4096 | 8), ('shown belly off by -.2 .. .2, drawn every meal', 8192), ('hunger drawn anew at every meal', 16)):
    s = f'{nm:48s}'
    for p, (gap, T) in PACES.items():
        z = livex(th, rooms([{'N': n}] * 16), 72, flags=HID | GREEDY | RECORD | TIMING, gap=gap, T=T, opts=op, xs=xs); e, mid, meals = ruler(z, n); s += f' | {p}: {float(e.mean()):.3f} ({float(e.std() / 4):.3f}) {int((e <= .12).sum()):2d} mid {float(mid.mean()):.2f} meals {float(meals.mean()):.1f}'; del z
    print(s, flush=True)
print('(a) log(first touch / ripening time) = a + b log(rate of this wait) + c log(mean rate of the waits before, in this life);   a clock in the core: b = c = 0;  a clock read off the belly: b = -1, c = +1')
for p, (gap, T) in PACES.items():
    z = livex(th, rooms([{'N': n}] * 16), 73, flags=HID | GREEDY | RECORD | TIMING, gap=gap, T=T, opts=op, xs=16); ph, V, al, dt, ex = z['LP'].cpu().numpy(), z['V'].long().cpu().numpy(), ((z['mk'] & 1) > 0).cpu().numpy(), z['DT'].cpu().numpy(), z['EX'].cpu().numpy() / .02; B, res = [], []
    for m in range(16):
        rows = []
        for j in range(n):
            ph_, t_, a_, d_, r_ = ph[m, :, j], (V[m, :, j] & 1) > 0, al[m, :, j], dt[m, :, j], ex[m, :, j]; L = int(a_.sum()); past = []; first = None; began = False
            for t in range(L):
                if t_[t] and first is None: first = ph_[t]
                if t_[t] and ph_[t] >= 1 - 3e-4:      # a meal
                    if began and first > 0:
                        if V[m, t, j] & 2 and past: rows.append((np.log(first), np.log(r_[t]), np.log(np.mean(past))))
                        past.append(r_[t])
                    elif not began: past.append(1.)      # the wait since birth: ordinary hunger
                    first = None; began = True
        q = np.array(rows); A = np.c_[np.ones(len(q)), q[:, 1], q[:, 2]]; b = np.linalg.lstsq(A, q[:, 0], rcond=None)[0]; B.append(b); res.append(len(q))
    B = np.array(B); print(f'  {p}: b {B[:, 1].mean():+.3f} ({B[:, 1].std(ddof=1) / 4:.3f})   c {B[:, 2].mean():+.3f} ({B[:, 2].std(ddof=1) / 4:.3f})   waits {sum(res)}   b of each infant ' + ' '.join(f'{x:+.2f}' for x in B[:, 1]), flush=True)
