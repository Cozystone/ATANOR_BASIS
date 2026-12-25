# does the infant profit in the exam from what shines through?  the timing ruler of room N, 16 practice infants
from kit import *
from t3_clock import ruler
import time, json
bs = list(range(4271, 4287)); th, op = brains(bs); n = 400; out = {}
B = lambda k: k << 22
CASES = [('as it is', 0, 0), ('bite felt whole, as at one look a second', 0, STRONG), ("the bite's look lasts 1 s (no message, right dose)", B(3), 0), ("the bite's look lasts .25 s (says: quick)", B(1), 0), ("the bite's look lasts 2 s (says: slow)", B(4), 0), ('no visible beat of the seconds', 1 << 25, 0), ('things change place at every look', 1 << 26, 0)]
print('16 practice infants, 400 lives each: middle error of the first touch, mean over infants (se), infants within .12 | middle of the first touch / ripening time (se) | meals a life; worst: infants within .12 at all four paces')
for nm, xs, off in CASES:
    t0 = time.time(); s = f'{nm:50s}'; w = torch.zeros(16)
    for p, (gap, T) in PACES.items():
        z = livex(th, rooms([{'N': n}] * 16), 81, flags=HID | GREEDY | RECORD | TIMING, gap=gap, T=T + 24, opts=op & ~off, xs=xs); e, mid, meals = ruler(z, n); w = torch.maximum(w, e); out[f'{nm}|{p}'] = (e.tolist(), mid.tolist(), meals.tolist()); s += f' | {p}: {float(e.mean()):.3f} ({float(e.std() / 4):.3f}) {int((e <= .12).sum()):2d} mid {float(mid.mean()):.2f} ({float(mid.std() / 4):.2f}) meals {float(meals.mean()):.1f}'; del z
    print(s, f'| worst {int((w <= .12).sum())} of 16 | {time.time() - t0:.0f} s', flush=True)
json.dump(out, open(MINE / 't6.json', 'w'))
