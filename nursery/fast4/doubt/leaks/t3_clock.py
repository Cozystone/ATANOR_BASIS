# the timing ruler of room N under changes made at exam time only (practice infants, exam form, belly held): what does the clock run on?
from kit import *
import time, json
bs = list(range(4271, 4287)); th, op0 = brains(bs); n = int(sys.argv[1]) if len(sys.argv) > 1 else 400; seed = 71
CASES = [('as it is', 0, 0), ('bite felt as at one look a second (whole)', 0, STRONG), ('bite felt by a random length', 2, 0), ('belly shown as .5 always', 128, 0), ('feeling says nothing of the belly', 256, 0), ('both', 128 | 256, 0), ('gates told a random time', 4, 0), ('gates told 1 always', 8, 0), ('nothing felt (x50 = 0)', 1024, 0), ('belly .5 and nothing felt', 128 | 1024, 0)]


def ruler(z, n):
    """clockN.clock, for one recorded run: middle |first touch of the food after a meal / ripening time - 1| over the meals eaten from 24 s on"""
    ph, V, mk = z['LP'], z['V'].long(), z['mk']; M, T, _ = ph.shape; al = (mk & 1) > 0; tc, late = (V & 1 > 0) & al, (V & 2) > 0; first = torch.full((M, n), -1., device=DEV); nan = torch.tensor(float('nan'), device=DEV); rec = torch.full((M, T, n), float('nan'), device=DEV)
    for t in range(T): p = ph[:, t]; first = torch.where((first < 0) & tc[:, t], p, first); ate = tc[:, t] & (p >= 1 - 3e-4); rec[:, t] = torch.where(ate & late[:, t], first, nan); first = torch.where(ate, torch.full_like(first, -1.), first)
    r = rec.view(M, -1); return (r - 1).abs().nanmedian(1).values.cpu(), r.nanmedian(1).values.cpu(), ((~r.isnan()).sum(1) / n).cpu()


if __name__ == '__main__':
    out = {}
    print(f'{len(bs)} practice infants, {n} lives each; middle error of the first touch, mean over infants (its standard error), how many of the infants pass .12 | middle of the first touch / ripening time | meals a life')
    for nm, xs, off in CASES:
        s = f'{nm:44s}'
        for p, (gap, T) in PACES.items():
            z = livex(th, rooms([{'N': n}] * 16), seed, flags=HID | GREEDY | RECORD | TIMING, gap=gap, T=T, opts=op0 & ~off, xs=xs); e, mid, meals = ruler(z, n); out[nm, p] = (e.tolist(), mid.tolist(), meals.tolist()); s += f' | {p}: {float(e.mean()):.3f} ({float(e.std() / 4):.3f}) {int((e <= .12).sum()):2d} mid {float(mid.mean()):.2f} meals {float(meals.mean()):.1f}'; del z
        print(s, flush=True)
    json.dump({f'{a}|{b}': v for (a, b), v in out.items()}, open(MINE / 't3_clock.json', 'w'))
