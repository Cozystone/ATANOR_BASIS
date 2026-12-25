"""The timing ruler of the record (12-23 10:20): in the ripening room, when does an infant reach for the food again after a meal, as a share of this life's ripening time?
Middle size of (first touch after a meal / ripening time - 1) over the eaten meals from 24 s on.  Line: at most .12 at one, two and four looks a second and at uneven looks; and above .12 with memory wiped at every look.
   python fast4/clockN.py N SEED FILE:OPTS .."""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
from paces import PACE
TIMING = 256
@torch.no_grad()
def clock(th, opts, n, seed, floor=.2, flags=0):
    """infants x paces x (middle error, 10 % 50 % 90 % of the first touch, meals counted a life)"""
    M = len(th); w = pack(th); kd = rooms([{'N': n}] * M); out = torch.full((M, len(PACE), 5), float('nan')); nan = torch.tensor(float('nan'), device=DEV)
    for j, (_, gap, T) in enumerate(PACE):
        _, _, ph, V, _, mk, _, _, _, _ = live(th, kd, seed + 7 * j, HID | GREEDY | RECORD | TIMING | flags, floor=floor, packed=w, opts=opts, gap=gap, span=64., T=T); V = V.long(); al = (mk & 1) > 0; tc, late = (V & 1 > 0) & al, (V & 2) > 0
        first = torch.full((M, n), -1., device=DEV); rec = torch.full((M, T, n), float('nan'), device=DEV)
        for t in range(T): p = ph[:, t]; first = torch.where((first < 0) & tc[:, t], p, first); ate = tc[:, t] & (p >= 1 - 3e-4); rec[:, t] = torch.where(ate & late[:, t], first, nan); first = torch.where(ate, torch.full_like(first, -1.), first)
        r = rec.view(M, -1); out[:, j, 0] = (r - 1).abs().nanmedian(1).values.cpu(); out[:, j, 1:4] = torch.nanquantile(r[:, :4000000], torch.tensor([.1, .5, .9], device=DEV), 1).T.cpu(); out[:, j, 4] = ((~r.isnan()).sum(1) / n).cpu()
    return out
if __name__ == '__main__':
    n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); a, b = clock(th, opts, n, seed), clock(th, opts, n, seed, flags=WIPE)
    print('middle error of the first touch after a meal (1 a second / 2 / 4 / uneven) | wiped | first touch 10 50 90 % at each pace | meals a life')
    for m, (f, o) in enumerate(F_): print(os.path.basename(f)[:-3], o, '/'.join('%.3f' % float(x) for x in a[m, :, 0]), '|', '/'.join('%.3f' % float(x) for x in b[m, :, 0]), '|', ' '.join('-'.join('%.2f' % float(x) for x in a[m, j, 1:4]) for j in range(4)), '|', ' '.join('%.1f' % float(x) for x in a[m, :, 4]), '| holds' if bool((a[m, :, 0] <= .12).all()) and bool((b[m, :, 0] > .12).all()) else '', flush=True)
