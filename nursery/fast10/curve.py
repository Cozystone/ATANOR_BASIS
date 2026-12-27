"""Is a new room learnt faster?  Share wrong at look 1, 2 .. 8 of a room (LANDS.md): in room 1, in rooms 2 to 4, in rooms 9 to 16; and in rooms 9 to 16 when all but the notebook of the hands is forgotten at every door, and when the hands stay but the rest of the land is new at every door.  The belly is set back to .5 at every door.
   python fast5/curve.py N SEED FILE:GIFTS ..      (the critic's way of reading, tmp/voyage/critic/within_room.py, on the card)"""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
SETS = (('thing', (0, 1)), ('thing by lamp or bell', (2, 3, 4, 5)), ('place', (6, 7)), ('place by lamp or bell', (8, 9, 10, 11)), ('taste', (12, 13)), ('taste by lamp or bell', (14, 15, 16, 17)), ('SIX NEVER LIVED', (3, 4, 7, 8, 12, 17)), ('all eighteen', tuple(range(18))))
@torch.no_grad()
def table(th, opts, n, seed, flags, which, w, T=128):
    M = len(th); form = torch.zeros(M, 4, dtype=torch.int32, device=DEV); form[:, 2] = which << 16; z = live(th, rooms([{'V': n}] * M), seed, HID | GREEDY | HALFBELLY | flags, floor=.2, packed=w, opts=opts, form=form, gap=1., span=float(T), T=T, hunger=torch.ones(M, len(KINDS), device=DEV))
    return 1 - (z[5] >> 1 & 1).view(M, T // 8, 8, n).float().mean(3)
if __name__ == '__main__':
    n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([x for x, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); w = pack(th); f = lambda v: ' '.join('%.2f' % float(x) for x in v)
    P_, C_ = (torch.stack([table(th, opts, n, seed + q, fl, 32 + q, w) for q in range(18)]) for fl in (0, DOORS | KEEPMAP)); L_ = table(th, opts, 6 * n, seed + 40, LAWLESS | KEEPMAP, 2, w)
    for m, (x, o) in enumerate(F_):
        print(f'\n== {os.path.basename(x)[:-3]} {o}   the law new at every door, rooms 9-16, all lands: {f(L_[m, 8:].mean(0))}')
        for k, q in SETS: a, c = P_[list(q), m].mean(0), C_[list(q), m].mean(0); print(f'  {k:22s} room 1 {f(a[0])} | 2-4 {f(a[1:4].mean(0))} | 9-16 {f(a[8:].mean(0))} = {float(a[8:].sum(1).mean()):.2f} | all but the hands forgotten {f(c[8:].mean(0))} = {float(c[8:].sum(1).mean()):.2f}')
