"""A life of many rooms in one land (LANDS.md): is a new room learnt sooner the more rooms this life has seen?
   python fast5/lands.py N SEED FILE:GIFTS ..      W(k): wrong acts of 8 in room k; F(k): wrong at the first look of room k.  plain | memory wiped at every look | wiped at the doors | wiped at the doors but for the notebook of the hands | a land drawn anew at every door
   which: 0 the six kinds never lived, 1 the twelve lived ones, 2 all, 32 + q one kind"""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
@torch.no_grad()
def lands(th, opts, n, seed, flags=0, which=0, T=128, floor=.2, packed=None, hunger=1.):
    """-> W and F (infants x rooms), share alive at the end, mean wholeness"""
    M = len(th); form = torch.zeros(M, 4, dtype=torch.int32, device=DEV); form[:, 2] = which << 16; z = live(th, rooms([{'V': n}] * M), seed, HID | GREEDY | flags, floor=floor, packed=packed, opts=opts, form=form, gap=1., span=float(T), T=T, hunger=torch.full((M, len(KINDS)), float(hunger), device=DEV))
    r = (z[5] >> 1 & 1).view(M, T // 8, 8, n).float(); e = z[6].view(M, n, 8); return 8 - r.sum(2).mean(2), 1 - r[:, :, 0].mean(2), e[..., 3].mean(1), e[..., 6].mean(1)
KIND = [f"{('straight', 'crossed')[q % 2]} {('none', 'lamp', 'bell')[q // 2 % 3]} {('thing', 'place', 'taste')[q // 6]}" for q in range(18)]; HELD = (3, 4, 7, 8, 12, 17)
if __name__ == '__main__':
    n, seed = int(ARG[0]), int(ARG[1]); th0 = born([1]); o1 = torch.zeros(1, dtype=torch.int32, device=DEV); f = lambda v: ' '.join('%.2f' % float(x) for x in v)
    print('one who is told the right act', f(lands(th0, o1, 2000, seed, ANSWER)[0][0][:4]), '| dice', f(lands(th0, o1, 4000, seed, DICE)[0][0][:4]))
    if len(ARG) > 2:
        F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([x for x, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); w = pack(th); go = lambda fl=0, wh=0: lands(th, opts, n, seed, fl, wh, packed=w)
        R = dict(plain=go(), wiped=go(WIPE), doors=go(DOORS), hands=go(DOORS | KEEPMAP), lawless=go(LAWLESS), lived=go(0, 1)); K_ = [go(0, 32 + q)[0] for q in range(18)]
        for m, (x, o) in enumerate(F_):
            print('\n' + os.path.basename(x)[:-3], o); [print(f'  {k:8s} W', f(v[0][m]), '| F', f(v[1][m][[0, 1, 2, 3, 7, 11, 15]]), f'| alive {float(v[2][m]):.2f}') for k, v in R.items()]
        KH = [go(DOORS | KEEPMAP, 32 + q)[0] for q in range(18)]; print('\nby kind, mean of these infants: W(1), W(2-4), W(9-16)   | the same when all but the hands is forgotten at the doors'); [print(f"  {q:2d} {KIND[q]:24s} {'never lived' if q in HELD else '':12s}", '%.2f %.2f %.2f' % (float(v[:, 0].mean()), float(v[:, 1:4].mean()), float(v[:, 8:].mean())), '  | %.2f %.2f %.2f' % (float(b[:, 0].mean()), float(b[:, 1:4].mean()), float(b[:, 8:].mean()))) for q, (v, b) in enumerate(zip(K_, KH))]
