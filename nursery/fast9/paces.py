"""How much of what a brain knows holds when it looks faster, slower or unevenly (rule of 12-23 01:50: more than .05 below its own score at one look a second fails).  Fast nursery, exam form, 64 seconds a life; a scene lasts its second however often it is looked at, and only the first look at an asked scene counts.
   python fast4/paces.py N SEED FILE:OPTS ..        (add 2048 to OPTS to let the gates of an old brain run on time)"""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, engine as E
from engine import *
PACE = (('1 a second', 1., 64), ('2 a second', .5, 128), ('4 a second', .25, 256), ('uneven', -1., 168)); R8 = 'ADGHKNPR'
@torch.no_grad()
def paces(th, opts, n, seed, ks=R8, floor=.2, flags=0):
    """right share: infants x rooms x paces (belly held, but in H)"""
    M = len(th); w = pack(th); out = torch.zeros(M, len(ks), len(PACE)); alive = torch.zeros(M, len(ks), len(PACE))
    for i, k in enumerate(ks):
        c = n * (6 if k == 'G' else 1); kd = rooms([{k: c}] * M)
        for j, (_, gap, T) in enumerate(PACE):
            s = 0.
            for q in range(0, 1): e = live(th, kd, seed + 31 * i + q, HID | GREEDY | flags, floor=0. if k == 'H' else floor, packed=w, opts=opts, gap=gap, span=64., T=T)[6].view(M, c, 8); s = s + e.sum(1)
            out[:, i, j] = (s[:, 0] / s[:, 1].clamp(min=1)).cpu(); alive[:, i, j] = (s[:, 3] / c).cpu()
    return out, alive
if __name__ == '__main__':
    n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); a, al = paces(th, opts, n, seed); b, _ = paces(th, opts, n, seed, floor=0.) if os.environ.get('ALONE') else (None, None)
    print('room by room: 1 a second / 2 / 4 / uneven;  X: more than .05 below the first')
    for m, (f, o) in enumerate(F_): print(os.path.basename(f)[:-3], o, ' '.join(f"| {k} " + '/'.join('%.3f' % float(a[m, i, j]) + ('X' if a[m, i, j] < a[m, i, 0] - .05 else '') for j in range(4)) for i, k in enumerate(R8)), '| rooms that hold', sum(bool((a[m, i] >= a[m, i, 0] - .05).all()) for i in range(8)), flush=True)
