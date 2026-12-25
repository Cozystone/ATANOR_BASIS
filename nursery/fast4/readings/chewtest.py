"""the one-second meal: (1) at one look a second the food room is the old one, number for number; (2) other rooms untouched at every pace; (3) the same acts at 1 and at 4 looks a second (held through the second) give the same belly in the food room"""
import sys; sys.path.insert(0, 'fast4'); sys.argv = sys.argv[:1]
import torch
from engine import *
th = load(['out/snap/to_ADGHKNPR_4159_u600.pt', 'out/snap/to_ADGHKNPR_4160_u600.pt']); a = torch.full((2,), 1838345, dtype=torch.int32, device=DEV); b = a + 33554432; C = 33554432
for ks in ('ADGHKNPR',):
    kd = rooms([{k: 200 for k in ks}] * 2)
    for nm, gap, T in (('1/s', 1., 64), ('2/s', .5, 128), ('4/s', .25, 256), ('uneven', -1., 256)):
        r0, r1 = [live(th, kd, 11, RECORD | HID | GREEDY, floor=.2, opts=o, gap=gap, span=64., T=T) for o in (a, b)]; kk = kd.view(2, -1); food = kk == KINDS.index('N')
        al = ((r0[5] & 1) > 0) | ((r1[5] & 1) > 0); d = lambda x, y, w: float(((x.float() - y.float()).abs() * (al if x.dim() == 3 else al[..., None]) * (w[:, None] if x.dim() == 3 else w[:, None, :, None])).max())
        print(nm.ljust(7), 'food room: largest difference in what is sensed %.1e, act %.0f, felt %.1e' % (d(r0[0], r1[0], food), d(r0[1], r1[1], food), d(r0[4], r1[4], food)), '| all other rooms: %.1e %.0f %.1e' % (d(r0[0], r1[0], ~food), d(r0[1], r1[1], ~food), d(r0[4], r1[4], ~food)))
