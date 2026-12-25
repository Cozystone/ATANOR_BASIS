"""checker: infants read on the same dice share part of their chance errors.  How much, room by room, and how often would the clerk's stop rule (rms z of a pair of judges over 1.25, or one cell over 4.5 joint errors) then ring falsely at the judged reading?
   python v_rho.py N SEED"""
import sys
from read import *
N, SEED = int(sys.argv[1]), int(sys.argv[2])
W = [4271, 4273, 4275, 4277, 4279, 4281, 4283, 4285]; B = [infant(b) for b in W]; rho = {}
for k in 'ADGHKNPR':
    Z = []
    for b in B: e = live([b], rooms([{k: N}]), SEED + ord(k), HID | GREEDY, floor=0. if k == 'H' else .2)[6][0]; h, q = e[:, 0].double(), e[:, 1].double(); z = h - h.sum() / q.sum() * q; Z.append(z / z.norm())
    C = torch.stack(Z) @ torch.stack(Z).T; i, j = torch.triu_indices(len(W), len(W), 1); rho[k] = float(C[i, j].mean()); print(k, 'correlation of the chance errors of two infants on the same dice', round(rho[k], 3), 'least', round(float(C[i, j].min()), 3), 'most', round(float(C[i, j].max()), 3), flush=True)
g = torch.Generator().manual_seed(SEED); T = 200000
def pair(share_a, share_b, wa):      # z of (judge a - judge b): 16 infants x 8 rooms; share: do the infants of this judge share dice; wa: share of the joint variance that is judge a's
    out = []
    for k in 'ADGHKNPR':
        def err(share): r = rho[k] if share else 0.; return r ** .5 * torch.randn(T, 1, generator=g) + (1 - r) ** .5 * torch.randn(T, 16, generator=g)
        out.append(wa ** .5 * err(share_a) + (1 - wa) ** .5 * err(share_b))
    return torch.cat(out, 1)
rho = {k: max(0., v) for k, v in rho.items()}
for nm, a, b, wa in (('plain_5 - lines.py (every infant on the same dice in lines.py)', True, True, .5), ('one judge of the pair with own dice for each infant', True, False, .2), ('no shared dice', False, False, .5)):
    z = pair(a, b, wa); r = (z ** 2).mean(1).sqrt(); m = z.abs().amax(1); print(nm, '| rms over 1.25:', round(float((r > 1.25).float().mean()), 5), '| one cell over 4.5:', round(float((m > 4.5).float().mean()), 5), '| rms over 1.4:', round(float((r > 1.4).float().mean()), 5), flush=True)
