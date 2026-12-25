"""lines.py lets every infant live the very same lives (one infant at a time, the same dice).  How alike are then the chance errors of two infants?   python shared.py LIVES SEED FILE:GIFTS ..      processor only"""
import os, sys, json; ARG2 = sys.argv[1:]; sys.argv = sys.argv[:1] + ['1', '1', 'x']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, mine as Mi
n, seed = int(ARG2[0]), int(ARG2[1]); files = [x.rsplit(':', 1) for x in ARG2[2:]]; NM = ['Ks', 'K2', 'R4a', 'R4b', 'R4c', 'R4d', 'D3', 'F', 'D right', 'H2a', 'H2b', 'H2c', 'N1', 'Nmark', 'N right', 'Pn', 'P right']; keep = []; se0 = Mi.se
def se(x): Z.append(x[0].clone()); return se0(x)
Mi.se = se; every = []
for f, o in files:
    Z = []; p = Mi.J.load([f]); Mi.readings(p, n, seed * 100, int(o)); assert len(Z) == len(NM), len(Z); d = dict(zip(NM, Z))
    for nm, m, prs in (('L6', 6, [(1, 3), (1, 4), (2, 4)]), ('L8', 8, [(2, 4), (3, 5), (2, 5)])): z = Mi.led(p, int(o), n, seed * 100 + m, m, prs, False)[2][0]; d[nm] = (z - z.mean()) / n
    every.append(d)
print(len(files), 'infants,', n, 'lives, the same for all; correlation of their chance errors (mean over pairs, least, most)')
for k in NM + ['L6', 'L8']:
    X = torch.stack([d[k] for d in every]); X = X / X.norm(dim=1, keepdim=True).clamp(min=1e-12); C = X @ X.T; i, j = torch.triu_indices(len(X), len(X), 1); c = C[i, j]; print(f'{k:8s} {float(c.mean()):+.2f} {float(c.min()):+.2f} {float(c.max()):+.2f}')
