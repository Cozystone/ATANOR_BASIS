# when do infants starve in room A when nobody holds the belly?   python tmp/g3lead/starveA.py ROOM N SEED FILE:OPTS ..
import sys; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast4']
import torch, os
from engine import *
k, n, seed = ARG[0], int(ARG[1]), int(ARG[2]); F_ = [a.rsplit(':', 1) for a in ARG[3:]]; th = load([f for f, _ in F_]); M = len(th); op = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); TT = (3, 5, 7, 9, 12, 16, 20, 28, 40, 63)
Z = live(th, rooms([{k: n}] * M), seed, HID | GREEDY | RECORD, floor=0., opts=op); X, a, mk = Z[0], Z[1], Z[5]; al = (mk & 1).float(); s = X[..., 32]; rt = ((mk >> 1) & 1).float(); pr = ((mk >> 2) & 1).float()
d = torch.zeros_like(s); d[:, :-1] = s[:, 1:] - s[:, :-1]; ate, hurt, rest = (d > .05).float() * al, (d < -.12).float() * al, (a == 3).float() * al
W_ = [(0, 2), (2, 4), (4, 6), (6, 9), (9, 12), (12, 16), (16, 24), (24, 40), (40, 63)]; g = lambda x, m, i, j: float(x[m, i:j].sum() / al[m, i:j].sum().clamp(min=1))
print('alive after beat', *TT, '| share of beats that feed / hurt in beats', *(f'{i}-{j}' for i, j in W_))
for m in range(M): print(os.path.basename(F_[m][0])[:-3], F_[m][1], ' '.join('%.2f' % float(al[m, t].mean()) for t in TT), '|', ' '.join('%.2f/%.2f' % (g(ate, m, i, j), g(hurt, m, i, j)) for i, j in W_), '| rests %.2f' % g(rest, m, 0, 63), flush=True)
