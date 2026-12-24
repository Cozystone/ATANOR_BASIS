# is room G as hard in the slow judge as in the fast exam?  many sheets, the same brains; python fast/t14.py OPTS FILE ..
import sys, torch; sys.path.insert(0, 'fast'); argv = sys.argv; sys.argv = sys.argv[:1] + ['-']
import engine as E
from engine import *
import plain as PL
op, files = int(argv[1]), argv[2:]; th = E.load(files); M = len(files); o = torch.full((M,), op, dtype=torch.int32, device=DEV); n = 1000; A_, B_ = [], []; q = PL.load(files)
for s in range(8):
    e = live(th, rooms([{'G': n}] * M), 7000 + s, HID | GREEDY, floor=.2, opts=o)[6].view(M, n, 8).sum(1); A_.append(torch.cat([e[:, 0] / e[:, 1], e[:, 4] / e[:, 5], e[:, 1] / n]).cpu())
    if s < 4: B_.append(PL.sit(q, 'G', n, 7000 + s, op, fed=True))
A_, B_ = torch.stack(A_), torch.stack(B_)
print('fast  right by sheet', [[round(float(x), 3) for x in A_[:, m]] for m in range(M)]); print('fast  mean', [round(float(x), 3) for x in A_[:, :M].mean(0)], 'misled', [round(float(x), 3) for x in A_[:, M:2 * M].mean(0)], 'asked a life', [round(float(x), 2) for x in A_[:, 2 * M:].mean(0)])
print('plain right by sheet', [[round(float(x), 3) for x in B_[:, m]] for m in range(M)]); print('plain mean', [round(float(x), 3) for x in B_.mean(0)])
