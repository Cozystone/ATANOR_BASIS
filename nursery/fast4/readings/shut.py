# which of the three gates does what?  the same brains with one gate held shut, at 1, 2 and 4 looks a second   python tmp/g3lead/shut.py N SEED FILE:OPTS ..
import sys; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast4']
import torch
from engine import *
from paces import paces, R8
n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); M = len(th); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); (a, b), (c, d) = OFF['beat.weight'][:2], OFF['beat.bias'][:2]
for name, cut in (('as it is', ()), ('core by the second', (0,)), ('kept by the second', (1,)), ('written by the second', (2,)), ('core and kept', (0, 1)), ('all three', (0, 1, 2))):
    t = th.clone(); W = t[:, a:b].view(M, 3, -1); B = t[:, c:d]
    for k in cut: W[:, k] = 0; B[:, k] = -30
    P = paces(t, opts, n, seed)[0].mean(0); print(name.ljust(22), ' '.join('%s %.2f %+.2f/%+.2f' % (k, float(P[i, 0]), float(P[i, 1] - P[i, 0]), float(P[i, 2] - P[i, 0])) for i, k in enumerate(R8)), flush=True)
