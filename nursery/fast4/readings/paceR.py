"""the pace rule in chosen rooms, averaged over an arm, with the gifts the arm was reared with or others.
   PYTHONUTF8=1 python tmp/paceR.py ROOMS N SEED TAG U "BIRTHS.." GIFTS GIFTS .."""
import sys; sys.path.insert(0, 'fast4'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
from paces import paces
ks, n, seed, tag, u, births = ARGS[0], int(ARGS[1]), int(ARGS[2]), ARGS[3], ARGS[4], ARGS[5].split(); th = load([f'out/snap/{tag}_ADGHKNPR_{b}_u{u}.pt' for b in births])
for g in ARGS[6:]:
    a, _ = paces(th, torch.full((len(births),), int(g), dtype=torch.int32, device=DEV), n, seed, ks=ks); m = a.mean(0); worst = a.min(2)[0] - a[:, :, 0]
    print(g, len(births), ' | '.join(f"{k} {m[i, 0]:.3f} " + ' '.join('%+.3f' % float(m[i, j] - m[i, 0]) for j in (1, 2, 3)) + f" (within .05: {int((worst[:, i] >= -.05).sum())})" for i, k in enumerate(ks)), flush=True)
