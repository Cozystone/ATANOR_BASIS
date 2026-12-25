# how much time has gone by since the look before when a new scene is first seen in rooms H and P, in rearing, without and with meets
import sys; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast4']
import torch
from engine import *
th = born([1]); op = torch.tensor([3337], dtype=torch.int32, device=DEV)
for k in 'HPA':
    for mt in (0., .5, 1.):
        Z = live(th, rooms([{k: 2000}]), 5, RECORD, opts=op, uneven=torch.ones(1, device=DEV), gap=0., meets=torch.full((1,), mt, device=DEV)); X, DT, al = Z[0][0], Z[8][0], (Z[5][0] & 1) > 0; new = torch.zeros(X.shape[:2], dtype=torch.bool, device=DEV); new[1:] = (X[1:, :, :24] != X[:-1, :, :24]).any(2); el = torch.ones_like(DT); el[1:] = DT[:-1]; e = el[new & al]
        print(k, 'meets', mt, 'new scenes a life %.2f' % float((new & al).sum() / 2000), '| seconds since the look before: mean %.2f, share at .25: %.2f, up to .5: %.2f, up to 1: %.2f' % (float(e.mean()), float((e <= .2501).float().mean()), float((e <= .5).float().mean()), float((e <= 1.).float().mean())), '| looks lived %.1f, seconds %.1f' % (float(al.sum(0).float().mean()), float((DT * al).sum(0).mean())), flush=True)
