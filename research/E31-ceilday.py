"""The ceiling of line (da): one who KNOWS the kind of the room (what matters) and finds only its particulars, by Bayes, greedy. First 24 beats of a new room.  python tmp/ceil_day.py KIND"""
import os, sys, itertools; k = int(sys.argv[1]); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.argv = ['x', 'none']; sys.path.insert(0, '.')
import torch, infant2 as I, laws as Lw, day
from infant2 import DEV, K
I.Base.floor = .2; n = 4096; g = torch.Generator().manual_seed(11); day.R, day.BT = 2, 64; day.KIND = [day.NEWK[k]] * 4; D_ = day.Day(n, g, False); w = D_.rooms[0]; place = day.NEWK[k]['att'] == Lw.PLACE; both = day.NEWK[k]['when'] == Lw.BOTH
H = torch.tensor([h for h in itertools.product(range(3), repeat=4)]); H = H[H[:, 0] != H[:, 1]]; H = H if both else H[(H[:, 2] == 0) & (H[:, 3] == 0)]; P = torch.full((n, len(H)), 1. / len(H)); ok = []; i = torch.arange(n)
for t in range(64):
    D_.sense(); right = H[:, w.c].T      # n x m: what every guess holds right in the state of now
    who = torch.arange(K)[None].expand(n, -1) if place else w.o; hit = (who[:, None] == right[:, :, None]).float(); a = ((P[:, :, None] * hit).sum(1) + 1e-5 * torch.rand(n, K, generator=g)).argmax(1); good = a == w.best; ok.append(good.float()); D_.step(a)
    lik = torch.where((hit[i, :, a] > 0) == good[:, None], 1., 1e-6); P = P * lik; P = P / P.sum(1, keepdim=True)
o = torch.stack(ok); print(f'kind {k}: one who knows what matters and finds only the particulars: beats 1-8 {o[:8].mean():.3f} | 9-24 {o[8:24].mean():.3f} | first 24 {o[:24].mean():.3f} | 25-64 {o[24:].mean():.3f}')
