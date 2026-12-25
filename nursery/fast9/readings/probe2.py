"""as tmp/probe.py, and with it: the belly at first looks, how often it rests at a first look, how often it changes its act within a scene.   PROBE=n python tmp/probe2.py ROOMS LIVES SEED FILE:GIFTS .."""
import sys, os; ROOMS, n, seed, F_ = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [x.rsplit(':', 1) for x in sys.argv[4:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, 'fastp')
import torch, engine as E
from engine import *
th = load([f for f, _ in F_]); M = len(F_); opts = torch.tensor([int(g) for _, g in F_], dtype=torch.int32, device=DEV)
for r in ROOMS:
    for gap in (1., .5, .25, -1.):
        T = {1.: 64, .5: 128, .25: 256, -1.: 128}[gap]; X, a, LP, V, R, mk, end, hand, DT, FE = live(th, rooms([{r: n}] * M), seed, HID | GREEDY | RECORD, floor=.2, opts=opts, gap=gap, span=64., T=T); al = (mk & 1) > 0; pr = (mk >> 2 & 1) > 0; rt = (mk >> 1 & 1) > 0
        print(f"{r} PROBE {os.environ.get('PROBE', '0'):4s} gap {gap:5.2f} right %s | belly %.2f rests %.3f | right when belly < .5 %.3f, .5-.8 %.3f, > .8 %.3f (share %.2f %.2f %.2f)" % (' '.join('%.3f' % float((rt & pr)[m].sum() / pr[m].sum()) for m in range(M)), float(X[..., 32][pr].mean()), float((a[pr] == 3).float().mean()), *[float((rt & pr & b).sum() / (pr & b).sum().clamp(min=1)) for b in (X[..., 32] < .5, (X[..., 32] >= .5) & (X[..., 32] <= .8), X[..., 32] > .8)], *[float((pr & b).sum() / pr.sum()) for b in (X[..., 32] < .5, (X[..., 32] >= .5) & (X[..., 32] <= .8), X[..., 32] > .8)]), flush=True)
