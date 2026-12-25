"""infants already reared, with one more gift switched on and nothing re-learnt: room by room at 1, 2, 4 and uneven looks a second.   python tmp/morepace.py fastN MORE ROOMS LIVES SEED FILE:GIFTS .."""
import sys; V, more, ROOMS, n, seed, F_ = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), [x.rsplit(':', 1) for x in sys.argv[6:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, V)
import torch, engine as E
from engine import *
th = load([f for f, _ in F_]); M = len(F_)
for nm, extra in (('as reared', 0), (f'with {more}', more)) if more else (('as reared', 0),):
    opts = torch.tensor([int(g) | extra for _, g in F_], dtype=torch.int32, device=DEV)
    for r in ROOMS:
        out = []
        for gap in (1., .5, .25, -1.):
            T = {1.: 64, .5: 128, .25: 256, -1.: 128}[gap]; end = live(th, rooms([{r: n}] * M), seed, HID | GREEDY, floor=.2, opts=opts, gap=gap, span=64., T=T)[6]; out.append((end[..., 0].sum(1) / end[..., 1].sum(1).clamp(min=1)).tolist())
        print(f'{r} {nm:14s} ' + ' | '.join(' '.join('%.3f' % x[m] for x in out) for m in range(M)) + '   mean ' + ' '.join('%.3f' % (sum(x) / M) for x in out), flush=True)
