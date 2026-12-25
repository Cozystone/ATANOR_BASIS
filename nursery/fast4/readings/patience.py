"""exam-only: is the clock itself good and only the willingness early?  The wish to rest gets a push of b in the food room.   python tmp/patience.py TAG8 U GIFTS "BIRTHS" b b b .."""
import sys, os; sys.path.insert(0, os.environ.get('ENG', 'fast4')); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
from paces import paces
import clockN as C
tag, u, g, births = ARGS[0], ARGS[1], int(ARGS[2]), ARGS[3].split(); M = len(births); op = torch.full((M,), g, dtype=torch.int32, device=DEV)
for b in ARGS[4:]:
    th = load([f'out/snap/{tag}_{x}_u{u}.pt' for x in births])
    named(th)['act.2.bias'][:, 6] += float(b)
    c = C.clock(th, op, 200, 5); a, _ = paces(th, op, 600, 9, ks='N'); m = a.mean(0)[0]
    print(f'rest +{b}'.ljust(10), 'clock', ' '.join('%.3f' % float(z) for z in c[:, :, 0].mean(0)), '| keep all four', int((c[:, :, 0] <= .12).all(1).sum()), 'of', M, '| 4/s each', ' '.join('%.3f' % float(z) for z in c[:, 2, 0]), '| middle touch', ' '.join('%.2f' % float(c[:, j, 2].mean()) for j in range(4)), '| N right', ' '.join('%.3f' % float(z) for z in m), '| meals', ' '.join('%.1f' % float(c[:, j, 4].mean()) for j in range(4)), flush=True)
