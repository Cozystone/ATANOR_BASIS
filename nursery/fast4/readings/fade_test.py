"""exam-only: how the thought's fading runs (scratch engine fast4y).   python tmp/fade_test.py TAG U "BIRTHS" GIFTS NAME+EXTRA ..   clocks (food room) and rights at 1, 2, 4 a second and uneven"""
import sys, os; sys.path.insert(0, 'fast4y'); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
from paces import paces
import clockN as C
tag, u, births, g = ARGS[0], ARGS[1], ARGS[2].split(), int(ARGS[3]); th = load([f'out/snap/{tag}_ADGHKNPR_{b}_u{u}.pt' for b in births]); M = len(births); n = int(os.environ.get('N', 800)); ks = os.environ.get('ROOMS', 'HRGN')
for x in ARGS[4:]:
    nm, more = x.split('+'); op = torch.full((M,), (g | sum(int(q) for q in more.split(',') if int(q) > 0)) & ~sum(-int(q) for q in more.split(',') if int(q) < 0), dtype=torch.int32, device=DEV); c = C.clock(th, op, 150, 5); a, _ = paces(th, op, n, 9, ks=ks); m = a.mean(0)
    print(nm.ljust(26), 'clock', ' '.join('%.3f' % float(z) for z in c[:, :, 0].mean(0)), '| 4/s each', ' '.join('%.3f' % float(z) for z in c[:, 2, 0]), '| 4/s middle touch', '%.2f' % float(c[:, 2, 2].mean()), '|', ' | '.join(f"{k} {m[i, 0]:.3f} " + ' '.join('%+.3f' % float(m[i, j] - m[i, 0]) for j in (1, 2, 3)) for i, k in enumerate(ks)), flush=True)
