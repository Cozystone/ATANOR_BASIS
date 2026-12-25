"""what of the learnt hand's expectation makes it miss?  the same infants with the expectation changed by hand (an exam only).   python tmp/handhold2.py LIVES SEED GIFTS FILE .."""
import sys, math; n, seed, op, files = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; sys.argv = ['x', str(n), str(seed), '0', 'none']; sys.path.insert(0, 'fast9')
import torch
from engine import *
import lines as LNS
def lg(x): return math.log(x / (1 - x))
for name, f_ in (('as reared', None), ('nothing below nought', lambda L, p: L.clamp_(min=0.)), ('.. and the straight way .7', lambda L, p: L.copy_(.7 * torch.eye(4, device=L.device)[None])), ('.. .7, .99 and .999', lambda L, p: (L.copy_(.7 * torch.eye(4, device=L.device)[None]), p[:, 0].fill_(lg(.99)), p[:, 1].fill_(lg(.999)))), ('.. .5, .99 and .999', lambda L, p: (L.copy_(.5 * torch.eye(4, device=L.device)[None]), p[:, 0].fill_(lg(.99)), p[:, 1].fill_(lg(.999))))):
    r = []
    for f in files:
        th = load([f]); t = named(th)
        if f_: f_(t['hand.prior'].view(-1, 4, 4), t['hand.pace'])
        r.append(LNS.room_D2(th, n, seed, op, 1.))
    print(f'{name:28s} right', ' '.join('%.3f' % x[0] for x in r), '| D3', ' '.join('%.2f' % x[1] for x in r), '| F', ' '.join('%.2f' % x[2] for x in r), flush=True)
