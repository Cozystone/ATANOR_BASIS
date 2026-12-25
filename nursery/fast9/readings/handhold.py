"""would a learnt hand that forgets more slowly do better?  the same infants with the number changed by hand (an exam only, nothing is learnt).   python tmp/handhold.py LIVES SEED GIFTS FILE .."""
import sys, math; n, seed, op, files = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; sys.argv = ['x', str(n), str(seed), '0', 'none']; sys.path.insert(0, 'fast9')
import torch
from engine import *
import lines as LNS
for name, pace, hold in (('as reared', None, None), ('holds .99 a second', None, .99), ('holds .999', None, .999), ('one try moves it by .99', .99, None), ('both .99 and .999', .99, .999)):
    r = []
    for f in files:
        th = load([f]); p = named(th)['hand.pace']      # a view into th
        if pace: p[:, 0] = math.log(pace / (1 - pace))
        if hold: p[:, 1] = math.log(hold / (1 - hold))
        assert (hold is None) or abs(float(named(th)['hand.pace'].sigmoid()[0, 1]) - hold) < 1e-3
        r.append(LNS.room_D2(th, n, seed, op, 1.))
    print(f'{name:26s} right', ' '.join('%.3f' % x[0] for x in r), '| D3', ' '.join('%.2f' % x[1] for x in r), '| F', ' '.join('%.2f' % x[2] for x in r), flush=True)
