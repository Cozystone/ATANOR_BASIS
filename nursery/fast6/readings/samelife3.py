"""the same lives, number for number, for brains on file, in two nurseries.   python tmp/samelife3.py fastV FILE:GIFTS .."""
import sys; V, F_ = sys.argv[1], [x.rsplit(':', 1) for x in sys.argv[2:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, V)
import torch, engine as E
from engine import *
assert V == E.__file__.replace('\\', '/').split('/')[-2]
th = load([f for f, _ in F_]); opts = torch.tensor([int(g) for _, g in F_], dtype=torch.int32, device=DEV); M = len(F_); print(V, 'numbers a brain', SIZE)
for nm, fl, kw in (('uneven', RECORD, dict(uneven=torch.ones(M, device=DEV), gap=0.)), ('quick', RECORD | HID | GREEDY, dict(gap=.25, span=64., T=256)), ('wiped', RECORD | HID | WIPE, dict(gap=.5, span=64., T=128)), ('lands', RECORD | DOORS, dict(gap=1., span=128., T=128))):
    kd = rooms([{'V': 64}] * M if nm == 'lands' else [{k: 16 for k in 'ADGHKNPR'}] * M); Z = live(th, kd, 11, fl, opts=opts, **kw); print(nm, 'record %.9f acts %d chances %.9f worth %.9f' % (float(Z[0].double().sum()), int(Z[1].long().sum()), float(Z[2].double().sum()), float(Z[3].double().sum())), [int(x) for x in Z[6][..., 0].sum(1)])
