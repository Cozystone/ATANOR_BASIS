import sys, numpy as np
from sm import read
e = lambda x: x.std(ddof=1) / len(x) ** .5
own = read('out/%s.txt' % sys.argv[1]); C = [read('out/%s.txt' % f) for f in sys.argv[2:]]; b = sorted(own)
for k in ('known', 'hand'):
    o = np.array([own[x][k] for x in b]); c = np.array([[R[x][k] for R in C] for x in b]); d = o - c.mean(1)
    print('%-6s own %.2f (%.2f) ; strict copy from %d other births, mean %.2f (%.2f), each %s ; own minus copy %+.2f (%.2f), births better %d worse %d' % (k, o.mean(), e(o), len(C), c.mean(), e(c.mean(1)), np.round(c.mean(0), 2), d.mean(), e(d), (d > 0).sum(), (d < 0).sum()))
