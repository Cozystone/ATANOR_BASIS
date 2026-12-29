import sys, numpy as np
from sm import read
e = lambda x: x.std(ddof=1) / len(x) ** .5
base = None
for f in sys.argv[1:]:
    if f.startswith('='): base = None; print(f[1:]); continue
    R = read('out/%s.txt' % f); b = sorted(R); v = lambda k: np.array([R[x][k] for x in b])
    if base is None: base = R; bn = f
    c = [x for x in b if x in base]; d = np.array([base[x]['known'] - R[x]['known'] for x in c])
    print('  %-16s n %d known %.2f (%.2f) hand %.2f | rich %.2f dull %.2f strange %.2f silent %.2f kept %.2f | wires moved %.3f after(max) %.6f after(mean) %.4f | %s minus this %+.2f (%.2f) better %d worse %d' % (f, len(b), v('known').mean(), e(v('known')), v('hand').mean(), v('rich').mean(), v('dull').mean(), v('strange').mean(), v('silent').mean(), v('kept')[v('kept') > -1].mean() if (v('kept') > -1).any() else -1, v('moved').mean(), v('movedafter').max(), v('movedafter').mean(), bn, d.mean(), e(d), (d > 0).sum(), (d < 0).sum()))
