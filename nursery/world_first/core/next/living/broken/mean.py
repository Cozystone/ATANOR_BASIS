# mean.py FILE... : every "name number" pair of every line, mean, error, median, lowest, highest over the births
import sys, numpy as np
for f in sys.argv[1:]:
    R = {}; order = []
    for l in open(f):
        p = l.split()
        if not p: continue
        for a, b in zip(p[1::2], p[2::2]):
            try: x = float(b)
            except ValueError: continue
            if a not in R: R[a] = []; order.append(a)
            R[a].append(x)
    print('==', f)
    for a in order:
        v = np.array(R[a]); v = v[~np.isnan(v)]
        if len(v): print('  %-16s n %3d mean %9.4f (%.4f) median %9.4f lowest %9.4f highest %9.4f' % (a, len(v), v.mean(), v.std(ddof=1) / len(v) ** .5 if len(v) > 1 else 0, np.median(v), v.min(), v.max()))
