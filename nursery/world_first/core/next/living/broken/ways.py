# ways.py FILE [KEY] : lines "seed way NAME key value ..." ; every way beside 'own', paired over the births
import sys, numpy as np
f = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else 'own'
R = {}; order = []
for l in open(f):
    p = l.split(); way = p[2]
    if way not in R: R[way] = {}; order.append(way)
    R[way][int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
print('==', f)
for way in order:
    S = sorted(set(R[way]) & set(R[ref])); g = lambda r, k: np.array([R[r][s][k] for s in S]); keys = list(R[way][S[0]])
    x = '%-9s n %d' % (way, len(S)); a, b = g(ref, 'new'), g(way, 'new'); e = lambda q: q.std(ddof=1) / len(q) ** .5
    x += ' new %.3f (%.3f)' % (b.mean(), e(b));
    if way != ref: d = a - b; x += ' %s-this %+.3f (%.3f) %s better in %2d' % (ref, d.mean(), e(d), ref, (d > 0).sum())
    a8, b8 = (g(ref, 'new') + g(ref, 'old')) / 2, (g(way, 'new') + g(way, 'old')) / 2; x += ' | all eight %.3f' % b8.mean()
    if way != ref: d = a8 - b8; x += ' %+.3f (%.3f) in %2d' % (d.mean(), e(d), (d > 0).sum())
    x += ' | ' + ' '.join('%s %.2f' % (k, g(way, k).mean()) for k in keys if k not in ('new', 'old'))
    print(x)
