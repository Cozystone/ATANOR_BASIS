# agesum.py OWN LOT [..] : stretch by stretch
import sys, numpy as np
def rd(f):
    R = {}
    for l in open(f):
        p = l.split(); R.setdefault(p[2], {})[int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
    return R
F = [rd(f) for f in sys.argv[1:]]; ways = [w for w in F[0] if all(w in R for R in F)]
for w in ways:
    S = sorted(set.intersection(*[set(R[w]) for R in F])); g = lambda R, k: np.array([R[w][s][k] for s in S])
    if g(F[0], 'after1').mean() == 0: continue
    x = '%-6s n %d' % (w, len(S))
    for k in ('newest', 'others', 'noise', 'quiet'): x += ' | %s %s' % (k, ' '.join('%.3f' % g(R, k).mean() for R in F))
    R = F[0]; x += ' | hold newest/other/noise %.0f/%.0f/%.0f' % (g(R, 'holdnewest').mean(), g(R, 'holdother').mean(), g(R, 'holdnoise').mean())
    for k in ('after1', 'after2', 'allnow', 'allset'):
        v = [g(R, k) for R in F]; x += ' | %s %s' % (k, ' '.join('%.3f' % q.mean() for q in v))
        if len(v) > 1: d = v[0] - v[1]; x += ' diff %+.3f (%.3f) in %d' % (d.mean(), d.std(ddof=1) / len(d) ** .5, (d > 0).sum())
    x += ' | level %.2f (max %.2f) teeth %.3f (max %.3f)' % (g(R, 'level').mean(), g(R, 'level').max(), g(R, 'teeth').mean(), g(R, 'teeth').max())
    print(x)
