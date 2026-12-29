# longsum.py OWNFILE LOTFILE [TURNFILE] : hour by hour, settled likeness of the four new tunes, of all eight, and number known, own against lottery, paired over births
import sys, re, numpy as np
def rd(f):
    R = {}
    for l in open(f):
        p = l.split(); s = int(p[0])
        for a, b in zip(p[1::2], p[2::2]):
            h, k = a.split('_', 1); R.setdefault((int(h[1:]), k), {})[s] = float(b)
    return R
F = [rd(f) for f in sys.argv[1:]]; hs = sorted({h for h, k in F[0]})
for h in hs:
    S = sorted(set.intersection(*[set(R[(h, 'newS')]) for R in F])); g = lambda R, k: np.array([R[(h, k)][s] for s in S])
    out = '%4d h n %d' % (h, len(S))
    for nm, fn in (('new tunes', lambda R: g(R, 'newS')), ('all eight', lambda R: (g(R, 'newS') + g(R, 'oldS')) / 2), ('all eight now(W)', lambda R: (g(R, 'newW') + g(R, 'oldW')) / 2), ('known of 8', lambda R: g(R, 'known'))):
        v = [fn(R) for R in F]; out += ' | %s own %.3f lot %.3f' % (nm, v[0].mean(), v[1].mean())
        if len(v) > 2: out += ' turn %.3f' % v[2].mean()
        d = v[0] - v[1]; out += ' diff %+.3f (%.3f) own better in %d' % (d.mean(), d.std(ddof=1) / len(d) ** .5, (d > 0).sum())
    R = F[0]; out += ' | time new %.2f old %.2f unknowable %.2f quiet %.2f onehold %.2f longest %.2f h, teeth %.3f level %.2f (max %.2f)' % (g(R, 'tnew').mean(), g(R, 'told').mean(), g(R, 'thiss').mean(), g(R, 'quiet').mean(), g(R, 'onehold').mean(), g(R, 'longestH').max(), g(R, 'teeth').mean(), g(R, 'level').mean(), g(R, 'level').max())
    print(out)
