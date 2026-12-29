import sys, numpy as np
for f in sys.argv[1:]:
    R = {}
    for l in open(f):
        p = l.split(); R.setdefault(p[2], {})[int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
    print('==', f)
    for w in R:
        S = sorted(R[w]); g = lambda k: np.array([R[w][s][k] for s in S])
        print('  %-6s n %d | own turn %.3f (min %.3f, births under .05: %d) | teeth mean %.3f median %.3f max %.3f, births over .5: %d | strike %.3f | level %.2f | knows old %.3f new %.3f' % (w, len(S), g('own').mean(), g('own').min(), (g('own') < .05).sum(), g('teeth').mean(), np.median(g('teeth')), g('teeth').max(), (g('teeth') > .5).sum(), g('strike').mean(), g('level').mean(), g('old').mean(), g('new').mean()))
