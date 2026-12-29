import sys, numpy as np
for f in sys.argv[1:]:
    R = {}
    for l in open(f):
        p = l.split(); R.setdefault(p[2], {})[int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
    print('==', f)
    for w in R:
        S = sorted(R[w]); g = lambda k, w=w: np.array([R[w][s][k] for s in S])
        x = '%-8s n %d' % (w, len(S))
        for k in ('tnew', 'told', 'thiss', 'quiet'): x += ' | %s %.3f' % (k, g(k).mean())
        x += ' | stays median %.0f (min %.0f) | longest %.2f | births whose last hold is over half the time %d, over a quarter %d | same toy as on %.3f, first parting median %.4f | dW %.3f dS %.3f, in the last third dW %.4f, births changing then %d | last change max %.0f' % (np.median(g('stays')), g('stays').min(), g('longest').mean(), (g('lasthold') > .5).sum(), (g('lasthold') > .25).sum(), g('same').mean(), np.median(g('first')), g('dW').mean(), g('dS').mean(), g('late_dW').mean(), (g('late_dW') > 0).sum(), g('lastch').max())
        print(x)
