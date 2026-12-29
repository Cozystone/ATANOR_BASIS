import sys, numpy as np
def rd(f):
    R = {}
    for l in open(f):
        p = l.split(); R.setdefault(p[2], {})[int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
    return R
for r in sys.argv[1].split(','):
    print('ROOM', r)
    for q in sys.argv[2:]:
        R = rd('sick_%s_%s.txt' % (r, q)); S = sorted(R['own']); g = lambda w, k: np.array([R[w][s][k] for s in S]); e = lambda d: d.std(ddof=1) / len(d) ** .5
        d = g('own', 'new') - g('lot', 'new'); a = (g('own', 'new') + g('own', 'old') - g('lot', 'new') - g('lot', 'old')) / 2; n = (g('own', 'newW') + g('own', 'oldW') - g('lot', 'newW') - g('lot', 'oldW')) / 2
        print('%-13s new tunes settled own %.3f lot %.3f diff %+.3f (%.3f) in %2d | all eight settled %+.3f (%.3f) in %2d | all eight now %+.3f (%.3f) in %2d | time new %.2f old %.2f unkn %.2f quiet %.2f longest %.2f | teeth own %.3f | HAND CUT dW %.4f dS %.4f, births with any change %d, last change at %.2f' % (q, g('own', 'new').mean(), g('lot', 'new').mean(), d.mean(), e(d), (d > 0).sum(), a.mean(), e(a), (a > 0).sum(), n.mean(), e(n), (n > 0).sum(), g('own', 'tnew').mean(), g('own', 'told').mean(), g('own', 'thiss').mean(), g('own', 'quiet').mean(), g('own', 'longest').mean(), g('own', 'teeth').mean(), g('held', 'dW').mean(), g('held', 'dS').mean(), (g('held', 'dW') > 0).sum(), g('held', 'last').mean()))
