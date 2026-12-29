import sys, numpy as np
def rd(f):
    R = {}
    for l in open(f):
        p = l.split(); R.setdefault(p[2], {})[int(p[0])] = {a: float(b) for a, b in zip(p[3::2], p[4::2])}
    return R
for s in ('.003', '.01', '.03'):
    A, B = rd('trap_%s_0.txt' % s), rd('trap_%s_1.txt' % s)
    for h in A:
        S = sorted(A[h]); g = lambda R, k: np.array([R[h][x][k] for x in S]); d = g(A, 'new') - g(B, 'new')
        print('slide %s %-4s new own %.3f lot %.3f diff %+.3f in %2d | now all eight own %.3f lot %.3f | time new %.2f old %.2f sliding %.2f (lottery %.2f) hiss %.2f quiet %.2f | longest hold h mean %.2f max %.2f' % (s, h, g(A, 'new').mean(), g(B, 'new').mean(), d.mean(), (d > 0).sum(), (g(A, 'newW') + g(A, 'oldW')).mean() / 2, (g(B, 'newW') + g(B, 'oldW')).mean() / 2, g(A, 'tnew').mean(), g(A, 'told').mean(), g(A, 'tslide').mean(), g(B, 'tslide').mean(), g(A, 'thiss').mean(), g(A, 'quiet').mean(), g(A, 'longesth').mean(), g(A, 'longesth').max()))
