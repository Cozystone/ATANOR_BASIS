# seat na, 12-30: does the ruler for "faster?" work?  Made-up learning curves only (no result of z or l is used; their two start values and the 12-27 ceilings are).
# a copy's level after v visits of a kind = end - (end - start) * exp(-(v*speed/h)**.6);  the second kind is met with speed * 2**D.  copies differ by luck in speed (sd .35 doublings) and every reading errs by .008.
import numpy as np; r = np.random.default_rng(5); K = 4000
lev = lambda v, s, e, h, sp: e - (e - s) * np.exp(-(v * sp / h) ** .6)
kinds = {'like 7': (.74, .96, 60), 'like c': (.77, .90, 90), 'z slow': (.67, .92, 1500), 'z middling': (.67, .92, 500), 'l quick': (.69, 1., 80), 'l slow': (.69, 1., 700)}
rulers = {'ten nights': np.arange(1, 11) * 400., 'first day, 4 points': np.array([50, 100, 200, 400.]), 'seven doublings': np.array([50, 100, 200, 400, 800, 1600, 3200.]), 'night way, 1 2 4 8': np.array([400, 800, 1600, 3200.])}
def run(V, a, b, D, sd=.35, err=.008):
    ok = []
    for (s, e, h) in (a, b):
        x = [lev(V[None, None], s, e, h, 2 ** (r.normal(0, sd, (K, 4, 1)) + d)) + r.normal(0, err, (K, 4, len(V))) for d in (0, D)]; f, q = x[0].mean(2), x[1].mean(2); c = x[0].mean(1); ok.append((q.mean(1) - f.mean(1), (q[:, :, None] > f[:, None]).sum((1, 2)), (c[:, -1] - c[:, 0]) / (len(V) - 1), (c[:, 0] - s) / (c[:, -1] - s)))
    return ok
print('chance to say FASTER / NOT / do not know, for no change, 1.5 times, 2 times faster')
for pa, pb in (('like 7', 'like c'), ('z slow', 'l quick'), ('z middling', 'l slow'), ('z middling', 'l quick')):
    for name, V in rulers.items():
        out = []
        for D in (0, .585, 1.):
            (d1, n1, R1, q1), (d2, n2, R2, q2) = run(V, kinds[pa], kinds[pb], D)
            if name == 'ten nights': yes = (d1 >= .03) & (d2 >= .03) & (n1 + n2 >= 26); no = (d1 < .01) & (d2 < .01)
            elif name.startswith('first'): yes = (d1 >= .02) & (d2 >= .02) & (n1 + n2 >= 26); no = (d1 < .01) & (d2 < .01)
            else: yes = (d1 >= np.maximum(R1 / 2, .01)) & (d2 >= np.maximum(R2 / 2, .01)) & (n1 + n2 >= 26); no = (d1 < R1 / 5) & (d2 < R2 / 5) & (q1 < .75) & (q2 < .75)
            out.append('%.2f/%.2f/%.2f' % (yes.mean(), no.mean(), 1 - yes.mean() - no.mean()))
        print(f'{pa:11s}+ {pb:9s}| {name:20s}|', '   '.join(out))
print('\nseven doublings (night way: four), pass if ahead by R/2 or R/3 and .01 and 26 of 32; for no change / 1.25 / 1.5 / 2 times: chance to say FASTER;  then chance to say NOT when both are under R/5')
for sd, err in ((.35, .008), (.6, .012)):
    for pa, pb in (('z slow', 'l quick'), ('z middling', 'l slow'), ('z middling', 'l quick'), ('like 7', 'like c')):
        for name in ('seven doublings', 'night way, 1 2 4 8'):
            V = rulers[name]; h2, h3, no = [], [], []
            for D in (0, .322, .585, 1.):
                (d1, n1, R1, q1), (d2, n2, R2, q2) = run(V, kinds[pa], kinds[pb], D, sd, err); n = n1 + n2 >= 26
                h2.append(((d1 >= np.maximum(R1 / 2, .01)) & (d2 >= np.maximum(R2 / 2, .01)) & n).mean()); h3.append(((d1 >= np.maximum(R1 / 3, .01)) & (d2 >= np.maximum(R2 / 3, .01)) & n).mean()); no.append(((d1 < R1 / 5) & (d2 < R2 / 5) & (q1 < .75) & (q2 < .75)).mean())
            print(f'luck {sd} err {err} {pa:11s}+ {pb:9s}| {name:19s}| R/2', ' '.join('%.3f' % x for x in h2), '| R/3', ' '.join('%.3f' % x for x in h3), '| not', ' '.join('%.2f' % x for x in no))
