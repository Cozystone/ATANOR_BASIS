# seat na, 12-30 03:59: the same ruler with two days a kind instead of ten, eight copies instead of four, and a rule that fills a kind in about half a day.  Made-up curves only.
import numpy as np; src = open('WORK/na_check/ruler.py', encoding='utf-8').read().split("print('chance to say")[0]; exec(src); K = 3000
P5 = np.array([50, 100, 200, 400, 800.]); P7 = np.array([12.5, 25, 50, 100, 200, 400, 800.]); KD = {'z fills in half a day': (.709, .92, 60), 'z in a quarter': (.709, .92, 30), 'z in two days': (.709, .92, 250), 'l half a day': (.678, .97, 60), 'l quarter': (.678, .97, 30), 'l two days': (.678, .97, 250), 'z rises only .12': (.709, .83, 60)}
def runc(V, a, b, D, C, sd, err):
    ok = []
    for (s, e, h) in (a, b): x = [lev(V[None, None], s, e, h, 2 ** (r.normal(0, sd, (K, C, 1)) + d)) + r.normal(0, err, (K, C, len(V))) for d in (0, D)]; f, q = x[0].mean(2), x[1].mean(2); c = x[0].mean(1); ok.append((q.mean(1) - f.mean(1), (q[:, :, None] > f[:, None]).mean((1, 2)), (c[:, -1] - c[:, 0]) / (len(V) - 1), (c[:, 0] - s) / (c[:, -1] - s)))
    return ok
print('chance to say FASTER / NOT / do not know, for no change | 1.5 times | 2 times faster   (ahead by half a step and .01 in both kinds, 81 of 100 pairs; NOT: both under a fifth of a step; do not know if the first point has 3/4 of the rise)')
for sd in (.35, .6):
    for a, b in (('z fills in half a day', 'l half a day'), ('z in a quarter', 'l quarter'), ('z in two days', 'l half a day'), ('z in two days', 'l two days'), ('z rises only .12', 'l half a day')):
        for nm, V, C in (('5 points, 4 copies', P5, 4), ('5 points, 8 copies', P5, 8), ('7 points, 8 copies', P7, 8)):
            out = []
            for D in (0, .585, 1.): (d1, n1, R1, q1), (d2, n2, R2, q2) = runc(V, KD[a], KD[b], D, C, sd, .01); late = (q1 >= .75) | (q2 >= .75); yes = (d1 >= np.maximum(R1 / 2, .01)) & (d2 >= np.maximum(R2 / 2, .01)) & ((n1 + n2) / 2 >= 26 / 32) & ~late; no = (d1 < R1 / 5) & (d2 < R2 / 5) & ~late; out.append('%.2f/%.2f/%.2f' % (yes.mean(), no.mean(), 1 - yes.mean() - no.mean()))
            print(f'luck {sd} | {a} + {b} | {nm} |', '   '.join(out))
