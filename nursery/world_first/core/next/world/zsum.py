import sys, re, numpy as np
def read(f):
    R = {}
    for l in open(f):
        x = re.findall(r'-?\d+\.?\d*', l)
        if len(x) < 11: continue
        x = list(map(float, x)); R[int(x[0])] = dict(known=x[2], hand=x[3], of=x[4], rich=x[5], dull=x[6], late=x[7], kept=x[8], silent=x[9], moved=x[10])
    return R
base = None
for f in sys.argv[1:]:
    R = read(f); base = base or R; v = lambda k: np.array([R[b][k] for b in sorted(R)]); n = len(R); e = lambda x: x.std(ddof=1) / len(x) ** .5
    d = np.array([base[b]['known'] - R[b]['known'] for b in R]); h = np.array([base[b]['hand'] - R[b]['hand'] for b in R])
    print('%-22s n %d | knows %.2f (%.2f) hand %.2f (%.2f) | with six verses %.2f late %.2f one verse %.2f same again %.2f silent %.2f | moved after: max %.6f | own minus this: knows %+.2f (%.2f) better %d worse %d ; hand %+.2f (%.2f)' % (f.split('/')[-1], n, v('known').mean(), e(v('known')), v('hand').mean(), e(v('hand')), v('rich').mean(), v('late').mean(), v('dull').mean(), v('kept').mean(), v('silent').mean(), v('moved').max(), d.mean(), e(d), (d > 0).sum(), (d < 0).sum(), h.mean(), e(h)))
