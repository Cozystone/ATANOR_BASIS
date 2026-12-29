import sys, numpy as np
def read(f):
    R = {}
    for l in open(f):
        p = l.split()
        if not p or not p[0].isdigit(): continue
        d = {}; i = 1
        while i < len(p):
            if p[i] == 'of': d['of'] = float(p[i+1]); i += 2; continue
            d[p[i]] = float(p[i+1]); i += 2
        R[int(p[0])] = d
    return R
if __name__ == '__main__':
    base = None
    for f in sys.argv[1:]:
        R = read('out/%s.txt' % f if '/' not in f else f)
        if not R: print(f, 'EMPTY'); continue
        b = sorted(R); v = lambda k: np.array([R[x][k] for x in b]); m = lambda k: v(k)[v(k) > -1 if k not in ('share',) else slice(None)].mean() if len(v(k)) else 0
        e = lambda x: x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else 0
        if base is None: base = R; bn = f
        c = [x for x in b if x in base]; d = np.array([base[x]['known'] - R[x]['known'] for x in c]); q = np.array([base[x]['hand'] - R[x]['hand'] for x in c])
        print('%-20s n %d known %.2f (%.2f) hand %.2f (%.2f) | rich %.3f dull %.3f strange %.3f silent %.3f | share %.3f kept %.3f found %.3f chance %.3f heldstr %.3f | near %.3f gold %.3f line %.3f | moved %.2f after max %.6f steps %.3f | %s minus this %+.2f (%.2f) better %d worse %d ; hand %+.2f (%.2f)' % (
            f, len(b), v('known').mean(), e(v('known')), v('hand').mean(), e(v('hand')), v('rich').mean(), v('dull').mean(), v('strange').mean(), v('silent').mean(), m('share'), m('kept'), m('found'), m('chance'), m('held_stranger'), m('near'), m('gold'), m('line'), v('moved').mean(), v('movedafter').max(), v('steps').mean(), bn, d.mean(), e(d), (d > 0).sum(), (d < 0).sum(), q.mean(), e(q)))
