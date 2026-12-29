import sys, numpy as np
for f in sys.argv[1:]:
    D = {}
    for l in open(f):
        p = l.split(); D.setdefault(int(p[0]), []).append({a: float(b) for a, b in zip(p[1::2], p[2::2])})
    S = sorted(D); per = lambda kind, key: np.array([np.mean([t[key] for t in D[s] if t['kind'] in kind]) for s in S])
    o = '%-18s n %d' % (f, len(S))
    for nm, kind in (('new', (0,)), ('old', (1,)), ('all eight', (0, 1))):
        d = per(kind, 'setown') - per(kind, 'setlot'); o += ' | %s settled own %.3f lot %.3f diff %+.3f (%.3f) in %d' % (nm, per(kind, 'setown').mean(), per(kind, 'setlot').mean(), d.mean(), d.std(ddof=1) / len(d) ** .5, (d > 0).sum())
    d = per((0, 1), 'nowown') - per((0, 1), 'nowlot'); o += ' | all eight now %+.3f in %d' % (d.mean(), (d > 0).sum())
    print(o)
    for nm, kind in (('new', 0), ('old', 1), ('unknowable', 2)):
        T = [[t for t in D[s] if t['kind'] == kind] for s in S]
        x = '    %-10s time by loudness, softest to loudest of its four:' % nm
        for i in range(4): q = [sorted(t, key=lambda z: z['loud'])[i] for t in T]; x += '  %.2f->%.3f' % (np.mean([z['loud'] for z in q]), np.mean([z['own'] for z in q]))
        c = [np.corrcoef([z['loud'] for z in t], [z['own'] for z in t])[0, 1] for t in T if np.std([z['own'] for z in t]) > 0 and np.std([z['loud'] for z in t]) > 0]
        if c: x += '  | correlation within a birth %.2f' % np.mean(c)
        print(x)
