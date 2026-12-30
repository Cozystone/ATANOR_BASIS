"""lumps.py LIVES   (seat 기억, 12-30 09:38)   numpy, no brain.   WHY DOES SHE LIVE BELOW A MIND THAT ONLY COUNTS, in the stairs?  (counting with twelve pairs, softly voted: .77 .73 .63 .76 .63 .76 ; the child .62 .64 .62 .69 .65 .56 ; not her sharpness (na 09:33), not her letting go (the lead 09:32))
Suspicions, each given by us and not learnt:   LUMP  her ear for a thing is one lump, shape and colour together: the voice 'look x place' adds shape x place and colour x place and is mended as one, so she cannot believe the one and leave the other
   LAST  a cell takes the last outcome for the truth (a fixed share of the surprise is written), it does not count how often    |   REST  she rests at a third of the looks and has touched less
rooms and lives of share_error.py ; her numbers in its units: sharp .3 x 100 = 30, writes .4 of a surprise"""
import sys, numpy as np; A_ = sys.argv[1:]; sys.argv = sys.argv[:1]; exec(open('WORK/nursery/night/calm/share_error.py', encoding='utf-8').read().split("if __name__")[0]); N = int(A_[0]) if A_ else 1500
c = {x: i for i, x in enumerate('SCPLNB')}; t = lambda *z: [(tuple(c[a] for a in x), q) for x, q in z]
SPLIT = [t((x, 1.)) for x in ('SC', 'SP', 'SL', 'SN', 'SB', 'CP', 'CL', 'CN', 'CB', 'PL', 'PN', 'PB')]; HERS = [t(('S', .5), ('C', .5)), t(('P', 1.)), t(('S', .25), ('C', .25), ('SC', .5)), t(('SP', .5), ('CP', .5)), t(('SL', .5), ('CL', .5)), t(('SN', .5), ('CN', .5)), t(('PL', 1.)), t(('PN', 1.)), t(('SB', .5), ('CB', .5)), t(('PB', 1.))]
HERSPLIT = [t(('S', 1.)), t(('C', 1.)), t(('P', 1.)), *SPLIT]
def live3(X, OK, V_, g, lr=.4, sharp=30., temp=.03, rest=0., count=0., keep=.98, shy=None, said=None):      # count > 0: a cell writes by how little it has seen: 1 / (times seen + count), else the fixed share lr
    n = len(X); V = len(V_); K = max(len(v) for v in V_); W = np.zeros((n, V, K, 27)); C = np.zeros((n, V, K, 27)); E = np.zeros((n, V)); hit = np.zeros((n, T)); r = np.arange(n); good, bad = .21, .10; q = np.array([[v[k][1] if k < len(v) else 0. for k in range(K)] for v in V_])      # V K
    for t_ in range(T):
        cu = X[:, t_]; key = np.stack([np.stack([sum(cu[:, :, a] * 3 ** j for j, a in enumerate(v[k][0])) if k < len(v) else np.zeros((n, 3), int) for k in range(K)], 2) for v in V_], 2)      # n 3 V K
        y = np.take_along_axis(W[:, None].repeat(3, 1), key[..., None], 4)[..., 0].sum(3)      # what every voice foresees (its tables added)
        w = np.exp(-sharp * (E - E.min(1, keepdims=True))); w /= w.sum(1, keepdims=True); tot = (y * w[:, None]).sum(2); pick0 = (tot + 1e-6 * g.random((n, 3))).argmax(1); hit[:, t_] = OK[r, t_, pick0]; z = tot / temp; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); a = (p.cumsum(1) > g.random((n, 1))).argmax(1); out = np.where(OK[r, t_, a], good, -bad); did = (g.random(n) >= rest).astype(float) if shy is None else (np.where(tot.max(1) < shy, g.random(n) < .1, 1.) > 0).astype(float); said is not None and said.append(1 - did.mean())
        err = (out[:, None] - y[r, a]) * did[:, None]; E = keep ** did[:, None] * E + err ** 2; ka = key[r, a]; i = (r[:, None, None], np.arange(V)[None, :, None], np.arange(K)[None, None], ka); share = q[None] / (C[i] + count) * 1. if count else q[None] * lr; W[i] += np.minimum(share, 1.) * err[..., None] * (q[None] > 0); C[i] += did[:, None, None] * (q[None] > 0)
    return hit[:, T // 2:].mean()
if __name__ == '__main__':
    R = {k: rooms(three, N, np.random.default_rng(5)) for k, three in NAMES.items()}; print('lives', N, '| kinds', ' '.join(f'{k}{v}' for k, v in NAMES.items()), '| the child as born .62 .64 .62 .69 .65 .56, mean .630, rests .30 to .38', flush=True)
    def row(name, **z):
        v, q = [], []
        for k in NAMES: b = []; v.append(live3(*R[k], g=np.random.default_rng(1), said=b, **z)); q.append(np.mean(b))
        print(f'{name:62s}', ' '.join('%.3f' % x for x in v), '| mean %.3f' % (sum(v) / 6), '| rests', ' '.join('%.2f' % x for x in q), flush=True)
    for nm, V_ in (('her ten voices', HERS), ('twelve pairs apart', SPLIT)):
        for say, z in (('writes .4, never rests', dict(lr=.4)), ('writes .4, rests at any third look', dict(lr=.4, rest=.34)), ('writes .4, rests when nothing looks better than nought', dict(lr=.4, shy=0.)), ('writes .4, rests when nothing looks better than -.02', dict(lr=.4, shy=-.02)), ('writes .4, rests when nothing looks better than .02', dict(lr=.4, shy=.02)), ('counts, never rests', dict(count=2.)), ('counts, rests when nothing looks better than nought', dict(count=2., shy=0.))): row(f'{nm}, {say}', V_=V_, **z)
