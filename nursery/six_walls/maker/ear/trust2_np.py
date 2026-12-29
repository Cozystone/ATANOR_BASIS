# Where does the hand of a child lose when the caller names ANY of the three?  Trust is then nought give or take .5, and a pull of 16 x .5 turns her hand either way.  A pull only by as much as the trust is sure (less what it may be off by): trust x max(0, 1 - C x variance / trust^2).  Same quick room as trust_np.py, but the ear points wrongly as often as at the true table (its best is the called one .62 of the time).
import numpy as np
N, T = 6000, 60
def live(law, true, KNOW=.42, G=16., a=.1, b=.25, P0=1., q=.01, start=1.2, late=None, C=0., R=.25, EAR=.62):
    w0, w1 = np.full(N, .3), np.full(N, start); P = np.zeros((N, 2, 2)); P[:, 0, 0], P[:, 1, 1] = .05, P0; got, turned, i = np.zeros(T), np.zeros(T), np.arange(N); r = np.random.default_rng(1); va = np.full(N, .3 ** 2)
    for t in range(T):
        tr_ = true if late is None or t < T // 2 else late; food = r.integers(3, size=N); own = np.where(r.random(N) < KNOW, food, (food + r.integers(1, 3, N)) % 3); said = np.where(r.random(N) < tr_, food, (food + r.integers(1, 3, N)) % 3); heard = np.where(r.random(N) < (EAR - .33) / .67, said, r.integers(3, size=N)); lg = np.zeros((N, 3)); lg[i, own] = r.random(N) * 8; k = np.zeros((N, 3)); k[i, heard] = r.uniform(.2, .7, N); k -= k.mean(1, keepdims=True); k *= (r.random(N) < .86)[:, None]
        if law == 'none': got[t] = (lg.argmax(1) == food).mean(); continue
        var = P[:, 1, 1] if law == 'unsure' else va; w = w1 * np.maximum(0, 1 - C * var / np.maximum(w1 * w1, 1e-9)); e = (lg + G * w[:, None] * k).argmax(1); x = (e == food).astype(float); got[t] = x.mean(); turned[t] = (e != lg.argmax(1)).mean(); ke = k[i, e]; told = np.abs(k).sum(1) > .02; er = (x - w0 - w1 * ke) * told
        if law == 'steps': w0 = w0 + a * er; w1 = w1 + b * er * ke / (.05 + ke * ke)
        else: u = np.stack([np.ones(N), ke], 1); Pu = np.einsum('nij,nj->ni', P, u); K = Pu / (R + (u * Pu).sum(1, keepdims=True)); w0 = w0 + K[:, 0] * er; w1 = w1 + K[:, 1] * er; P = np.where(told[:, None, None], P - K[:, :, None] * Pu[:, None] + np.diag([q / 4, q]), P)
    return got, turned
q4 = lambda x: ' '.join(f'{y:.2f}' for y in x.reshape(4, -1).mean(1))
CASE = (('any', 1 / 3, None), ('never', 0., None), ('always', 1., None), ('right 4 in 5', .8, None), ('never, then always', 0., 1.), ('always, then never', 1., 0.)); print(f'{"":60s} | ' + ' | '.join(f'{nm:19s}' for nm, *_ in CASE)); print(f'{"no ear":60s} | ' + ' | '.join(q4(live('none', t, late=l)[0]) for _, t, l in CASE))
for law, kw in (('steps', {}), ('steps', dict(C=1.)), ('steps', dict(C=4.)), ('unsure', dict(P0=1., q=.01)), ('unsure', dict(P0=1., q=.01, C=1.)), ('unsure', dict(P0=1., q=.01, C=2.)), ('unsure', dict(P0=1., q=.01, C=4.)), ('unsure', dict(P0=1., q=.03, C=2.)), ('unsure', dict(P0=.4, q=.02, C=2.)), ('unsure', dict(P0=.4, q=.02, C=1., G=24.))): print(f'{law + " " + str(kw):60s} | ' + ' | '.join(q4(live(law, t, late=l, **kw)[0]) for _, t, l in CASE) + f' | her hand turned at ANY {q4(live(law, 1 / 3, **kw)[1])}')
