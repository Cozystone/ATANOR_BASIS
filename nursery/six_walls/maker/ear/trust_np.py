# How should one number of trust be learnt from the belly?  A quick room without pictures (seconds): at a call she knows with KNOW which of three feeds (else she wishes for any), her leaning is 0 to 8 above the others, the ear points at the called one by .3 to .8 (the others 0), one call in five names something she cannot see (the ear then points at nothing).  60 calls = four tables.
import numpy as np
N, T = 4000, 60; r = np.random.default_rng(0)
def live(law, true, KNOW=.42, G=16., a=.1, b=.25, P0=1., q=.01, start=1.2, late=None):
    w0, w1 = np.full(N, .3), np.full(N, start); P = np.zeros((N, 2, 2)); P[:, 0, 0], P[:, 1, 1] = .05, P0; got, tr, i = np.zeros(T), np.zeros(T), np.arange(N); r = np.random.default_rng(1)
    for t in range(T):
        tr_ = true if late is None or t < T // 2 else late; food = r.integers(3, size=N); own = np.where(r.random(N) < KNOW, food, (food + r.integers(1, 3, N)) % 3); said = np.where(r.random(N) < tr_, food, (food + r.integers(1, 3, N)) % 3); lg = np.zeros((N, 3)); lg[i, own] = r.random(N) * 8; k = np.zeros((N, 3)); k[i, said] = r.uniform(.3, .8, N); k -= k.mean(1, keepdims=True); k *= (r.random(N) < .86)[:, None]
        if law == 'none': e = lg.argmax(1); got[t] = (e == food).mean(); continue
        e = (lg + G * w1[:, None] * k).argmax(1); x = (e == food).astype(float); got[t] = x.mean(); ke = k[i, e]; told = np.abs(k).sum(1) > .02; er = (x - w0 - w1 * ke) * told
        if law == 'steps': w0 = w0 + a * er; w1 = w1 + b * er * ke / (.05 + ke * ke)
        else: u = np.stack([np.ones(N), ke], 1); Pu = np.einsum('nij,nj->ni', P, u); K = Pu / (.25 + (u * Pu).sum(1, keepdims=True)); w0 = w0 + K[:, 0] * er; w1 = w1 + K[:, 1] * er; P = np.where(told[:, None, None], P - K[:, :, None] * Pu[:, None] + np.diag([q / 4, q]), P)
        tr[t] = w1.mean()
    return got, tr, w1.std()
q4 = lambda x: ' '.join(f'{y:.2f}' for y in x.reshape(4, -1).mean(1))
for nm, tr_, late in (('any', 1 / 3, None), ('never', 0., None), ('always', 1., None), ('right 4 in 5', .8, None), ('never, then always', 0., 1.), ('always, then never', 1., 0.)):
    print(f'--- caller: {nm:20s} fed at a call, table by table | no ear {q4(live("none", tr_, late=late)[0])}')
    for law, kw in (('steps', {}), ('steps', dict(a=.05, b=.1)), ('unsure', dict(P0=1., q=.01)), ('unsure', dict(P0=1., q=.002)), ('unsure', dict(P0=.4, q=.004)), ('unsure', dict(P0=1., q=.002, start=0.)), ('unsure', dict(P0=1., q=.002, start=.6))): g, t, sd = live(law, tr_, late=late, **kw); print(f'      {law} {str(kw):42s} {q4(g)} | trust {q4(t)} spread {sd:.2f}')
