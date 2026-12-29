"""How many names does the sheet hold (12-30, speech; asked by na)?   numpy only, no brain.   python many_names.py
Things: colours as in the rooms, through the child's own kind of eye (eye8: eight cosines of the colour), or made-up looks that are alike by .6 (na's).  Each touch: the thing is seen (perhaps blurred) and its name is heard.  Law: the board's own surprise.
Under what a sound is laid:  L the raw look (8) | LL the look with itself, as na's patch LL (81 cells with the 'rest' cell) | L+LL both | rand a fixed random opening of the look into 64 and 256 cells (cosines, as the eye itself opens the colour) | nearest: a mindless list, the last sound under the most alike look
Read backwards: share of names that are nearest to the true one among all names of this life / and near enough to be understood (cos over .6)"""
import numpy as np; rs = np.random.RandomState(4); nz = lambda x: x / np.sqrt((x ** 2).sum(-1, keepdims=True) + 1e-9); un = lambda x: x / np.sqrt((x ** 2).sum(-1, keepdims=True) + .01)
def eye(c, OM, PH): return nz(np.cos(np.einsum('rkc,rcd->rkd', nz(c), OM) + PH[:, None]))
def go(n, looks, blur, kind, runs=200, firm=1.):
    if kind == 'eye': OM, PH = rs.randn(runs, 3, 8) * 5, rs.rand(runs, 8) * 6.2832; c = rs.rand(runs, n, 3); c = c / c.max(2, keepdims=True); th = eye(c, OM, PH)
    else: th = nz(.6 ** .5 * nz(rs.randn(runs, 1, 8)) + .4 ** .5 * nz(rs.randn(runs, n, 8)))
    nm = nz(rs.randn(runs, n, 8)); i = np.arange(runs); R1, R2, p1, p2 = (rs.randn(runs, 8, 64) * 1.5, rs.randn(runs, 8, 256) * 1.5, rs.rand(runs, 64) * 6.2832, rs.rand(runs, 256) * 6.2832)
    def keys(x): u = un(x); o = np.concatenate([u, np.ones_like(u[..., :1])], -1); q = nz((o[..., :, None] * o[..., None, :]).reshape(*o.shape[:-1], 81)); return dict(L=u, LL=q, both=nz(np.concatenate([u, q], -1)), rand64=nz(np.cos(np.einsum('r...d,rdk->r...k', x, R1) + (p1 if x.ndim == 2 else p1[:, None]))), rand256=nz(np.cos(np.einsum('r...d,rdk->r...k', x, R2) + (p2 if x.ndim == 2 else p2[:, None]))))
    S = {k: np.zeros((runs, 8, v.shape[-1])) for k, v in keys(th[:, 0]).items()}; Kx, Ks = [], []
    for t in range(looks):
        j = rs.randint(n, size=runs); x = nz(th[i, j] + blur * rs.randn(runs, 8) / 8 ** .5); s = nz(nm[i, j] + .1 * rs.randn(runs, 8)); Kx.append(x); Ks.append(s)
        for k, u in keys(x).items(): S[k] += firm * ((s - (S[k] @ u[..., None])[..., 0])[:, :, None] * u[:, None])
    q = nz(th + blur * rs.randn(runs, n, 8) / 8 ** .5); out = {}
    def score(said): c = np.einsum('rjw,rkw->rjk', nz(said), nm); ok = c.argmax(2) == np.arange(n); return ok.mean(), (ok & (c.max(2) > .6)).mean()
    for k, u in keys(q).items(): out[k] = score(np.einsum('rwd,rjd->rjw', S[k], u))
    Kx, Ks = np.stack(Kx, 1), np.stack(Ks, 1); out['nearest'] = score(np.take_along_axis(Ks, np.einsum('rjd,rtd->rjt', q, Kx).argmax(2)[..., None].repeat(8, 2), 1)); return out
for kind in ('eye', 'alike'):
    for n, looks in ((3, 60), (6, 120), (12, 240), (12, 1000), (24, 2000)):
        for blur in (0., .3): print(f'{kind:5s} {n:2d} names, {looks:4d} touches, blur {blur}:', '  '.join(f'{k} {a:.2f}/{b:.2f}' for k, (a, b) in go(n, looks, blur, kind).items()), flush=True)
