"""One question about the joined bank, with nothing learnt: does each sheet mend its own error (and the ones that foresaw best lately are believed), or do all sheets mend the one error of their sum (Rescorla & Wagner 1972 with cues for elements and for conjunctions; two paces, one error: Smith, Ghazizadeh & Shadmehr 2006)?
A hand-made being that reaches for what it foresees best, in the slow rooms A (values change), G (which of two never seen together), P (two of eight measures).   PYTHONUTF8=1 python tmp/bankprice/handshare.py ROOMS LIVES SEED"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g3sec' / 'ceilings')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import rooms_sec as S
from simple import parts, outcome
class Bank:
    def __init__(s, n, room, G=16, C=12, how='own', beta=1., rate=.9, link=0., p=.5, seed=0, both=0.):
        s.n, s.room, s.G, s.C, s.how, s.beta, s.both = n, room, G, C, how, beta, both; g = s.rng = np.random.default_rng(seed); e = g.random((n, G, 5)) < np.array([.5, p, p, p, p]); none = ~e[..., :4].any(2); e[none, 0] = True
        s.o = np.where(e, .88, .12); u = lambda *z: (g.random(z) * 2 - 1) * 3; s.W = [u(n, G, C, 8), u(n, G, C, 3), u(n, G, C, 2), u(n, G, C, 8), u(n, G, C, 13) * .6]; lg = (g.random((n, G)) * 2 - 1) * 2.4 + 3.; s.keep = 1 / (1 + np.exp(-lg)); s.S = np.zeros((n, G, C)); s.R = np.zeros((n, G)); s.felt = np.zeros((n, 13))
        w = (1 - s.keep) ** link; s.rate = rate * w / (w.mean(1, keepdims=True) if how == 'one' else 1.)
    def key(s, look, lamp):
        li = np.stack([lamp, 1 - lamp], 1); near = look[:, [1, 0, 0]] + look[:, [2, 2, 1]]; z = [np.einsum('ngcd,nkd->nkgc', s.W[0], look), np.moveaxis(s.W[1], 3, 1), np.einsum('ngcd,nd->ngc', s.W[2], li)[:, None], np.einsum('ngcd,nkd->nkgc', s.W[3], near), np.einsum('ngcd,nd->ngc', s.W[4], s.felt)[:, None]]; k = 1.
        for j, x in enumerate(z): k = k * (1 + s.o[:, None, :, j, None] * (np.tanh(x) - 1))
        return k / np.sqrt((k * k).sum(3, keepdims=True) + 1e-4)
    def __call__(s, x, e, i):
        n, r, look, b1, lamp, met, end, act, rate = parts(x); there = np.abs(look).sum(2) > 1e-6
        if i:
            if s.room == 'G': t = np.where((rate > 0) | ((np.abs(rate) < 1e-9) & (b1 > .999)), 1., -1.)
            else: c = outcome(b1, rate, e, np.zeros(n, bool), .05, (.15, 0., -.15), np.ones(n, bool)); t = np.select([c == 1, c == 3], [1., -1.], -.7 if s.room == 'A' else -.5)
            own = t[:, None] - s.p[r, s.a]; all_ = (t - s.v[r, s.a])[:, None]; er = own if s.how == 'own' else all_ if s.how == 'one' else (1 - s.both) * own + s.both * all_
            s.S = s.S * s.keep[..., None] + (s.rate * er)[..., None] * s.k[r, s.a]; s.R = .98 * s.R + own ** 2; s.felt = np.concatenate([s.look[r, s.a], np.eye(4)[s.a], t[:, None] * 1.5], 1)
        s.look = look.copy(); s.k = s.key(look, lamp.astype(float)); s.p = (s.k * s.S[:, None]).sum(3)
        if s.how == 'one': s.v = s.p.sum(2) / s.G
        else: w = np.exp(-s.beta * (s.R - s.R.min(1, keepdims=True))); w /= w.sum(1, keepdims=True); s.v = (s.p * w[:, None]).sum(2)
        s.a = np.where(there, s.v + 1e-6 * s.rng.random((n, 3)), -99.).argmax(1); return s.a
if __name__ == '__main__':
    n, seed = int(sys.argv[2]), int(sys.argv[3])
    for nm, kw in (('own errors, the best lately believed (as built)', {}), ('own errors, believed alike', dict(beta=0.)), ('one shared error, rate .9', dict(how='one')), ('one shared error, rate .5', dict(how='one', rate=.5)), ('one shared error, the quick mend more', dict(how='one', link=.5)), ('one shared error, .5, the quick mend more', dict(how='one', rate=.5, link=.5)), ('one shared error, side ears open in a quarter', dict(how='one', p=.25)), ('own errors, side ears open in a quarter', dict(p=.25))):
        out = []
        for room in sys.argv[1]: w = S.live(room, n, seed, '1', Bank(n, room, **kw)); p, se = S.ratio(w.hit.numpy(), w.asks.numpy()); out.append(f'{room} {p:.3f} ({se:.3f})')
        print(f'{nm:52s}', '  '.join(out), flush=True)
