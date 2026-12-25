"""The joined bank as it is at birth (sixteen sheets by lot, five ears, cells that multiply) against the first bank (cells that add) in the slow rooms of tmp/g3sec/ceilings, with nothing learnt: a hand-made being that reaches for what it foresees best.   PYTHONUTF8=1 python tmp/bankprice/handjoin.py ROOM LIVES SEED"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g3sec' / 'ceilings')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import rooms_sec as S
from simple import parts, outcome
class Join:
    def __init__(s, n, G, C, beta, rec, form, keepless=1., seed=0, only=None):
        s.n, s.G, s.C, s.beta, s.rec, s.form = n, G, C, beta, rec, form; g = s.rng = np.random.default_rng(seed); e = g.random((n, G, 5)) < .5; none = ~e[..., :4].any(2); e[none, 0] = True
        if only is not None: e[..., only] = False      # an ear cut off in every sheet
        s.o = np.where(e, .88, .12); u = lambda *z: (g.random(z) * 2 - 1) * 3; s.W = [u(n, G, C, 8), u(n, G, C, 3), u(n, G, C, 2), None, u(n, G, C, 8 + 4 + 1) * .6]; s.keep = 1 / (1 + np.exp(-(g.random((n, G)) * 2 - 1) * 2.4 - 3.)) * keepless; s.S = np.zeros((n, G, C)); s.R = np.zeros((n, G)); s.felt = np.zeros((n, 13))
    def key(s, look, lamp):
        n, G, C = s.n, s.G, s.C; li = np.stack([lamp, 1 - lamp], 1); z = [np.einsum('ngcd,nkd->nkgc', s.W[0], look), np.moveaxis(s.W[1], 3, 1), np.einsum('ngcd,nd->ngc', s.W[2], li)[:, None], None, np.einsum('ngcd,nd->ngc', s.W[4], s.felt)[:, None]]
        if s.form == 'add': k = np.tanh(sum(x * (s.o[:, None, :, j, None] > .5) for j, x in enumerate(z) if x is not None) * .5)
        else:
            k = 1.
            for j, x in enumerate(z):
                if x is not None: k = k * (1 + s.o[:, None, :, j, None] * (np.tanh(x) - 1))
        return k / np.sqrt((k * k).sum(3, keepdims=True) + 1e-4)
    def __call__(s, x, e, i):
        n, r, look, b1, lamp, met, end, act, rate = parts(x)
        if i:
            c = outcome(b1, rate, e, np.zeros(n, bool), .05, (.15, 0., -.15), np.ones(n, bool)); t = np.select([c == 1, c == 3], [1., -1.], -.7); er = t[:, None] - s.p[r, s.a]; s.S = s.S * s.keep[..., None] + .9 * er[..., None] * s.k[r, s.a]; s.R = s.rec * s.R + er ** 2; s.felt = np.concatenate([s.look[r, s.a], np.eye(4)[s.a], t[:, None] * 1.5], 1)
        s.look = look.copy(); s.k = s.key(look, lamp.astype(float)); s.p = (s.k * s.S[:, None]).sum(3); w = np.exp(-s.beta * (s.R - s.R.min(1, keepdims=True))); w /= w.sum(1, keepdims=True); s.a = ((s.p * w[:, None]).sum(2) + 1e-6 * s.rng.random((n, 3))).argmax(1); return s.a
if __name__ == '__main__':
    room, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for nm, G, C, beta, form, only in (('first bank form, 8 x 12', 8, 12, 1., 'add', 4), ('first bank form with the fifth ear, 8 x 12', 8, 12, 1., 'add', None), ('adding, 16 x 12, fifth ear', 16, 12, 1., 'add', None), ('joined, 16 x 12, no fifth ear', 16, 12, 1., 'join', 4), ('joined, 16 x 12', 16, 12, 1., 'join', None), ('joined, 16 x 12, listened to alike', 16, 12, 0., 'join', None), ('joined, 48 x 12', 48, 12, 1., 'join', None)):
        w = S.live(room, n, seed, '1', Join(n, G, C, beta, .98, form, only=only)); p, se = S.ratio(w.hit.numpy(), w.asks.numpy()); print(f'{room} {nm:46s} {p:.3f} ({se:.4f})', flush=True)
