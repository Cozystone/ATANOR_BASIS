"""The fifth ear of the joined bank ("what had just been felt") at other paces of looking, nothing learnt: a hand-made being in room A (slow rooms, tmp/g3sec/ceilings), writing and fading by the second like the real bank.
ear: just = what was felt since the look before (as built)   ago = what was under way a second ago   scene = what was felt when this scene came up   none = no such ear     PYTHONUTF8=1 python tmp/bankprice/handpace.py ROOM LIVES SEED"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g3sec' / 'ceilings')); sys.path.insert(0, str(Path(__file__).resolve().parent))
import rooms_sec as S
from simple import parts, outcome
class Bank:
    def __init__(s, n, room, ear='just', G=16, C=12, beta=1., rate=.9, seed=0):
        s.n, s.room, s.G, s.C, s.ear, s.beta, s.rate = n, room, G, C, ear, beta, rate; g = s.rng = np.random.default_rng(seed); e = g.random((n, G, 5)) < .5; none = ~e[..., :4].any(2); e[none, 0] = True; e[..., 4] &= ear != 'none'
        s.o = np.where(e, .88, .12); u = lambda *z: (g.random(z) * 2 - 1) * 3; s.W = [u(n, G, C, 8), u(n, G, C, 3), u(n, G, C, 2), None, u(n, G, C, 13) * .6]; s.keep = 1 / (1 + np.exp(-((g.random((n, G)) * 2 - 1) * 2.4 + 3.))); s.S = np.zeros((n, G, C)); s.R = np.zeros((n, G)); s.hist = []; s.t = np.zeros(n); s.ctx = np.zeros((n, 13))
    def key(s, look, lamp):
        li = np.stack([lamp, 1 - lamp], 1); z = [np.einsum('ngcd,nkd->nkgc', s.W[0], look), np.moveaxis(s.W[1], 3, 1), np.einsum('ngcd,nd->ngc', s.W[2], li)[:, None], None, np.einsum('ngcd,nd->ngc', s.W[4], s.ctx)[:, None]]; k = 1.
        for j, x in enumerate(z):
            if x is not None: k = k * (1 + s.o[:, None, :, j, None] * (np.tanh(x) - 1))
        return k / np.sqrt((k * k).sum(3, keepdims=True) + 1e-4)
    def __call__(s, x, e, i):
        n, r, look, b1, lamp, met, end, act, rate = parts(x)
        if i:
            c = outcome(b1, rate, e, np.zeros(n, bool), .05, (.15, 0., -.15), np.ones(n, bool)); t = np.select([c == 1, c == 3], [1., -1.], -.7)
            er = t[:, None] - s.p[r, s.a]; s.S = s.S * (s.keep ** e[:, None])[..., None] + ((1 - (1 - s.rate) ** e)[:, None] * er)[..., None] * s.k[r, s.a]; s.R = .98 ** e[:, None] * s.R + np.minimum(e, 1.)[:, None] * er ** 2
            f = np.concatenate([s.look[r, s.a], np.eye(4)[s.a], t[:, None] * 1.5], 1); s.hist.append((s.t.copy(), f)); s.t = s.t + e
            if s.ear == 'just': s.ctx = f
            elif s.ear == 'ago':
                s.ctx = np.zeros((n, 13)); s.hist = s.hist[-6:]
                for at, g_ in s.hist: s.ctx = np.where((at <= s.t - 1 + 2e-3)[:, None], g_, s.ctx)      # the latest touch that had begun by a second ago
            elif s.ear == 'scene': new = (np.abs(look - s.look).sum((1, 2)) > 1e-4) | (lamp != s.lamp); s.ctx = np.where(new[:, None], f, s.ctx)
        s.look, s.lamp = look.copy(), lamp.copy(); s.k = s.key(look, lamp.astype(float)); s.p = (s.k * s.S[:, None]).sum(3); w = np.exp(-s.beta * (s.R - s.R.min(1, keepdims=True))); w /= w.sum(1, keepdims=True); s.a = ((s.p * w[:, None]).sum(2) + 1e-6 * s.rng.random((n, 3))).argmax(1); return s.a
if __name__ == '__main__':
    room, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    for ear in ('just', 'ago', 'scene', 'none'):
        out = []
        for pace in ('1', '2', '4', 'uneven'): w = S.live(room, n, seed, pace, Bank(n, room, ear)); p, se = S.ratio(w.hit.numpy(), w.asks.numpy()); out.append(f'{pace}: {p:.3f}')
        print(f'{room} ear {ear:6s}', '  '.join(out), f'({se:.3f})', flush=True)
