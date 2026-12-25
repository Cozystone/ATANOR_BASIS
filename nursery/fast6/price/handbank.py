"""A hand-made being with several sheets in room A (slow rooms of tmp/g3sec/ceilings): every sheet foresees what the touch will bring from its own cue, all are mended by their own error, the ones that foresaw best lately are listened to more.  The price of the bank before it is built into the eight rooms.
   python handbank.py LIVES SEED"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g3sec' / 'ceilings'))
import rooms_sec as S
from simple import parts, outcome
class Bank:
    """cues: T thing, P place, l under this lamp, e after this last event (which cue was touched last and whether it fed)"""
    def __init__(s, n, sheets, beta, rec, seed=0): s.n, s.sheets, s.beta, s.rec = n, sheets, beta, rec; s.v = [np.zeros((n, 3 * 2 * 7)) for _ in sheets]; s.L = np.zeros((n, len(sheets))); s.last = np.full(n, 6); s.lastp = np.full(n, 6); s.rng = np.random.default_rng(seed)
    def cell(s, cue, thing, place, l):      # thing, place, l: any shape beginning with n
        sh = lambda x: x.reshape(s.n, *[1] * (thing.ndim - 1)); k = thing if 'T' in cue else place; k = k + 3 * (l if 'l' in cue else 0); return k + 6 * (sh(s.last if 'T' in cue else s.lastp) if 'e' in cue else 0)
    def __call__(s, x, e, i):
        n, r, look, b1, lamp, met, end, act, rate = parts(x); l = lamp.astype(int)
        if i == 0: s.base = look.copy()
        ids = np.abs(look[:, :, None] - s.base[:, None]).sum(3).argmin(2)
        if i:
            c = outcome(b1, rate, e, np.zeros(n, bool), .05, (.15, 0., -.15), np.ones(n, bool)); t = np.select([c == 1, c == 3], [1., -1.], -.7); s.L *= s.rec
            for g, (cue, lr, keep) in enumerate(s.sheets): s.v[g] *= keep; er = t - s.pg[r, g, s.a]; s.v[g][r, s.k[g][r, s.a]] += lr * er; s.L[:, g] += er ** 2
            s.last, s.lastp = s.th + 3 * (c != 1), s.a + 3 * (c != 1)
        pl = np.broadcast_to(np.arange(3)[None], (n, 3)); s.k = [s.cell(cue, ids, pl, np.broadcast_to(l[:, None], (n, 3))) for cue, _, _ in s.sheets]; s.pg = np.stack([np.take_along_axis(v, k, 1) for v, k in zip(s.v, s.k)], 1); w = np.exp(-s.beta * (s.L - s.L.min(1, keepdims=True))); w /= w.sum(1, keepdims=True)
        a = ((s.pg * w[..., None]).sum(1) + 1e-6 * s.rng.random((n, 3))).argmax(1); s.a, s.th = a, ids[r, a]; return a
SETS = {
 'T P': [(c, 1., .99) for c in ('T', 'P')],
 'T P, slow and quick': [(c, lr, k) for c in ('T', 'P') for lr, k in ((.4, .995), (1., .9))],
 'T P Tl Pl': [(c, 1., .99) for c in ('T', 'P', 'Tl', 'Pl')],
 'T P Tl Pl, slow and quick': [(c, lr, k) for c in ('T', 'P', 'Tl', 'Pl') for lr, k in ((.4, .995), (1., .9))],
 'T P Te Pe': [(c, 1., .99) for c in ('T', 'P', 'Te', 'Pe')],
 'T P Tl Pl Te Pe': [(c, 1., .99) for c in ('T', 'P', 'Tl', 'Pl', 'Te', 'Pe')],
 'T P Tl Pl Te Pe Tle Ple': [(c, 1., .99) for c in ('T', 'P', 'Tl', 'Pl', 'Te', 'Pe', 'Tle', 'Ple')]}
if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    for nm, sh in SETS.items():
        out = []
        for beta, rec in ((0., .98), (.5, .98), (1., .98), (2., .98), (1., .9), (3., .9)):
            w = S.live('A', n, seed, '1', Bank(n, sh, beta, rec)); p, se = S.ratio(w.hit.numpy(), w.asks.numpy()); moved = None; out.append('%.3f' % p)
        print('%-32s' % nm, 'beta/record 0 | .5/.98 | 1/.98 | 2/.98 | 1/.9 | 3/.9:', '  '.join(out), '(%.4f)' % se, flush=True)
