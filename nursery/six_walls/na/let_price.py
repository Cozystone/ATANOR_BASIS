"""An exception is not a change (12-30 09:25, seat na).  No brain, numpy.  The board of twelve pairs (counts, answers added, trusted bluntly) with several ways of letting go, in rooms that never change but have exceptions (the six stairs) and in rooms whose rule changes (thing x lamp, as k: once ; as p: one look in sixteen ; a staircase that changes once).
   none      nothing is ever let go
   now       as she is made: how far was the food from what all voices together foretold, against how far it usually is lately ; a big miss empties the whole board (LETNUM 1.33 .23 .836, one change in 64 looks)
   chain     the same, but the wonder of look after look is summed and a good look takes it down again (Page 1954): one miss is an exception, several in a row are a change
   two       nothing is thrown away: a second board is begun at every surprise, and both are heard by how well they foretold since (what is unlearnt is not wiped out: Bouton 2004 ; two paces side by side: Yu & Dayan 2005 ; two run lengths: Adams & MacKay 2007)
   cell      only what was wrong goes: in every table the cell that spoke for the thing and missed is halved, the rest of the board stays
   python ../na_check/let_price.py LIVES     (from nursery)"""
import sys, time, numpy as np; sys.path.insert(0, 'night/calm'); N = int(sys.argv[1]); sys.argv = ['x', '10']; import share_error as SE; T, PAIRS, IX = SE.T, SE.PAIRS, SE.IX; r = np.arange(N); t0 = time.time(); V = len(PAIRS); KAP = .3; GOOD, BAD = 2.1, -1.
def deal(three, g, rate=0., once=False, plain=False):      # cues and what is good ; the five numbers of the rule are drawn anew when it changes ; plain: only thing x lamp (the usual thing, and another when the lamp is on)
    a, b, c = [IX[x] for x in three]; new = lambda: [g.integers(3, size=N), g.integers(3, size=N), g.integers(3, size=N), 1 + g.integers(2, size=N), 1 + g.integers(2, size=N)]; R = new(); prev = g.integers(3, size=N); when = g.integers(20, 44, size=N); X, OK, CH = [], [], []
    for t in range(T):
        ch = (when == t) if once else g.random(N) < rate; R = [np.where(ch, y, x) for x, y in zip(R, new())]; a0, b0, c0, sb, sc = R; b0 = b0 % 2 if b == 3 else b0; c0 = c0 % 2 if c == 3 else c0; q = g.random((N, 2, 3)).argsort(2); lamp = g.integers(2, size=N); snd = g.integers(3, size=N); u = g.random(N); odd = b0 if b == 3 else c0 if c == 3 else None; lamp = lamp if odd is None or plain else np.where(u < 1 / 3, odd, 1 - odd)
        cue = np.stack([q[:, 0], q[:, 1], np.tile(np.arange(3), (N, 1)), np.repeat(lamp[:, None], 3, 1), np.repeat(snd[:, None], 3, 1), np.repeat(prev[:, None], 3, 1)], 2); prev = snd; A = cue[:, :, a]; at = lambda gg: (A == gg[:, None]).argmax(1); of = lambda x, j: cue[r, j, x]
        if plain: gd = (a0 + lamp * sc) % 3
        else: gd = (a0 + (of(c, at(a0)) == c0) * sc) % 3; gd = (gd + (of(b, at(gd)) == b0) * sb) % 3
        X.append(cue); OK.append(A == gd[:, None]); CH.append(ch)
    return np.stack(X, 1), np.stack(OK, 1), np.stack(CH, 1)
def keys(X): return np.stack([sum(X[..., v_] * 3 ** j for j, v_ in enumerate(v)) for v in PAIRS], -1)
sg = lambda x: 1 / (1 + np.exp(-x))
def run(K, OK, g, how, h=1 / 64, v0=1.33, n0=.23, keep=.836, kap=KAP, share=1., need=0., half=.5):
    B = 2 if how == 'two' else 1; W = np.zeros((N, B, V, 9, 2)); L = np.zeros((N, B, V)); H = np.zeros((N, B)); R_, n_, c_ = np.zeros(N), np.zeros(N), np.zeros(N); hit = np.zeros((N, T)); wiped = np.zeros((N, T))
    for t in range(T):
        k_ = K[:, t]; q = np.take_along_axis(np.broadcast_to(W[:, :, None], (N, B, 3, V, 9, 2)), np.broadcast_to(k_[:, None, :, :, None, None], (N, B, 3, V, 1, 2)), 4)[..., 0, :]; p = (q[..., 0] + 1 / 3) / (q.sum(4) + 1); lo = np.log(p / (1 - p)) - np.log(.5)      # N B 3 V
        m = L * kap; w = np.exp(m - m.max(2, keepdims=True)); w /= w.sum(2, keepdims=True); bw = np.exp(H - H.max(1, keepdims=True)); bw /= bw.sum(1, keepdims=True); s = ((lo * w[:, :, None]).sum(3) * bw[..., None]).sum(1); a = (s + 1e-3 * g.random((N, 3))).argmax(1); ok = OK[r, t, a]; hit[:, t] = ok; go = g.random(N) < share
        pv = np.moveaxis(p, 2, 1)[r, a]; pb = (pv * w).sum(2); pa = (pb * bw).sum(1); E = pa * GOOD + (1 - pa) * BAD; got = np.where(ok, GOOD, BAD); far = (E - got) ** 2 * go; s2 = (R_ + v0 * n0) / (n_ + n0); l_ = (.5 * np.log(s2 / v0) + far / 2 * (1 / s2 - 1 / v0)) * go; l_ = np.where(E <= got, np.minimum(l_, 0), l_); c_ = np.maximum(c_ + l_, 0) if how == 'chain' else l_; z = sg(c_ + np.log(h / (1 - h)) - need) * go; z = z * 0 if how in ('none', 'cell') else z; wiped[:, t] = z; fade = keep ** go; R_ = (1 - z) * fade * R_ + far; n_ = (1 - z) * fade * n_ + go; c_ = c_ * (1 - z)
        ph = np.clip(pb, .02, .98); H = H * .9 + go[:, None] * np.where(ok[:, None], np.log(ph), np.log(1 - ph)) if B == 2 else H      # how each board has foretold lately
        ka = k_[r, a]; ev = go[:, None, None] * np.where(ok[:, None, None], np.log(pv * 3), np.log((1 - pv) * 1.5)); j = B - 1; W[:, j] *= (1 - z)[:, None, None, None]; L[:, j] *= (1 - z)[:, None]
        if B == 2: H[:, 1] = np.where(z > .5, H[:, 0], H[:, 1])      # a board just begun is believed as much as the old one, until they differ
        if how == 'cell': cut = np.where((go & ~ok)[:, None] & (pv[:, 0] > .5), half, 1.); W[r[:, None], 0, np.arange(V)[None], ka] *= cut[..., None]; L[:, 0] = np.where((go & ~ok)[:, None] & (pv[:, 0] > .5), L[:, 0] * half, L[:, 0])
        L = L + ev; W[r[:, None, None], np.arange(B)[None, :, None], np.arange(V)[None, None], ka[:, None], (~ok).astype(int)[:, None, None]] += go[:, None, None]
    return hit, wiped
if __name__ == '__main__':
    ROOMS = [(k, x, {}) for k, x in SE.NAMES.items()] + [('stairs once', 'SPN', dict(once=True)), ('k-like', 'SCL', dict(once=True, plain=True)), ('p-like', 'SCL', dict(rate=1 / 16, plain=True)), ('no change', 'SCL', dict(plain=True))]; HOW = [('none', {}), ('now', {}), ('chain', {}), ('chain', dict(need=2.)), ('two', {}), ('cell', {}), ('cell', dict(half=.2))]
    print('made to pick, looks 33-64 | ' + ' | '.join(h + (f' {z}' if z else '') for h, z in HOW) + ' || how much of the board goes at a look: now, chain'); TOT = []
    for k, x, z in ROOMS:
        X, OK, CH = deal(x, np.random.default_rng(5), **z); K = keys(X); G = lambda: np.random.default_rng(1); out = [run(K, OK, G(), h, **q) for h, q in HOW]; row = [o[0][:, T // 2:].mean() for o in out]; TOT.append(row); print(f'{k:11s} {x} | ' + ' | '.join('%.3f' % v for v in row) + f' || {out[1][1].mean():.3f} {out[2][1].mean():.3f}   ({time.time() - t0:.0f} s)', flush=True)
    print('six stairs      | ' + ' | '.join('%.3f' % v for v in np.mean(TOT[:6], 0)) + '\nthose that change | ' + ' | '.join('%.3f' % v for v in np.mean(TOT[6:9], 0)))
