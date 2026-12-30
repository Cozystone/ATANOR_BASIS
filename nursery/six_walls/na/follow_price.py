"""What the ruler follow.py says of minds without a brain (12-30 09:30, seat na): a board of twelve pairs whose answers are added (own counts, trusted bluntly), the best single pair only, a board of single clues, and who knows the rule.  numpy.   python ../na_check/follow_price.py LIVES (from nursery)"""
import sys, time, numpy as np; sys.path.insert(0, 'night/calm'); N = int(sys.argv[1]); sys.argv = ['x', '10']; import share_error as SE; T, PAIRS, IX = SE.T, SE.PAIRS, SE.IX; r = np.arange(N); NM = {v: k for k, v in IX.items()}
def deal(three, g):
    a, b, c = [IX[x] for x in three]; a0, b0, c0 = g.integers(3, size=N), g.integers(2 if b == 3 else 3, size=N), g.integers(2 if c == 3 else 3, size=N); sb, sc = 1 + g.integers(2, size=N), 1 + g.integers(2, size=N); prev = g.integers(3, size=N); X = []
    for t in range(T):
        q = g.random((N, 2, 3)).argsort(2); lamp = g.integers(2, size=N); snd = g.integers(3, size=N); odd = b0 if b == 3 else c0 if c == 3 else None; lamp = lamp if odd is None else np.where(g.random(N) < 1 / 3, odd, 1 - odd); X.append(np.stack([q[:, 0], q[:, 1], np.tile(np.arange(3), (N, 1)), np.repeat(lamp[:, None], 3, 1), np.repeat(snd[:, None], 3, 1), np.repeat(prev[:, None], 3, 1)], 2)); prev = snd
    def good(cue): A = cue[:, :, a]; at = lambda gg: (A == gg[:, None]).argmax(1); gd = a0; gd = (gd + (cue[r, at(gd), c] == c0) * sc) % 3; gd = (gd + (cue[r, at(gd), b] == b0) * sb) % 3; return at(gd)
    return X, good, (a, b, c)
def turn(cue, x, g):
    cue = cue.copy(); stay = np.tile(np.arange(3), (N, 1)); q = np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]])[g.integers(3, size=N)]
    if x in (0, 1): cue[..., x] = np.take_along_axis(cue[..., x], q, 1)
    elif x == 2: cue[..., 0], cue[..., 1] = np.take_along_axis(cue[..., 0], q, 1), np.take_along_axis(cue[..., 1], q, 1); stay = q
    elif x == 3: cue[..., 3] = 1 - cue[..., 3]
    else: cue[..., x] = (cue[..., x] + 1 + g.integers(2, size=(N, 1))) % 3
    return cue, stay
def live(three, sets, kap, share, g):      # sets: which tables ; -> right at looks 33-64, followed by clue
    X, good, use = deal(three, np.random.default_rng(5)); V = len(sets); ky = lambda cue: np.stack([sum(cue[..., v_] * 3 ** j for j, v_ in enumerate(v)) for v in sets], -1); W = np.zeros((N, V, 27, 2)); L = np.zeros((N, V)); R = np.zeros((3, 3)); hit = []
    def pick(cue, e): k = ky(cue); q = W[r[:, None, None], np.arange(V)[None, None], k]; p = (q[..., 0] + 1 / 3) / (q.sum(3) + 1); lo = np.log(p / (1 - p)) - np.log(.5); m = L * kap; w = np.exp(m - m.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); return ((lo * w[:, None]).sum(2) + e).argmax(1), k, p
    for t in range(T):
        cue = X[t]; e = 1e-3 * g.random((N, 3)); best = good(cue); a, k, p = pick(cue, e)
        if t >= T // 2:
            hit.append(a == best)
            for j, x in enumerate(use):
                if x == 5: continue
                c2, now = turn(cue, x, g); b2 = good(c2); mv = b2 != now[r, best]; p2 = pick(c2, e)[0]; idle = now[r, a]; R[j] += [((p2 == b2) & mv).sum(), ((idle == b2) & mv).sum(), mv.sum()]
        ok = a == best; go = g.random(N) < share; pv = p[r, a]; ka = k[r, a]; L += go[:, None] * np.where(ok[:, None], np.log(pv * 3), np.log((1 - pv) * 1.5)); W[r[:, None], np.arange(V)[None], ka, (~ok).astype(int)[:, None]] += go[:, None]
    return np.mean(hit), (R[:, 0] - R[:, 1]) / np.maximum(R[:, 2], 1)
if __name__ == '__main__':
    ALL2 = [tuple(v) for v in PAIRS]
    for k, x in SE.NAMES.items():
        if 'B' in x or k in '㊆㊇㊈㊉㊊㊋㊌㊍㊎㊏㊐㊑㊒': continue
        u = [IX[c] for c in x]; three2 = [(u[0], u[1]), (u[0], u[2]), (u[1], u[2])]; out = [('twelve pairs added', live(x, ALL2, .3, 1., np.random.default_rng(1))), ('the same, touches 6 in 10', live(x, ALL2, .3, .6, np.random.default_rng(1))), ('told which three count', live(x, three2, .3, 1., np.random.default_rng(1))), ('one pair', live(x, three2[1:2], .3, 1., np.random.default_rng(1))), ('all at once, told', live(x, [tuple(u)], .3, 1., np.random.default_rng(1)))]
        print(k, x, '| right ; follows', ' '.join(NM[c] for c in u), '; least | ' + ' | '.join(f'{n} {h:.3f} ; ' + ' '.join('%+.2f' % v for v in f) + f' ; {min(f):+.3f}' for n, (h, f) in out), flush=True)
