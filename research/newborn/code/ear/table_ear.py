"""THE TABLE'S HALF (na, 12-31, 14:55).  One saying of each of 35 words is stored from ONE voice ; another voice says one of them.
Old way: cepstra and their slopes, cleaned per saying, matched with a stretch in time (dynamic programming), nearest one wins.
No brain in it.  Bars fixed before looking (told to the lead at 14:52):
   one stored voice: 70 or more right of 100 = no wall ; 50 or fewer = a wall.      ten stored voices: must stay under 80.
Settings are chosen on 40 voices, counted on the other 120."""
import os, sys, time
import numpy as np, numba as nb
if os.name == "nt":
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
Z = np.load(sys.argv[1], allow_pickle=False)
S, WHO, WHAT, WORDS = Z['sound'], Z['who'], Z['what'], Z['words']
print(S.shape, S.dtype, len(set(WHO.tolist())), 'voices', len(WORDS), 'words', flush=True)
SR, WIN, HOP, NF = 16000, 400, 160, 512

def mel(nb_, lo=80., hi=7600., warp=1.):
    f = lambda m: 700 * (10 ** (m / 2595) - 1) ; g = lambda h: 2595 * np.log10(1 + h / 700)
    p = f(np.linspace(g(lo), g(hi), nb_ + 2)) * warp
    k = np.fft.rfftfreq(NF, 1 / SR) ; W = np.zeros((nb_, len(k)))
    for i in range(nb_):
        a, b, c = p[i:i + 3] ; W[i] = np.maximum(0, np.minimum((k - a) / (b - a), (c - k) / (c - b)))
    return W / W.sum(1, keepdims=True).clip(1e-9)

HAM = np.hamming(WIN) ; NB = 26
DCT = np.cos(np.pi / NB * (np.arange(NB) + .5)[None] * np.arange(13)[:, None]) * np.sqrt(2 / NB)

def spec(x):
    x = x.astype(np.float64) ; x = np.append(x[0], x[1:] - .97 * x[:-1])
    n = 1 + (len(x) - WIN) // HOP
    f = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n] * HAM
    return np.abs(np.fft.rfft(f, NF)) ** 2

def cut(P):
    """the silence before and after goes"""
    e = np.log(P.sum(1) + 1) ; q = np.percentile(e, 10) ; t = q + .35 * (e.max() - q) ; on = np.flatnonzero(e > t)
    a, b = max(0, on[0] - 4), min(len(e), on[-1] + 5)
    return P[a:b] if b - a >= 12 else P

def slope(c, w=2):
    p = np.pad(c, ((w, w), (0, 0)), 'edge') ; n = len(c)
    return sum(k * (p[w + k:w + k + n] - p[w - k:w - k + n]) for k in range(1, w + 1)) / (2 * sum(k * k for k in range(1, w + 1)))

def ceps(P, W):
    c = np.log(P @ W.T + 1) @ DCT.T
    c = np.concatenate([c, slope(c)], 1)
    c = (c - c.mean(0)) / (c.std(0) + 1e-6)
    return c.astype(np.float32)

@nb.njit(fastmath=True, cache=False)
def dtw(a, b, slack):
    n, m = len(a), len(b) ; big = 1e18
    D = np.full((n + 1, m + 1), big) ; D[0, 0] = 0
    w = max(slack * max(n, m), abs(n - m) + 2)
    for i in range(1, n + 1):
        c = i * m / n
        for j in range(max(1, int(c - w)), min(m, int(c + w)) + 1):
            s = 0.
            for k in range(a.shape[1]):
                d = a[i - 1, k] - b[j - 1, k] ; s += d * d
            s = s ** .5
            D[i, j] = min(D[i - 1, j - 1] + 2 * s, D[i - 1, j] + s, D[i, j - 1] + s)
    return D[n, m] / (n + m)

@nb.njit(parallel=False)
def many(flat, at, ln, qs, ps, slack):
    out = np.empty((len(qs), len(ps)), np.float32)
    for i in range(len(qs)):
        q = flat[at[qs[i]]:at[qs[i]] + ln[qs[i]]]
        for j in range(len(ps)):
            p = flat[at[ps[j]]:at[ps[j]] + ln[ps[j]]] ; out[i, j] = dtw(q, p, slack)
    return out

def pack(L):
    ln = np.array([len(x) for x in L]) ; return np.concatenate(L), np.concatenate([[0], np.cumsum(ln)[:-1]]), ln

t0 = time.time()
P = [cut(spec(x)) for x in S]
WARPS = [.86, .93, 1., 1.08, 1.16]
F = {w: pack([ceps(p, mel(NB, warp=w)) for p in P]) for w in WARPS}
print(f'cut to words, {np.mean([len(p) for p in P]):.0f} steps each, {time.time() - t0:.0f} s', flush=True)
voices = np.array(sorted(set(WHO.tolist()))) ; rng = np.random.default_rng(1978) ; voices = rng.permutation(voices)
TUNE, REST = voices[:40], voices[40:]
of = {(a, b): i for i, (a, b) in enumerate(zip(WHO.tolist(), WHAT.tolist()))}
says = lambda v: [of[v, w] for w in range(len(WORDS)) if (v, w) in of]

def one(qv, pvs, slack=.2, warps=(1.,)):
    """right of asked: voice qv speaks, the voices pvs are stored ; the pattern may be bent (longer or shorter throat): the best bend counts, one bend for the whole voice"""
    q = np.array(says(qv)) ; best = None ; f1, at1, ln1 = F[1.]
    near = np.full((len(q), len(WORDS)), 1e9)
    for pv in pvs:
        p = np.array(says(pv)) ; Ds = []
        for w in warps:
            f2, at2, ln2 = F[w] ; fl = np.concatenate([f1, f2]) if w != 1. else f1
            at = np.concatenate([at1, at2 + len(f1)]) if w != 1. else at1 ; ln = np.concatenate([ln1, ln2]) if w != 1. else ln1
            Ds.append(many(fl, at, ln, q, p + (len(at1) if w != 1. else 0), slack))
        D = min(Ds, key=lambda d: d.min(1).sum())
        for j, i in enumerate(p): near[:, WHAT[i]] = np.minimum(near[:, WHAT[i]], D[:, j])
    return int((near.argmin(1) == WHAT[q]).sum()), len(q)

def run(vs, n, k, **kw):
    r = a = 0 ; g = np.random.default_rng(7)
    for _ in range(n):
        v = g.permutation(vs) ; x, y = one(int(v[0]), [int(u) for u in v[1:1 + k]], **kw) ; r += x ; a += y
    return 100 * r / a, a

many(F[1.][0], F[1.][1], F[1.][2], np.array([0]), np.array([1]), .2)
print('settling on 40 voices, one stored voice:')
best = (0, None)
for slack in (.1, .2, .4):
    for name, wp in (('as it is', (1.,)), ('throat bent', tuple(WARPS))):
        s, a = run(TUNE, 40, 1, slack=slack, warps=wp) ; print(f'   stretch {slack} {name:12} {s:5.1f}  of {a}  ({time.time() - t0:.0f} s)', flush=True)
        if s > best[0]: best = (s, dict(slack=slack, warps=wp))
print('taken:', best[1]['slack'], 'throat bent' if len(best[1]['warps']) > 1 else 'as it is')
for k, n in ((1, 200), (3, 60), (10, 60)):
    s, a = run(REST, n, k, **best[1]) ; print(f'COUNTED on the other 120 voices, {k:2} stored: {s:5.1f} right of 100   ({a} sayings, {time.time() - t0:.0f} s)', flush=True)
