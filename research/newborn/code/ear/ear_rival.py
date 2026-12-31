# The old technique first (삶, 12-31): how well does DTW of 1978 find a KNOWN WORD INSIDE A SENTENCE of a real voice ?
# Material not made by us: LibriSpeech dev-clean, 40 voices, 5.4 h, on this PC. No recogniser, no trained brain, one processor.
# The text is used for MARKING only: letters are laid along the sound by an aligner grown here from nothing (flat start), so that I know where a word stands.
import numpy as np, soundfile as sf, glob, os, sys, time, collections
from numba import njit
from scipy.fft import dct
sys.stdout.reconfigure(encoding='utf-8')
t0 = time.time(); rng = np.random.default_rng(1231)
ROOT = 'LibriSpeech/dev-clean'
NF, WIN, HOP, NM = 512, 400, 160, 40
def melbank():
    m = lambda f: 2595 * np.log10(1 + f / 700); im = lambda x: 700 * (10 ** (x / 2595) - 1)
    p = np.floor((NF + 1) * im(np.linspace(m(20), m(8000), NM + 2)) / 16000).astype(int); B = np.zeros((NM, NF // 2 + 1), np.float32)
    for i in range(NM):
        a, b, c = p[i:i + 3]; b = max(b, a + 1); c = max(c, b + 1)
        B[i, a:b] = (np.arange(a, b) - a) / (b - a); B[i, b:c] = (c - np.arange(b, c)) / (c - b)
    return B
MB, HAM = melbank(), np.hamming(WIN).astype(np.float32)
def mfcc(x):
    x = np.append(x[0], x[1:] - .97 * x[:-1]); n = 1 + (len(x) - WIN) // HOP
    F = np.abs(np.fft.rfft(x[np.arange(WIN)[None] + HOP * np.arange(n)[:, None]] * HAM, NF)) ** 2
    return dct(np.log(F @ MB.T + 1e-8), norm='ortho')[:, :13].astype(np.float32)
def delta(c):
    p = np.pad(c, ((2, 2), (0, 0)), 'edge'); return (2 * (p[4:] - p[:-4]) + p[3:-1] - p[1:-3]) / 10

V = sorted(os.listdir(ROOT)); X, W, who = [], [], []
for v in V:
    fs = []
    for tr in glob.glob(f'{ROOT}/{v}/*/*.trans.txt'):
        for l in open(tr, encoding='utf-8'):
            k, *w = l.split(); fs.append((mfcc(sf.read(f'{os.path.dirname(tr)}/{k}.flac', dtype='float32')[0]), w))
    A = np.concatenate([f for f, _ in fs]); m, s = A.mean(0), A.std(0)
    for f, w in fs: X.append((f - m) / s); W.append(w); who.append(v)
who = np.array(who); print(f"{len(X)} sentences, {sum(map(len, X)) / 360000:.2f} h, features {time.time() - t0:.0f} s", flush=True)

# ---- the marker: two states a letter, a pause that may stand between words
AL = {c: i for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")}; SIL = 2 * len(AL); K = SIL + 1
def chain(w):
    sid, skip, wi = [SIL], [0], [-1]
    for i, x in enumerate(w):
        for j, c in enumerate(x):
            for h in (0, 1): sid.append(2 * AL[c] + h); skip.append(int(j == 0 and h == 0)); wi.append(i)
        sid.append(SIL); skip.append(0); wi.append(-1)
    return np.array(sid), np.array(skip), np.array(wi)
CH = [chain(w) for w in W]
@njit(cache=True)
def vit(E, sid, skip):
    T, S = E.shape[0], len(sid); d = np.full(S, -1e30); d[0] = E[0, sid[0]]; d[1] = E[0, sid[1]]; bp = np.zeros((T, S), np.uint8)
    for t in range(1, T):
        for s in range(S - 1, -1, -1):
            b = d[s]; k = 0
            if s > 0 and d[s - 1] > b: b = d[s - 1]; k = 1
            if skip[s] and s > 1 and d[s - 2] > b: b = d[s - 2]; k = 2
            d[s] = b + E[t, sid[s]]; bp[t, s] = k
    s = S - 1 if d[S - 1] >= d[S - 2] else S - 2; tot = d[s]; path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1): path[t] = s; s -= bp[t, s]
    return path, tot
F2 = [np.hstack([x, delta(x)]).astype(np.float32) for x in X]
P = []
for x, (sid, skip, wi) in zip(X, CH):                              # flat start: loud part cut evenly
    e = x[:, 0]; loud = np.flatnonzero(e > np.quantile(e, .2)); a, b = loud[0], loud[-1] + 1; core = np.flatnonzero(sid != SIL)
    p = np.zeros(len(x), int); p[a:b] = core[np.minimum((np.arange(b - a) * len(core)) // (b - a), len(core) - 1)]; p[b:] = len(sid) - 1
    low = np.flatnonzero(e < np.quantile(e, .12)); P.append((p, low))
for it in range(14):
    n = np.zeros(K); m1 = np.zeros((K, 26)); m2 = np.zeros((K, 26))
    for f, (sid, _, _), (p, low) in zip(F2, CH, P):
        q = sid[p].copy()
        if low is not None: q[low] = SIL
        np.add.at(n, q, 1); np.add.at(m1, q, f); np.add.at(m2, q, f * f)
    mu = m1 / np.maximum(n, 1)[:, None]; va = np.maximum(m2 / np.maximum(n, 1)[:, None] - mu ** 2, .05); iv = 1 / va; cst = -.5 * np.log(va).sum(1) - .5 * (mu * mu * iv).sum(1)
    tot = 0; NP = []
    for f, (sid, skip, _) in zip(F2, CH):
        E = cst + f @ (mu * iv).T - .5 * (f * f) @ iv.T; p, s = vit(E, sid, skip); NP.append((p, None)); tot += s
    P = NP
print(f"marker grown: score a frame {tot / sum(map(len, F2)):.2f}, {time.time() - t0:.0f} s", flush=True)
del F2
tok = []                                                            # (voice, sentence, word, first frame, last frame)
for i, (w, (sid, _, wi), (p, _)) in enumerate(zip(W, CH, P)):
    q = wi[p]
    for j, x in enumerate(w):
        z = np.flatnonzero(q == j); tok.append((i, x, z[0], z[-1] + 1))
i = 0; print("a look at the marking:", ' '.join(f"{x}[{a / 100:.2f}-{b / 100:.2f}]" for k, x, a, b in tok if k == i))
rate = np.array([(b - a) / len(x) for _, x, a, b in tok]); print(f"frames a letter: median {np.median(rate):.1f}, 5% {np.quantile(rate, .05):.1f}, 95% {np.quantile(rate, .95):.1f}")

# ---- the old technique
def feat(x):                                                       # 39 numbers every 20 ms, length one
    d = delta(x); f = np.hstack([x, d, delta(d)]); f = f[:len(f) // 2 * 2].reshape(-1, 2, 39).mean(1); return (f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float32)
Z = [feat(x) for x in X]
@njit(cache=True, fastmath=True)
def dtw(a, b, free):                                               # free: b may be entered and left anywhere (a word in a sentence)
    n, m, K = a.shape[0], b.shape[0], a.shape[1]; D = np.empty(m); L = np.empty(m)
    for i in range(n):
        pd = pl = 0.
        for j in range(m):
            c = 1.
            for k in range(K): c -= a[i, k] * b[j, k]
            if i == 0:
                if free or j == 0: nd, nl = c, 1.
                else: nd, nl = D[j - 1] + c, L[j - 1] + 1
            else:
                bd, bl = D[j], L[j]                                # from the row above
                if j > 0:
                    if pd / pl <= bd / bl: bd, bl = pd, pl          # diagonal
                    if D[j - 1] / L[j - 1] < bd / bl: bd, bl = D[j - 1], L[j - 1]
                nd, nl = bd + c, bl + 1
                pd, pl = D[j], L[j]
            if i == 0: pass
            D[j], L[j] = nd, nl
    if not free: return D[m - 1] / L[m - 1]
    r = 1e9
    for j in range(m): r = min(r, D[j] / L[j])
    return r
def ap(s, y):
    o = np.argsort(s, kind='stable'); y = np.asarray(y)[o]; return (np.cumsum(y) / np.arange(1, len(y) + 1))[y > 0].mean()

good = [t for t in tok if len(t[1]) >= 6 and t[3] - t[2] >= 40]; by = collections.defaultdict(list)
for t in good: by[who[t[0]]].append(t)
cut = lambda t: Z[t[0]][t[2] // 2:max(t[3] // 2, t[2] // 2 + 8)]
res = []
for v in V:
    G = by[v]; c = [cut(t) for t in G]; s, y = [], []
    for i in range(len(G)):
        for j in range(i):
            s.append(dtw(c[i], c[j], False)); y.append(G[i][1] == G[j][1])
    if sum(y): res.append((ap(s, y), np.mean(y)))
res = np.array(res); print(f"\n1. two words cut out, SAME voice: average precision {res[:, 0].mean():.3f} (chance {res[:, 1].mean():.3f}), {len(good)} words of six letters and .4 s, {time.time() - t0:.0f} s", flush=True)
g = [good[i] for i in rng.choice(len(good), 1800, replace=False)]; c = [cut(t) for t in g]; s, y = [], []
for i in range(len(g)):
    for j in range(i):
        if who[g[i][0]] != who[g[j][0]]: s.append(dtw(c[i], c[j], False)); y.append(g[i][1] == g[j][1])
print(f"   two words cut out, OTHER voice: average precision {ap(s, y):.3f} (chance {np.mean(y):.4f}), {time.time() - t0:.0f} s", flush=True)

out = {'same': [], 'other': []}; full = collections.defaultdict(list)
for t in good: full[t[1]].append(t)
sent = {v: np.flatnonzero(who == v) for v in V}
for v in V:
    types = collections.defaultdict(list)
    for t in by[v]: types[t[1]].append(t)
    for w, T in types.items():
        has = {k for k in sent[v] if w in W[k]}
        if len(has) < 2: continue
        ex = T[rng.integers(len(T))]; rest = [k for k in sent[v] if k != ex[0]]; yy = np.array([k in has for k in rest]); far = [t for t in full[w] if who[t[0]] != v]
        for kind, e in (('same', ex), ('other', far[rng.integers(len(far))] if far else None)):
            if e is None: continue
            q = cut(e); s = np.array([dtw(q, Z[k], True) for k in rest]); out[kind].append((V.index(v), s[yy].min() <= s.min(), ap(s, yy), yy.mean(), len(w), len(q)))
print("\n2. a KNOWN WORD, heard once and cut out, sought INSIDE the other sentences of a voice")
for kind, r in out.items():
    r = np.array(r, float); pv = np.array([r[r[:, 0] == i, 1].mean() for i in np.unique(r[:, 0])])
    print(f"   example from the {kind:5s} voice: the best sentence is right {r[:, 1].mean():.2f} of {len(r)} (chance {r[:, 3].mean():.3f}) | average precision {r[:, 2].mean():.2f} | voices at .8 or more: {(pv >= .8).sum()} of {len(pv)} | by length 6-7 letters {r[r[:, 4] < 8, 1].mean():.2f}, 8 and more {r[r[:, 4] >= 8, 1].mean():.2f}")
print(f"all {time.time() - t0:.0f} s")
