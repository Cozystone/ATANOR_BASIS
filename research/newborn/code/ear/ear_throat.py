# The next oldest technique (삶, 12-31): ONE NUMBER A VOICE, the length of the throat (stretching the frequency line, 1990s). How far does it lift .20 ?
# A: the number is found without any text (a mixture of 64 over all voices, each voice stretched to where it fits best, four rounds).
# B: the number is found WITH the text (only to know the ceiling of one number ; she could not do that).
import numpy as np, soundfile as sf, glob, os, sys, time, pickle, collections
from numba import njit
from scipy.fft import dct
sys.stdout.reconfigure(encoding='utf-8')
t0 = time.time(); ROOT = 'LibriSpeech/dev-clean'
X, W, who, tok = pickle.load(open('ear_tok.pkl', 'rb')); who = np.array(who); V = sorted(set(who), key=str); assert V == sorted(os.listdir(ROOT))
del X
sex = {l.split('|')[0].strip(): l.split('|')[1].strip() for l in open('LibriSpeech/SPEAKERS.TXT', encoding='utf-8') if not l.startswith(';')}
AL = np.round(np.arange(.82, 1.19, .03), 2); ONE = int(np.argmin(abs(AL - 1)))
NF, WIN, HOP, NM = 512, 400, 160, 40; HAM = np.hamming(WIN).astype(np.float32)
def bank(al):
    m = lambda f: 2595 * np.log10(1 + f / 700); im = lambda x: 700 * (10 ** (x / 2595) - 1)
    f = im(np.linspace(m(20), m(8000), NM + 2)); c = 6400 * min(1, 1 / al); f = np.where(f <= c, al * f, al * c + (8000 - al * c) / (8000 - c) * (f - c))
    p = np.floor((NF + 1) * f / 16000).astype(int); B = np.zeros((NM, NF // 2 + 1), np.float32)
    for i in range(NM):
        a, b, c2 = p[i:i + 3]; b = max(b, a + 1); c2 = max(c2, b + 1); b = min(b, 256); c2 = min(c2, 257)
        B[i, a:b] = (np.arange(a, b) - a) / max(b - a, 1); B[i, b:c2] = (c2 - np.arange(b, c2)) / max(c2 - b, 1)
    return B
BK = [bank(a) for a in AL]
def spec(x):
    x = np.append(x[0], x[1:] - .97 * x[:-1]); n = 1 + (len(x) - WIN) // HOP
    return np.abs(np.fft.rfft(x[np.arange(WIN)[None] + HOP * np.arange(n)[:, None]] * HAM, NF)) ** 2
cep = lambda F, B: dct(np.log(F @ B.T + 1e-8), norm='ortho')[:, :13].astype(np.float32)
def delta(c):
    p = np.pad(c, ((2, 2), (0, 0)), 'edge'); return (2 * (p[4:] - p[:-4]) + p[3:-1] - p[1:-3]) / 10
files = []
for v in V:
    for tr in glob.glob(f'{ROOT}/{v}/*/*.trans.txt'): files += [f'{os.path.dirname(tr)}/{l.split()[0]}.flac' for l in open(tr, encoding='utf-8')]
assert len(files) == len(W)
seg = collections.defaultdict(list)
for i, w, a, b in tok: seg[i].append((w, a, b))
CH = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'"
sm = np.zeros((40, len(AL), 13)); s2 = np.zeros((40, len(AL), 13)); sn = np.zeros(40); keep, kv, kq = [], [], []; off = np.random.default_rng(1)
for i, f in enumerate(files):
    F = spec(sf.read(f, dtype='float32')[0]); vi = V.index(who[i]); sn[vi] += len(F); at = np.arange(off.integers(16), len(F), 16); q = np.full(len(F), 27)
    for w, a, b in seg[i]: q[a:b] = [CH.index(w[min(int((k + .5) / (b - a) * len(w)), len(w) - 1)]) for k in range(b - a)]
    r = np.empty((len(at), len(AL), 26), np.float32)
    for k, B in enumerate(BK):
        c = cep(F, B); sm[vi, k] += c.sum(0); s2[vi, k] += (c.astype(float) ** 2).sum(0); r[:, k, :13] = c[at]; r[:, k, 13:] = delta(c)[at]
    keep.append(r); kv += [vi] * len(at); kq.append(q[at])
keep = np.concatenate(keep); kv = np.array(kv); kq = np.concatenate(kq); mean = sm / sn[:, None, None]; std = np.sqrt(s2 / sn[:, None, None] - mean ** 2)
keep[:, :, :13] = (keep[:, :, :13] - mean[kv]) / std[kv]; keep[:, :, 13:] /= std[kv]
print(f"{len(keep)} moments under {len(AL)} throats, {time.time() - t0:.0f} s", flush=True)

def logg(f, w, mu, va): return np.log(w) - .5 * (np.log(va).sum(1) + ((mu * mu) / va).sum(1)) + f @ (mu / va).T - .5 * (f * f) @ (1 / va).T
def em(f, w, mu, va, n):
    for _ in range(n):
        L = logg(f, w, mu, va); m = L.max(1, keepdims=True); R = np.exp(L - m); R /= R.sum(1, keepdims=True); c = R.sum(0) + 1e-3
        mu = R.T @ f / c[:, None]; va = np.maximum(R.T @ (f * f) / c[:, None] - mu ** 2, .05); w = c / c.sum()
    return w, mu, va
def fit(kind):
    a = np.full(40, ONE); g = np.random.default_rng(2); f = keep[np.arange(len(kv)), a[kv]].astype(np.float64)
    par = em(f, np.full(64, 1 / 64), f[g.choice(len(f), 64, replace=False)], np.tile(f.var(0), (64, 1)), 15) if kind == 'A' else None
    for r in range(6):
        f = keep[np.arange(len(kv)), a[kv]].astype(np.float64)
        if kind == 'A': par = em(f, *par, 5)
        else:
            mu = np.array([f[kq == c].mean(0) for c in range(28)]); va = np.array([f[kq == c].var(0) for c in range(28)])
        S = np.zeros((40, len(AL)))
        for k in range(len(AL)):
            x = keep[:, k].astype(np.float64)
            if kind == 'A': L = logg(x, *par); m = L.max(1); l = m + np.log(np.exp(L - m[:, None]).sum(1))
            else: l = -.5 * (np.log(va[kq]) + (x - mu[kq]) ** 2 / va[kq]).sum(1) * (kq < 27)
            S[:, k] = np.bincount(kv, l, 40) / np.bincount(kv, minlength=40)
        a = S.argmax(1)
    return a
pick = {'none': np.full(40, ONE), 'A': fit('A'), 'B': fit('B')}; men = np.array([sex[v] == 'M' for v in V])
for k in 'AB': print(f"{k}: men {AL[pick[k][men]].mean():.3f} (sd {AL[pick[k][men]].std():.3f})  women {AL[pick[k][~men]].mean():.3f} (sd {AL[pick[k][~men]].std():.3f})", flush=True)
del keep

@njit(cache=True, fastmath=True)
def dtw(a, b):
    n, m, K = a.shape[0], b.shape[0], a.shape[1]; D = np.empty(m); L = np.empty(m)
    for i in range(n):
        pd = pl = 0.
        for j in range(m):
            c = 1.
            for k in range(K): c -= a[i, k] * b[j, k]
            if i == 0: nd, nl = c, 1.
            else:
                bd, bl = D[j], L[j]
                if j > 0:
                    if pd / pl <= bd / bl: bd, bl = pd, pl
                    if D[j - 1] / L[j - 1] < bd / bl: bd, bl = D[j - 1], L[j - 1]
                nd, nl = bd + c, bl + 1
                pd, pl = D[j], L[j]
            D[j], L[j] = nd, nl
    r = 1e9
    for j in range(m): r = min(r, D[j] / L[j])
    return r
def ap(s, y):
    o = np.argsort(s, kind='stable'); y = np.asarray(y)[o]; return (np.cumsum(y) / np.arange(1, len(y) + 1))[y > 0].mean()
good = [t for t in tok if len(t[1]) >= 6 and t[3] - t[2] >= 40]; full = collections.defaultdict(list)
for t in good: full[t[1]].append(t)
sent = {v: np.flatnonzero(who == v) for v in V}; rng = np.random.default_rng(1231); Q = []
for v in V:
    for w in sorted({t[1] for t in good if who[t[0]] == v}):
        has = {k for k in sent[v] if w in W[k]}
        if len(has) < 2: continue
        own = [t for t in full[w] if who[t[0]] == v]; far = [t for t in full[w] if who[t[0]] != v]; ex = own[rng.integers(len(own))]
        Q.append(('same', ex, v, w, ex[0]))
        for z in rng.permutation(len(far))[:3]: Q.append(('other', far[z], v, w, ex[0]))
print(f"{sum(q[0] == 'same' for q in Q)} words with an example of the same voice, {sum(q[0] == 'other' for q in Q)} examples of other voices")
for name, a in pick.items():
    Z = []
    for i, f in enumerate(files):
        vi = V.index(who[i]); c = (cep(spec(sf.read(f, dtype='float32')[0]), BK[a[vi]]) - mean[vi, a[vi]]) / std[vi, a[vi]]; d = delta(c)
        x = np.hstack([c, d, delta(d)]); x = x[:len(x) // 2 * 2].reshape(-1, 2, 39).mean(1); Z.append((x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32))
    R = []
    for kind, e, v, w, skip in Q:
        rest = [k for k in sent[v] if k != skip]; y = np.array([w in W[k] for k in rest]); q = Z[e[0]][e[2] // 2:max(e[3] // 2, e[2] // 2 + 8)]
        s = np.array([dtw(q, Z[k]) for k in rest]); R.append((kind == 'same', sex[who[e[0]]] == sex[v], s[y].min() <= s.min(), ap(s, y), V.index(v)))
    R = np.array(R, float); o = R[R[:, 0] == 0]; n = lambda r: f"{r[:, 2].mean():.2f}"
    pv = np.array([o[o[:, 4] == i, 2].mean() for i in np.unique(o[:, 4])])
    print(f"throat {name:4s}: same voice {n(R[R[:, 0] == 1])} | other voice {n(o)} (same sex {n(o[o[:, 1] == 1])}, other sex {n(o[o[:, 1] == 0])}), average precision {o[:, 3].mean():.2f}, best voice {pv.max():.2f}, worst {pv.min():.2f}   {time.time() - t0:.0f} s", flush=True)
