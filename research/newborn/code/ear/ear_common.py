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
HAM = np.hamming(WIN).astype(np.float32); ALPHA = np.round(np.arange(.82, 1.201, .03), 2)
MB = melbank()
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


import pickle; pickle.dump((X,W,list(who),tok), open('ear_tok.pkl','wb'), protocol=4); print('kept', time.time()-t0)
