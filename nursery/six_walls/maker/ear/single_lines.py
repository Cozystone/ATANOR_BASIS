"""seat maker, 12-30 05:30: can straight lines be LEARNT by the ear's own rule (what goes with one thing is one word: keep what stays when somebody else says it, drop what changes with the mouth)?  Same questions as single.py: words nobody cut, people never heard."""
import numpy as np, single as S, sys, time; E = S.E; HERE = S.HERE; t0 = time.time()
Z = np.load('D:/ATANOR-experiments/fetched/speech_commands_v2/single_words.npz'); wav, who, what, words = Z['sound'], Z['who'], Z['what'], Z['words']; n = len(wav); P, L, D = np.zeros((n, 99, 24), np.float32), np.zeros(n, int), np.zeros((n, 128))
for j in range(n): x = wav[j] / 32768.; a, b = S.alone(x); x = x[a:b]; x = x if len(x) >= 2000 else np.pad(x, (0, 2000 - len(x))); q = S.picture(x); L[j] = min(len(q), 99); P[j, :L[j]] = q[:99]; y = E.shape(wav[j] / 32768.); D[j] = 0 if y is None else y
X = S.lay(P, L).reshape(n, -1); Q, V = np.load(HERE + 'pictures.npz'), np.load(HERE + 'words.npz'); W, WHO, good, names = Q['word'], Q['who'], Q['good'], Q['names']; often = np.bincount(W, minlength=len(names)); ex = np.isin(W, [w for w in np.argsort(-good) if often[w] >= 20][:24]); quiet = np.isin(WHO, np.random.default_rng(4).permutation(np.unique(WHO))[:14]); ok = np.where(~ex & ~quiet)[0]; R = S.lay(Q['P'][ok], Q['L'][ok]).reshape(len(ok), -1); Rw, Rp = W[ok], WHO[ok]; RD = np.zeros((len(ok), 128)); wv, wn = V['wav'], V['n']
for i, j in enumerate(ok): y = E.shape(wv[j, :max(wn[j], 2000)] / 32768.); RD[i] = 0 if y is None else y
print('ready', round(time.time() - t0), 's', flush=True); r = np.random.default_rng(2); T = []; at = {(a, b): i for i, (a, b) in enumerate(zip(what, who))}
while len(T) < 20000: a = r.permutation(35)[:3]; p = r.permutation(160)[:4]; k = [(a[0], p[0]), (a[1], p[1]), (a[2], p[2]), (a[0], p[3])]; all(x in at for x in k) and T.append([at[x] for x in k])
T = np.array(T)
def tell(name, z): z = S.unit(z); v = np.stack([(z[T[:, 3]] * z[T[:, k]]).sum(1) for k in range(3)], 1); h = v[:, 0] > v[:, 1:].max(1); print(f'{name:66s} {h.mean():.3f}', flush=True); return h.mean()
def pca(A, k, white=True): mu = A.mean(0); val, vec = np.linalg.eigh(np.cov((A - mu).T)); return lambda x: (x - mu) @ vec[:, -k:] / (np.sqrt(val[-k:]) if white else 1)
def kept(A, w, k, shrink, white=True):      # lines along which different words differ most for how little one word changes from mouth to mouth
    mu = A.mean(0); C = A - mu; tot = np.cov(C.T); u_, inv = np.unique(w, return_inverse=True); M = np.stack([C[inv == x].mean(0) for x in range(len(u_))]); g = np.bincount(inv)[inv] > 1; d = (C - M[inv])[g]; In = d.T @ d / max(1, g.sum() - len(set(w[g]))); s = np.trace(In) / len(In); In = (1 - shrink) * In + shrink * s * np.eye(len(In)); val, vec = np.linalg.eigh(In); half = vec / np.sqrt(val); v2, u = np.linalg.eigh(half.T @ tot @ half); B = half @ u[:, -k:]; return lambda x: (x - mu) @ B / (np.sqrt(np.maximum(v2[-k:], 1e-9)) if white else 1)
for tag, A, Y in (('picture 576', R, X), ('december 128', RD, D)):
    tell(f'{tag}: as it is', Y - A.mean(0)); [tell(f'{tag}: {k} straight lines, evened', pca(A, k)(Y)) for k in (8, 16)]; tell(f'{tag}: 8 straight lines, not evened', pca(A, 8, False)(Y))
    for k in (8, 12, 16, 32):
        for sh in (.1, .3, .6): tell(f'{tag}: {k} lines learnt by the rule, smoothing {sh}', kept(A, Rw, k, sh)(Y))
    tell(f'{tag}: 8 lines learnt by the rule, smoothing .3, not evened', kept(A, Rw, 8, .3, False)(Y))
