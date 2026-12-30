"""price_ear_top.py : how far can a LINEAR ear go on words and people never met?  (what is the same word is pressed flat: within-word spread whitened, all living words at once ; a ruler, no part of her)"""
import sys, numpy as np; r = np.random.RandomState(5); un = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
Z = np.load('WORK/maker/ear/voices_one.npz'); ok = Z['ok']; X = Z['shape'][ok].astype(np.float64); W, P = Z['word'][ok], Z['who'][ok]; EW, EP = Z['exam_words'], Z['exam_people']; live = ~np.isin(W, EW) & ~np.isin(P, EP); ex = np.isin(W, EW) & np.isin(P, EP); mu, sd = X[live].mean(0), X[live].std(0)
def exam(F, K, G=4000):
    ws = [w for w in np.unique(W[ex])]; pool = {w: np.where(ex & (W == w))[0] for w in ws}; h = 0
    for _ in range(G): w = r.choice(ws, K, False); a = np.array([r.choice(pool[q]) for q in w]); j = r.randint(K); c = r.choice(pool[w[j]]); h += (F[a] @ F[c]).argmax() == j
    return h / G
for nm, Y in (('raw', un(X - mu)), ('flat', un((X - mu) / sd))):
    print(nm, 'as born: three %.3f six %.3f' % (exam(Y, 3), exam(Y, 6)), flush=True); L = Y[live]; w = W[live]; M = np.stack([L[w == q].mean(0) for q in np.unique(w)]); R = np.concatenate([L[w == q] - L[w == q].mean(0) for q in np.unique(w)]); C = R.T @ R / len(R); v, U = np.linalg.eigh(C)
    for lam in (.001, .003, .01, .03, .1, .3): T = U @ np.diag((v + lam * v.max()) ** -.5) @ U.T; F = un(Y @ T); print(f'   within-word spread pressed, floor {lam:g}: three %.3f six %.3f' % (exam(F, 3), exam(F, 6)), flush=True)
z = un(Z['z'][ok]); print("the maker's eight numbers: three %.3f six %.3f" % (exam(z, 3), exam(z, 6)))
