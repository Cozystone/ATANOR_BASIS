import os, sys, time; sys.argv = ['judge.py', 'none']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judge as Q, numpy as np, voice as Vo, ear as Ea
try: import numba; Q.dtw = None
except ImportError: numba = None
if numba:
    @numba.njit(cache=False)
    def dtw(a, b):
        n, m = len(a), len(b); C = np.full((n + 1, m + 1), np.inf); C[0, 0] = 0.
        for i in range(1, n + 1):
            for j in range(1, m + 1): C[i, j] = np.sqrt(((a[i - 1] - b[j - 1]) ** 2).sum()) + min(C[i - 1, j], C[i, j - 1], C[i - 1, j - 1])
        return C[n, m] / (n + m)
    Q.dtw = dtw
B2 = [(w, Q.cep(Ea.load(f))) for w, f in Q.G('v2')]; V2 = Q.G('v2'); one = V2[::3]; three = [0, 1, 3]
def near(c, book, among): d = {w: np.sort([Q.dtw(c, b) for k, b in book if k == w])[:3].mean() for w in among}; return min(d, key=d.get)
def score(make, name):
    t = time.time(); C = [(w, Q.cep(make(f))) for w, f in one]; r = lambda book, am: round(float(np.mean([near(c, book, am) == w for w, c in C if w in am])), 2); print(f'{name:34s} other voice, of 12: {r(Q.BOOK, range(12)):.2f}, of 3: {r(Q.BOOK, three):.2f} | the voice she grew up with, of 12: {r(B2, range(12)):.2f}, of 3: {r(B2, three):.2f} | {time.time() - t:.0f}s', flush=True)
if __name__ == '__main__':
    R = [Vo.raw(Ea.load(f)) for _, f in V2]; U, Z = np.mean([r[1] for r in R], 0), float(np.mean([np.linalg.norm(r[0]) for r in R])); score(lambda f: Ea.load(f), 'recordings themselves')
    for p in (120., 200., 300.): th = Vo.Throat(U, Z, pitch=p); score(lambda f: th.sing(Ea.shape(Ea.load(f))), f'sung, pitch {p:.0f}')
