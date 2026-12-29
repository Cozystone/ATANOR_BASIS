"""(12-30 07:15, seat na) After 가's break of the scene table (ga_wall3/scene_np.py): rooms that share their things.  Without a brain: which ADDRESS tells apart rooms made of few things, and which PICTURE says truly 'I know this place'?   python company_np.py SEED REP
   address (256 cells)   sum: every cell answers to one thing, summed over the things (my fourth make)   pair: to two things together (가's mend)   three: to the whole company, a product of three random looks, summed over the orders
   picture               what the table gives back of how the place looked: old = 64 cells, one thing each (fourth make) ; or cells of the same kinds
   known                 (how much of the picture comes back) x (how well it points the same way), to a power: the power is chosen so that a place seen again exactly but a little otherwise (cosine .97 a thing) keeps the half or more
   columns: the right room (what was held is most like the right one) | known: seen again | .99 | .97 | .95 | near .9 | one thing of three is another | never seen, of the same things | never seen, new things"""
import numpy as np, sys, itertools, time; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); g = np.random.default_rng(SEED); u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); W_, P0 = 256, 100.; c0 = np.random.default_rng(5); some = lambda k, n=1: u(c0.normal(size=(k, n, 8)))
PERM2, PERM3 = [(a, b) for a in range(3) for b in range(3) if a != b], list(itertools.permutations(range(3)))
class Cells:
    def __init__(s, kind, n, few, centre=False):
        s.k, s.n, s.few = kind, n, few; s.R = [u(c0.normal(size=(n, 8))) for _ in range({'sum': 1, 'pair': 2, 'three': 3}[kind])]; s.th, s.m = 0., 0.; ref = some(6000, 3); raw = s.raw(ref); s.th = np.quantile(raw, 1 - few, axis=(0, 1)); s.m = np.maximum(raw - s.th, 0).sum(1).mean(0) if centre else 0.
    def raw(s, L):      # looks .. 3 8 -> .. orders cells
        d = [L @ R.T for R in s.R]
        if s.k == 'sum': return d[0]
        if s.k == 'pair': return np.stack([d[0][..., a, :] * d[1][..., b, :] for a, b in PERM2], -2)
        return np.stack([d[0][..., a, :] * d[1][..., b, :] * d[2][..., c, :] for a, b, c in PERM3], -2)
    def __call__(s, L): return u(np.maximum(s.raw(L) - s.th, 0).sum(-2) - s.m)
def write(C, X):
    W, P = np.zeros((X.shape[1], W_)), np.eye(W_) * P0
    for c, x in zip(C, X): Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(x - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    return W
def jit(T, c): e = g.normal(size=T.shape); e = u(e - (e * T).sum(-1, keepdims=True) * T); return c * T + np.sqrt(1 - c * c) * e
cos = lambda S, X: (S @ X.T) / np.maximum(np.linalg.norm(S, axis=-1)[:, None] * np.linalg.norm(X, axis=-1)[None], 1e-9)
def world(K, N):
    if K == 0: t = u(g.normal(size=(N, 3, 8))); return t, np.zeros((0, 3, 8))
    th = u(g.normal(size=(K, 8))); tr = np.array(list(itertools.combinations(range(K), 3))); tr = tr[g.permutation(len(tr))]; return th[tr[:N]], th[tr[N:N + 60]]
ADD = {k: Cells(k, W_, f) for k, f in (('sum', .02), ('pair', .01), ('three', .01))}; ADD['three3'] = Cells('three', W_, .03); ADD['pair3'] = Cells('pair', W_, .03)
PIC = {'old': Cells('sum', 64, .03, True), 'pair': Cells('pair', 128, .05, True), 'three': Cells('three', 128, .05, True), 'three.1': Cells('three', 128, .15, True)}
if __name__ == '__main__':
    print(f'seed {SEED}, {REP} worlds each | world, address, picture | right room: exactly, .97 | known (before the power): again .99 .97 .95 near.9 | one thing other | never seen of the same things | new things')
    for K, N in ((0, 12), (0, 50), (0, 200), (6, 12), (8, 30), (12, 30), (12, 100), (20, 200)):
        for a, A in ADD.items():
            for p, F in PIC.items():
                if (a, p) not in (('sum', 'old'), ('pair', 'old'), ('pair', 'pair'), ('pair', 'three'), ('pair3', 'three'), ('three', 'three'), ('three', 'three.1'), ('three3', 'three'), ('three3', 'three.1'), ('three3', 'old')): continue
                out = []
                for r in range(REP if N < 100 else max(1, REP // 4)):
                    t, nv = world(K, N); X = g.normal(size=(N, 64)); W = write(A(t), np.concatenate([X, F(t)], 1)); new = u(g.normal(size=(60, 3, 8))); oth = t.copy(); oth[np.arange(N), g.integers(0, 3, N)] = u(g.normal(size=(N, 8)))
                    def ask(L): S = A(L) @ W.T; pic = S[:, 64:]; f = F(L); d = (pic * f).sum(1); return S[:, :64], np.clip(d, 0, 1) * np.clip(d / np.maximum(np.linalg.norm(pic, axis=1), 1e-6), 0, 1)
                    hit = lambda L: (cos(ask(L)[0], X).argmax(1) == np.arange(N)).mean(); out.append([hit(t), hit(jit(t, .97))] + [ask(L)[1].mean() if len(L) else np.nan for L in (t, jit(t, .99), jit(t, .97), jit(t, .95), jit(t, .9), oth, nv, new)])
                m = np.nanmean(np.array(out), 0) if np.array(out).size else []; print(f"{N:3d} rooms of {K if K else 'own'} things".ljust(24), f'{a:7s}{p:8s}| {m[0]:.2f} {m[1]:.2f} | ' + ' '.join('%.2f' % x for x in m[2:7]) + ' | ' + ' | '.join('%.2f' % x for x in m[7:]), flush=True)
