"""(12-30 08:10, seat na) Fifth make: how wide, how stiff.   python company7_np.py SEED REP
   address pair+three ; one-thing picture (64) says whether it is known ; what comes back is divided by the length of that picture.
   like what was held x called back: again .97 .95 .9 | one of three another, one hidden || called back though never seen: shares ONE thing with a known place, made of the same few things, all new"""
import sys, numpy as np, itertools; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); exec(open('company4_np.py', encoding='utf-8').read().split("FORMS = sys.argv")[0].split('SEED, REP = int(sys.argv[1]), int(sys.argv[2]);')[1].lstrip())
FORMS = ['pair:128:.02:1+three:128:.03:1', 'pair:256:.02:1+three:256:.03:1', 'pair:256:.01:1+three:256:.015:1', 'pair:512:.02:1+three:512:.03:1']; A_ = {f: Address(f) for f in FORMS}; F = Cells('sum', 64, .05, True); hill = lambda k, h, p: np.clip(k, 0, 1) ** p / (np.clip(k, 0, 1) ** p + h ** p)
def write_(C, X, P0):
    W, P = np.zeros((X.shape[1], C.shape[1])), np.eye(C.shape[1]) * P0
    for c, x in zip(C, X):
        if c.sum() == 0: continue
        Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(x - W @ c, Pc / l) * min(l, 1); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    return W
def ridge(C, X, lam): return X.T @ np.linalg.solve(C @ C.T + lam * np.eye(len(C)), C)
def home(N, two):
    t = u(g.normal(size=(N, 3, 8)))
    for r in range(1, 5): t[r, 0] = t[0, (r - 1) % 3]; t[r, 1] = t[0, r % 3] if two else t[r, 1]
    return t, np.zeros((0, 3, 8))
for name, make in ([(f"{N} of {K if K else 'own'}", (lambda K=K, N=N: world(K, N))) for K, N in ((0, 12), (0, 50), (0, 200), (6, 12), (12, 30), (20, 200))] + [('50, home shares two', lambda: home(50, True))]):
    for form, A in A_.items():
        for lam in (0, .1, .3):
            out, hm = [], []
            for r in range(REP if '200' not in name else max(1, REP // 4)):
                t, nv = make(); N = len(t); X = g.normal(size=(N, 64)); Y = np.concatenate([X, F(t)], 1); C = A(t); W = write_(C, Y, 100.) if lam == 0 else ridge(C, Y, lam).reshape(Y.shape[1], -1)
                new = u(g.normal(size=(60, 3, 8))); j = g.integers(0, 3, N); oth, hid, one = t.copy(), t.copy(), u(g.normal(size=t.shape)); i_ = np.arange(N); oth[i_, j] = u(g.normal(size=(N, 8))); hid[i_, j] = 0; one[i_, j] = t[i_, j]
                def ask(L): S = A(L) @ W.T; p = S[:, 64:]; n_ = np.linalg.norm(p, axis=1); return S[:, :64] / np.maximum(n_, .25)[:, None], hill((p * F(L)).sum(1) / np.maximum(n_, 1e-6), .5, 6)
                cs = lambda S: (S * X).sum(1) / np.maximum(np.linalg.norm(S, axis=1) * np.linalg.norm(X, axis=1), 1e-9); q = [ask(L) for L in (t, jit(t, .97), jit(t, .95), jit(t, .9), oth, hid)]; like = [cs(a) * k for a, k in q]; m_ = lambda L: ask(L)[1].mean() if len(L) else np.nan
                out.append([x.mean() for x in like] + [m_(one), m_(nv), m_(new)]); hm.append([like[k][0] for k in (4, 5)])
            m, h = np.nanmean(np.array(out), 0), np.mean(hm, 0); print(f'{name:20s}{form:34s} ridge {lam:3.1f} | ' + ' '.join('%.2f' % x for x in m[:4]) + ' | ' + ' '.join('%.2f' % x for x in m[4:6]) + ' || ' + ' '.join('%.2f' % x for x in m[6:]) + (' | home itself, changed, hidden: %.2f %.2f' % tuple(h) if 'home' in name else ''), flush=True)
print('how like the view just before the view now is, same things seen with a little noise (code pair+three 256 ; one-thing picture):'); t = some(400, 3); A = A_[FORMS[0]]
for c in (.995, .99, .97, .95, .9): a, b = jit(t, c ** .5), jit(t, c ** .5); print('   looks alike %.3f: code %.2f (lowest tenth %.2f), picture %.2f (%.2f)' % (c, (A(a) * A(b)).sum(1).mean(), np.quantile((A(a) * A(b)).sum(1), .1), (F(a) * F(b)).sum(1).mean(), np.quantile((F(a) * F(b)).sum(1), .1)))
