"""(12-30 07:45, seat na) The fifth make of the scene table, without a brain: address = cells for one thing, for two together, for the whole company, side by side (256 in all) ; known = how well the one-thing picture that comes back points to what is seen now (two of three things of ONE place are enough: a home with one thing changed or hidden), to the power of a hill ; what comes back is divided by the length of that picture.     python company5_np.py SEED REP [FORMS]
   columns: like what was held x called back: again, .97, .95, one other, one hidden | called back: again .97 .95 .9 | one of three another, one hidden | never seen: of the same few things, all new"""
import sys, numpy as np, itertools; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); exec(open('company4_np.py', encoding='utf-8').read().split("FORMS = sys.argv")[0].split('SEED, REP = int(sys.argv[1]), int(sys.argv[2]);')[1].lstrip()); HALF, POW = .5, 6
FORMS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['sum:64:.03:.6+pair:96:.02:1+three:96:.03:1', 'pair:128:.02:1+three:128:.03:1', 'three:256:.03:1', 'sum:32:.03:.5+pair:64:.02:.8+three:160:.03:1']; A_ = {f: Address(f) for f in FORMS}; FS = {(f, z): Cells('sum', z, f, True) for f, z in ((.05, 64),)}
hill = lambda k: np.clip(k, 0, 1) ** POW / (np.clip(k, 0, 1) ** POW + HALF ** POW)
def home(N, two):      # a home of three things ; four rooms that hold home's things too (one of them each, or two) ; the rest of their own things
    t = u(g.normal(size=(N, 3, 8)))
    for r in range(1, 5): t[r, 0] = t[0, (r - 1) % 3]; t[r, 1] = t[0, r % 3] if two else t[r, 1]
    return t, np.zeros((0, 3, 8))
for name, make in ([(f"{N} rooms of {K if K else 'own'} things", (lambda K=K, N=N: world(K, N))) for K, N in ((0, 12), (0, 50), (0, 200), (0, 400), (6, 12), (8, 30), (12, 30), (12, 100), (20, 200))] + [('12, home shares one', lambda: home(12, False)), ('12, home shares two', lambda: home(12, True)), ('50, home shares two', lambda: home(50, True))]):
    for form, A in A_.items():
        for z, F in FS.items():
            out, hm = [], []
            for r in range(REP if 'home' not in name else 3 * REP):
                t, nv = make(); N = len(t); 
                if N >= 100 and r >= max(1, REP // 4): break
                X = g.normal(size=(N, 64)); W = write_(A(t), np.concatenate([X, F(t)], 1)); new = u(g.normal(size=(60, 3, 8))); j = g.integers(0, 3, N); oth, hid = t.copy(), t.copy(); oth[np.arange(N), j] = u(g.normal(size=(N, 8))); hid[np.arange(N), j] = 0
                def ask(L): S = A(L) @ W.T; p = S[:, 64:]; n_ = np.linalg.norm(p, axis=1); return S[:, :64] / np.maximum(n_, .25)[:, None], hill((p * F(L)).sum(1) / np.maximum(n_, 1e-6))
                q = [ask(L) for L in (t, jit(t, .97), jit(t, .95), jit(t, .9), oth, hid)]; cs = lambda S: (S * X).sum(1) / np.maximum(np.linalg.norm(S, axis=1) * np.linalg.norm(X, axis=1), 1e-9)
                like = [cs(q[k][0]) * q[k][1] for k in (0, 1, 2, 4, 5)]; m_ = lambda L: ask(L)[1].mean() if len(L) else np.nan; out.append([x.mean() for x in like] + [q[k][1].mean() for k in range(6)] + [m_(nv), m_(new)]); hm.append([x[0] for x in like])
            m, h = np.nanmean(np.array(out), 0), np.mean(hm, 0); print(f'{name:24s}{form:44s}| ' + ' '.join('%.2f' % x for x in m[:5]) + ' | ' + ' '.join('%.2f' % x for x in m[5:9]) + ' | ' + ' '.join('%.2f' % x for x in m[9:11]) + ' | ' + ' '.join('%.2f' % x for x in m[11:]) + (' | the home itself: ' + ' '.join('%.2f' % x for x in h) if 'home' in name else ''), flush=True)
