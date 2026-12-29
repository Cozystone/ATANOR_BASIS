"""(12-30 07:20, seat na) After two breaks of the scene table: 가's (rooms made of the same things are not told apart, and rooms never seen are 'known') and the life seat's (home with one thing of three changed or hidden comes back only by half).   Without a brain.      python company3_np.py SEED REP
   The address: PAIR cells (two things together) and THREE cells (the whole company) side by side, W in all.   Beside what was held the table keeps the picture (three cells) and the number 1.   What comes back is a blend of places, sum of a_r x (what was held at r):
      amount = what became of the 1 = the sum of the a_r         purity = (length of the picture that comes back) / amount: 1 for one place alone, 1 / root m for m places mixed (pictures of different companies lie at right angles)   -> 'does this look like ONE place I know, more than like any other', no list, no counting of places
      called back = hill(amount, HALF_A) x hill(purity, HALF_P), and what comes back is divided by the amount
   columns: like what was held: again, .97, one other, one hidden | called back: again .99 .97 .95 .9 | one of three is another, one hidden | never seen: two of three from ONE known room, of the same few things, all new"""
import sys, numpy as np, itertools; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); exec(open('company_np.py', encoding='utf-8').read().split("ADD = {k:")[0]); FORM = [x for x in (sys.argv[3] if len(sys.argv) > 3 else 'pair:256,three:256,mix:128:128,mix:160:96,mix:96:160').split(',')]
hill = lambda k, h, p=6: np.maximum(k, 0) ** p / (np.maximum(k, 0) ** p + h ** p); HA, HP = .2, .72
class Address:
    def __init__(s, form): k, *n = form.split(':'); s.C = [Cells(q, int(m), .015) for q, m in ((k, n[0]),)] if k != 'mix' else [Cells('pair', int(n[0]), .015), Cells('three', int(n[1]), .015)]; s.n = sum(c.n for c in s.C)
    def __call__(s, L): return u(np.concatenate([np.maximum(c.raw(L) - c.th, 0).sum(-2) / np.sqrt(c.n) * (1. if c.k == 'pair' else 1.4) for c in s.C], -1))
def write_(C, X):
    W, P = np.zeros((X.shape[1], C.shape[1])), np.eye(C.shape[1]) * P0
    for c, x in zip(C, X):
        if c.sum() == 0: continue
        Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(x - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    return W
A_ = {f: Address(f) for f in FORM}; F = Cells('three', 64, .05, True); print(f'seed {SEED}, {REP} worlds each, half points amount {HA} purity {HP}')
for K, N in ((0, 12), (0, 50), (0, 200), (0, 400), (6, 12), (6, 16), (8, 12), (8, 30), (12, 30), (12, 100), (20, 200)):
    for form, A in A_.items():
        out = []; am = []
        for r in range(REP if N < 100 else max(1, REP // 4)):
            t, nv = world(K, N); X = g.normal(size=(N, 64)); W = write_(A(t), np.concatenate([X, F(t), np.ones((N, 1))], 1)); new = u(g.normal(size=(60, 3, 8))); j = g.integers(0, 3, N); oth, hid = t.copy(), t.copy(); oth[np.arange(N), j] = u(g.normal(size=(N, 8))); hid[np.arange(N), j] = 0
            def ask(L): S = A(L) @ W.T; a = S[:, -1]; n_ = np.linalg.norm(S[:, 64:-1], axis=1); r_ = n_ / np.maximum(np.abs(a), 1e-6); pu = np.minimum(r_, 1 / np.maximum(r_, 1e-6)); return S[:, :64] / np.maximum(a, .1)[:, None], hill(a, HA) * hill(pu, HP), a, pu
            c = lambda S: ((S * X).sum(1) / np.maximum(np.linalg.norm(S, axis=1) * np.linalg.norm(X, axis=1), 1e-9)).mean(); q = [ask(L) for L in (t, jit(t, .99), jit(t, .97), jit(t, .95), jit(t, .9), oth, hid)]; m_ = lambda L: ask(L)[1].mean() if len(L) else np.nan; out.append([c(q[0][0]), c(q[2][0]), c(q[5][0]), c(q[6][0])] + [x[1].mean() for x in q] + [m_(nv), m_(new)]); nn = ask(nv) if len(nv) else ask(new); am.append([q[0][2].mean(), q[0][3].mean(), q[2][2].mean(), q[2][3].mean(), q[5][2].mean(), q[5][3].mean(), nn[2].mean(), nn[3].mean(), ask(new)[2].mean(), ask(new)[3].mean()])
        m, b = np.nanmean(np.array(out), 0), np.nanmean(np.array(am), 0); print(f"{N:3d} rooms of {K if K else 'own'} things".ljust(23), f'{form:12s}| ' + ' '.join('%.2f' % x for x in m[:4]) + ' | ' + ' '.join('%.2f' % x for x in m[4:9]) + ' | ' + ' '.join('%.2f' % x for x in m[9:11]) + ' | ' + ' '.join('%.2f' % x for x in m[11:]) + '   (amount, purity: again %.2f %.2f, .97 %.2f %.2f, one other %.2f %.2f, never/same things %.2f %.2f, new %.2f %.2f)' % tuple(b), flush=True)
