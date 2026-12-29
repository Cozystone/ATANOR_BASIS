"""(12-30 07:35, seat na) Which signs in what comes back tell 'a place I know (seen a little otherwise, one thing changed, one hidden)' from 'a place never seen (of the same things, of new things)'?   No brain.    python company4_np.py SEED REP
   signs: nT, nS = length of the picture that comes back (whole-company cells ; one-thing cells) ; cS = how well the one-thing picture points to what is seen now ; cT the same for the company ; nT / nS = one place or a blend"""
import sys, numpy as np, itertools; SEED, REP = int(sys.argv[1]), int(sys.argv[2]); exec(open('company_np.py', encoding='utf-8').read().split("ADD = {k:")[0])
class Address:
    def __init__(s, form):
        s.C = []
        for q in form.split('+'): k, n, few, w = q.split(':'); s.C.append((Cells(k, int(n), float(few)), float(w)))
        s.n = sum(c.n for c, _ in s.C)
    def __call__(s, L): return u(np.concatenate([w * np.maximum(c.raw(L) - c.th, 0).sum(-2) / (np.linalg.norm(np.maximum(c.raw(REF) - c.th, 0).sum(-2), axis=-1).mean()) for c, w in s.C], -1))
REF = some(3000, 3)
def write_(C, X):
    W, P = np.zeros((X.shape[1], C.shape[1])), np.eye(C.shape[1]) * P0
    for c, x in zip(C, X):
        if c.sum() == 0: continue
        Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(x - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    return W
FORMS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['three:256:.03:1', 'pair:256:.015:1', 'pair:128:.02:1+three:128:.03:1', 'sum:64:.03:.6+pair:96:.02:1+three:96:.03:1']; A_ = {f: Address(f) for f in FORMS}; FT, FS = Cells('three', 96, .05, True), Cells('sum', 64, .05, True)
KINDS = ('again', '.97', '.95', '.9', 'one other', 'one hidden', 'never, same things', 'never, new'); good = {0, 1, 2, 4, 5}; bad = {6, 7}
for form, A in A_.items():
    ROW = []; print('==', form, '| nT nS cS cT nT/nS, middle (lowest tenth .. highest tenth)')
    for K, N in ((0, 12), (0, 50), (0, 200), (6, 12), (8, 30), (12, 30), (12, 100), (20, 200)):
        for r in range(REP if N < 100 else max(1, REP // 4)):
            t, nv = world(K, N); W = write_(A(t), np.concatenate([FT(t), FS(t)], 1)); new = u(g.normal(size=(60, 3, 8))); j = g.integers(0, 3, N); oth, hid = t.copy(), t.copy(); oth[np.arange(N), j] = u(g.normal(size=(N, 8))); hid[np.arange(N), j] = 0
            for k, L in enumerate((t, jit(t, .97), jit(t, .95), jit(t, .9), oth, hid, nv, new)):
                if len(L) == 0: continue
                S = A(L) @ W.T; T, s_ = S[:, :96], S[:, 96:]; nT, nS = np.linalg.norm(T, axis=1), np.linalg.norm(s_, axis=1); cS, cT = (s_ * FS(L)).sum(1) / np.maximum(nS, 1e-6), (T * FT(L)).sum(1) / np.maximum(nT, 1e-6); ROW.append(np.stack([np.full(len(L), k), np.full(len(L), N), np.full(len(L), K), nT, nS, cS, cT, nT / np.maximum(nS, 1e-6)], 1))
    R = np.concatenate(ROW)
    for Ns, name in (((12,), '12 places'), ((30, 50), '30, 50 places'), ((100, 200), '100, 200 places')):
        for k, nm in enumerate(KINDS): x = R[(R[:, 0] == k) & np.isin(R[:, 1], Ns)][:, 3:]; print(f'   {name:16s}{nm:20s}', ' | '.join('%.2f (%.2f .. %.2f)' % tuple(np.quantile(x[:, q], (.5, .1, .9))) for q in range(5)), flush=True)
    # how well can they be told apart at all: a straight line over the signs (logistic, all worlds together), and by single products
    y = np.isin(R[:, 0], list(good)) * 1.; use = np.isin(R[:, 0], list(good | bad)); X = np.log(np.clip(R[:, 3:], .02, 3)); X = np.concatenate([X, np.ones((len(X), 1))], 1); w = np.zeros(X.shape[1]); wt = np.where(y > 0, .5 / y[use].sum(), .5 / (1 - y[use]).sum())
    for _ in range(300): p = 1 / (1 + np.exp(-X[use] @ w)); G_ = X[use].T @ ((p - y[use]) * wt[use]) + 1e-5 * w; H_ = (X[use] * (p * (1 - p) * wt[use])[:, None]).T @ X[use] + 1e-5 * np.eye(len(w)); w -= np.linalg.solve(H_, G_)
    p = 1 / (1 + np.exp(-X @ w)); print('   line over log signs:', dict(zip('nT nS cS cT purity one'.split(), [round(float(a), 1) for a in w])), '| taken for known:', ' '.join(f'{nm} {p[R[:, 0] == k].mean():.2f}' for k, nm in enumerate(KINDS)))
    for nm_, sc in (('nT*cS', R[:, 3] * R[:, 5]), ('nS*cS', R[:, 4] * R[:, 5]), ('nT*cT', R[:, 3] * R[:, 6]), ('nT*cS*purity', R[:, 3] * R[:, 5] * R[:, 7])): th = np.quantile(sc[np.isin(R[:, 0], list(bad))], .9); print(f'   by {nm_:13s} with one never-seen in ten called back:', ' '.join(f'{nm} {(sc[R[:, 0] == k] > th).mean():.2f}' for k, nm in enumerate(KINDS)), '| at %.2f' % th, flush=True)
