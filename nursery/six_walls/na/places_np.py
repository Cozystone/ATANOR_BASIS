"""How many places does one table of fixed size hold, laid over one another?  No brain, no torch (12-30 06:00, seat na).  A place = three things with looks of their own (unit vectors of eight numbers) and a fast memory of its own (here 64 numbers by lot, standing for the 10,000).  Every place is lived once, 64 looks, in turn; then every one is asked again by its look.
   plain  the delta rule: what is in view is told what the table did not say
   turned the same, written only along that part of the address which no other place has used (the inverse of the addresses' own overlap, one matrix wide x wide)
   python places_np.py"""
import numpy as np, sys, time
g = np.random.default_rng(1); u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
def cells(d, p): R = u(g.normal(size=(d, 8))); th = np.quantile(u(g.normal(size=(20000, 8))) @ R.T, 1 - p); return lambda look: (lambda h: h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6))(np.maximum(look @ R.T - th, 0).sum(-2))
def run(N, d, p, rule, blur=.05, looks=64, rate=.5, V=64):
    f = cells(d, p); T = u(g.normal(size=(N, 3, 8))); X = g.normal(size=(N, V)); W = np.zeros((V, d)); one = np.zeros(d); P = np.eye(d) * 10.
    see = lambda T_, b: f(u(T_ + g.normal(size=T_.shape) * b))
    for r in range(N):
        for t in range(looks if rule == 'plain' else 16):      # 16 looks a place are enough to see it; the turned rule costs wide x wide a look
            c = see(T[r], blur); e = X[r] - W @ c; e1 = 1 - one @ c
            if rule == 'plain': W += rate * np.outer(e, c); one += rate * e1 * c
            else: Pc = P @ c; k = Pc / max(c @ Pc, 1e-9); W += rate * np.outer(e, k); one += rate * e1 * k; P -= np.outer(Pc, Pc) / (1 + c @ Pc)
    C = see(T, blur); S = C @ W.T; kn = np.clip(C @ one, 0, 1); S_ = S / np.maximum(kn, .05)[:, None]; cs = (S_ * X).sum(1) / np.linalg.norm(S_, axis=1) / np.linalg.norm(X, axis=1); new = see(u(g.normal(size=(300, 3, 8))), blur); kn_ = np.clip(new @ one, 0, 1); q = max(N // 4, 1)
    two = T[g.integers(0, N, 300)].copy(); two[:, 2] = u(g.normal(size=(300, 8))); one_ = two.copy(); one_[:, 1] = u(g.normal(size=(300, 8))); like = lambda z: np.clip(see(z, blur) @ one, 0, 1).mean()
    return cs.mean(), cs[:q].mean(), kn.mean(), kn_.mean(), np.quantile(kn_, .9), like(one_), like(two)
print('wide few rule   places | what comes back is like what was held (1 = the same): all, oldest quarter | known: lived places, places never seen (9 of 10 under), one thing of three known, two of three')
for d, p in ((128, .05), (256, .05), (256, .02), (512, .02), (512, .01)):
    for rule in ('plain', 'turned'):
        for N in (12, 50, 200):
            if rule == 'turned' and d == 512 and N == 200: continue
            t = time.time(); r = run(N, d, p, rule); print(f'{d:4d} {p:.2f} {rule:6s} {N:4d} | %.2f %.2f | %.2f %.2f (%.2f) %.2f %.2f | {time.time() - t:.0f} s' % r, flush=True)
