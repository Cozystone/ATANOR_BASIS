"""places_np.py, second try (12-30 06:05): the table is written only along the part of an address no other place has used (turned), and what counts as KNOWN is how much of the view lies inside what has been seen before (one minus the leverage), not a sum that every place shares.  Also: 64 looks a place; and places that share one or two of their three things with another place, and hold another memory."""
import numpy as np, sys, time
g = np.random.default_rng(1); u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); P0 = 10.
def cells(d, p): R = u(g.normal(size=(d, 8))); th = np.quantile(u(g.normal(size=(20000, 8))) @ R.T, 1 - p); return lambda look: (lambda h: h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6))(np.maximum(look @ R.T - th, 0).sum(-2))
def run(N, d, p, blur=.05, looks=32, rate=.5, V=64, share=0):
    f = cells(d, p); T = u(g.normal(size=(N, 3, 8))); X = g.normal(size=(N, V)); W = np.zeros((V, d)); P = np.eye(d) * P0
    if share: T[1::2, :share] = T[0::2, :share][:len(T[1::2])]      # every second place shares its first things with the one before
    see = lambda T_, b: f(u(T_ + g.normal(size=T_.shape) * b))
    lev = lambda C: 1 - np.einsum('nd,de,ne->n', C, P, C) / P0
    for r in range(N):
        for t in range(looks):
            c = see(T[r], blur); Pc = P @ c; l = c @ Pc; W += rate * np.outer(X[r] - W @ c, Pc / max(l, 1e-9)); P -= np.outer(Pc, Pc) / (1 + l) * (l / P0)
    C = see(T, blur); S = C @ W.T; cs = (S * X).sum(1) / np.linalg.norm(S, axis=1) / np.linalg.norm(X, axis=1); size = np.linalg.norm(S, axis=1).mean() / np.linalg.norm(X, axis=1).mean(); new = lev(see(u(g.normal(size=(300, 3, 8))), blur)); q = max(N // 4, 1)
    two = T[g.integers(0, N, 300)].copy(); two[:, 2] = u(g.normal(size=(300, 8))); one_ = two.copy(); one_[:, 1] = u(g.normal(size=(300, 8)))
    return cs.mean(), cs[:q].mean(), size, lev(C).mean(), np.quantile(lev(C), .1), new.mean(), np.quantile(new, .9), lev(see(one_, blur)).mean(), lev(see(two, blur)).mean()
print('wide few  share places | what comes back is like what was held: all, oldest quarter, its size | known: lived (9 of 10 over), never seen (9 of 10 under), one thing of three known, two of three')
for d, p in ((128, .03), (256, .02), (256, .01), (512, .01)):
    for share, N in ((0, 12), (0, 50), (0, 200), (1, 12), (2, 12), (2, 50)):
        if d == 512 and N == 200: continue
        t = time.time(); r = run(N, d, p, share=share); print(f'{d:4d} {p:.2f}  {share}  {N:4d} | %.2f %.2f %.2f | %.2f (%.2f) %.2f (%.2f) %.2f %.2f | {time.time() - t:.0f} s' % r, flush=True)
