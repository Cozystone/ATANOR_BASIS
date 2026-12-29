"""known_np.py, the picture made better (12-30 06:55, seat na): centred, more cells, and how much of it comes back (not only which way it points)"""
import numpy as np; u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); P0, D_ = 100., 256; g = np.random.default_rng(5); R = u(g.normal(size=(D_, 8))); S0 = u(g.normal(size=(20000, 8))); th = np.quantile(S0 @ R.T, .98); f = lambda x: '%.2f' % x
code = lambda look: u(np.maximum(look @ R.T - th, 0).sum(-2))
def picture(m, q, seed=9):
    r = np.random.default_rng(seed); R2 = u(r.normal(size=(m, 8))); t2 = np.quantile(S0 @ R2.T, 1 - q); mu = np.maximum(S0 @ R2.T - t2, 0).mean(0); return lambda look: u((np.maximum(look @ R2.T - t2, 0) - mu).sum(-2))
def blend(x, c): e = g.normal(size=x.shape); e = u(e - (e * x).sum(-1, keepdims=True) * x); return c * x + np.sqrt(1 - c * c) * e
print('places, picture (cells, tuning) | known by how much of the picture comes back: lived (1 in 10 under), a little otherwise (.99), never seen (9 in 10 under), near .9, one thing of three known | by which way it points: the same')
for N in (12, 50, 200, 400, 800):
    T = u(g.normal(size=(N, 3, 8))); jit, new, near, one = blend(T, .99), u(g.normal(size=(400, 3, 8))), blend(T, .9), u(g.normal(size=(N, 3, 8))); one[:, 0] = T[:, 0]
    for m, q in ((64, .10), (64, .03), (128, .05)):
        pic = picture(m, q); Y = pic(T); W, P = np.zeros((m, D_)), np.eye(D_) * P0
        for t, y in zip(T, Y): c = code(t); Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(y - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
        ask = lambda V: ((code(V) @ W.T * pic(V)).sum(1), (u(code(V) @ W.T) * pic(V)).sum(1)); row = [ask(v) for v in (T, jit, new, near, one)]
        print(f'{N:4d} {m:3d} {q:.2f}', *(f' | {f(row[0][j].mean())} ({f(np.quantile(row[0][j], .1))}) {f(row[1][j].mean())} {f(row[2][j].mean())} ({f(np.quantile(row[2][j], .9))}) {f(row[3][j].mean())} {f(row[4][j].mean())}' for j in (0, 1)), flush=True)
