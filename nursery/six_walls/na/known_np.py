"""When the table is over-full, does a place never seen feel known?  (12-30 06:50, seat na; the danger for a long life: every visit is a new room)   No brain.
   a  what scene.py does now: how much of the view lies inside what has been seen (one minus the leverage)
   b  the table also holds what the place LOOKED like, a second picture of the view (64 cells, tuned otherwise, in no order); a place is known in so far as the picture that comes back is like what is seen now"""
import numpy as np, time; u = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); P0, D_ = 100., 256; g = np.random.default_rng(5); R = u(g.normal(size=(D_, 8))); th = np.quantile(u(g.normal(size=(20000, 8))) @ R.T, .98); R2 = u(g.normal(size=(64, 8))); th2 = np.quantile(u(g.normal(size=(20000, 8))) @ R2.T, .90)
code = lambda look: u(np.maximum(look @ R.T - th, 0).sum(-2)); pic = lambda look: u(np.maximum(look @ R2.T - th2, 0).sum(-2) - 0); f = lambda x: '%.2f' % x
def blend(x, c): e = g.normal(size=x.shape); e = u(e - (e * x).sum(-1, keepdims=True) * x); return c * x + np.sqrt(1 - c * c) * e
print('places | what comes back is like what was held there (old quarter) | how known: lived, the same a little otherwise (.99), never seen (9 in 10 under), near .9, one thing of three known | a: leverage   b: picture')
for N in (12, 50, 200, 400, 800):
    T = u(g.normal(size=(N, 3, 8))); X = g.normal(size=(N, 64)); Y = np.concatenate([X, pic(T) * 8], 1); W, P = np.zeros((128, D_)), np.eye(D_) * P0
    for t, y in zip(T, Y): c = code(t); Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(y - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    def ask(V): C = code(V); S = C @ W.T; a = 1 - np.einsum('nd,de,ne->n', C, P, C) / P0; b = (u(S[:, 64:]) * pic(V)).sum(1); return S[:, :64], a, b
    jit, new, near, one = blend(T, .99), u(g.normal(size=(400, 3, 8))), blend(T, .9), u(g.normal(size=(N, 3, 8))); one[:, 0] = T[:, 0]; like = (u(ask(T)[0]) * u(X)).sum(1); lj = (u(ask(jit)[0]) * u(X)).sum(1); row = [ask(v)[1:] for v in (T, jit, new, near, one)]
    print(f'{N:4d} | {f(like.mean())} ({f(like[:N // 4].mean())}), .99: {f(lj.mean())}', *(f' | {nm}: ' + ' '.join(f(r[j].mean()) for r in row[:3]) + f' ({f(np.quantile(row[2][j], .9))}) ' + ' '.join(f(r[j].mean()) for r in row[3:]) for j, nm in enumerate('ab')), flush=True)
