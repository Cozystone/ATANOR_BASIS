"""Are the three sentences for the founder true of the table in scene.py?  (12-30 06:35, seat na)   No brain: a place is three things (unit looks of eight), what is held there is 64 numbers by lot; written once, on leaving, as scene.py does (P0 100).
   1 it never grows   2 no place has a spot of its own: how many cells a place lights, how many other places light the same cell, and what is lost when a tenth, a quarter of the cells die (a memory of slots would lose whole places)   3 when it is over-full, the oldest fade first"""
import numpy as np; g = np.random.default_rng(4); u = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); P0, D_ = 100., 256; R = u(g.normal(size=(D_, 8))); th = np.quantile(u(g.normal(size=(20000, 8))) @ R.T, .98)
def code(look, dead=None): h = np.maximum(look @ R.T - th, 0).sum(-2); h = h if dead is None else h * ~dead; return h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-6)
def write(T, X):
    W, P = np.zeros((X.shape[1], D_)), np.eye(D_) * P0
    for t, x in zip(T, X): c = code(t); Pc = P @ c; l = max(c @ Pc, 1e-6); W += np.outer(x - W @ c, Pc / l); P -= np.outer(Pc, Pc) * max(l - 1, 0) / l ** 2
    return W, P
cos = lambda S, X: (S * X).sum(1) / np.maximum(np.linalg.norm(S, axis=1) * np.linalg.norm(X, axis=1), 1e-9)
print('places | cells a place lights, other places on the same cell, places that share no cell with any other | like what was held: all, by age from oldest to newest quarter | the same places seen again a little otherwise (cosine .99) | a tenth of the cells dead: all, the worst place in ten; a quarter dead: all, the worst in ten, places wholly lost | size')
for N in (12, 50, 200, 400, 800):
    T, X = u(g.normal(size=(N, 3, 8))), g.normal(size=(N, 64)); W, P = write(T, X); C = code(T); on = C > 0; many = on.sum(0); alone = (((on.astype(int) @ on.T.astype(int)) > 0).sum(1) == 1).mean(); S = cos(C @ W.T, X); q = np.array_split(S, 4); B = cos(code(u(T + g.normal(size=T.shape) * .05)) @ W.T, X); out = []
    for share in (.1, .25): dead = g.random(D_) < share; Sd = cos(code(T, dead) @ np.where(dead, 0, W).T, X); out += [Sd.mean(), np.quantile(Sd, .1), (Sd < .2).mean()]
    print(f'{N:4d} | {on.sum(1).mean():.1f} {np.mean([(many[o] - 1).mean() for o in on]):.1f} {alone:.2f} | {S.mean():.2f}   ' + ' '.join('%.2f' % x.mean() for x in q) + f' | {B.mean():.2f} | {out[0]:.2f} {out[1]:.2f} ; {out[3]:.2f} {out[4]:.2f} {out[5]:.2f} | {W.size + P.size}', flush=True)
