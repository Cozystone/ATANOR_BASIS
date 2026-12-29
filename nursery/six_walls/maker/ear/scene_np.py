"""seat maker, 12-30 07:26, for na's scene organ: two true diaries (160 lives, 320 tables).  How alike is a whole table with itself k looks later, and with another table?  Whole table = the best matching of the things in view (mean likeness of the matched), against its single things."""
import numpy as np, itertools; H = 'WORK/maker/hand/'; U = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9); r = np.random.default_rng(1); PM = np.array(list(itertools.permutations(range(3)))); Q = lambda x: ' '.join(f'{np.quantile(x, q):.2f}' for q in (.01, .1, .5, .9, .99)); L, B, X = [], [], []
for f in ('diary_body_g5_23.npz', 'diary_pieces_body_g5_29.npz'): d = np.load(H + f); z = U(d['look'].astype(np.float32)); nb = d['nb']; T, N = nb.shape; [(L.append(z[v * 64:v * 64 + 64]), B.append(nb[v * 64:v * 64 + 64]), X.append(d['XY'][v * 64:v * 64 + 64])) for v in range(T // 64)]
Z, B, X = np.concatenate(L, 1), np.concatenate(B, 1), np.concatenate(X, 1).astype(np.float32); T, N = B.shape; print(T, 'looks', N, 'tables; hundredth, tenth, median, nine tenths, ninety-nine hundredths')
def best(a, b): S = np.einsum('nid,njd->nij', a, b); s = np.stack([S[:, [0, 1, 2], p].mean(1) for p in PM], 1); return s.max(1), S
full = B == 3
for k in (1, 4, 16, 40):
    t = np.arange(8, T - k); i, j = np.where(full[t] & full[t + k]); s, _ = best(Z[t[i], j], Z[t[i] + k, j]); print(f'the same table, {k:2d} looks later: the three together {Q(s)}')
i = r.integers(0, N, 20000); j = (i + 1 + r.integers(0, N - 1, 20000)) % N; t, u = r.integers(8, T, 20000), r.integers(8, T, 20000); m = full[t, i] & full[u, j]; s, S = best(Z[t, i][m], Z[u, j][m]); print(f'another table:                  the three together {Q(s)} | the most alike pair of the nine {Q(S.reshape(len(S), 9).max(1))}')
# gathered over eight looks: the table as remembered = the mean look of each place over the last eight looks (nearest places)
def gathered(t0, n_, k=8):
    out = Z[t0, n_].copy(); 
    for h in range(1, k): d_ = np.linalg.norm(X[t0, n_][:, :, None] - X[t0 - h, n_][:, None], axis=3); c = d_.argmin(2); w = (d_.min(2) < 20)[..., None]; out += np.take_along_axis(Z[t0 - h, n_], c[..., None], 1) * w
    return U(out)
for k in (16, 40):
    t = np.arange(8, T - k); a, b = np.where(full[t] & full[t + k]); q = r.permutation(len(a))[:20000]; s, _ = best(gathered(t[a[q]], b[q]), gathered(t[a[q]] + k, b[q])); print(f'the same table, {k} looks later, each place gathered over eight looks: {Q(s)}')
s, _ = best(gathered(t := np.maximum(r.integers(8, T, m.sum()), 8), i[m]), gathered(np.maximum(r.integers(8, T, m.sum()), 8), j[m])); print(f'another table, gathered: {Q(s)}')
