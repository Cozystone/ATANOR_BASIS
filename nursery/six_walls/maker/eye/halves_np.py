# Asked by na (12-30 08:14): do the first four and the last four of the eye's eight numbers mean different things (shape / colour), as in the made rooms?  Exam table, 128 lives; a straight line learnt on lives 0-79, read on lives 80-127: share of what varies that is told.
import numpy as np
z = np.load('hand/diary_pieces_body_g5_29.npz'); L, near, P = z['look'], z['near'], z['piece']; i, t, k = np.where((near >= 0) & (np.abs(L).sum(3) > 0)); X = L[i, t, k]; X = X / np.linalg.norm(X, axis=1, keepdims=True); C = P[i, t, k].astype(np.float32) / 255; print('looks at true things', len(X))
mid = C[:, 7:17, 7:17]; m = mid.mean((1, 2)); light = m.sum(1, keepdims=True); hue = np.concatenate([(m[:, :1] - m[:, 2:]) / (light + .1), (m[:, 1:2] - (m[:, :1] + m[:, 2:]) / 2) / (light + .1)], 1)
g = C.mean(3); g = g - g.mean((1, 2), keepdims=True); g = g[:, ::2, ::2].reshape(len(g), -1); g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-3); u, s, v = np.linalg.svd(g[i < 80] - g[i < 80].mean(0), full_matrices=False); form = (g - g[i < 80].mean(0)) @ v[:8].T
a, b = i < 80, i >= 80
def told(x, y):
    x = np.concatenate([x, x[:, :, None].repeat(x.shape[1], 2).reshape(len(x), -1) * np.tile(x, (1, 1)).repeat(x.shape[1], 1).reshape(len(x), -1), np.ones((len(x), 1))], 1); w = np.linalg.solve(x[a].T @ x[a] + 1. * np.eye(x.shape[1]), x[a].T @ y[a]); e = y[b] - x[b] @ w; return 1 - (e ** 2).sum() / ((y[b] - y[a].mean(0)) ** 2).sum()
for nm, y in (('how light', light), ('which colour (two numbers)', hue), ('which form (light and dark laid out, eight numbers)', form)):
    print(f'{nm:52s} | first four {told(X[:, :4], y):.2f} | last four {told(X[:, 4:], y):.2f} | all eight {told(X, y):.2f} | each alone ' + ' '.join(f'{told(X[:, [j]], y):.2f}' for j in range(8)))
