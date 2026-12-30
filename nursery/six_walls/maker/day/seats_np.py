"""seat maker, 12-30 09:46: what if a thing kept its place of the three as long as it stands there (day m4: .532 > .560 with the true thing known)?  Here by a rule the body can follow itself: a found place belongs to the seat whose place it is nearest to (nearer than NEAR_ dots); a place that fits none takes an empty seat, the one that keeps left to right best; none empty: the one not seen the longest.  What my own arm pushed takes its seat along.
Read on the diary with places (29, two visits, taught eye): how often does a thing sit where it sat a moment ago, with order (as now) and with seats."""
import numpy as np, sys
HD = 'WORK/maker/'; NEAR_ = 26.
def seats(XY, nb, went=None, near_=NEAR_):      # XY T x N x 3 x 2 ; nb T x N ; went: T x N x 4 (where my push took something from and to; nan: nothing) -> T x N x 3: the seat of every found place (-1: not found)
    T, N = nb.shape; out = np.full((T, N, 3), -1)
    for i in range(N):
        P, when = np.full((3, 2), np.nan), np.full(3, -1)
        for t in range(T):
            if t % 64 == 0: P[:] = np.nan; when[:] = -1
            q = XY[t, i, :nb[t, i]]; D = np.linalg.norm(q[:, None] - P[None], axis=2) if len(q) else np.zeros((0, 3)); D = np.where(np.isnan(D), 1e9, D); s = np.full(len(q), -1)
            while D.size and D.min() < near_: a, b = np.unravel_index(D.argmin(), D.shape); s[a] = b; D[a] = 1e9; D[:, b] = 1e9
            for a in np.where(s < 0)[0]:
                free = [b for b in range(3) if b not in s]; empty = [b for b in free if np.isnan(P[b, 0])]
                if empty: b = min(empty, key=lambda b: (sum((P[c, 0] < q[a, 0]) != (c < b) for c in range(3) if c != b and not np.isnan(P[c, 0])) + sum((q[c, 0] < q[a, 0]) != (c < a) for c in range(0)), abs(b - a)))
                else: b = min(free, key=lambda b: when[b])
                s[a] = b; P[b] = q[a]
            for a, b in enumerate(s): P[b] = q[a]; when[b] = t
            out[t, i, :len(q)] = s
            if went is not None and not np.isnan(went[t, i, 0]):
                d = np.linalg.norm(P - went[t, i, :2], axis=1); d = np.where(np.isnan(d), 1e9, d)
                if d.min() < near_: P[d.argmin()] = went[t, i, 2:]
    return out
def lay(look, near, nb, s):      # by order -> by seat
    T, N = nb.shape; L, Q = np.zeros_like(look), np.full_like(near, -1); t, i, a = np.where(s >= 0); L[t, i, s[t, i, a]] = look[t, i, a]; Q[t, i, s[t, i, a]] = near[t, i, a]; return L, Q
def moved(Q, there):      # among looks at which a thing is found twice running: how often in another place of the three
    T = len(Q); m = n = 0
    for k in range(3): a = Q == k; has = a.any(2); p = a.argmax(2); ok = has[:-1] & has[1:] & (np.arange(T - 1) % 64 != 63)[:, None]; m += (p[1:] != p[:-1])[ok].sum(); n += ok.sum()
    return m / n
if __name__ == '__main__':
    x = np.load(HD + 'hand/diary_pieces_body_g5_29.npz'); e = np.load(HD + 'hand/looks29_by_eye.npz')['tables, same = same thread'].astype(np.float32); nb = x['nb']; on = np.arange(3)[None, None] < nb[:, :, None]; near = np.where(on, x['near'], -1); look = np.where(on[..., None], e, 0)
    p = x['pushed']; print('pushed:', p.shape, np.nanmean(np.abs(p), (0, 1, 2)).round(3))
    print('found in another place than a moment ago: by order', round(moved(near, on), 3))
    for nr in (14., 20., 26., 34.): s = seats(x['XY'], nb, near_=nr); L, Q = lay(look, near, nb, s); print(f'   by seat, nearer than {nr:.0f} dots', round(moved(Q, on), 3))
    s = seats(x['XY'], nb); L, Q = lay(look, near, nb, s); f = lambda z: np.concatenate([z[v * 64:v * 64 + 64] for v in range(2)], 1); np.savez_compressed(HD + 'day/seat29.npz', look=f(L).astype(np.float16), near=f(Q).astype(np.int8)); np.savez_compressed(HD + 'day/order29.npz', look=f(look).astype(np.float16), near=f(near).astype(np.int8)); print('written', f(L).shape)
