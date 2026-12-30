"""seat maker, 12-30 10:16: when the eye does not find a thing, does it still lie where it was last found?  (day/k1 counted the body's KEPT places, which mirages fill; ga asks about the THINGS.)  Diaries 29 and 37: poses of all three at every look."""
import numpy as np, sys; sys.path.append('WORK/maker/day'); import seat_bank as B; B.SPOT_HALF = .026
for nm in ('hand/diary_pieces_body_g5_29.npz', 'hand/diary_living_body_g5_37.npz'):
    d = np.load(B.HD + nm); XY, nb, near, S = d['XY'], d['nb'], d['near'], B.spot(d['pushed']); T, N = nb.shape; idx = np.arange(3)[None, None] < nb[:, :, None]; near = np.where(idx, near, -1); e, order = d['e'], d['order']
    last, when = np.full((N, 3, 2), np.nan), np.full((N, 3), -99); rows = []; never = 0; lost = 0; seenk = 0; why = []
    for t in range(T):
        if t % 64 == 0: last[:] = np.nan; when[:] = -99
        for k in range(3):
            f = near[t] == k; has = f.any(1); p = f.argmax(1); seenk += has.sum(); mis = ~has; lost += mis.sum(); known = mis & (when[:, k] > -99); never += (mis & ~known).sum()
            i = np.where(known)[0]; far = np.linalg.norm(S[t, i, k] - last[i, k], axis=1); own = np.array([any(e[u, j] < 3 and order[u, j, e[u, j]] == k for u in range(when[j, k], t)) for j in i]) if len(i) else np.zeros(0, bool)
            rows += list(zip(far, t - when[i, k], own, nb[t, i], (near[t, i] < 0).sum(1) - (3 - nb[t, i]))); last[has, k] = XY[t, has, p[has]]; when[has, k] = t
    R = np.array(rows, float); there = R[:, 0] < 15; print('   within 5, 10, 15, 25, 40 dots:', ' '.join(f'{(R[:, 0] < c).mean():.3f}' for c in (5, 10, 15, 25, 40)), '-> of all that is lost', ' '.join(f'{(R[:, 0] < c).sum() / lost:.3f}' for c in (5, 10, 15, 25, 40))); print(nm, f'things found {seenk / (seenk + lost):.3f} | lost: never yet found at this table {never / lost:.2f}, found before {len(R) / lost:.2f} -> it still lies there (15 dots) {there.mean():.3f}, median distance {np.median(R[:, 0]):.1f}')
    print('   by how long it has been lost (1, 2, 3-4, 5-8, 9+ looks): share', ' '.join(f'{m.mean():.2f}' for m in (R[:, 1] == 1, R[:, 1] == 2, (R[:, 1] > 2) & (R[:, 1] < 5), (R[:, 1] > 4) & (R[:, 1] < 9), R[:, 1] > 8)), '| still there', ' '.join(f'{there[m].mean():.2f}' for m in (R[:, 1] == 1, R[:, 1] == 2, (R[:, 1] > 2) & (R[:, 1] < 5), (R[:, 1] > 4) & (R[:, 1] < 9), R[:, 1] > 8)))
    print(f'   touched by herself since it was last found {R[:, 2].mean():.2f}: still there {there[R[:, 2] > 0].mean():.2f} ; not touched {there[R[:, 2] == 0].mean():.2f} | a place of the three is held by a mirage meanwhile {(R[:, 4] > 0).mean():.2f}, fewer than three places filled {(R[:, 3] < 3).mean():.2f}')
