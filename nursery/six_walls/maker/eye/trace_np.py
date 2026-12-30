"""seat maker, 12-30 08:52: does it help if the eye itself keeps a short trace of what stands where?  People do not see a thing anew at every glance: what stands where it stood, and what I just pushed there, is seen as one thing with what I saw of it before.  Here: the eight numbers of a place are not those of this glance alone but a running mean along the thread (same place within 15 dots; what I pushed takes its trace along, if exactly one thing is gone and exactly one has come).  No name, no number of things, nothing told: only places.  Diary 29 (exam tables, 80 lives, two tables), taught eye.
python trace_np.py [step]      the share of the new glance in the mean, from the third glance on"""
import sys, numpy as np
D, L = np.load('hand/diary_pieces_body_g5_29.npz'), np.load('eye/../hand/looks29_by_eye.npz'); near, nb, XY, e, act = D['near'], D['nb'], D['XY'], D['e'], D['act']; T, N = nb.shape
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
def trace(X, step, follow=True, R=15., alike=-2., keepfor=6, sharp=False):      # alike: a glance less like the trace than this begins a new one ; sharp: a wrong turn of the place's look (another thing stands there now) wipes the trace
    Y, own, kept = X.copy(), np.full((T, N, 3), -1), [0, 0, 0, 0]
    for i in range(N):
        th = []      # [place, mean, times seen, last look, number]
        num = 0
        for t in range(T):
            if t % 64 == 0: th = []
            P = XY[t, i, :nb[t, i]]; th = [h for h in th if t - h[3] <= keepfor]; used, got = set(), {}
            if len(P) and th:
                d = np.linalg.norm(P[:, None] - np.array([h[0] for h in th])[None], axis=2)
                for j in range(len(P)):
                    h = int(d[j].argmin())
                    if d[j, h] < R and int(d[:, h].argmin()) == j and unit(th[h][1]) @ unit(X[t, i, j]) > alike: got[j] = h; used.add(h)
            if follow and t % 64 and e[t - 1, i] < 3 and act[t - 1, i] < 3:      # what I saw change at the last look: is it gone from there, and is one thing new?
                p0 = XY[t - 1, i, e[t - 1, i]]; g = [h for h in range(len(th)) if h not in used and np.linalg.norm(th[h][0] - p0) < R]; n_ = [j for j in range(len(P)) if j not in got]
                if len(g) == 1 and len(n_) == 1: got[n_[0]] = g[0]; used.add(g[0]); kept[0] += 1; h = g[0]; a, b = th[h][5], near[t, i, n_[0]]; kept[1] += a == b
            for j in range(len(P)):
                c = X[t, i, j]
                if j in got: h = th[got[j]]; h[2] += 1; kept[2] += 1; kept[3] += h[5] == near[t, i, j]; h[1] = h[1] + max(step, 1 / h[2]) * (c - h[1]); h[0], h[3] = P[j], t
                else: h = [P[j], c.copy(), 1, t, num, near[t, i, j]]; num += 1; th.append(h)
                Y[t, i, j] = unit(h[1]) * np.linalg.norm(c); own[t, i, j] = h[4]
    return Y, own, kept
def again(X, gap):      # the thing I saw GAP looks ago: is it, among what I see now, the one most like what I saw then?
    ok = tot = 0
    for t in range(gap, T):
        if t % 64 < gap: continue
        for i in range(N):
            a, b = near[t - gap, i, :nb[t - gap, i]], near[t, i, :nb[t, i]]
            if len(b) < 2: continue
            for j, k in enumerate(a):
                if k >= 0 and (b == k).any(): ok += b[int((unit(X[t, i, :len(b)]) @ unit(X[t - gap, i, j])).argmax())] == k; tot += 1
    return ok / tot, tot
if __name__ == '__main__':
    X = L['tables, same = same thread'].astype(np.float64); print('the glance alone            ', ' '.join(f'{again(X, g)[0]:.3f}' for g in (1, 4, 16, 40)), '(the same thing 1, 4, 16, 40 looks later)', again(X, 16)[1])
    for step, al, kf in ((.15, -2., 6), (.15, 0., 6), (.15, .3, 6), (.15, .5, 6), (.15, .3, 20), (.08, .3, 20), (.0, .3, 20)):
        Y, own, k = trace(X, step, True, alike=al, keepfor=kf); print(f'trace, step {step}, joined if more alike than {al:4.1f}, kept {kf:2d} looks', ' '.join(f'{again(Y, g)[0]:.3f}' for g in (1, 4, 16, 40)), f'| threads joined rightly {k[3] / max(1, k[2]):.3f} (of {k[2]}), at a push {k[1] / max(1, k[0]):.3f} (of {k[0]})', flush=True)
