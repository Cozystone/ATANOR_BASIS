# What the two laws do, reach by reach (12-30 08:18; vain_43.npz: visit, look, life, place meant x y, arm, something changed, where the fingers were seen on something hard x y, the true thing nearest x y)
import numpy as np, sys
z = np.load('hand/' + (sys.argv[1] if len(sys.argv) > 1 else 'vain_43.npz')); L, way, W = z['L'], z['way'], list(z['ways'])
for k, nm in enumerate(W):
    q = L[way[L[:, 2].astype(int)] == k]; n = 0; A, B, S, same_arm, again, ok2, real1, ok_real, gap = [], [], [], [], [], [], [], [], []
    for i in np.unique(q[:, 2]):
        a = q[q[:, 2] == i]
        for v in np.unique(a[:, 0]):
            b = a[a[:, 0] == v]
            for r in range(len(b)):
                if b[r, 6]: continue
                near = np.where(np.hypot(b[r + 1:, 3] - b[r, 3], b[r + 1:, 4] - b[r, 4]) < 12)[0]
                if not len(near): continue
                y = b[r + 1 + near[0]]; gap.append(y[1] - b[r, 1]); d1 = np.hypot(*(b[r, 7:9] - b[r, 3:5])); d2 = np.hypot(*(y[7:9] - y[3:5])); re = np.hypot(*(b[r, 9:11] - b[r, 3:5])) < 15; ok2.append(y[6]); same_arm.append(y[5] == b[r, 5]); real1.append(re)
                if y[5] == b[r, 5] and np.isfinite(d1) and np.isfinite(d2) and re: A.append(d1); B.append(d2)
    ok2, same_arm, real1, gap = map(np.array, (ok2, same_arm, real1, gap)); v_ = q[:, 6] == 0
    print(f"{nm:20s} | vain {v_.mean():.3f} | after a vain one, the next time there: {len(ok2)} times, by the same arm {same_arm.mean():.2f}, looks later (median) {np.median(gap):.0f}, now something changes {ok2.mean():.2f} (where a true thing stood {ok2[real1].mean():.2f} of {int(real1.sum())}) | same arm, a thing there, fingers beside the place meant: first {np.median(A) if A else np.nan:.0f} dots, the next time {np.median(B) if B else np.nan:.0f} (in {len(A)})")
q = L[way[L[:, 2].astype(int)] == 0]; m = (q[:, 6] == 0) & np.isfinite(q[:, 7]) & (np.hypot(q[:, 9] - q[:, 3], q[:, 10] - q[:, 4]) < 15); off = q[m, 7:9] - q[m, 3:5]; to = q[m, 9:11] - q[m, 3:5]; print('old way, vain though a thing stood there: fingers less place meant, quarters', np.percentile(np.hypot(*off.T), [10, 25, 50, 75, 90]).round(0), '| thing less place meant', np.percentile(np.hypot(*to.T), [10, 25, 50, 75, 90]).round(0), '| fingers less thing', np.percentile(np.hypot(*(off - to).T), [10, 25, 50, 75, 90]).round(0), '| direction of the miss, mean', off.mean(0).round(1), 'spread', off.std(0).round(1))
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 60), (60, 400)): h = np.hypot(*(off - to).T); print(f'  fingers {lo}-{hi} dots from the thing: {((h >= lo) & (h < hi)).mean():.2f}')
