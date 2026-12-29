# She reached for a place k times running and nothing changed: is anything there?
import numpy as np; H = 'WORK/maker/hand/'
for f in ('diary_pieces_body_g5_29.npz', 'diary_living_body_g5_37.npz', 'diary_body_g5_23.npz'):
    d = np.load(H + f); 
    if 'act' not in d: print(f, 'no act'); continue
    near, nb, XY, e, act = d['near'], d['nb'], d['XY'].astype(np.float32), d['e'], d['act']; T, N = nb.shape; C = np.zeros((12, 2), int); left = np.zeros((12, 2), int)
    for v in range(T // 64):
        for i in range(N):
            mem = []      # [place, k]
            for t in range(v * 64, v * 64 + 64):
                j = act[t, i]
                if j < 3 and j < nb[t, i]:
                    p = XY[t, i, j]; h = [m for m in mem if np.hypot(*(m[0] - p)) < 12]; m = h[0] if h else [p, 0]; h or mem.append(m); m[0] = p
                    if e[t, i] == 3: m[1] += 1; k = min(m[1], 11); g = int(near[t, i, j] < 0); C[k, g] += 1; ex = [x for x in range(nb[t + 1, i])] if (t + 1) % 64 else []; left[k, g] += any(np.hypot(*(XY[t + 1, i, x] - p)) < 12 for x in ex)
                    elif e[t, i] == j: m[1] = 0
    print(f, 'k times running nothing changed there: nothing is there (share) / how many / taken for a thing at the next look again'); print('   ' + '  '.join(f'{k}: {C[k, 1] / max(1, C[k].sum()):.2f} / {C[k].sum()} / {left[k].sum() / max(1, C[k].sum()):.2f}' for k in range(1, 12)))
