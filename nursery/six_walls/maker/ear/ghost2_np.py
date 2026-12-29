# Ghosts reached for six times and more: what happens there?
import numpy as np; H = 'WORK/maker/hand/'
for f in ('diary_pieces_body_g5_29.npz', 'diary_living_body_g5_37.npz'):
    d = np.load(H + f); near, nb, XY, e, act, po = d['near'], d['nb'], d['XY'].astype(np.float32), d['e'], d['act'], d['pushed']; T, N = nb.shape; ok = np.arange(3)[None, None] < nb[:, :, None]
    a_, b_ = [], []      # the things' true places in the picture, by a map fitted to the diary
    for j in range(3): t_, i_ = np.where((near[:, :, j] >= 0) & ok[:, :, j]); a_.append(po[t_, i_, near[t_, i_, j], :2]); b_.append(XY[t_, i_, j])
    Q = lambda q: np.stack([np.ones(len(q)), q[:, 0], q[:, 1], q[:, 0] * q[:, 1], q[:, 0] ** 2, q[:, 1] ** 2], 1); W = np.linalg.lstsq(Q(np.concatenate(a_)), np.concatenate(b_), rcond=None)[0]; SP = (Q(po[..., :2].reshape(-1, 2)) @ W).reshape(T, N, 3, 2); fell = po[..., 2] < .012
    rows = []
    for v in range(T // 64):
        for i in range(N):
            open_ = []
            for t in range(v * 64, v * 64 + 64):
                for j in [j for j in range(nb[t, i]) if near[t, i, j] < 0]:
                    p = XY[t, i, j]; hit = [o for o in open_ if np.hypot(*(o['p'] - p)) < 15 and t - o['t'] <= 3]; o = hit[0] if hit else dict(p=p, t=t, n=0, r=0, self=0, none=0, other=0, dist=[]); hit or open_.append(o); o['p'], o['t'] = p, t; o['n'] += 1; o['dist'].append(np.where(fell[t, i], 999, np.linalg.norm(SP[t, i] - p, axis=1)).min())
                    if act[t, i] == j: o['r'] += 1; o['self'] += e[t, i] == j; o['none'] += e[t, i] == 3; o['other'] += e[t, i] not in (j, 3)
            rows += open_
    for lo, hi in ((1, 2), (2, 3), (3, 6), (6, 99)):
        q = [o for o in rows if lo <= o['r'] < hi]; r = sum(o['r'] for o in q); D = np.array([np.median(o['dist']) for o in q]); print(f"{f[:14]} reached {lo}~{hi - 1}: {len(q)} ghosts, {sum(o['n'] for o in q)} looks | of the reaches: something changed at this very place {sum(o['self'] for o in q) / r:.2f}, nothing changed {sum(o['none'] for o in q) / r:.2f}, another place changed {sum(o['other'] for o in q) / r:.2f} | how far the nearest true thing lies (dots; a thing is about 24 wide): under 20: {(D < 20).mean():.2f}, 20-30: {((D >= 20) & (D < 30)).mean():.2f}, 30-45: {((D >= 30) & (D < 45)).mean():.2f}, farther {(D >= 45).mean():.2f} | where: across {np.median([o['p'][0] for o in q]):.0f}, down {np.median([o['p'][1] for o in q]):.0f}")
    x = XY[ok & (near >= 0)]; print('   true things stand across', np.percentile(x[:, 0], [5, 50, 95]).round(), 'down', np.percentile(x[:, 1], [5, 50, 95]).round())
