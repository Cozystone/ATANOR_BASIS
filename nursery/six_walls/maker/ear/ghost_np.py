# The places taken for things that are none (ghosts), diary by diary: how long do they stand, are they reached for, do they go after two reaches?
import numpy as np; H = 'WORK/maker/hand/'
for f in ('diary_pieces_body_g5_29.npz', 'diary_living_body_g5_37.npz'):
    d = np.load(H + f); print(f, list(d.keys())); near, nb, XY, e = d['near'], d['nb'], d['XY'].astype(np.float32), d['e']; act = d['act'] if 'act' in d else None; T, N = nb.shape; ok = np.arange(3)[None, None] < nb[:, :, None]; po = d['pushed']; fell = po[..., 2] < .012
    per = []; tall = []
    for v in range(T // 64):
        for i in range(N):
            open_ = []      # ghosts now standing: [place, first look, last look, reaches]
            for t in range(v * 64, v * 64 + 64):
                g = [j for j in range(nb[t, i]) if near[t, i, j] < 0]
                for j in g:
                    p = XY[t, i, j]; hit = [o for o in open_ if np.hypot(*(o[0] - p)) < 15 and t - o[2] <= 3]
                    o = hit[0] if hit else [p, t, t, 0]; hit or open_.append(o); o[0], o[2] = p, t
                    if act is not None and act[t, i] == j: o[3] += 1
            tall += [(o[2] - o[1] + 1, o[3]) for o in open_]; per.append(sum(o[2] - o[1] + 1 for o in open_) / 64)
    L, R = np.array(tall).T; per = np.array(per); print(f'   ghost places {len(L)} on {len(per)} tables; looks each stands: median {np.median(L):.0f}, those longer than 20 looks hold {L[L > 20].sum() / L.sum():.2f} of all; tables with a ghost at more than half the looks {(per > .5).mean():.2f}, hardly any (< .05) {(per < .05).mean():.2f}')
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 6), (6, 99)): m = (R >= a) & (R < b); print(f'   reached for {a}~{b - 1} times: {m.sum()} ghosts, standing {np.median(L[m]) if m.any() else 0:.0f} looks, holding {L[m].sum() / L.sum():.2f} of all')
    seen = np.stack([((near == k) & ok).any(2) for k in range(3)], 2); print('   not seen: on tables by look 1-8, 9-16, 17-32, 33-64:', ' '.join(f'{1 - np.concatenate([seen[v * 64 + a:v * 64 + b] for v in range(T // 64)]).mean():.2f}' for a, b in ((0, 8), (8, 16), (16, 32), (32, 64))), '| fallen or out of reach', round(float(fell.mean()), 3))
    if 'role' in d: food = d['role'].argmin(2); s_ = np.take_along_axis(seen, food[..., None], 2)[..., 0]; print('   the thing that FEEDS is seen', round(float(s_.mean()), 3))
