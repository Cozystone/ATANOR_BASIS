# Why is one thing in six not seen at a look (diary 29)?  Run lengths of not being seen, and where the thing stood then.
import numpy as np; H = 'WORK/maker/hand/'
for f in ('diary_pieces_body_g5_29.npz', 'diary_living_body_g5_37.npz'):
    d = np.load(H + f); near, nb, po = d['near'], d['nb'], d['pushed']; T, N = nb.shape; ok = np.arange(3)[None, None] < nb[:, :, None]; seen = np.stack([((near == k) & ok).any(2) for k in range(3)], 2); print(f, 'seen', round(seen.mean(), 3), '| places taken for things that are none', round(((near < 0) & ok).sum() / ok.sum(), 3), '| looks with three, two, one, none', [round(float((nb == k).mean()), 3) for k in (3, 2, 1, 0)])
    x = po[..., :2]; D = np.linalg.norm(x[:, :, :, None] - x[:, :, None], axis=-1) + 9 * np.eye(3)[None, None]; close = D.min(3); z = po[..., 2]
    for name, v, cuts in (('to the nearest other thing (cm)', close * 100, (0, 3, 4, 5, 6, 8, 12, 99)), ('height (cm)', z * 100, (-99, -1, .5, 1.5, 2.5, 4, 99)), ('x (cm)', x[..., 0] * 100, (-99, -20, -15, -10, 0, 10, 15, 20, 99)), ('y (cm)', x[..., 1] * 100, (-99, -10, -5, 0, 5, 10, 15, 20, 25, 99))): print(f'   {name}: ' + ' '.join(f'{a}~{b}: {seen[(v >= a) & (v < b)].mean():.2f}({((v >= a) & (v < b)).mean():.2f})' for a, b in zip(cuts, cuts[1:]) if ((v >= a) & (v < b)).any()))
    runs = {}; tot = 0
    for v in range(T // 64):
        s = seen[v * 64:v * 64 + 64]
        for i in range(N):
            for k in range(3):
                c = 0
                for t in range(64):
                    if not s[t, i, k]: c += 1
                    elif c: runs[c] = runs.get(c, 0) + c; tot += c; c = 0
                if c: runs[99] = runs.get(99, 0) + c; tot += c
    c = np.cumsum([runs.get(k, 0) / tot for k in (1, 2, 3, 4, 5, 6, 8, 10)]); print('   of the looks at which a thing is not seen, those in a gap of 1, up to 2, 3, 4, 5, 6 looks:', ' '.join(f'{sum(v for k, v in runs.items() if k <= m) / tot:.2f}' for m in (1, 2, 3, 4, 5, 6)), '| to the end of the table', round(runs.get(99, 0) / tot, 2))
