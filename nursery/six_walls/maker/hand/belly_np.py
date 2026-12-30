"""seat maker, 12-30 08:43: what the belly says at the true table, with the brain and without it (diary of c6, dice 31): what each look brought, how often she ate, how full she was."""
import numpy as np
d = np.load('hand/diary_whole2_31.npz', allow_pickle=True); T, N = d['e'].shape; t_, i_ = np.arange(T)[:, None], np.arange(N)[None]; e, near, role, way = d['e'], d['near'], d['role'], d['way']; k = near[t_, i_, np.clip(e, 0, 2)]; tch = (e < 3) & (k >= 0); ro = np.where(tch, role[t_, i_, np.maximum(k, 0)], 1); got = np.where(tch, np.choose(ro, [1., 0., -1 / 3]), 0.); st = np.full(N, .5); full = np.zeros((T, N))
for t in range(T): st = np.clip(st + .3 * got[t] - .05, .2, 1.); full[t] = st
quiet = (d['lamp'] == 0) & (np.arange(T) % 64 >= 8)[:, None]; b = np.arange(N) // (N // 4)
for w, nm in enumerate(['sheet, wholly', 'sheet, heeded 10', 'deaf', 'ANY name', 'NO BRAIN', 'brain alone, ANY']):
    m = way == w; q = lambda y: f'{y[:, m].mean():.3f} (by birth ' + ' '.join(f'{y[:, m & (b == j)].mean():.2f}' for j in range(4)) + ')'
    print(f"{nm:18s} lives {m.sum():3d} | what a look brought {q(got)} | how full {q(full)} | at looks without a call: ate {((got == 1) & quiet)[:, m].sum() / quiet[:, m].sum():.3f}, was hurt {((got < 0) & quiet)[:, m].sum() / quiet[:, m].sum():.3f}, touched something {(tch & quiet)[:, m].sum() / quiet[:, m].sum():.3f} | below .35 {(full[:, m] < .35).mean():.3f}")
