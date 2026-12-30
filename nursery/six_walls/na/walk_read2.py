import sys, numpy as np; from walk_read import load
d = load(sys.argv[1]); BR, N, act = d['brains'], d['lives'], d['act']; n = 2 * N; acts = sorted(set(act.tolist())); G = 40; rng = np.random.default_rng(0)
def sums(b, k, lo, hi):      # life x law: looks waited, glasses, opened by her
    out = []
    for o in d['out']:
        s_ = slice(b * n + k * N, b * n + k * N + N); x, c, sh, ow = o['wait'][s_].astype(float), o['which'][s_], o['shuts'][s_], o['own'][s_]; j = np.arange(G)[None]; q = (j >= lo) & (j < hi) & (j < sh[:, None] - 1) & (c >= 0); a_ = act[np.clip(c, 0, None)]
        out.append(np.stack([np.stack([(x * (q & (a_ == u))).sum(1), (q & (a_ == u)).sum(1), ((ow > 0) & q & (a_ == u)).sum(1)], 1) for u in acts], 1))
    return np.concatenate(out, 0)      # lives x laws x 3
def tell(S): t = S.sum(0); return t[:, 0] / np.maximum(t[:, 2], 1), t[:, 2] / np.maximum(t[:, 1], 1), t[:, 1]
for b, name in enumerate(BR):
    for nm, lo, hi in (('1-24', 0, 24), ('1-6', 0, 6), ('7-24', 6, 24)):
        K_, D_ = sums(b, 0, lo, hi), sums(b, 1, lo, hi); a, z = tell(K_), tell(D_); boot = np.array([[(tell(x[rng.integers(len(x), size=len(x))])[1]).mean() for x in (K_, D_)] for _ in range(200)])
        print(f"{name[-10:]} glasses {nm:5s} | looks waited for one she opens herself, kept {' '.join('%.0f' % v for v in a[0])} || dealt {' '.join('%.0f' % v for v in z[0])} | share she opens kept {' '.join('%.2f' % v for v in a[1])} = {a[1].mean():.3f} || dealt {' '.join('%.2f' % v for v in z[1])} = {z[1].mean():.3f} | use {a[1].mean() - z[1].mean():+.3f} (+-{(boot[:, 0] - boot[:, 1]).std():.3f})")
