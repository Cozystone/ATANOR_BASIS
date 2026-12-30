"""how_break2.py (ga, 12-30 09:50): the same rooms ; how far above 1/3 can a hand get that carries nothing but its BELLY (what it does depends on how full it is, and on nothing else)?   Random search over such hands, then the best ones on new dice.   counted: every room once ; the last cover carried on (cover 5, 10, 15)"""
import numpy as np
def live(P, N=900, T=64, seed=0, need=(3, 2, 2)):      # P: bins of the belly x three things to do
    rs = np.random.RandomState(seed); way = np.arange(N) % 3; good, bad, drain = .16 + .1 * rs.rand(N), .01 + .02 * rs.rand(N), .03 + .02 * rs.rand(N); s = np.full(N, .5); shut = np.ones(N, bool); cnt = np.zeros(N, int); nth = np.zeros(N, int); first = np.full(N, -1); M = np.zeros((N, 80)); C = P.cumsum(1); la = np.zeros((N, 16)); tot = np.zeros(N); num = np.zeros(N)
    for t in range(T):
        r = rs.rand(N); b = np.minimum((s * len(P)).astype(int), len(P) - 1); k = np.minimum((r[:, None] > C[b]).sum(1), 2); k = np.where(shut, k, 0); fr = shut & (first < 0); first = np.where(fr, k, first); hitf = (k == way) * 1.; tot += fr; num += fr * hitf
        for c in range(16): z = fr & (nth <= c); la[z, c] = hitf[z]
        hit = k == way; cnt = np.where(shut & hit, cnt + 1, 0); opens = shut & (cnt >= np.array(need)[way]); eats = (k == 0) & (~shut | opens & (way == 0)); s = np.clip(s + np.where(eats, good, np.where(k == 2, -bad, 0)) - drain, .02, 1); shut = shut & ~opens | eats; nth += eats; first = np.where(eats, -1, first); cnt = np.where(eats, 0, cnt)
    return (num / tot).mean(), la[:, 4].mean(), la[:, 9].mean(), la[:, 14].mean()
rs = np.random.RandomState(1); R = []
for z in range(1500): P = rs.dirichlet([.25] * 3, 5); R.append((live(P, seed=z)[2], P))
R.sort(key=lambda x: -x[0]); best = [live(P, 9000, seed=77) for _, P in R[:20]]; j = int(np.argmax([b[2] for b in best])); print('best of 1500 hands that carry only their belly, new dice: rooms each once %.3f, the last cover carried on, 5 10 15: %.3f %.3f %.3f' % best[j]); print('what it does by fulness (again, leave, other), five steps from empty to full:', np.round(R[j][1], 2).tolist())
