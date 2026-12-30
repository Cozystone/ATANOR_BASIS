"""(12-30 09:20, seat na)  Whom to listen to: against one another, or each against knowing nothing?   Same rooms and lives as add_up.py ; every table learns by itself (counts), answers added (log odds), twelve pairs, nobody says which count.
   plain      all are heard alike
   rivals     heard by how well it foretold against the OTHERS (softmax: the best takes nearly all)              as she is made
   itself     heard by how much better it foretold than one who knows nothing (its own evidence, a sigmoid): three good tables are then all heard, nine empty ones none
   touches    the same, but only so many of the looks are touched (she rests at some): SHARE
   python ../na_check/add_up2.py LIVES      (from nursery)"""
import sys, time, numpy as np; sys.path.insert(0, 'night/calm'); N = int(sys.argv[1]); sys.argv = ['x', '10']; import share_error as SE; T, PAIRS, IX = SE.T, SE.PAIRS, SE.IX; r = np.arange(N); t0 = time.time(); V = len(PAIRS)
def keys(X, voices): return np.stack([sum(X[..., v_] * 3 ** j for j, v_ in enumerate(v)) for v in voices], -1)
sg = lambda x: 1 / (1 + np.exp(-x))
def run(K, OK, g, how, kap=1., b=0., keep=1., share=1., one=1 / 3, W0=None):
    W = np.zeros((N, V, 9, 2)); L = np.zeros((N, V)); hit = np.zeros((N, T))
    for t in range(T):
        q = np.take_along_axis(W[:, None].repeat(3, 1), K[:, t][..., None, None].repeat(2, 4), 3)[..., 0, :]; p = (q[..., 0] + one) / (q.sum(3) + 3 * one); lo = np.log(p / (1 - p)) - np.log(.5); m = L * kap + b      # lo: 0 = as if it knew nothing
        w = np.ones_like(L) if how == 'plain' else np.exp(m - m.max(1, keepdims=True)) if how == 'rivals' else sg(m)
        if how == 'rivals': w /= w.sum(1, keepdims=True)
        s = (lo * w[:, None]).sum(2); a = (s + 1e-3 * g.random((N, 3))).argmax(1); ok = OK[r, t, a]; hit[:, t] = ok; go = g.random(N) < share; ka = K[r, t, a]; pa = p[r, a]
        L = keep * L + go[:, None] * np.where(ok[:, None], np.log(pa * 3), np.log((1 - pa) * 1.5)); W[r[:, None], np.arange(V)[None], ka, (~ok).astype(int)[:, None]] += go[:, None]
    return hit[:, T // 2:].mean()
print('made to pick, looks 33-64 | plain | rivals (k .5 1 2) | itself: k 1 b 0, k 1 b -1, k 2 b -1, k 1 b -2, k 2 b -2 | touches six in ten: plain, rivals 1, itself 1 -1')
R = {}
for k, three in SE.NAMES.items():
    X, OK = SE.rooms(three, N, np.random.default_rng(5)); K = keys(X, PAIRS); G = lambda: np.random.default_rng(1); f = lambda *a, **z: run(K, OK, G(), *a, **z)
    row = [f('plain'), *(f('rivals', c) for c in (.5, 1., 2.)), *(f('itself', c, b) for c, b in ((1, 0), (1, -1), (2, -1), (1, -2), (2, -2))), f('plain', share=.6), f('rivals', 1., share=.6), f('itself', 1., -1., share=.6)]; R[k] = row
    print(k, three, '| %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f %.3f %.3f | %.3f %.3f %.3f' % tuple(row), f'  ({time.time() - t0:.0f} s)', flush=True)
print('mean      | %.3f | %.3f %.3f %.3f | %.3f %.3f %.3f %.3f %.3f | %.3f %.3f %.3f' % tuple(np.mean(list(R.values()), 0)))
