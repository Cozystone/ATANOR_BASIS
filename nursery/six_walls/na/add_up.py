"""Beside the lead's share_error.py (12-30 09:15, seat na): is it the ERROR that must be shared, or only the ANSWERS that must be added instead of averaged?  Same rooms, same lives, own touches only, made to pick at looks 33-64 ; numpy, no brain.
   vote    every table learns by itself, answers averaged, trusted by how well it foretold (as she is made)            : the lead's 'own'
   add     every table learns by itself (it only counts how often what lay in a cell was good), answers ADDED (log odds)
   share   answers added AND one error for all                                                                         : the lead's 'shared'
   all at once   the best that adding can do with the same touches: at every look the sums are fitted anew to everything touched so far, knowing that exactly one of three is good
   python ../na_check/add_up.py LIVES      (from nursery)"""
import sys, time, numpy as np; sys.path.insert(0, 'night/calm'); N = int(sys.argv[1]); sys.argv = ['x', '10']; import share_error as SE; T, PAIRS, IX = SE.T, SE.PAIRS, SE.IX; ONES = [(0,), (1,), (2,)]; r = np.arange(N); t0 = time.time()
def keys(X, voices): return np.stack([sum(X[..., v_] * 3 ** j for j, v_ in enumerate(v)) for v in voices], -1)      # n T 3 V
def add(K, OK, g, one=1 / 3):
    V = K.shape[3]; W = np.zeros((N, V, 9, 2)); hit = np.zeros((N, T))
    for t in range(T):
        q = np.take_along_axis(W[:, None].repeat(3, 1), K[:, t][..., None, None].repeat(2, 4), 3)[..., 0, :]; s = np.log((q[..., 0] + one) / (q[..., 1] + 2 * one)).sum(2); a = (s + 1e-3 * g.random((N, 3))).argmax(1); ok = OK[r, t, a]; hit[:, t] = ok; ka = K[r, t, a]
        W[r[:, None], np.arange(V)[None], ka, (~ok).astype(int)[:, None]] += 1
    return hit[:, T // 2:].mean()
def fit(K, OK, g, lam, steps=12, lr=.5):      # w: one number a cell ; what is good is drawn from softmax of the sums ; touched and good: that one, touched and bad: one of the other two
    V = K.shape[3]; W = np.zeros((N, V * 9)); hit = np.zeros((N, T)); F = (K + np.arange(V) * 9).reshape(N, T, 3 * V); act = np.zeros((N, T), int); G2 = np.zeros_like(W) + 1e-2; row = r[:, None, None]
    for t in range(T):
        if t:
            for _ in range(steps):
                z = W[row, F[:, :t]].reshape(N, t, 3, V).sum(3); p = np.exp(z - z.max(2, keepdims=True)); p /= p.sum(2, keepdims=True); me = np.eye(3)[act[:, :t]]; ok = np.take_along_axis(OK[:, :t], act[:, :t][..., None], 2); rest = p * (1 - me); rest /= rest.sum(2, keepdims=True) + 1e-9; d = np.where(ok, me, rest) - p      # which was good, as far as the touch says, less what was thought
                gr = -lam * W; np.add.at(gr, (np.repeat(r, t * 3 * V), F[:, :t].reshape(-1)), np.repeat(d.reshape(-1), V)); G2 = .9 * G2 + .1 * gr ** 2; W += lr * gr / (np.sqrt(G2) + .1) * .5
        s = W[row[:, 0], F[:, t]].reshape(N, 3, V).sum(2); a = (s + 1e-3 * g.random((N, 3))).argmax(1); act[:, t] = a; hit[:, t] = OK[r, t, a]
    return hit[:, T // 2:].mean()
print('made to pick, looks 33-64 |  vote (all 12) | add: the three pairs that count, all 12, 12 and the three single clues | share (all 12 ; the three) | all at once (all 12 ; the three)')
for k, three in SE.NAMES.items():
    X, OK = SE.rooms(three, N, np.random.default_rng(5)); cl = sorted(IX[x] for x in three); tp = [p for p in PAIRS if p[0] in cl and p[1] in cl]; G = lambda: np.random.default_rng(1)
    v = max(SE.live(X, OK, PAIRS, 'own', lr, sh, .03, G()) for lr in (.3, .6) for sh in (20., 200.)); s = [max(SE.live(X, OK, q, 'shared', lr, 0, tm, G()) for lr in (.6, 1.) for tm in (.015, .03)) for q in (PAIRS, tp)]; a = [add(keys(X, q), OK, G()) for q in (tp, PAIRS, PAIRS + ONES)]; print(f'{k} {three} | {v:.3f} | {a[0]:.3f} {a[1]:.3f} {a[2]:.3f} | {s[0]:.3f} {s[1]:.3f}', end=' | ', flush=True)
    print(' '.join('%.3f' % max(fit(keys(X, q), OK, G(), lam) for lam in (.1, .4)) for q in (PAIRS, tp)), f'  ({time.time() - t0:.0f} s)', flush=True)
