# seat na, 12-30: does the core of the brain still hold the sound of the look before (and before that), so that a sixth ear could hear it?   python echo.py BRAIN..
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check"); import torch, infant2 as I, roomLot as RL, cpuany as Y
torch.set_num_threads(6); J = Y.J; n = 1500
for F_ in ARG:
    p = J.load([F_]); H_, S_ = [], []; old = J.beat
    def spy(p_, look, store, lamp, sound, felt, st, opts, el=None): o = old(p_, look, store, lamp, sound, felt, st, opts, el); H_.append(o[3][0][0].clone()); S_.append(sound[0].clone()); return o
    J.beat = spy
    with torch.no_grad(): Y.lives(p, [('⑩', n)], 1901858568, 77, True, floors=(.2,))
    J.beat = old; H, S = torch.stack(H_), torch.stack(S_); out = []
    for back in (0, 1, 2, 3):
        X = H[20:].reshape(-1, 176); y = S[20 - back:64 - back].reshape(-1, 8); X = torch.cat([X, torch.ones(len(X), 1)], 1); k = n * 22; w = torch.linalg.solve(X[:k].T @ X[:k] + 1e-3 * k * torch.eye(177) * (X[:k] ** 2).mean(), X[:k].T @ y[:k]); e = y[k:] - X[k:] @ w; out.append(1 - (e ** 2).mean() / y[k:].var())
    print(F_.split('/')[-1][:40], 'share of the sound that a straight line reads from what the core holds: now %.2f, one look back %.2f, two back %.2f, three back %.2f' % tuple(float(x) for x in out), flush=True)
