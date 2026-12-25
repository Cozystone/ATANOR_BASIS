import os, sys; sys.argv = sys.argv[:1] + ['1', '1', 'x']; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/tmp/g3doubt/clerk')
import torch, mine as Mi
F = 'out/snap/tp_ADGHKNPR_%d_u600.pt'; E = []
for b, o in ((4271, 18352385), (4275, 18353409), (4280, 18353417), (4283, 18615561)):
    p = Mi.J.load([F % b]); w, (a, e, ok, pr, s0, best), S = Mi.life(p, 'N', 2000, 7705, o, lambda w, t: None); q = pr.sum(0).double(); E.append((q - q.mean()) / (q - q.mean()).norm()); print(b, 'questions a life %.3f, spread between lives %.2f, error at 8000 lives %.4f' % (float(q.mean()), float(q.std()), float(q.std()) / 8000 ** .5))
X = torch.stack(E); C = X @ X.T; print('correlation between infants on the same lives', [round(float(C[i, j]), 2) for i in range(4) for j in range(i)])
