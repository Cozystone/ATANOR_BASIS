# room G: the first meeting of a pair, split by whether its two things were met before with other partners.  And the second meeting, counted only on pairs whose records from other partners do not mislead, or do.   python tmp/g3lead/firstmeet.py AGE N BIRTHS
import sys; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast'); age, n, births = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); sys.argv = sys.argv[:1]
import torch
from engine import *
th = load([f'out/snap/g3b_ADGHKNPR_{b}_u{age}.pt' for b in births]); M = len(births); op = torch.full((M,), 3, dtype=torch.int32, device=DEV); T = 44
def lives(fl=0): return live(th, rooms([{'G': n}] * M), 4712, HID | GREEDY | RECORD | fl, floor=.2, opts=op)
X, a, *_ = lives(); truth = lives(ANSWER)[1][:, :T].long(); act = a[:, :T].long(); L_ = X[:, :T, :, :24].reshape(M, T, n, 3, 8); there = L_.abs().sum(4) > 0; code = torch.where(there, (L_[..., 0] * 1e4).round().long(), torch.zeros_like(L_[..., 0]).long())
g = truth.clamp(max=2); cg = code.gather(3, g[..., None])[..., 0]; cb = code.sum(3) - cg      # the better thing's look, the worse one's
at = torch.gather(torch.cat([code, torch.full_like(code[..., :1], -10 ** 9)], 3), 3, act[..., None])[..., 0]; right, wrong, blank, rest = at == cg, at == cb, at == 0, act == 3; key = cg + cb
def before(t, z): return (((cg[:, :t] == z[:, t:t + 1]) | (cb[:, :t] == z[:, t:t + 1]))).any(1)
seenp = torch.zeros(M, T, n, dtype=torch.long, device=DEV); G0, B0 = torch.zeros(M, T, n, dtype=torch.bool, device=DEV), torch.zeros(M, T, n, dtype=torch.bool, device=DEV)
for t in range(1, T): seenp[:, t] = (key[:, :t] == key[:, t:t + 1]).sum(1); G0[:, t], B0[:, t] = before(t, cg), before(t, cb)
f = lambda z: f'right {float((right & z).sum() / z.sum().clamp(min=1)):.2f} wrong {float((wrong & z).sum() / z.sum().clamp(min=1)):.2f} blank {float((blank & z).sum() / z.sum().clamp(min=1)):.2f} rest {float((rest & z).sum() / z.sum().clamp(min=1)):.2f}   (share of beats {float(z.float().mean()):.3f})'
one = seenp == 0; print('room G, fed, six judged infants, beats 0-43. first sight of a pair:'); print('   both things new                        ', f(one & ~G0 & ~B0)); print('   the better one known, the other new    ', f(one & G0 & ~B0)); print('   the worse one known, the better one new', f(one & ~G0 & B0)); print('   both known from other partners         ', f(one & G0 & B0))
for k in (1, 2, 3): print(f'seen {k} time(s) before:', f(seenp == k))
print('seen 4-6 times before:', f((seenp >= 4) & (seenp < 7)), '\nseen 7+ times before: ', f(seenp >= 7))
