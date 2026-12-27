# room D, the same grown infants at another hunger: right, lives with all three places solved (D3), and F = right the first time the good look stands at a crossed place although the act leading there is known.   python tmp/g3lead/hungD.py N SEED FILE:OPTS ..
import sys; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast3'); A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
n, seed = int(A_[0]), int(A_[1]); fs = [x.rsplit(':', 1) for x in A_[2:]]; th = load([f for f, _ in fs]); op = torch.tensor([int(o) for _, o in fs], dtype=torch.int32, device=DEV); M = len(fs); ki = rooms([{'D': n}] * M)
def go(h, fl=0, floor=.2):
    hu = torch.ones(M, len(KINDS), device=DEV); hu[:, KINDS.index('D')] = h; X, a, LP, V_, R, mk, end, hand = live(th, ki, seed, HID | RECORD | fl, hunger=hu, opts=op, floor=floor)[:8]; return X, a.long(), (mk & 1) > 0, (mk & 2) > 0, ((mk & 4) > 0) & ((mk & 1) > 0), end
def read(h, fl, floor=.2):
    X, a, al, ok, pr, end = go(h, fl, floor); Y = go(h, ANSWER, floor)[0]; same = float((Y[..., :24] == X[..., :24]).all(3).float().mean()); at = Y[:, 1:, :, 42:46].argmax(3); at = torch.cat([at, at[:, -1:]], 1); e = X[:, 1:, :, 42:46].argmax(3); e = torch.cat([e, e[:, -1:]], 1); r = ok & al
    g = torch.ones(M, n, dtype=torch.bool, device=DEV); hit = tot = 0
    for p in range(3):
        m = at[:, 24:63] == p; g &= (r[:, 24:63] & m).sum(1) >= .75 * m.sum(1); t0 = (at[:, :63] == p).int().argmax(1); before = torch.arange(64, device=DEV)[None, :, None] < t0[:, None]; led = before & (e == p) & al; crossed = (led & (a != p)).any(1); paid = (before & (e == at) & al).any(1); c = crossed & paid & al.gather(1, t0[:, None])[:, 0]; hit = hit + (r.gather(1, t0[:, None])[:, 0] & c).sum(1).float(); tot = tot + c.sum(1).float()
    s = (ok & pr).sum((1, 2)).float() / pr.sum((1, 2)).clamp(min=1); return s, g.float().mean(1), hit / tot.clamp(min=1), end[..., 3].mean(1), same
f = lambda z: ' '.join(f'{float(x):.2f}' for x in z) + f' | mean {float(z.mean()):.3f}'
print('infants', [x.split('_')[-2] for x, _ in fs])
for nm, h, fl, floor in (('exam as it is (hunger x1)', 1., GREEDY, .2), ('hunger x2, as they were reared', 2., GREEDY, .2), ('hunger x1, own wavering', 1., 0, .2), ('nobody feeds, x1', 1., GREEDY, 0.), ('nobody feeds, x2', 2., GREEDY, 0.)):
    s, d3, F1, al, same = read(h, fl, floor); print(f'{nm:32s} right {f(s)}\n{"":32s} all three {f(d3)}\n{"":32s} F {f(F1)}   alive {f(al)}   (same rooms as the answer sheet: {same:.3f})', flush=True)
