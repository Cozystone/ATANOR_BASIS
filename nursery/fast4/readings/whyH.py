# room H at quick looks: which scenes lose, and what is picked instead?   python tmp/g3lead/whyH.py N SEED FILE:OPTS ..
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast4')
import torch, engine as E
from engine import *
from paces import PACE
n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); M = len(th); w = pack(th); kd = rooms([{'H': n}] * M)
print('right share by scene (1st 2nd .. 8th); then of the asked picks: right, a thing sharing one half with the word, the thing sharing nothing, rest')
for name, gap, T in PACE:
    X, a, LP, V, RW, mk, end, hand, DT, FE = live(th, kd, seed, HID | GREEDY | RECORD, floor=0., packed=w, opts=opts, gap=gap, span=64., T=T); al = (mk & 1) > 0; ok = (mk & 2) > 0; pr = ((mk & 4) > 0) & al
    now = torch.cat([torch.zeros_like(DT[:, :1]), DT.cumsum(1)[:, :-1]], 1); sc = (now / 8 + 1e-4).long(); row = []
    for s in range(8): c = pr & (sc == s); row.append(float((ok & c).sum() / c.sum().clamp(min=1)))
    e = X[:, 1:, :, 42:46].argmax(3); pe = pr[:, :-1]; same = X[:, 1:, :, 34:42]      # what was touched: place; the feeling tells harm
    prev = torch.zeros(M, 0)
    print(name.ljust(10), ' '.join('%.3f' % x for x in row), '| rest %.3f' % float(((e == 3) & pe).sum() / pe.sum()), flush=True)
