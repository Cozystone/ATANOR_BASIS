"""When does an infant with gift 32768 count a look for more than its seconds?  Lives of the fast nursery, the net written once more slowly over the same looks, the gates read look by look.
   [FAST=fast4_tlook4] [ROOMS=HNG] python tmp/g3lead/gate_when.py N SEED FILE:OPTS .."""
import sys, os; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = [os.environ.get('FAST', 'fast4')]
import torch, plain_5 as PL, engine as E
from engine import *
from paces import PACE
n, seed = int(ARG[0]), int(ARG[1]); F_ = [a.rsplit(':', 1) for a in ARG[2:]]; th = load([f for f, _ in F_]); M = len(th); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); w = pack(th); G_ = [z for k, z in SPEC if k == 'beat.bias'][0][0]
print('mean gate (%s): first look at a new scene | the same scene again, nothing felt | something just felt | a word sounding | time counted a second' % ('core / kept / written' if G_ == 3 else 'core / sheets'))
for k in os.environ.get('ROOMS', 'ADGHKNPR'):
    for name, gap, T in (PACE[2], PACE[1]):
        e = live(th, rooms([{k: n}] * M), seed, RECORD | HID | GREEDY, floor=0. if k == 'H' else .2, packed=w, opts=opts, gap=gap, span=64., T=T); X, a, mk, DT = e[0], e[1], e[5], e[8]; al = (mk & 1) > 0; rows = []
        with torch.no_grad():
            for m in range(M):
                op = int(opts[m]); ps = named(th[m:m + 1]); st = PL.fresh(1, n, torch.float32, op); el = torch.ones(1, n, device=DEV); g = []
                for t in range(X.shape[1]):
                    x = X[m:m + 1, t]; g.append(PL.lin(ps, 'beat', torch.cat([x, st[0]], 2)).sigmoid()[0]); o = PL.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op, el); st = o[3]; el = DT[m:m + 1, t]
                    if t + 1 < X.shape[1]: led = st[3].clone(); on = al[m, t]; q = X[m, t + 1, :, 42:46]; led[0, torch.arange(n, device=DEV)[on], a[m, t].long()[on]] = q[on]; st = (st[0], st[1], st[2], led)
                g = torch.stack(g); x = X[m]; same = torch.zeros(x.shape[:2], dtype=torch.bool, device=DEV); same[1:] = (x[1:, :, :24] == x[:-1, :, :24]).all(2); ate = x[..., 34:42].abs().sum(2) > 0; word = x[..., 24:32].abs().sum(2) > 0; A_ = al[m]; dt = torch.ones_like(DT[m]); dt[1:] = DT[m][:-1]
                f = lambda c: [float(g[..., i][c & A_].mean()) if (c & A_).any() else float('nan') for i in range(G_)]; rows.append(f(~same) + f(same & ~ate) + f(ate) + f(word) + [float(((dt + (1 - dt).clamp(min=0) * g[..., i])[A_]).sum() / dt[A_].sum()) for i in range(G_)])
        r = torch.tensor(rows).nanmean(0).tolist(); s = lambda i: '/'.join('%.2f' % v for v in r[G_ * i:G_ * i + G_]); print(k, name.ljust(10), '| new', s(0), '| again', s(1), '| felt', s(2), '| word', s(3), '| counted', s(4), flush=True)
