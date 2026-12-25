"""where the seconds of one learning step go (exam of the program, not of an infant).   python tmp/prof.py fastN BIRTHS LIVES GIFTS [cutsT]"""
import sys, time; V, M, n, op = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); sys.argv = ['x']; sys.path.insert(0, V)
import torch, engine as E
from engine import *
T_ = {}
class W:
    def __init__(s, o): s.o = o
    def __getattr__(s, k):
        f = getattr(s.o, k)
        def go(*a, **q): torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **q); torch.cuda.synchronize(); T_[k] = T_.get(k, 0) + time.perf_counter() - t; return r
        return go
def timed(name, f):
    def go(*a, **q): torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a, **q); torch.cuda.synchronize(); T_[name] = T_.get(name, 0) + time.perf_counter() - t; return r
    return go
E.LIFE, E.LEARN, E.LEADS = W(E.LIFE), W(E.LEARN), W(E.LEADS); four, banks = E.FOUR(), E.BANKS(4); wf, wb = W(four), W(banks); E.FOUR = lambda: wf; E.BANKS = lambda k: wb
for nm in ('joined', 'joined_back', 'stamps', 'stamps_back', 'ask2', 'ask2_back', 'setting2', 'before'): setattr(E, nm, timed(nm, getattr(E, nm)))
E.push = timed('push', E.push)
th = born(list(range(4283, 4283 + M))); opts = torch.full((M,), op, dtype=torch.int32, device=DEV); kd = rooms([{k: n // 8 for k in 'ADGHKNPR'}] * M); g = torch.Generator(device=DEV).manual_seed(1); opt = Adam(th); un = torch.ones(M, device=DEV)
for i in range(3):
    if i == 1: T_.clear(); torch.cuda.synchronize(); t0 = time.perf_counter()
    Z = live(th, kd, 100 + i, opts=opts, uneven=un, gap=0., T=128); mk = Z[5]; used = int((mk & 1).amax((0, 2)).nonzero().max()) + 1; learn(th, opt, Z, g, opts=opts, cuts=2 if M > 6 else 1)
torch.cuda.synchronize(); tot = (time.perf_counter() - t0) / 2; print(f'{V} {M} births x {n}: {tot:.2f} s a step; looks used {used} of 128; alive share {float((mk & 1).float().mean()):.2f}'); print(' '.join(f'{k} {v / 2:.3f}' for k, v in sorted(T_.items(), key=lambda x: -x[1])))
