"""seconds a learning step takes, with and without parts.   python tmp/prof2.py fastN BIRTHS LIVES T GIFTS .."""
import sys, time; V, M, n, T = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); ops = [int(x) for x in sys.argv[5:]]; sys.argv = ['x']; sys.path.insert(0, V)
import torch, engine as E
from engine import *
for op in ops:
    th = born(list(range(4283, 4283 + M))); opts = torch.full((M,), op, dtype=torch.int32, device=DEV); kd = rooms([{k: n // 8 for k in 'ADGHKNPR'}] * M); g = torch.Generator(device=DEV).manual_seed(1); opt = Adam(th); un = torch.ones(M, device=DEV); a = []; torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        torch.cuda.synchronize(); t0 = time.perf_counter(); Z = live(th, kd, 100 + i, opts=opts, uneven=un, gap=0., T=T); torch.cuda.synchronize(); t1 = time.perf_counter(); learn(th, opt, Z, g, opts=opts, cuts=2 if M > 6 else 1); torch.cuda.synchronize(); a.append((t1 - t0, time.perf_counter() - t1))
    a = a[1:]; print(f'{V} gifts {op}: {M} births x {n} x {T}: living {sum(x for x, _ in a) / 3:.2f} s, learning {sum(x for _, x in a) / 3:.2f} s; card memory at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
