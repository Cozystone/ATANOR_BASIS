import os, sys, time, warnings; S = 'WORK/'; [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836', ROOMFILES='roomLot,roomTie,three_clues').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', 'night/strict']; sys.path.append('../na_check'); sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import gift, torch, plain_5 as J, two_counts as T2, collections; torch.set_grad_enabled(False); E, OP = T2.E, T2.OP; torch.cuda.set_per_process_memory_fraction(1.2 / 16)
th = E.load(['out/snap/one5_yIL892ADGHKNPRJm_9283_u300.pt']).repeat(8, 1); p = E.named(th); m, n = 8, 100; D = 'cuda'; st = J.fresh(m, n, opts=OP); z = lambda *s: torch.rand(m, n, *s, device=D)
def beat(st): return J.beat(p, z(3, 8), z(), z(), z(8), z(17), st, OP)
for _ in range(3): st = beat(st)[3]
torch.cuda.synchronize()
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always'); torch.cuda.set_sync_debug_mode('warn'); beat(st); torch.cuda.set_sync_debug_mode('default')
c = collections.Counter((os.path.basename(x.filename), x.lineno) for x in w if 'synchroniz' in str(x.message)); print('syncs in one beat', sum(c.values()), c.most_common(20))
from torch.profiler import profile, ProfilerActivity
t = time.time()
for _ in range(20): st = beat(st)[3]
t1 = time.time(); torch.cuda.synchronize(); print(f'20 beats: given out in {t1 - t:.2f} s, done in {time.time() - t:.2f} s')
with profile(activities=[ProfilerActivity.CPU]) as pr: beat(st)
print('calls in one beat', sum(e.count for e in pr.key_averages() if e.key.startswith('aten::')), [(e.key, e.count) for e in sorted(pr.key_averages(), key=lambda e: -e.count)[:14]])
