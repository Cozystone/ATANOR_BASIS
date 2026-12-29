"""where the skill of later days goes: end of every day, by birth, less the old child on the very same lives.   ARMS='asis;night;..' python night/byday.py LIVES SHEET ORDERS PATTERN"""
import sys, os, time; sys.path[:0] = ['night', 'fast9', '.', 'gates']; n, sheet, orders, pat = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; F = [pat.replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)]
days, BT = int(os.environ.get('DAYS', 12)), int(os.environ.get('BT', 256)); sys.argv = ['x', str(n), str(sheet), '1901858568', os.environ.get('KINDS', 'R9A8P2'), str(days), str(BT), *F]
import torch, one11 as O, night
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); ar = night.use(O.J); names = os.environ['ARMS'].split(';'); p = O.J.load(F * len(ar)); f = lambda x: ' '.join('%5.2f' % v for v in x.tolist())
Q = [O.life(p, False, sheet + q) for q in range(orders)]; kn = Q[0][0]; en = torch.stack([q[3] for q in Q]).mean(0); fi = torch.stack([q[2] for q in Q]).mean(0)
print('day      ', '     '.join(kn[:days])); 
for j, nm in enumerate(names):
    for b in range(4): m = 4 * j + b; print(f'{nm:18s} {4283 + b} end of day', f(en[:, m]) if j == 0 else f(en[:, m] - en[:, b]) + '  (less the old child)', '| first 24 looks', f(fi[:, m]) if j == 0 else f(fi[:, m] - fi[:, b]))
