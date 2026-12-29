"""what does the lasting part say, and is it right?  gate 11's days, arms side by side.   ARMS=.. python night/heard.py LIVES SHEET PATTERN
for every day: how loud its answer is beside the lesson (|said| / |lesson|), how much of the lesson it holds (said . lesson / |lesson|2), and what is left that is not the lesson (noise / |lesson|); looks 1-8, 9-64, last 64 ; second sheet and bank"""
import sys, os; n, sheet, pat = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sys.path[:0] = ['night', 'fast9', '.', 'gates']; F = [pat.replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)]; days, BT, KD = int(os.environ.get('DAYS', 12)), int(os.environ.get('BT', 256)), os.environ.get('KINDS', 'R9A8P2'); sys.argv = ['x', str(n), str(sheet), '1901858568', KD, str(days), str(BT), *F]
import torch, one11 as O, night
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); ar = night.use(O.J); names = os.environ['ARMS'].split(';'); p = O.J.load(F * len(ar)); J = O.J; acc = {}; clock = [0]; beat0 = J.beat
def beat(*a, **k):
    J.heard = []; o = beat0(*a, **k); t = clock[0]; clock[0] += 1
    if t < days * BT:
        d, b = divmod(t, BT); part = 0 if b < 8 else 1 if b < 64 else 2 if b >= BT - 64 else None
        if part is not None:
            for s, said, post, own, w, ln in J.heard:
                w = w * (1. if b else 0.); P2 = (post * post).sum(2) + 1e-9; al = (said * post).sum(2) / P2; no = ((said - al[..., None] * post) ** 2).sum(2) / P2; al2 = (own * post).sum(2) / P2; x = torch.stack([(said * said).sum(2) / P2, al, no, al2, torch.ones_like(al)], 2) * w[..., None]; acc[(s, d, part)] = acc.get((s, d, part), 0) + x.sum(1)
    J.heard = None; return o
J.beat = beat
with torch.no_grad(): kn, back, first, end, live_ = O.life(p, False, sheet)
print('kinds', ' '.join(kn[:days])); g = lambda v: ' '.join('%5.2f' % float(x) for x in v)
for j, nm in enumerate(names):
    print('==', nm, '| skill at the end of the day', ' '.join('%.2f' % float(x) for x in end[:, 4 * j:4 * j + 4].mean(1)))
    for s, sn in ((2, 'second sheet'), (3, 'bank')):
        for part, pn in ((0, 'looks 1-8'), (1, 'looks 9-64'), (2, 'last 64')):
            X = torch.stack([acc[(s, d, part)][4 * j:4 * j + 4].sum(0) for d in range(days)]); X = X / X[:, 4:].clamp(min=1); print(f'   {sn:12s} {pn:10s} loud {g(X[:, 0].sqrt())} | of the lesson {g(X[:, 1])} | noise {g(X[:, 2].sqrt())} | own sheet holds {g(X[:, 3])}')
