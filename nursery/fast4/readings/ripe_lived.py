"""room N, lived ripening times (3 4 6 7 9 10 12 13 15 16 18) and the exam's (5 8 11 14 17): share of first reaches too early / on the second / late, births pooled and one by one.   python tmp/ripe_lived.py fastV N SEED U BIRTH:GIFTS .."""
import sys; V, n, seed, U = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; F_ = [a.split(':') for a in sys.argv[5:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, V)
import torch, engine as E, glob
from engine import *
files = [glob.glob(f'out/snap/*_ADGHKNPR_{b}_u{U}.pt')[0] for b, _ in F_]; th = load(files); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); M = len(th); kd = rooms([{'N': n}] * M); res = {}
for fl in (0, HID):
    _, _, ph, W_, _, mk, _, _, _, _ = live(th, kd, seed, fl | GREEDY | RECORD | 256, floor=.2, opts=opts, gap=1., span=64., T=64); al = (mk & 1) > 0; tc = ((W_.long() & 1) > 0) & al; d = ph[:, 1:] - ph[:, :-1]; good = (d > 0) & (d < .5); tau = torch.where(good, 1 / d.clamp(min=1e-6), torch.full_like(d, float('nan'))).nanmedian(1).values; since = ph * tau[:, None]; T = ph.shape[1]
    first = torch.full((M, n), -1., device=DEV)
    acc = {}
    for t in range(T):
        first = torch.where((first < 0) & tc[:, t], since[:, t], first); ate = tc[:, t] & (since[:, t] >= tau - 1e-3)
        if t >= 24:
            q = first - tau
            for ta in range(3, 19):
                on = ate & ((tau - ta).abs() < .3); a = acc.setdefault(ta, torch.zeros(M, 4)); a[:, 0] += (on & (q < -.5)).sum(1).cpu(); a[:, 1] += (on & (q.abs() <= .5)).sum(1).cpu(); a[:, 2] += (on & (q > .5)).sum(1).cpu(); a[:, 3] += on.sum(1).cpu()
        first = torch.where(ate, torch.full_like(first, -1.), first)
    for ta, a in acc.items():
        if a[:, 3].sum() > 0: res[ta] = (a, 'exam' if fl else 'lived')
print('ripening time: early / on the second / late, all births together | on the second, birth by birth ' + ' '.join(b for b, _ in F_))
for ta in sorted(res): a, w = res[ta]; s = a.sum(0); print(f'{ta:3d} {w:5s} {float(s[0] / s[3]):.2f} / {float(s[1] / s[3]):.2f} / {float(s[2] / s[3]):.2f} | ' + ' '.join(f'{float(x[1] / x[3].clamp(min=1)):.2f}' for x in a))
