"""is lateness satiety?  room N: the share of meals taken a second or more late, by how full the belly was at the moment the food ripened, for each ripening time.   python tmp/ripe_belly.py fastV N SEED U BIRTH:GIFTS .."""
import sys; V, n, seed, U = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; F_ = [a.split(':') for a in sys.argv[5:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, V)
import torch, engine as E, glob
from engine import *
files = [glob.glob(f'out/snap/*_ADGHKNPR_{b}_u{U}.pt')[0] for b, _ in F_]; th = load(files); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); M = len(th); kd = rooms([{'N': n}] * M)
X, _, ph, W_, _, mk, _, _, _, _ = live(th, kd, seed, HID | GREEDY | RECORD | 256, floor=.2, opts=opts, gap=1., span=64., T=64); belly = X[..., 32]; tc = ((W_.long() & 1) > 0) & ((mk & 1) > 0); al = (mk & 1) > 0
d = ph[:, 1:] - ph[:, :-1]; good = (d > 0) & (d < .5); tau = torch.where(good, 1 / d.clamp(min=1e-6), torch.full_like(d, float('nan'))).nanmedian(1).values; T = ph.shape[1]
since = ph * tau[:, None]; ripe = al & (since >= tau[:, None] - 1e-3) & (since < tau[:, None] + 1 - 1e-3); ripe[:, :24] = False; now = tc & ripe; edges = [0, .5, .7, .8, .9, .95, .999, 1.01]
print('share of meals taken on the very second, by the belly at that second (births pooled):')
for ta in (5, 8, 11, 14, 17):
    on = ((tau - ta).abs() < .3)[:, None].expand_as(ripe) & ripe; s = f'{ta:3d}: mean belly {float(belly[on].mean()):.2f} | '
    for a, b in zip(edges, edges[1:]): q = on & (belly >= a) & (belly < b); k = int(q.sum()); s += f'{a:.2f}-{b:.2f} ' + (f'{float(now[q].float().mean()):.2f} ({k}) ' if k > 100 else '  -   ')
    print(s)
