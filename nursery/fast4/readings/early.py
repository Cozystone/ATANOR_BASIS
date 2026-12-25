"""food room, exam: by how many seconds is the first touch after a meal early, for each ripening time and pace, and by how many meals the life has had?   python tmp/early.py TAG8 U GIFTS N BIRTHS..   (engine: ENG, default fast4)"""
import sys, os; sys.path.insert(0, os.environ.get('ENG', 'fast4')); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
tag, u, g, n = ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3]); th = load([f'out/snap/{tag}_{b}_u{u}.pt' for b in ARGS[4:]]); M = len(th); op = torch.full((M,), g, dtype=torch.int32, device=DEV); TIMING = 256
for nm, gap, T in (('1/s', 1., 64), ('2/s', .5, 128), ('4/s', .25, 256)):
    _, _, ph, V, _, mk, _, _, _, _ = live(th, rooms([{'N': n}] * M), 5, HID | GREEDY | RECORD | TIMING, floor=.2, opts=op, gap=gap, span=64., T=T); V = V.long(); al = (mk & 1) > 0; tc, late = (V & 1 > 0) & al, (V & 2) > 0
    d = ph[:, 1:] - ph[:, :-1]; m = (gap / d.clamp(min=1e-6)).where(d > 1e-6, torch.tensor(float('nan'), device=DEV)).nanmedian(1).values.round()      # M n: this life's ripening time
    first = torch.full((M, n), -1., device=DEV); R = []; k = torch.zeros(M, n, device=DEV)
    for t in range(T):
        p = ph[:, t] * m; first = torch.where((first < 0) & tc[:, t], p, first); ate = tc[:, t] & (ph[:, t] >= 1 - 3e-4); R.append(torch.stack([torch.where(ate, first, torch.full_like(first, float('nan'))), m, k, torch.where(ate, p, torch.full_like(p, float('nan')))])); k = k + ate; first = torch.where(ate, torch.full_like(first, -1.), first)
    R = torch.stack(R, 1).view(4, -1); R = R[:, ~R[0].isnan()]; q = lambda x: ' '.join('%+5.2f' % float(v) for v in torch.quantile(x[:4000000], torch.tensor([.1, .5, .9], device=DEV))) if len(x) else '-'
    print(nm, '| seconds from ripe to the first touch, 10 50 90 %, by ripening time:', ' | '.join(f"{c}: {q(R[0][(R[1] == c) & (R[2] >= 2)] - c)}" for c in (5, 8, 11, 14, 17)), '|| by meals before (all times, share): ', ' '.join(f"{int(j)}: {float((R[0][R[2] == j] / R[1][R[2] == j]).median()):.2f}" for j in (0, 1, 2, 3, 4, 6)), flush=True)
