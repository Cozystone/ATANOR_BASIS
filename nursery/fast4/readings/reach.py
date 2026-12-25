"""food room, exam: how likely is the hand to go to the food at a look, by how many seconds are left until it is ripe (looks since the last meal at which it has not yet been touched), for each pace; for uneven looks also by the length of the interval just gone by
   python tmp/reach.py TAG8 U GIFTS N BIRTHS..      (engine: ENG, default fast4)"""
import sys, os; sys.path.insert(0, os.environ.get('ENG', 'fast4')); ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
tag, u, g, n = ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3]); th = load([f'out/snap/{tag}_{b}_u{u}.pt' for b in ARGS[4:]]); M = len(th); op = torch.full((M,), g, dtype=torch.int32, device=DEV); TIMING = 256; nan = torch.tensor(float('nan'), device=DEV)
B = [-9, -3, -2.5, -2, -1.5, -1, -.5, -.01, .49, .99, 1.99]; print('seconds past ripe (from .. to)'.ljust(34), ' '.join(f'{a:+5.1f}' for a in B[:-1]))
for nm, gap, T in (('1/s', 1., 64), ('2/s', .5, 128), ('4/s', .25, 256), ('uneven', -1., 256)):
    r = live(th, rooms([{'N': n}] * M), 5, HID | GREEDY | RECORD | TIMING, floor=.2, opts=op, gap=gap, span=64., T=T); ph, V, mk, DT = r[2], r[3].long(), r[5], r[8]; al = (mk & 1) > 0; tc = (V & 1 > 0) & al
    dn = DT[:, :-1]; dp = ph[:, 1:] - ph[:, :-1]; ok = al[:, 1:] & al[:, :-1] & (dp > 1e-5); m = torch.where(ok, dn / dp, nan).nanmedian(1).values.round()
    last = torch.ones_like(DT); last[:, 1:] = DT[:, :-1]; fresh = torch.zeros(M, n, dtype=torch.bool, device=DEV); k = torch.zeros(M, n, device=DEV); rows = []
    for t in range(T):
        left = (ph[:, t] - 1) * m; w = fresh & al[:, t] & (k >= 2); rows.append(torch.stack([left[w], tc[:, t][w].float(), last[:, t][w], m[w], k[w]])); ate = tc[:, t] & (ph[:, t] >= 1 - 3e-4); fresh = torch.where(ate, torch.ones_like(fresh), fresh & ~tc[:, t]); k = k + ate
    R = torch.cat(rows, 1)
    def line(tl, w): print(tl.ljust(34), ' '.join('%5.2f' % float(R[1][w & (R[0] >= a) & (R[0] < b)].mean()) if int((w & (R[0] >= a) & (R[0] < b)).sum()) > 50 else '    -' for a, b in zip(B[:-1], B[1:])), flush=True)
    a = torch.ones_like(R[0], dtype=torch.bool); line(nm, a)
    if nm in ('4/s', 'uneven'): line('   ripens in 5-8 s', R[3] < 9); line('   ripens in 11-17 s', R[3] > 9); line('   after 2-3 meals', R[4] < 4); line('   after 4 or more', R[4] >= 4)
    if nm == 'uneven': line('   last interval under .4 s', R[2] < .4); line('   .4 to .8', (R[2] >= .4) & (R[2] < .8)); line('   .8 to 1.4', (R[2] >= .8) & (R[2] < 1.4)); line('   over 1.4 s', R[2] >= 1.4)
