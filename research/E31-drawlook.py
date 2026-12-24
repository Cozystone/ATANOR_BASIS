"""Which of the held-out rules does an infant find out within a life? (a ruler) Right surest acts over the life, for each held pairing: beats 1-8, 9-24, 25-64; nobody starves.      python drawlook.py BRAIN..."""
import sys, torch, flock as F, infant2 as I, drawrooms as Z
B = sys.argv[1:]; sd = [torch.load(f, weights_only=True, map_location=F.DEV) for f in B]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; M, n = len(sd), 1024; cut = {}; TOP = {3: .95, 4: .86, 7: 1., 10: .86, 12: 1., 17: .85, 18: 1., 23: .86}
print('held pairing              best | ' + ' | '.join(f.split('/')[-1][4:-3].replace('_Z', '').replace('_Y', '') for f in B))
for c in Z.HELD:
    Z.WZ.only = [c]; I.Base.floor = .2; W = F.live('corr', p, [{'Z': n}] * M, torch.Generator(device=F.DEV).manual_seed(31), True); ok = W[9]; f = lambda s: ok[:, s].float().mean((1, 2)).tolist(); cut[c] = x = [f(slice(0, 8)), f(slice(8, 24)), f(slice(24, 64))]
    print(f'{Z.name(c):24s} {TOP[c]:.2f} | ' + ' | '.join(' '.join(f'{y[m]:.2f}' for y in x) for m in range(M)), flush=True)
Z.WZ.only = None; I.Base.floor = 0.; print('mean of the last          .92 | ' + ' | '.join(f'          {sum(cut[c][2][m] for c in cut) / 8:.2f}' for m in range(M)))
