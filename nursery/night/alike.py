"""how alike are the questions?  cosines between the bank's joint questions (192 numbers) and the second sheet's (24): the same thing at other looks of the same life, other things of the same life, things of other lives of the same kind of room, of other kinds.   python night/alike.py PATTERN"""
import sys, os; PAT = sys.argv[1]; sys.path[:0] = ['night', 'fast9', '.']; sys.argv = ['x', '-']; os.environ['CELLS'] = '64'; os.environ['WIN'] = '4'
import torch, anyroom as Y, night, infant2 as I; J, DEV, K = Y.J, Y.DEV, I.K; night.use(J, ['night']); n = 24; C = 'yIL892ADGHKNPRJm'; f = lambda x: ' '.join('%.2f' % float(v) for v in x)
for sd in (4284, 4286):
    p = J.load([PAT.replace('SEED', str(sd))]); J.tap = []
    with torch.no_grad(): Y.lives(p, [(k, n) for k in C], 1901858568, 740001, True, floors=(.2,))
    T = 64
    for s, nm in ((3, 'bank, 192'), (2, 'second sheet, 24')):
        k = torch.stack([x[1][0, :, 1:1 + K] for x in J.tap if x[0] == s])[16:]      # looks, lives, things in view, numbers
        T_, N, _, d = k.shape; u = k / (k.norm(dim=3, keepdim=True) + 1e-9); allk = u.reshape(-1, d); mu = allk.mean(0); X = allk - mu; ev, vec = torch.linalg.eigh(X.T @ X / len(X)); print(sd, nm, '| length of the mean question %.2f' % float(mu.norm()), '| directions that carry nine tenths', int((ev.flip(0).cumsum(0) / ev.sum() < .9).sum()) + 1)
        for how in ('as it is', 'less the mean', 'spread evenly .01', 'spread evenly .1'):
            z = u if how == 'as it is' else u - mu
            if 'spread' in how: e = float(how.split()[-1]); z = z @ (vec * (ev / ev.max() + e).rsqrt()) @ vec.T
            z = z / (z.norm(dim=3, keepdim=True) + 1e-9); rows = []
            for r, kd in enumerate(C):
                q = z[:, r * n:(r + 1) * n]; a = q[0:48:12]      # four looks of every life
                G = torch.einsum('tnkd,sokd->tsnok', a, a); same = G[0, 1:].diagonal(dim1=1, dim2=2).mean(); G2 = torch.einsum('tnkd,sold->tsnokl', a, a); on = torch.eye(n, device=DEV, dtype=torch.bool); oth = G2[:, :, on][..., ~torch.eye(K, dtype=torch.bool, device=DEV)].mean(); o2 = G2[:, :, ~on].mean(); hi = G2[:, :, ~on].flatten(0, 1).amax((-1, -2)).mean(); rows.append((same, oth, o2, hi))
            R = torch.tensor(rows); print(f'   {how:18s} same place again, other looks: {f(R[:, 0])} | other things here {float(R[:, 1].mean()):.2f} | other lives, same kind {float(R[:, 2].mean()):.2f}, the nearest of them {f(R[:, 3])}')
    J.tap = None
print('rooms in order', ' '.join(C))
