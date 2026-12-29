# seat na, 12-30: is there ROOM for three at once in a sheet of so few cells, whoever tunes it?  One patch of so many cells hears shape, place and sound through wires drawn by lot (every ear fully open, the product of three), keeps by the same error-mending rule, and always takes what it foretells best.  The exact patch (all 4 x 3 x 8 products) beside it.   python room3.py LIVES
import torch, sys, math; N = int(sys.argv[1]); g = torch.Generator().manual_seed(5); T = 64
def run(cells, how, rate=1.):
    n = N; i = torch.arange(n); sh = torch.linalg.qr(torch.randn(n, 4, 3, generator=g))[0].transpose(1, 2); so = torch.linalg.qr(torch.randn(n, 8, 3, generator=g))[0].transpose(1, 2); pl = torch.eye(3).expand(n, 3, 3); perm = torch.tensor([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])[torch.randint(6, (n,), generator=g)]
    if how == 'exact': key = lambda s, p, c: torch.einsum('na,nb,nc->nabc', s, p, c).flatten(1)
    else:      # tanh products through wires by lot
        W = [torch.randn(1, cells, d, generator=g) * l for d, l in ((4, 1.6), (3, 1.6), (8, 1.6))]
        def key(s, p, c): k = torch.tanh((W[0] * s[:, None]).sum(2)) * torch.tanh((W[1] * p[:, None]).sum(2)) * torch.tanh((W[2] * c[:, None]).sum(2)); return k / (k.square().sum(1, keepdim=True) + 1e-3).sqrt()
    dim = key(sh[:, 0], pl[:, 0], so[:, 0]).shape[1]; M = torch.zeros(n, dim); right = []
    for t in range(T):
        q = torch.rand(n, 3, generator=g).argsort(1); c = torch.randint(3, (n,), generator=g); ok = torch.stack([q[:, k] == perm[i, (k + c) % 3] for k in range(3)], 1)
        for _ in range(40):      # like the room: exactly one good thing at a look
            bad = ok.sum(1) != 1
            if not bad.any(): break
            q2 = torch.rand(n, 3, generator=g).argsort(1); q = torch.where(bad[:, None], q2, q); ok = torch.stack([q[:, k] == perm[i, (k + c) % 3] for k in range(3)], 1)
        ks = torch.stack([key(sh[i, q[:, k]], pl[:, k], so[i, c]) for k in range(3)], 1); v = (ks * M[:, None]).sum(2) + 1e-4 * torch.rand(n, 3, generator=g); a = v.argmax(1); r = ok[i, a].float() * 2 - 1; right.append(ok[i, a].float().mean()); k = ks[i, a]; M = M + rate * (r - (k * M).sum(1))[:, None] * k
    return torch.stack(right)
for how, cells in (('exact', 0), ('lot', 12), ('lot', 24), ('lot', 48), ('lot', 96), ('lot', 192)): r = run(cells, how); print(how, cells or 96, 'cells | looks 8-16 %.2f | 16-32 %.2f | last half %.2f' % (r[8:16].mean(), r[16:32].mean(), r[32:].mean()), flush=True)
