import torch, scene, sys; torch.set_num_threads(4); g = torch.Generator().manual_seed(3); M, n = 1, 6; u = lambda x: x / x.norm(dim=-1, keepdim=True); st0 = (torch.zeros(M, n, 5), torch.zeros(M, n, 2, 3)); s = scene.Scene(st0, {}, 256, .02); N = 12
T = u(torch.randn(N, M, n, 3, 8, generator=g)); X = [tuple(torch.randn(*x.shape, generator=g) for x in st0) for _ in range(N)]; far = 0.
for r in range(N):
    for t in range(6):
        look = T[r][:, :, torch.randperm(3, generator=g)]; a = s.enter(st0, look); far = max(far, float(s.go.max()) if r else 0.); s.keep(X[r])      # whatever is called back is overwritten here by what this room holds
print('while living the twelve, called back at most', round(far, 3)); s.just.zero_()
for r in (0, 5, 11): a = s.enter(st0, T[r]); f = s.flat(a); x = s.flat(X[r]); print('place', r, 'called back', [round(float(v), 2) for v in s.go[0]], 'like what was held', round(float((f * x).sum() / f.norm() / x.norm()), 3)); s.just.zero_()
a = s.enter(st0, u(torch.randn(M, n, 3, 8, generator=g))); print('never seen: called back', [round(float(v), 3) for v in s.go[0]], 'known', [round(float(v), 2) for v in s.known[0]])
