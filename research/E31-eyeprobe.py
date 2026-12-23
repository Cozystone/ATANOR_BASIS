"""What does the infant's own seeing say of the things? A straight line from its seen look (3 x 8) to the true eight measures, fitted on half of the lives, scored on the other half. Newborn beside grown.   python eyeprobe.py KIND TAG SEED..."""
import sys, torch, eyed as E, flock as N; from flock import DEV
torch.cuda.set_per_process_memory_fraction(.12); k, tag = sys.argv[1:3]; seeds = list(map(int, sys.argv[3:])); T = []; old = E.draw
def draw(t, *a, **b): T.append(t.clone()); return old(t, *a, **b)
E.draw = draw
for name, sd in (('newborn', [E.born('corr', s).state_dict() for s in seeds]), ('grown', [torch.load(f'out/inf{tag}_{s}.pt', weights_only=True) for s in seeds])):
    T.clear(); p = {q: torch.stack([s[q] for s in sd]).float().to(DEV) for q in sd[0] if q != 'eye'}; M, n = len(seeds), 256; Z = E.live('corr', p, [{k: n}] * M, torch.Generator(device=DEV).manual_seed(5), hid=True, act=False); L = Z[0]; t = torch.stack(T, 1).view(M, n, -1, 3, 8).transpose(1, 2)
    for m, s in enumerate(seeds):
        x, y = L[m].flatten(2), t[m].flatten(2); X = torch.cat([x, torch.ones_like(x[..., :1])], 2); tr = lambda a: a[:, :n // 2].flatten(0, 1).double(); te = lambda a: a[:, n // 2:].flatten(0, 1).double(); A = tr(X); w = torch.linalg.solve(A.T @ A + 1e-3 * torch.eye(25, device=DEV), A.T @ tr(y)); r = 1 - ((te(X) @ w - te(y)) ** 2).mean(0) / te(y).var(0)
        print(name, s, 'by place', [round(float(v), 2) for v in r.view(3, 8).mean(1)], 'by measure', [round(float(v), 2) for v in r.view(3, 8).mean(0)], 'gaze near', N.NEAR, flush=True)
