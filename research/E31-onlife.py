"""A life that is not cut at 64 beats: a grown infant walks on from room to room with its memory as it is. No learning, a look only.
carry: memory and last feeling go along | fresh: a twin whose memory is emptied at every door (what it was reared for).   same: every next room of the same kind (new things, new rules inside)   mixed: any of the eight, by lot
python onlife.py same|mixed DOORS BRAIN..."""
import sys, torch, time; import flock as F, infant2 as I
from torch.nn import functional as f_
DEV, K, D, A, L = F.DEV, F.K, F.D, F.A, F.L; how, doors, tags = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; KS = 'ADGHKNPR'; EYE = torch.eye(A, device=DEV)
sd = [torch.load(f'out/keep/{t}.pt', weights_only=True, map_location=DEV) for t in tags]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; M, per = len(tags), 192; n = per * 8; N = M * n; t0 = time.time()
@torch.no_grad()
def walk(carry):
    g = torch.Generator(device=DEV).manual_seed(7); I.Base.floor = .2; h = torch.zeros(M, n, F.HID['corr'], device=DEV); felt = torch.zeros(N, D + 2 * A + 1, device=DEV); out = []; i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); size = []
    for d in range(doors):
        ws = [I.WORLDS[k](per * M, g, True) for k in KS]; kind = (i % n) // per; order = kind.argsort(stable=True)
        if how == 'mixed':      # inside every infant's own lives, a new lot of kinds
            q = torch.stack([torch.rand(n, generator=g, device=DEV).argsort() for _ in range(M)]); kind = (q // per).flatten(); order = kind.argsort(stable=True)
        back = order.argsort(); hit = torch.zeros(M, 8, device=DEV); tot = hit.clone()
        if not carry: h = h * 0; felt = felt * 0
        for _ in range(L):
            for w in ws: w.sense()
            c = lambda k: torch.cat([getattr(w, k) for w in ws])[back]; ob = (c('look'), torch.stack([c('store'), c('lamp')], 1), felt, c('sound'))
            h, lg, _, _ = F.fwd('corr', p, *map(V, ob), h); a = lg.reshape(N, A).argmax(1); rw, e, ok, pr, _ = [torch.cat(x)[back] for x in zip(*[w.step(x) for w, x in zip(ws, a[order].split(per * M))])]
            felt = torch.cat([f_.pad(ob[0], (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1); at = i // n * 8 + kind; hit.view(-1).index_add_(0, at, (ok & pr).float()); tot.view(-1).index_add_(0, at, pr.float())
        out.append(hit / tot.clamp(min=1)); size.append(h[..., -288:].norm(dim=2).mean(1))
    I.Base.floor = 0.; return torch.stack(out).cpu(), torch.stack(size).cpu()
c, sc = walk(True); f, sf = walk(False); groups = [(0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32)]
for m, t in enumerate(tags):
    print(f'{how} {t}  ({time.time() - t0:.0f} s)'); print('   kinds          ' + '     '.join(KS) + '   mean')
    print('   emptied     ' + ' '.join(f'{x:.2f} ' for x in f[:, m].mean(0)), f'{f[:, m].mean():.3f}')
    for a, b in groups:
        if a < doors: print(f'   room {a + 1:2d}-{b:2d}  ' + ' '.join(f'{x:.2f} ' for x in c[a:b, m].mean(0)), f'{c[a:b, m].mean():.3f}   sheet {sc[a:b, m].mean():.1f} (emptied {sf[:, m].mean():.1f})')
