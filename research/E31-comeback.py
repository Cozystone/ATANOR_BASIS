"""Does an uncut infant make use of a room it has lived in before? It lives a room, then GAP other rooms, then comes back to the very same one (same things, same rules), beside a twin who at that moment enters a new room of the same kind. Right acts in the first 12 beats (all beats, surest act, nobody starves).
python comeback.py GAP BRAIN...      No learning; a look only."""
import sys, torch; import flock as F, infant2 as I; import onward as O
from torch.nn import functional as f_
DEV, K, D, A = F.DEV, F.K, F.D, F.A; KS = 'DGKNPR'; gap, tags = int(sys.argv[1]), sys.argv[2:]; EYE = torch.eye(A, device=DEV); per = 256
def twin(x, seen=None):
    if torch.is_tensor(x): return x.clone()
    if isinstance(x, dict): return {k: twin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return type(x)(twin(v) for v in x)
    if hasattr(x, '__dict__') and not isinstance(x, torch.Generator) and not isinstance(x, type) and not callable(x): y = object.__new__(type(x)); y.__dict__ = {k: twin(v) for k, v in vars(x).items()}; return y
    return x
@torch.no_grad()
def room(p, ws, h, felt):
    n = per * len(ws); ok_ = []
    for _ in range(F.L):
        for w in ws: w.sense()
        c = lambda k: torch.cat([getattr(w, k) for w in ws]); ob = (c('look'), torch.stack([c('store'), c('lamp')], 1), felt, c('sound')); V = lambda x: x.view(1, 1, n, *x.shape[1:])
        h, lg, _, _ = F.fwd('corr', p, *map(V, ob), h); a = lg.reshape(n, A).argmax(1); rw, e, ok, _, _ = [torch.cat(x) for x in zip(*[w.step(x) for w, x in zip(ws, a.split(per))])]
        felt = torch.cat([f_.pad(ob[0], (0, 0, 0, 1))[torch.arange(n, device=DEV), e], EYE[e], EYE[a], rw[:, None] * 10], 1); ok_.append(ok.float())
    return h, felt, torch.stack(ok_).view(F.L, len(ws), per).mean(2)
for t in tags:
    p = {k: v.to(DEV).float()[None] for k, v in torch.load(f'out/keep/{t}.pt', weights_only=True, map_location='cpu').items() if k != 'eye'}; I.Base.floor = .2; R = {q: [] for q in ('first', 'back', 'new', 'emptied')}; n = per * len(KS)
    for rep in range(3):
        g = torch.Generator(device=DEV).manual_seed(50 + rep); mk = lambda: [I.WORLDS[k](per, g, True) for k in KS]; X = mk(); X2 = twin(X); X3 = twin(X); h = torch.zeros(1, n, F.HID['corr'], device=DEV); felt = torch.zeros(n, D + 2 * A + 1, device=DEV)
        h, felt, o = room(p, X, h, felt); R['first'].append(o[:12].mean(0))
        for _ in range(gap): q = torch.randperm(n, generator=g, device=DEV); h, felt, _ = room(p, mk(), h[:, q], felt[q]); r = q.argsort(); h, felt = h[:, r], felt[r]      # each life its own lot of kinds between
        R['back'].append(room(p, X2, h, felt)[2][:12].mean(0)); R['new'].append(room(p, mk(), h, felt)[2][:12].mean(0)); R['emptied'].append(room(p, X3, h * 0, felt * 0)[2][:12].mean(0))
    I.Base.floor = 0.; m = {k: torch.stack(v).mean(0).cpu() for k, v in R.items()}; print(f'{t} gap {gap} | ' + '  '.join(f'{k}: back {m["back"][j]:.2f} new {m["new"][j]:.2f}' for j, k in enumerate(KS)) + f' | mean: first {m["first"].mean():.3f} back {m["back"].mean():.3f} new {m["new"].mean():.3f} back but emptied {m["emptied"].mean():.3f}', flush=True)
