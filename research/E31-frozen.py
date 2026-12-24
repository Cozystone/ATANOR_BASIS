"""Is what a new room asks for already inside the unchanged brain? The core and the memory sheet are left as they are; only the thin part that reads them and picks an act is taught, by a teacher who tells the right act (a ceiling, never a way for the infant).
python frozen.py BRAIN...      rooms ROOMS_, lives given NS"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, flock as F, infant2 as I
from torch.nn import functional as T
dv = dict(device=F.DEV); HEAD = ('see', 'where', 'ctx', 'read', 'thing.1', 'act.'); RM, NS = os.environ.get('ROOMS_', '9fknr'), [int(x) for x in os.environ.get('NS', '32,128,512').split(',')]; TEST = 768
@torch.no_grad()
def walk(p, k, n, seed, lot=True):
    """live n lives with the brain as it is; keep what the thin part reads, and the right act of each beat"""
    g = torch.Generator(**dv).manual_seed(seed); I.Base.floor = .2; W = I.WORLDS[k](n, g, True); h = torch.zeros(1, n, F.HID['corr'], **dv); felt = torch.zeros(n, I.D + 2 * I.A + 1, **dv); eye = torch.eye(I.A, **dv); i = torch.arange(n, **dv); box, keep = {}, []; lin = F.lin
    def spy(q, name, x): box[name] = x; return lin(q, name, x)
    F.lin = spy
    for t in range(I.L):
        W.sense(); V = lambda x: x.view(1, 1, n, *x.shape[1:]); lk = W.look; h, lg, _, _ = F.fwd('corr', p, V(lk), V(torch.stack([W.store, W.lamp], 1)), V(felt), V(W.sound), h); lg = lg.view(n, I.A); want = (W.wire == W.best[:, None]).int().argmax(1); al = W.alive.clone()
        a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0] if lot else lg.argmax(1); keep.append((lk.clone(), box['val'][0, 0].clone(), box['ctx'][0, 0].clone(), box['read'][0, 0].clone(), want, al, lg.argmax(1) == want))
        r, e, ok, pr, _ = W.step(a); felt = torch.cat([T.pad(lk, (0, 0, 0, 1))[i, e], eye[e], eye[a], r[:, None] * 10], 1) * W.alive.float()[:, None]
    F.lin = lin; I.Base.floor = 0.; return [torch.stack(x) for x in zip(*keep)]
def wish(w, d):
    lk, y, c, q = d[:4]; l = lambda k, x: x @ w[k + '.weight'].T + w.get(k + '.bias', 0); z = l('see', lk) + w['where'] + l('ctx', c)[:, :, None] + l('read', q); z = l('thing.1', torch.tanh(z)); o = l('act.2', torch.tanh(l('act.0', y))).view(*y.shape[:2], I.A, 2); return F.firm((o + T.pad(z, (0, 0, 0, 1)))[..., 0])
def score(lg, d): on = d[5][24:]; return float(((lg.argmax(-1) == d[4])[24:] & on).sum() / on.sum())
for f in sys.argv[1:]:
    sd = {k: v.float() for k, v in torch.load(f, weights_only=True, map_location=F.DEV).items() if k != 'eye'}; p = {k: v[None] for k, v in sd.items()}; nm = os.path.basename(f)[7:-3]
    for k in RM:
        te = walk(p, k, TEST, 5); base = score(wish({a: b for a, b in sd.items()}, te), te); out = []
        y = te[1][24:].flatten(0, 1); y = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(1))[:600]]; cs = lambda v: float((T.normalize(v, dim=1) @ T.normalize(v, dim=1).T).abs().mean())
        for n in NS:
            tr = walk(p, k, n, 6); w = {a: b.clone().requires_grad_() for a, b in sd.items() if a.startswith(HEAD)}; op = torch.optim.Adam(w.values(), 2e-3); best = base
            for s in range(121):
                lg = wish(w, tr); on = tr[5]; loss = T.cross_entropy(lg[on], tr[4][on]); op.zero_grad(); loss.backward(); op.step()
                if s % 10 == 0:
                    with torch.no_grad(): best = max(best, score(wish(w, te), te))
            out.append(f'{n}:{best:.2f}')
        print(f'{nm:30s} room {k} as it is {base:.2f} | thin part taught, lives {" ".join(out)} | states alike {cs(y):.2f}, less their mean {cs(y - y.mean(0)):.2f}', flush=True)
