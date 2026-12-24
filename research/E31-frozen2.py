"""Two checks on frozen.py. (1) the same lives, lived by the unchanged brain, shown to one who knows the rule's form: how well could anyone choose from what was lived? (2) the same teacher, but the whole brain may change.
python frozen2.py BRAIN..."""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.argv, B = sys.argv[:1], sys.argv[1:]
import torch, flock as F, infant2 as I, drawrooms as R
from torch.nn import functional as T
dv = dict(device=F.DEV); K, D, PERMS = I.K, I.D, I.PERMS; RM = os.environ.get('ROOMS_', '9fknr'); N = int(os.environ.get('N', 512))
@torch.no_grad()
def walk(p, k, n, seed):
    c = R.ROOMS[k]; ty = c // 6; g = torch.Generator(**dv).manual_seed(seed); I.Base.floor = .2; W = I.WORLDS[k](n, g, True); h = torch.zeros(1, n, F.HID['corr'], **dv); felt = torch.zeros(n, D + 2 * I.A + 1, **dv); eye = torch.eye(I.A, **dv); i = torch.arange(n, **dv); one = lambda x: torch.full((n,), x, **dv); keep = []
    hyp = [[(0, a, 1, 0) for a in range(3)], [(1, a, 1, 0) for a in range(3)], [(2, a, b, 0) for a in range(3) for b in (1, 2)], [(3, 0, 1, a) for a in range(2 * D)]][ty]; m = len(hyp); P = torch.full((n, m), 1. / m, **dv); Q = torch.full((n, 24), 1. / 24, **dv) if c % 2 else (PERMS == torch.arange(K + 1, **dv)).all(1).float().expand(n, -1).clone(); drift = (0., .02, .06)[c // 2 % 3]
    for t in range(I.L):
        W.sense(); V = lambda x: x.view(1, 1, n, *x.shape[1:]); lk = W.look; ob = (lk.clone(), torch.stack([W.store, W.lamp], 1), felt, W.sound.clone()); h, lg, _, _ = F.fwd('corr', p, *map(V, ob), h); a = torch.multinomial(lg.view(n, I.A).softmax(1), 1, generator=g)[:, 0]; want = (W.wire == W.best[:, None]).int().argmax(1)
        U = torch.stack([W.worth(one(x[0]), one(x[1]), one(x[2]), one(x[3])) for x in hyp], 1); e_ = (P[:, :, None] * torch.cat([U, torch.zeros(n, m, 1, **dv)], 2)).sum(1); kn = (Q[:, :, None] * e_[:, PERMS]).sum(1).argmax(1); vv = W.v.clone()
        keep.append((*ob, want, W.alive.clone(), kn == want)); r, e, ok, pr, _ = W.step(a); j = e.clamp(max=K - 1); lik = torch.where(U[i, :, j] == vv[i, j][:, None], 1., .02); P = torch.where((e < K)[:, None], P * lik, P); P = P / P.sum(1, keepdim=True); P = (1 - drift) * P + drift / m; Q = Q * (PERMS[:, a].T == e[:, None]).float().clamp(min=1e-4); Q = Q / Q.sum(1, keepdim=True)
        felt = torch.cat([T.pad(lk, (0, 0, 0, 1))[i, e], eye[e], eye[a], r[:, None] * 10], 1) * W.alive.float()[:, None]
    I.Base.floor = 0.; return [torch.stack(x) for x in zip(*keep)]
def run(p, d, q=slice(None)): n = d[4][:, q].shape[1]; return F.fwd('corr', p, *[x[:, q][None] for x in d[:4]], torch.zeros(1, n, F.HID['corr'], **dv))[1][0]
def score(ok, d): on = d[5][24:]; return float((ok[24:] & on).sum() / on.sum())
for f in B:
    sd = {k: v.float() for k, v in torch.load(f, weights_only=True, map_location=F.DEV).items() if k != 'eye'}; p0 = {k: v[None] for k, v in sd.items()}; nm = os.path.basename(f)[7:-3]
    for k in RM:
        te, tr = walk(p0, k, 768, 5), walk(p0, k, N, 6); base = score(run(p0, te).argmax(-1) == te[4], te); w = {a: b.clone().requires_grad_() for a, b in p0.items()}; op = torch.optim.Adam(w.values(), 1e-3); best = base; g = torch.Generator(**dv).manual_seed(1)
        for s in range(int(os.environ.get('STEPS', 200)) + 1):
            q = torch.randperm(N, generator=g, **dv)[:128]; lg = run(w, tr, q); on = tr[5][:, q]; loss = T.cross_entropy(lg[on], tr[4][:, q][on]); op.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(w.values(), 1.); op.step()
            if s % 20 == 0:
                with torch.no_grad(): best = max(best, score(run(w, te).argmax(-1) == te[4], te))
        print(f'{nm:30s} room {k} as it is {base:.2f} | whole brain taught, {N} lives {best:.2f} | one who knows the rule form, from the same lives {score(te[6], te):.2f}', flush=True)
