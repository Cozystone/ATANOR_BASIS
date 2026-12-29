"""Do her memories already hold how each thing's name SOUNDS, in a form a new wire could read out?   (12-30, speech; copies, processor only)
Lives: her brain, fresh head, a home-like room: three new colours, three new names a life; the thing just touched is named by the mobile; the food moves about once in ten touches, so all three are met.
A straight map (ridge) from what the memories answer about a thing to the eight numbers of its name, fitted on some lives, read on others."""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import inner; from inner import B, J, OP; import torch, eye8; from torch.nn import functional as F
torch.set_num_threads(8); torch.set_grad_enabled(False); assert str(J.DEV) == 'cpu'
BR = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; P = J.load([BR]); n, T = 1200, 96; g = torch.Generator().manual_seed(5); i = torch.arange(n); PAY = torch.tensor([.3, 0., -.1]); haz = .1
c = torch.rand(n, 3, 3, generator=g); base = eye8.look(c / c.amax(2, keepdim=True).clamp(min=1e-3)); name = 1.4 * F.normalize(torch.randn(n, 3, 8, generator=g), dim=2); o = torch.rand(n, 3, generator=g).argsort(1); food = torch.randint(0, 3, (n,), generator=g)
st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17); met = torch.full((n,), -1); store = torch.full((n,), .5); heard = torch.zeros(n, 3); u = lambda x: x[None].float(); X, Y, H, W, Hh = [], [], [], [], []
t0 = time.time(); same = 0.
for t in range(T):
    snd = torch.where((met >= 0)[:, None], name[i, met.clamp(min=0)], torch.zeros(n, 8)); snd = torch.where((met >= 0)[:, None], 1.4 * F.normalize(snd + .1 * torch.randn(n, 8, generator=g), dim=1), snd); heard[i[met >= 0], met[met >= 0]] += 1
    see = base[i[:, None], o]; a_ = (P, u(see), u(store), u(torch.zeros(n)), u(snd), u(felt), st, OP); lg, _, _, st2 = B.beat(*a_)
    if t in (0, 40): lg0 = J.beat(*a_)[0]; same = max(same, float((lg0 - lg).abs().max()))
    st = st2; a = lg[0].argmax(1); d = (torch.arange(3)[None] - food[:, None]) % 3; role = torch.where(d == 0, 0, 1 + d // 2); kind = role.gather(1, o); dv = torch.where(a < 3, PAY[kind[i, a.clamp(max=2)]], torch.zeros(n)); store = (store + dv - .05).clamp(.2, 1.); one = F.one_hot(a, 4).float(); felt = torch.cat([torch.where((a < 3)[:, None], see[i, a.clamp(max=2)], torch.zeros(n, 8)), one, one, dv[:, None] * 10], 1); met = torch.where(a < 3, o[i, a.clamp(max=2)], -1)
    turn = (torch.rand(n, generator=g) < haz) & (a < 3); food = torch.where(turn, (food + 1 + torch.randint(0, 2, (n,), generator=g)) % 3, food)
    if t in (32, 48, 64, 80, 95):
        I_ = B.IN; X.append(torch.cat([I_['q'][0], I_['q2'][0, :, :3], I_['qb'][0, :, :3]], 2)); Y.append(name.gather(1, o[..., None].expand(n, 3, 8))); H.append(heard.gather(1, o)); W.append(lg[0]); Hh.append(I_['h'][0])
X, Y, H, W, Hh = map(torch.stack, (X, Y, H, W, Hh)); print('lived', n, 'lives of', T, 'looks in', round(time.time() - t0), 's | patched step against the true one, largest difference', same, '| each thing had been named (times, median)', H[-1].median().item(), '| never named', round(float((H[-1] == 0).float().mean()), 3))
def fit(sel, extra=None, lam=1.):
    out = {}; tr = i < 800; Xs = X[..., sel]; Xs = Xs if extra is None else torch.cat([Xs, extra], 3); ok = H >= 1; m1 = ok & tr[None, :, None]; m2 = ok & ~tr[None, :, None]; one = lambda x: torch.cat([x, torch.ones(len(x), 1)], 1); A, b = one(Xs[m1]).double(), Y[m1].double(); w = torch.linalg.solve(A.T @ A + lam * torch.eye(A.shape[1]).double(), A.T @ b).float(); p = one(Xs[m2]) @ w; y = Y[m2]; c = F.cosine_similarity(p, y); r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()
    pr = (torch.cat([Xs, torch.ones(*Xs.shape[:3], 1)], 3) @ w); S = torch.einsum('tnkd,tnjd->tnkj', F.normalize(pr, dim=3), F.normalize(Y, dim=3)); near = (S.argmax(3) == torch.arange(3)); return dict(cos=round(float(c.mean()), 3), r2=round(float(r2), 3), nearest_of_three=round(float(near[m2].float().mean()), 3), understood=round(float((near & (S.diagonal(dim1=2, dim2=3) > .6))[m2].float().mean()), 3))
sl = lambda a, b: list(range(a, b)); print('first sheet ', fit(sl(0, 12))); print('second sheet', fit(sl(12, 24))); print('joined bank ', fit(sl(24, 36))); print('all three   ', fit(sl(0, 36)))
ex = lambda x: x[:, :, None].expand(*x.shape[:2], 3, x.shape[-1]); print('only her thought (176, says nothing of which thing)', fit([], ex(Hh), 30.))
