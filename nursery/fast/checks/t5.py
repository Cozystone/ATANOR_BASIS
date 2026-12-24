# my own differentiation against torch's, on flock.fwd in twice the precision
import torch, engine as E
from engine import *
F.FIRM = FIRM; old = [str(x) for x in sorted((HERE.parent / 'out').glob('inffullplain-corr_ADGHKNPR_10*.pt'))]
for name, th in (('newborn', born([1, 2])), ('grown', load(old))):
    kinds = rooms([{k: 5 for k in KINDS}] * 2); X, a, LP, V, R, mk, end, hand = live(th, kinds, 9); M, T, n = a.shape; al = (mk & 1).float(); g = torch.Generator(device=DEV).manual_seed(1); adv, ret = torch.randn(M, T, n, generator=g, device=DEV), V + .3 * torch.randn(M, T, n, generator=g, device=DEV); lp0 = LP + .1 * torch.randn(M, T, n, generator=g, device=DEV)
    with torch.no_grad(): mine = push(th, X, a, lp0, adv, ret, R, mk, hand, torch.zeros(M, T, n, XL, device=DEV), torch.zeros(M, dtype=torch.int32, device=DEV))
    ps = {k: v.double().detach().requires_grad_() for k, v in named(th).items() if k not in E.ZERO}; Xd = X.double(); f = lambda x: (x * al).sum((1, 2)) / al.sum((1, 2)); _, lg, v, fo = F.fwd('corr', ps, *[y for y in (Xd[..., :24].reshape(M, T, n, 3, 8), Xd[..., 32:34], Xd[..., 34:], Xd[..., 24:32])], torch.zeros(M, n, F.HID['corr'], device=DEV, dtype=torch.double)) if False else (None, None, None, None)
    # beat by beat, so that no card library with less precision is used
    h = torch.zeros(M, n, F.HID['corr'], device=DEV, dtype=torch.double); lg, v, fo = [], [], []
    for t in range(T): Y = Xd[:, t:t + 1]; h, l, q, o = F.fwd('corr', ps, Y[..., :24].reshape(M, 1, n, 3, 8), Y[..., 32:34], Y[..., 34:], Y[..., 24:32], h); lg.append(l); v.append(q); fo.append(o)
    lg, v, fo = torch.cat(lg, 1), torch.cat(v, 1), torch.cat(fo, 1); lp = lg.log_softmax(3); aa = a.long()[..., None]; k = (lp.gather(3, aa)[..., 0] - lp0).exp(); loss = -f(torch.min(k * adv, k.clamp(.8, 1.2) * adv)) + .5 * f((v - ret) ** 2) + f((fo.gather(3, aa)[..., 0] - R * 10) ** 2); G = dict(zip(ps, torch.autograd.grad(loss.sum(), list(ps.values())))); mine = named(mine)
    print(name, 'largest relative difference per weight group:', max(((float((mine[k] - G[k]).norm() / G[k].norm()), k) for k in G if k in mine)), '| all', float(torch.cat([(mine[k] - G[k]).flatten() for k in G]).norm() / torch.cat([G[k].flatten() for k in G]).norm()))
