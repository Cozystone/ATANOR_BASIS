# the scene seen against the last one (con): living and every push against the slow judge's net, differentiated by torch.  python fast/t18.py
import sys; sys.argv = sys.argv[:1]
import torch, importlib, os, engine as E; PL = importlib.import_module(os.environ.get('JUDGE_FILE', 'plain'))
from engine import *
th = E.born([1, 2, 3]); g = torch.Generator(device=DEV).manual_seed(4); th = th + .15 * torch.randn(th.shape, generator=g, device=DEV) * th.abs().mean(); a_, b_, _z = OFF['after.weight']; th[:, a_:b_] = .2 * torch.randn(3, b_ - a_, generator=g, device=DEV); a_, b_, _z = OFF['gain.weight']; th[:, a_:b_] = 0; opts = torch.tensor([11, 2, 11], dtype=torch.int32, device=DEV); con = torch.tensor([.25, .6, 0.], device=DEV); kinds = rooms([{k: 7 for k in KINDS}] * 3)
X, a, LP, V_, R, mk, end, hand = live(th, kinds, 9, opts=opts, con=con); M, T, n = a.shape; al = (mk & 1).double(); last = torch.zeros(M, T, n, 24, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V_ + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV)
with torch.no_grad(): mine = push(th, X, a, lp0, adv, ret, R, mk, hand, last, opts, con=con)
for m in range(M):
    w = th[m:m + 1].double().detach().requires_grad_(); ps = named(lean(w, con[m:m + 1].double())); op = int(opts[m]); st = PL.fresh(1, n, torch.double, op); lp, v, fo = [], [], []; Xd = X[m:m + 1].double()
    for t in range(T):
        x = Xd[:, t]; o = PL.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, torch.arange(n), aa]); v.append(o[1][0]); fo.append(o[2][0, torch.arange(n), aa])
        if t + 1 < T: led = st[3].clone(); on = al[m, t] > 0; e = Xd[0, t + 1, :, 34 + 8:34 + 12]; led[0, torch.arange(n, device=DEV)[on], aa[on]] = e[on]; st = (st[0], st[1], st[2], led)
    lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al[m]).sum() / al[m].sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - R[m].double() * 10) ** 2); G, = torch.autograd.grad(loss, w); G = named(G); my = named(mine)
    print('con', float(con[m]), 'gifts', op, '| log chance, largest difference', float(((lp - LP[m]) * al[m]).abs().max()), '| push, largest relative difference', max((float((my[k][m] - G[k][0]).norm() / G[k][0].norm()), k) for k in G if float(G[k].norm()) > 0))
