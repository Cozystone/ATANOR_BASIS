# the wide question and the same stamp (gifts 64, 128): living and every push against the slow judge's net, differentiated by torch in double.  python fast3/t24.py
import sys; ARG_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, plain_4 as PL, engine as E
from engine import *
B = [int(x) for x in ARG_] or [1280, 1291, 1803, 267, 3, 779, 195]; M = len(B); th = E.born(range(1, M + 1)); g = torch.Generator(device=DEV).manual_seed(4); th = th + .15 * torch.randn(th.shape, generator=g, device=DEV) * th.abs().mean(); opts = torch.tensor(B, dtype=torch.int32, device=DEV)
for k_, s_ in (('after.weight', .3), ('back.weight', .1), ('ask.weight', .08), ('wide.weight', .25), ('eye2.weight', .3), ('read2.weight', .3), ('past.weight', .2), ('rest.key', .3), ('rest.where', .3)): a_, b_, _z = OFF[k_]; th[:, a_:b_] = s_ * torch.randn(M, b_ - a_, generator=g, device=DEV)
a_, b_, _z = OFF['gain.weight']; th[:, a_:b_] = 0
X, a, LP, V_, R, mk, end, hand = live(th, rooms([{k: 7 for k in KINDS}] * M), 9, opts=opts); M, T, n = a.shape; al = (mk & 1).double(); last = torch.zeros(M, T, n, 24, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & 2) > 0).view(M, 1, 1, 1); adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V_ + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV)
with torch.no_grad(): mine = push(th, X, a, lp0, adv, ret, R, mk, hand, last, opts)
for m in range(M):
    w = th[m:m + 1].double().detach().requires_grad_(); ps = named(w); op = int(opts[m]); st = PL.fresh(1, n, torch.double, op); lp, v, fo = [], [], []; Xd = X[m:m + 1].double()
    for t in range(T):
        x = Xd[:, t]; o = PL.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, torch.arange(n), aa]); v.append(o[1][0]); fo.append(o[2][0, torch.arange(n), aa])
        if t + 1 < T: led = st[3].clone(); on = al[m, t] > 0; e = Xd[0, t + 1, :, 34 + 8:34 + 12]; led[0, torch.arange(n, device=DEV)[on], aa[on]] = e[on]; st = (st[0], st[1], st[2], led)
    lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al[m]).sum() / al[m].sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - R[m].double() * 10) ** 2); G, = torch.autograd.grad(loss, w); G = named(G); my = named(mine)
    print('gifts', op, '| log chance, largest difference %.1e' % float(((lp - LP[m]) * al[m]).abs().max()), 'worth %.1e' % float(((v - V_[m]) * al[m]).abs().max()), '| push, largest relative difference', '%.1e in %s, all in one row %.1e' % (*max((float((my[k][m] - G[k][0]).norm() / G[k][0].norm()), k) for k in G if float(G[k].norm()) > 0), float(sum(((my[k][m] - G[k][0]) ** 2).sum() for k in G)) ** .5 / float(sum((G[k][0] ** 2).sum() for k in G)) ** .5), '| recall wires %.1e of size %.1e' % (float((my['back.weight'][m] - G['back.weight'][0]).norm()), float(G['back.weight'].norm())), 'setting wires %.1e of size %.1e' % (float((my['wide.weight'][m] - G['wide.weight'][0]).norm()), float(G['wide.weight'].norm())), flush=True)
