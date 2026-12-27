# the bank of eight sheets (gift 134217728), few lives so that it fits beside a rearing: lives of uneven looks: living and every push against the slow judge's net, differentiated by torch in double; and at one look a second the new nursery is the old one, number for number.  python fast4/t26.py
import sys; ARG_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, plain_5 as PL, engine as E
from engine import *
B = [int(x) for x in ARG_] or [1291 + 2048, 1289 + 2048 + 32768, 1289 + 2048 + 32768 + 65536, 1291 + 16384, 11 + 2048 + 32768 + 65536, 1289 + 2048 + 4096 + 16384 + 32768, 1803 + 2048 + 8192 + 65536]; M = len(B); th = E.born(range(1, M + 1)); g = torch.Generator(device=DEV).manual_seed(4); th = th + .15 * torch.randn(th.shape, generator=g, device=DEV) * th.abs().mean(); opts = torch.tensor(B, dtype=torch.int32, device=DEV)
for k_, s_ in (('after.weight', .3), ('back.weight', .1), ('ask.weight', .08), ('wide.weight', .25), ('eye2.weight', .3), ('read2.weight', .3), ('past.weight', .2), ('rest.key', .3), ('rest.where', .3), ('bind.weight', .4), ('beat.weight', .2), ('beat.bias', .5)): a_, b_, _z = OFF[k_]; th[:, a_:b_] = s_ * torch.randn(M, b_ - a_, generator=g, device=DEV)
a_, b_, _z = OFF['bank.read']; th[:, a_:b_] = .3 * torch.randn(M, b_ - a_, generator=g, device=DEV)
for k_ in ('bank.look', 'bank.near', 'bank.place', 'bank.lamp', 'bank.sound', 'bank.past', 'bank.rest', 'bank.ear'): a_, b_, _z = OFF[k_]; th[:, a_:b_] += .2 * torch.randn(M, b_ - a_, generator=g, device=DEV)
a_, b_, _z = OFF['bank.trust']; th[:, a_ + 1:b_] = .5 * torch.randn(M, b_ - a_ - 1, generator=g, device=DEV)
a_, b_, _z = OFF['hand.prior']; th[:, a_:b_] = .25 + .3 * torch.randn(M, b_ - a_, generator=g, device=DEV); a_, b_, _z = OFF['hand.pace']; th[:, a_:b_] = torch.tensor([.3, 2.], device=DEV) + .5 * torch.randn(M, 2, generator=g, device=DEV)
a_, b_, _z = OFF['gain.weight']; th[:, a_:b_] = 0
X, a, LP, V_, R, mk, end, hand, DT, FE = live(th, rooms([{'V': 5, 'H': 3, 'G': 2}] * M), 9, opts=opts, **(dict(gap=.25, span=64., T=256) if os.environ.get('QUICK') else dict(gap=0., uneven=torch.ones(M, device=DEV), runs=torch.full((M,), .5, device=DEV)) if os.environ.get('RUNS') else dict(gap=-1.))); M, T, n = a.shape; al = (mk & 1).double(); last = torch.zeros(M, T, n, 24, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & 2) > 0).view(M, 1, 1, 1); adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V_ + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV); EL, EW = gone(DT, opts)
print('seconds between looks: least %.3f mean %.3f most %.3f' % (float(DT.min()), float(DT.mean()), float(DT.max())), '| lives last %.0f to %.0f s' % (float(DT.sum(1).min()), float(DT.sum(1).max())))
with torch.no_grad(): mine = push(th, X, a, lp0, adv, ret, FE, mk, hand, last, EL, EW, opts)
for m in range(M):
    w = th[m:m + 1].double().detach().requires_grad_(); ps = named(w); op = int(opts[m]); st = PL.fresh(1, n, torch.double, op); lp, v, fo = [], [], []; Xd = X[m:m + 1].double(); el = torch.ones(1, n, dtype=torch.double, device=DEV)
    for t in range(T):
        x = Xd[:, t]; o = PL.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op, el); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, torch.arange(n), aa]); v.append(o[1][0]); fo.append(o[2][0, torch.arange(n), aa]); el = DT[m:m + 1, t].double()
        if t + 1 < T: led = st[3].clone(); on = al[m, t] > 0; e = Xd[0, t + 1, :, 34 + 8:34 + 12]; led[0, torch.arange(n, device=DEV)[on], aa[on]] = e[on]; st = (st[0], st[1], st[2], led, *st[4:])
    lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al[m]).sum() / al[m].sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - FE[m].double() * 10) ** 2); G, = torch.autograd.grad(loss, w); G = named(G); my = named(mine)
    if op & BANK: print('      bank, relative difference of every push:', ' '.join('%s %.1e' % (k[5:], float((my[k][m] - G[k][0]).norm() / G[k][0].norm())) for k in G if k.startswith('bank')), '| how evenly the eight are listened to at the end (8 = evenly): %.1f' % float((1 / ((-ps['bank.trust'][0, 0].exp() * st[5] + ps['bank.trust'][0, 1:]).softmax(2) ** 2).sum(2)).mean()))
    if op & PL.LEAD: print('      hand, relative difference of every push:', ' '.join('%s %.1e' % (k, float((my[k][m] - G[k][0]).norm() / G[k][0].norm())) for k in G if k.startswith('hand')))
    print('gifts', op, '| log chance, largest difference %.1e' % float(((lp - LP[m]) * al[m]).abs().max()), 'worth %.1e' % float(((v - V_[m]) * al[m]).abs().max()), '| push, largest relative difference', '%.1e in %s, all in one row %.1e' % (*max((float((my[k][m] - G[k][0]).norm() / G[k][0].norm()), k) for k in G if float(G[k].norm()) > 0), float(sum(((my[k][m] - G[k][0]) ** 2).sum() for k in G)) ** .5 / float(sum((G[k][0] ** 2).sum() for k in G)) ** .5), flush=True)
# the surprises over seconds
adv2 = gae(R, V_, mk, .95, .95, DT); m_, j_ = 1, 3; last_, nv, on = 0., 0., 0.
worst = 0.
for t in reversed(range(T)):
    d = float(DT[m_, t, j_]); de = float(R[m_, t, j_]) * 10 + .95 ** d * nv * on - float(V_[m_, t, j_]); last_ = de + (.95 * .95) ** d * last_ * on; worst = max(worst, abs(last_ - float(adv2[m_, t, j_]))); nv = float(V_[m_, t, j_]); on = float(int(mk[m_, t, j_]) & 1)
print('surprises, largest difference %.1e' % worst)
