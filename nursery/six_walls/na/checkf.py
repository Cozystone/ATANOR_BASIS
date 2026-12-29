# is the push of enginef.py the true slope of the brain of foodmind.py?  two births, twelve lives of the lottery, against torch's own slopes in double numbers
import sys, os, time, math; sys.path[:0] = ['fast9', '.', 'gates', 'body']; GIFT = int(os.environ.get('GIFT', 0)); FILES = sys.argv[1:]; sys.argv = ['x', '-']; sys.path.insert(0, "../na_check")
import torch, infant2 as I, roomLot as RL, anymind as Y
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, DEV = Y.E, Y.J, Y.DEV; OP = 1901858568 | GIFT; ROOM = os.environ.get('ROOM', 'Ⓐ')
th = E.load(FILES); M = len(FILES); a_, b_, _ = E.OFF['bank.trust']; th[:, a_] = math.log(.3); th = E.mind_born(th, [1 + m for m in range(M)]) if GIFT & J.MIND else th; n = 12; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV)
if GIFT & J.MIND: c, d, _ = E.OFF['bank.mear']; th[:, c:d] = 0.
def brain(th): p = E.named(th); p['food'] = torch.stack([p['bank.trust'][:, 0], torch.zeros(M, device=DEV)], 1); return p
Y.FT_.clear()
with torch.no_grad(): _, Z = Y.lives(brain(th), [(ROOM, n)], OP, 5, act=True, floors=(0., .2), rec=True)
FT = torch.stack(Y.FT_, 1); X, a, LP, V, R, mk, _, hand, DT, FE = Z; T = a.shape[1]; g = torch.Generator(device=DEV).manual_seed(4); adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV); last = torch.zeros(M, T, n, 24, device=DEV); EL, EW = E.gone(DT, opts)
with torch.no_grad(): mine = E.named(E.push(th, X, a, lp0, adv, ret, FE, mk, hand, last, EL, EW, FT, opts))
al = (mk & 1).double()
for m in range(M):
    ps = {k: v[m:m + 1].double().detach().requires_grad_() for k, v in E.named(th).items()}; ps2 = dict(ps); ps2['food'] = torch.stack([ps['bank.trust'][:, 0], torch.zeros(1, device=DEV, dtype=torch.double)], 1); st = J.fresh(1, n, torch.double, opts=OP); lp, v, fo, ft = [], [], [], []; Xd = X[m:m + 1].double()
    for t in range(T): x = Xd[:, t]; o = J.beat(ps2, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, torch.arange(n), aa]); v.append(o[1][0]); fo.append(o[2][0, torch.arange(n), aa]); ft.append(st[5][0, :, 16:32])
    lp, v, fo, ft = torch.stack(lp), torch.stack(v), torch.stack(fo), torch.stack(ft); f = lambda x: (x * al[m]).sum() / al[m].sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - FE[m].double() * 10) ** 2); G = dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True)))
    er = {k: float((mine[k][m] - G[k][0]).norm() / G[k][0].norm().clamp(min=1e-9)) for k in G if G[k] is not None and float(G[k].abs().max()) > 1e-9}; w = sorted(er.items(), key=lambda x: -x[1])[:6]
    print('birth', m, 'log chance, largest difference %.1e' % float(((lp - LP[m]) * al[m]).abs().max()), '| food errors %.1e' % float((ft - FT[m]).abs().max()), '| worst slopes', ' '.join('%s %.1e' % x for x in w), '| trust', '%.1e' % er['bank.trust'], 'size of its slope %.1e' % float(G['bank.trust'].norm()), flush=True)
