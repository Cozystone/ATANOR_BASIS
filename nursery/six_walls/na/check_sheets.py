"""seat na, 12-30: with more sheets than sixteen, does the push still equal the true slope of the walking side, and what does it cost?      SHEETS=64 python ../na_check/check_sheets.py BRAIN BRAIN   (from nursery, on the card)"""
import sys, os, math, time; FILES = sys.argv[1:3]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, engine as E, anyroom as Y, roomLot as RL, infant2 as I; DEV = I.DEV; ON, T, n, M = gift.OP, 64, 12, 2; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
th_ = E.load(FILES); th_[:, E.OFF['bank.trust'][0]] = math.log(.3); print('sheets', J.GB, E.GB, 'numbers of a brain', E.SIZE, flush=True); g = torch.Generator(device=DEV).manual_seed(4); opts = torch.full((M,), ON, dtype=torch.int32, device=DEV)
with torch.no_grad(): _, Z = Y.lives(E.named(th_), [('Ⓐ', n)], ON, 6, act=True, floors=(0., .2), rec=True)
X, a, LP, V, R, mk, _, hand, DT, FE, FT = Z; adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV); EL, EW = E.gone(DT, opts)
with torch.no_grad(): mine = E.named(E.push(th_, X, a, lp0, adv, ret, FE, mk, hand, torch.zeros(M, T, n, 24, device=DEV), EL, EW, opts, FT=FT))
for m in range(M):
    ps = {k: v[m:m + 1].double().detach().requires_grad_() for k, v in E.named(th_).items()}; st = J.fresh(1, n, torch.double, opts=ON); Xd = X[m:m + 1].double(); al = (mk[m] & 1).double(); lp, v, fo = [], [], []; i = torch.arange(n)
    for t in range(T): x = Xd[:, t]; o = J.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, ON); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, i, aa]); v.append(o[1][0]); fo.append(o[2][0, i, aa])
    lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al).sum() / al.sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - FE[m].double() * 10) ** 2); G = dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True)))
    er = {k: float((mine[k][m] - G[k][0]).norm() / G[k][0].norm().clamp(min=1e-9)) for k in G if G[k] is not None and float(G[k].abs().max()) > 1e-9}; w = max(er.items(), key=lambda x: x[1]); print('birth', m, '| walking on the card against double numbers %.0e' % float(((lp - LP[m]) * al).abs().max()), '| push against the true slope: worst wire', w[0], '%.0e' % w[1], '| the trust %.0e' % er.get('bank.trust', 0.), flush=True)
B = 128
for rep in range(2):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
    with torch.no_grad(): _, Z = Y.lives(E.named(th_), [('Ⓐ', B)], ON, 7, act=True, floors=(0., .2), rec=True)
    torch.cuda.synchronize(); t1 = time.time(); X, a, LP, V, R, mk, _, hand, DT, FE, FT = Z; EL, EW = E.gone(DT, opts)
    with torch.no_grad(): E.push(th_, X, a, LP, V, V, FE, mk, hand, torch.zeros(M, T, B, 24, device=DEV), EL, EW, opts, FT=FT)
    torch.cuda.synchronize(); print('two brains of', B, 'lives: walking %.1f s, one push %.2f s, card memory at most %.2f GB' % (t1 - t0, time.time() - t1, torch.cuda.max_memory_allocated() / 2 ** 30), flush=True)
