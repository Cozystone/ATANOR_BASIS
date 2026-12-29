"""(12-30, seat 기억, walls 1 and 6) In which measure should a link be slowed for the sake of the old rooms?  Nothing is learnt here; the brain is held still, everything is read from pushes of single rooms.
   harm of a way D = half the mean over old rooms of (push of that room . D)^2: the whole Fisher of the old rooms, not only its diagonal.
   1. do the ways my 32 copies really went (s2: 7, s3: c) harm the old rooms as this measure says?  (the diagonal alone said nothing: alike .01 on c)
   2. for each rule of the step: gain G of the new kind for one room lived, shaking N by the chance in that room, shaking S by the steady part.  After n rooms: gain nG, harm (nN + n^2 S) / 2.
      adam  step / root of the mean square      F  step / mean square in the old rooms, link by link      turned  the same, but seen along the directions in which the old rooms really push (rows and columns of every matrix turned to the axes of their own pushes; EKFAC, George et al. 2018)
      ..x speeds   times a speed for every row, found on the two OTHER new kinds
python metric.py ROOMS_OLD KINDS"""
import sys, os, time; NO, KS = int(sys.argv[1]), sys.argv[2]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; M = 16; th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); mu = sd = None
def rec(plan, seed):
    global mu, sd
    X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), plan, OP, seed, act=True, floors=(.2,), T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]
    if mu is None: mu, sd = al.mean(), al.std()
    return [X, a, LP, ((adv - mu) / sd).contiguous(), adv + V, FE, mk, hand, last, EL, EW]
cnt = torch.full((M,), 64., device=DEV); one = lambda Z, j: E.push(th, *[z.index_select(2, torch.tensor([j], device=DEV)) for z in Z], opts, cnt=cnt).nan_to_num(0, 0, 0)
sh = torch.load('../memory_seat/shapes.pt'); LAY = [(k, a, b, s) for k, a, b, s in sh['names'] if len(s) == 2 and min(s) > 1]; row = sh['row'].to(DEV); nr = int(row.max()) + 1
A = rec([(k, NO // M // 16) for k in CH], 910001); n = A[1].shape[2]; F = torch.zeros(P, device=DEV); L = {k: torch.zeros(s[0], s[0], device=DEV) for k, a, b, s in LAY}; R_ = {k: torch.zeros(s[1], s[1], device=DEV) for k, a, b, s in LAY}
REAL, WAY, NAMES, PR = [], [], [], []
for r_, d_ in (('night/live/f1', 8), ('night/live/h1', 4)):
    if os.path.exists(f'{r_}/d{d_}.pt'): b_ = torch.load(f'{r_}/d{d_}.pt'); x0, x1 = torch.load(f'{r_}/x0.pt')[0], torch.load(f'{r_}/x{d_}.pt')[0]; REAL.append(x1 - x0); WAY.append(E.load([{k: v for k, v in q.items()} for q in b_]) if False else torch.stack([torch.cat([q[k].reshape(-1).to(DEV) for k, *_ in sh['names']]) for q in b_]) - th[0]); NAMES += [r_[-2:] + ' ' + x for x in torch.load(f'{r_}/now.pt')['arms']]
WAY = torch.cat(WAY)
for j in range(n):
    g = one(A, j); F += (g * g).sum(0); PR.append(g @ WAY.T)
    for k, a, b, s in LAY: w = g[:, a:b].view(M, *s); L[k] += torch.bmm(w, w.transpose(1, 2)).sum(0); R_[k] += torch.bmm(w.transpose(1, 2), w).sum(0)
F /= n * M; U = {k: (torch.linalg.eigh(L[k].double())[1].float(), torch.linalg.eigh(R_[k].double())[1].float()) for k, *_ in LAY}
def turn(g, back=False):      # every matrix of pushes seen along the axes of the old pushes
    o = g.clone()
    for k, a, b, s in LAY: l, r = U[k]; w = g[:, a:b].reshape(-1, *s); o[:, a:b] = (l @ w @ r.T if back else l.T @ w @ r).reshape(-1, b - a)
    return o
FT = torch.zeros(P, device=DEV)
for j in range(n): FT += (turn(one(A, j)) ** 2).sum(0)
FT /= n * M; print('axes ready %.0f s' % (time.time() - t0), flush=True); del A
top = lambda f: float((f.sort(descending=True).values[:P // 100]).sum() / f.sum()); print('share of all pushing in the first hundredth of links: as they are %.2f, turned %.2f' % (top(F), top(FT)))
B = rec([(k, 32 // 1) for k in CH[:]] if NO < 0 else [(k, 2) for k in CH], 910002); GB = torch.cat([one(B, j) for j in range(B[1].shape[2])]); kind = torch.tensor([i for i in range(16) for _ in range(2)], device=DEV).repeat_interleave(M); print('old rooms for the harm', len(GB), '%.0f s' % (time.time() - t0), flush=True)
harm = lambda D: ((GB @ D.T) ** 2).mean(0) / 2
real = torch.cat(REAL, 1).to(DEV); pr = torch.cat(PR).view(n, M, -1).permute(2, 0, 1); kd = torch.arange(16, device=DEV).repeat_interleave(NO // M // 16)      # copies x rooms; which old kind each of the n rooms is
fo = torch.stack([pr[:, kd == q].mean((1, 2)) for q in range(16)]); so = torch.stack([(pr[:, kd == q] ** 2).mean((1, 2)) / 2 for q in range(16)]); di = .5 * (WAY * WAY) @ F; loss = -real; cc = lambda x, y: float(torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1]); rk = lambda x: x.flatten().argsort().argsort().float()
print('1. %d copies that really lived, %d old kinds: what was lost against what the measures say' % (real.shape[1], 16)); print('   by copy (mean over the old kinds): first order %.2f, whole Fisher %.2f, its diagonal %.2f, length %.2f | in order: %.2f %.2f %.2f %.2f' % tuple(f(loss.mean(0), x) for f in (cc, lambda a, b: cc(rk(a), rk(b))) for x in (fo.mean(0), so.mean(0), di, WAY.norm(dim=1))))
print('   by copy and kind: first order %.2f, whole Fisher %.2f | in order: %.2f %.2f' % (cc(loss, fo), cc(loss, so), cc(rk(loss), rk(fo)), cc(rk(loss), rk(so)))); d1 = lambda x: x - x.mean(1, keepdim=True); print('   the same, every kind against its own mean over the copies: first order %.2f, whole Fisher %.2f; every copy against its own mean over the kinds: %.2f %.2f' % (cc(d1(loss), d1(fo)), cc(d1(loss), d1(so)), cc(d1(loss.T), d1(fo.T)), cc(d1(loss.T), d1(so.T))))
X_ = torch.stack([fo.flatten(), so.flatten(), torch.ones(fo.numel(), device=DEV)], 1).double(); w_ = torch.linalg.lstsq(X_, loss.flatten().double()[:, None]).solution[:, 0]; print('   best mix: lost = %.2f x first order + %.2f x whole Fisher %+.3f, alike %.2f' % (*[float(x) for x in w_], cc((X_ @ w_).float(), loss)))
for m in range(real.shape[1]): print('   %-32s lost %6.3f | first %7.4f whole %7.4f diagonal %7.4f length %5.2f' % (NAMES[m], loss[:, m].mean(), fo[:, m].mean(), so[:, m].mean(), di[m], WAY[m].norm()))
print('by old kind, mean over copies: lost / first order / whole Fisher:', ' '.join('%s %.2f/%.3f/%.3f' % (CH[q], loss[q].mean(), fo[q].mean(), so[q].mean()) for q in range(16)), flush=True)
# 2.
G, m1, m2, sq = {}, {}, {}, {}
for i, k in enumerate(KS):
    Z = rec([(k, 64)], 920000 + i); gs = [one(Z, j) for j in range(16)]; G[k] = torch.cat(gs).half() if False else torch.cat(gs); a_, b_, s_ = torch.zeros(P, device=DEV), torch.zeros(P, device=DEV), torch.zeros(P, device=DEV)
    for j in range(64): g = one(Z, j) if j >= 16 else gs[j]; s_ += (g * g).sum(0); (a_ if j % 2 else b_).add_(g.sum(0))
    m1[k], m2[k], sq[k] = a_ / 512, b_ / 512, s_ / 1024; print(k, '%.0f s' % (time.time() - t0), end=' ', flush=True)
print(); used = F > 0; e1, e2 = F[used].mean() * .01, FT[FT > 0].mean() * .01; aF, aT = used / (F + e1), (FT > 0) / (FT + e2); rows = lambda x: torch.zeros(nr, device=DEV).index_add_(0, row, x)
def rule(name, k):      # a linear map of the push: what comes out for pushes (rooms x links)
    o = [x for x in KS if x != k]
    if name == 'adam': c = used / (sq[k] / 4 + 1e-12).sqrt(); return lambda g: c * g
    if name == 'F': return lambda g: aF * g
    if name == 'turned': return lambda g: turn(aT * turn(g), True)
    if name == 'F x speeds': r = (rows(aF * sum(m1[x] * m2[x] for x in o)) / rows(aF ** 2 * sum(sq[x] for x in o) * F).clamp(min=1e-30)).clamp(min=0)[row]; return lambda g: r * aF * g
    if name == 'turned x speeds': t1, t2 = {x: turn(m1[x][None])[0] for x in o}, {x: turn(m2[x][None])[0] for x in o}; st = {x: (turn(G[x]) ** 2).mean(0) for x in o}; r = (rows(aT * sum(t1[x] * t2[x] for x in o)) / rows(aT ** 2 * sum(st[x] for x in o) * FT).clamp(min=1e-30)).clamp(min=0)[row]; return lambda g: turn(r * aT * turn(g), True)
print('for one room lived: gain G (G = 1 for all), shaking by chance N, by the steady part S; harm after n rooms at such a speed that the gain is the same | gain for the same harm against adam at n = 100, 800, 5000')
for k in KS:
    ref = None
    for name in ('adam', 'F', 'turned', 'F x speeds', 'turned x speeds'):
        f = rule(name, k); d1, d2 = f(m1[k][None])[0], f(m2[k][None])[0]; gain = float((d1 @ m2[k] + d2 @ m1[k]) / 2); D = f(G[k]); N = float(harm(D).mean()) * 2; x1, x2 = GB @ d1, GB @ d2; S = float((x1 * x2).mean()); N -= S; e = [gain / max(N / q + S, 1e-30) ** .5 for q in (100, 800, 5000)]; ref = ref or e; first = float((x1.mean() + x2.mean()) / 2) / gain; print(f'  {k} {name:16s} N {N / gain ** 2:9.3f} S {S / gain ** 2:9.5f} (S n/N at 800: {S * 800 / N:5.2f}) old rooms pulled {first:+.2f} | ' + ' '.join('%5.2f' % (x / y) for x, y in zip(e, ref)), flush=True)
print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
