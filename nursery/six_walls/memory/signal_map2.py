"""(12-30, seat 기억, wall 6) Does a speed fitted on some new kinds of room serve another new kind?  Eight new kinds, one left out at a time.  And how fine must the speeds be: one for every link, every cell (row or column of a matrix), or every part of the brain (matrix)?
The brain is held still; the pushes of every room are gathered in four quarters: speeds are fitted on two of them, the gain is read on the other two.
eff = steady gain of the new kind for the same shaking of the old rooms (first order), against Adam as it is = 1.   python signal_map2.py ROOMS_PER_KIND KINDS"""
import sys, os, time; NN, NEW = int(sys.argv[1]), sys.argv[2]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False)
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; M = 16; th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); t0 = time.time()
def rec(plan, seed):
    Z = Y.lives(E.named(th), plan, OP, seed, act=True, floors=(.2,), T=64, rec=True)[1]; X, a, LP, V, R, mk, _, hand, DT, FE = Z; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); return [X, a, LP, adv, adv + V, FE, mk, hand, last, EL, EW]
S = {}; mu = sd = None
for i, k in enumerate(['old'] + list(NEW)):
    Z = rec([(q, max(1, NN // M // 4)) for q in CH] if k == 'old' else [(k, NN // M)], 670000 + i); al = Z[3][(Z[6] & 1) > 0]
    if mu is None: mu, sd = al.mean(), al.std()
    n = Z[1].shape[2]; Q = torch.zeros(4, P, device=DEV, dtype=torch.float64); sq = torch.zeros(P, device=DEV, dtype=torch.float64); cnt = torch.full((M,), 64., device=DEV)
    for j in range(n): x = [z.index_select(2, torch.tensor([j], device=DEV)) for z in Z]; x[3] = ((x[3] - mu) / sd).contiguous(); g = E.push(th, *x, opts, cnt=cnt).double(); Q += g.view(4, M // 4, P).sum(1); sq += g.square().sum(0)
    N = M * n; Q /= N / 4; sq /= N; S[k] = dict(fit=Q[0] * Q[1], test=Q[2] * Q[3], m=Q.mean(0), sq=sq, var=(sq - Q.mean(0) ** 2).clamp(min=0) * N / (N - 1)); print(k, '%.0f s' % (time.time() - t0), end=' ', flush=True)
F = S['old']['sq']; used = F > 0; eps = F[used].mean() * .01; vp = {k: (S[k]['var'] + S['old']['var']) / 8 + (.5 * (S[k]['m'] + S['old']['m'])) ** 2 + 1e-30 for k in NEW}; print()
# groups: which part (matrix), which row, which column every link belongs to
part, row, col = (torch.zeros(P, dtype=torch.long, device=DEV) for _ in range(3)); names, r0, c0 = [], 0, 0
for i, (k, (a, b, s)) in enumerate(E.OFF.items()): z = torch.arange(b - a, device=DEV); w = s[-1] if len(s) > 1 else 1; part[a:b] = i; row[a:b] = r0 + z // w; col[a:b] = c0 + z % w; r0 += (b - a + w - 1) // w; c0 += w; names.append(k)
summ = lambda x, G, n: torch.zeros(n, device=DEV, dtype=torch.float64).index_add_(0, G[used], x[used]); base = {'F': 1 / (F + eps), 'adam': None}
def eff(k, al): return float((al * S[k]['test'])[used].sum() / (al ** 2 * vp[k] * F)[used].sum().sqrt())
def fit(src, b, G, n):      # one number for every group, best for the kinds in src taken together
    r = 0
    for x in src: a = base['F'] if b == 'F' else 1 / vp[x].sqrt(); num, den = summ(a * S[x]['fit'], G, n), summ(a ** 2 * vp[x] * F, G, n); r = r + (num / den.clamp(min=1e-30)).clamp(min=0) / float((num.sum() / den.sum().sqrt()).abs())
    return r[G]
one = torch.arange(P, device=DEV); GR = {'part': (part, len(names)), 'row': (row, r0), 'column': (col, c0), 'link': (one, P)}; T = {}
for k in NEW:
    al0 = 1 / vp[k].sqrt(); e0 = eff(k, al0); o = [x for x in NEW if x != k]; out = {'F alone': eff(k, base['F']) / e0}
    for b in ('adam', 'F'):
        a = al0 if b == 'adam' else base['F']
        for g_, (G, n) in GR.items(): out[f'{b} x {g_}, others'] = eff(k, a * fit(o, b, G, n)) / e0; out[f'{b} x {g_}, itself'] = eff(k, a * fit([k], b, G, n)) / e0
    r, c = fit(o, 'F', row, r0), fit(o, 'F', col, c0); out['F x row x column, others'] = eff(k, base['F'] * r * c) / e0; l = fit(o, 'F', one, P); out['F x (link + mean), others'] = eff(k, base['F'] * (l + l[used].mean())) / e0; out['F x root of link, others'] = eff(k, base['F'] * l.sqrt()) / e0; T[k] = out
print('eff against Adam as it is'.ljust(30), ' '.join(f'{k:>5s}' for k in NEW), ' | mean, least')
for n in T[NEW[0]]: v = [T[k][n] for k in NEW]; print(n.ljust(30), ' '.join('%5.2f' % x for x in v), ' | %.2f %.2f' % (sum(v) / len(v), min(v)))
r = {k: fit([k], 'F', part, len(names)) for k in NEW}; use = [i for i in range(len(names)) if (used & (part == i)).sum() > 0]; print('speed that fits every part (over F), every kind to its own mean = 1:')
for i in sorted(use, key=lambda i: -float(sum(r[k][part == i][0] / torch.stack([r[k][part == j][0] for j in use]).mean() for k in NEW))): print('  %-20s %7d links' % (names[i], int((used & (part == i)).sum())), ' '.join('%5.2f' % float(r[k][part == i][0] / torch.stack([r[k][part == j][0] for j in use]).mean()) for k in NEW))
torch.save(dict(F=F.float().cpu(), eps=float(eps), S={k: {a: b.float().cpu() for a, b in s.items()} for k, s in S.items()}), '../memory_seat/signal_map2.pt'); print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
