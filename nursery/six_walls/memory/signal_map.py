"""(12-30, seat 기억, wall 6) The price of giving every link its own speed, before building it.  The brain is held still; every room lived gives one push, and for every link we keep how steady (mean) and how noisy (spread) the pushes of each kind of room are.
a. is what there is to learn gathered in few links?   b. are the links that a first new kind (c) pushes steadily also those that a second one (7, k) pushes steadily?
c. for the same gain in the new kind, how much less do the old rooms get shaken if every link has the speed that fits it (known perfectly; learnt from another new kind; learnt from the old rooms alone)?
python signal_map.py ROOMS_PER_NEW_KIND"""
import sys, os, time; NN = int(sys.argv[1]); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False)
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; NEW = 'c7k'; M = 16; th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); t0 = time.time(); print('links', P)
def rec(plan, seed):      # what is lived, and for every look the surprise and the lesson of worth
    Z = Y.lives(E.named(th), plan, OP, seed, act=True, floors=(.2,), T=64, rec=True)[1]; X, a, LP, V, R, mk, _, hand, DT, FE = Z; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); return [X, a, LP, adv, adv + V, FE, mk, hand, last, EL, EW]
D = {k: rec([(k, NN // M)], 660000 + i) for i, k in enumerate(NEW)}; D['old'] = rec([(k, max(1, NN // M // 4)) for k in CH], 660100); print('lived %.0f s' % (time.time() - t0), {k: tuple(v[1].shape) for k, v in D.items()})
al = torch.cat([v[3][(v[6] & 1) > 0] for v in D.values()]); mu, sd = al.mean(), al.std()
S = {}
for k, Z in D.items():
    n = Z[1].shape[2]; s = [torch.zeros(P, device=DEV, dtype=torch.float64) for _ in range(4)]; cnt = torch.full((M,), 64., device=DEV); per = {}
    for j in range(n):
        q = torch.tensor([j], device=DEV); x = [z.index_select(2, q) for z in Z]; x[3] = ((x[3] - mu) / sd).contiguous(); g = E.push(th, *x, opts, cnt=cnt).double(); s[0] += g[:M // 2].sum(0); s[1] += g[M // 2:].sum(0); s[2] += g.square().sum(0)
        if k == 'old': kk = CH[j // (n // 16)]; per.setdefault(kk, torch.zeros(P, device=DEV, dtype=torch.float64)); per[kk] += g.square().sum(0) / (M * (n // 16))
    N = M * n; S[k] = dict(A=s[0] / (N / 2), B=s[1] / (N / 2), m=(s[0] + s[1]) / N, sq=s[2] / N, n=N, per=per)
print('pushed %.0f s' % (time.time() - t0))
for k, s in S.items(): s['var'] = (s['sq'] - s['m'] ** 2).clamp(min=0) * s['n'] / (s['n'] - 1)
F = S['old']['sq']; used = (F > 0) & (S['c']['sq'] > 0); print('links that are ever pushed: %.2f of all' % float(used.double().mean()))
f = lambda v: ' '.join('%.2f' % float(x) for x in v)
# ---- a. how gathered: the steady part, told apart from noise by two halves of the rooms, in units of each link's own usual push
for k in list(NEW) + ['old']:
    s = S[k]; rms = (.5 * s['sq'] + .5 * F).sqrt() + 1e-12; t2 = (s['m'] ** 2 / (s['var'] / s['n'] + 1e-30))[used]; both = (s['A'] * s['B'] / rms ** 2)[used]; tot = float(both.sum()); r1 = float(both.sum() / (s['sq'] / rms ** 2)[used].sum()); order = (s['A'].abs() / rms)[used].argsort(descending=True); got = both[order].cumsum(0) / tot
    print(f'a. {k:3s}: steady share of one room\'s push {r1:.3f} | links ranked on one half of the rooms, steady part found in the other half within the first 1, 3, 10, 30 per cent of links:', f([got[int(len(got) * q) - 1] for q in (.01, .03, .1, .3)]), '| links steady beyond doubt (4 spreads): %.3f' % float((t2 > 16).double().mean()))
# ---- b. do two kinds push the same links steadily (size, whatever the sign), and the same way?
nz = lambda k, h: (S[k][h] / ((.5 * S[k]['sq'] + .5 * F).sqrt() + 1e-12))[used]; rank = lambda x: x.argsort().argsort().double()
for x, y in (('c', 'c'), ('7', '7'), ('c', '7'), ('c', 'k'), ('7', 'k'), ('c', 'old'), ('7', 'old')):
    u, v = nz(x, 'A'), nz(y, 'B'); print(f'b. {x}-{y}: size alike (order) %.2f, direction alike (cosine) %.2f' % (float(torch.corrcoef(torch.stack([rank(u.abs()), rank(v.abs())]))[0, 1]), float((u * v).sum() / (u.norm() * v.norm()))))
# ---- c. new gained for the same shaking of the old
def worth(k, al):      # al: the speed of every link.  first-order gain of kind k (steady part, both halves apart) over the shaking of the old rooms that one push of 2 new and 2 old rooms brings (its noise, weighed by how much every link matters to the old rooms)
    s = S[k]; gain = (al * s['A'] * s['B'])[used].sum(); var = (s['var'] * 2 + S['old']['var'] * 2) / 16; shake = (al ** 2 * var * F)[used].sum().sqrt(); return float(gain / shake)
for k in '7ck':
    rms = (.5 * S[k]['sq'] + .5 * F).sqrt() + 1e-12; base = worth(k, 1 / rms); out = {}
    def fit(src, half=None):      # the speed that fits: steady part squared over noise and over what it means to the old
        s = S[src]; e2 = ((s['A'] * s['B']) if half is None else s[half] ** 2 - 2 * s['var'] / s['n']).clamp(min=0); return e2 / (s['var'] * F + 1e-30)
    out['every link alike in raw push'] = worth(k, torch.ones_like(F)); out['careful of the old only (1 / what it means to them)'] = worth(k, 1 / (F + F[used].mean() * .01)); out['as Adam, but only links steady in the kind itself (half of rooms)'] = worth(k, (S[k]['A'].abs() / rms > (S[k]['A'].abs() / rms)[used].quantile(.9) if used.sum() < 1.6e7 else 0) / rms)
    for o in [x for x in 'c7k' if x != k]: out[f'as Adam, only the tenth of links steadiest in {o}'] = worth(k, (S[o]['m'].abs() / rms > (S[o]['m'].abs() / rms)[used].quantile(.9)) / rms); out[f'fitted on {o}'] = worth(k, fit(o))
    out['fitted on the old rooms'] = worth(k, fit('old')); print(f'c. {k}: new gained for the same shaking of the old, against Adam as it is (1.00):', ' | '.join(f'{n} {v / base:.2f}' for n, v in out.items()))
torch.save({k: {a: b.float().cpu() for a, b in s.items() if torch.is_tensor(b)} for k, s in S.items()}, '../memory_seat/signal_map.pt'); print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
