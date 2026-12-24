# price before building: a grown infant, untouched, with a one-stroke memory laid beside it by hand.  wish of a thing += B x what such a thing in such a scene felt like (worth 0 when nothing like it was lived).   python tmp/g3lead/addmem.py N ROOMS BIRTHS
import sys; sys.path[:0] = ['D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast2']; A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch, plain_3 as J, infant2 as I; sys.path.insert(0, 'tmp/g3lead')
from plain_3 import *
G_ = dict(look=(0, 8), place=(8, 11), store=(11, 12), lamp=(12, 13), sound=(13, 21), felt=(21, 38), beside=(38, 46)); names = list(G_); SC = torch.cat([torch.ones(11), torch.full((2,), 2 ** .5), torch.ones(8), torch.full((17,), .7), torch.ones(8)]).to(DEV); own = torch.zeros(46, dtype=torch.long)
for q_, (a_, b_) in enumerate(G_.values()): own[a_:b_] = q_
O = torch.nn.functional.one_hot(own, len(names)).float().to(DEV); E3 = torch.eye(K, device=DEV)
def masks(m, p, sel, seed=1): g = torch.Generator().manual_seed(seed); pk = (torch.rand(m, len(names), generator=g) < p).float(); pk *= torch.tensor([float(x in sel) for x in names]); pk[pk.sum(1) == 0, 0] = 1.; return pk.to(DEV)
@torch.no_grad()
def life(p, room, n, seed, opts, B, pk, fed, kap=4., rate=.6, beta=1., alpha=.01):
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2 if fed else 0.; w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = fresh(M, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); hit = ask = 0.; m = len(pk); i = torch.arange(N, device=DEV); U, Y, on, Gs, Vo = torch.zeros(N, L, 46, device=DEV), torch.zeros(N, L, device=DEV), torch.zeros(N, L, device=DEV), torch.ones(N, m, L, device=DEV), torch.full((N, m), 1. / m, device=DEV); whole = 0.
    for t in range(L):
        w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st = beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); lg = lg.reshape(N, A); led = st[3].view(N, A, A); tot = look.sum(1, keepdim=True); u = torch.cat([look, E3.expand(N, K, K), w.store[:, None, None].expand(N, K, 1), w.lamp[:, None, None].expand(N, K, 1).float(), w.sound[:, None].expand(N, K, W), felt[:, None].expand(N, K, 17), tot - look], 2) * SC; c = max(t, 1)
        s = (-kap / 2 * torch.einsum('nkeg,mg->nmke', ((u[:, :, None] - U[:, None, :c]) ** 2) @ O, pk)).exp() * on[:, None, None, :c]; x_ = s * Gs[:, :, None, :c]; each = (x_ * Y[:, None, None, :c]).sum(3) / x_.sum(3).clamp(min=1.); val = (Vo[:, :, None] * each).sum(1) * (look.abs().sum(2) > 0)
        a = (lg + B * torch.einsum('nae,ne->na', led, torch.cat([val, torch.zeros(N, 1, device=DEV)], 1))).argmax(1); r, e, ok, pr, _ = w.step(a); hit = hit + V(ok & pr).sum(1); ask = ask + V(pr).sum(1); real = (e < K) & (al > 0); j = e.clamp(max=K - 1); y = r * 10
        x = (y[:, None] - each[i, :, j]) ** 2; Vo = torch.where(real[:, None], (1 - alpha) * torch.softmax(Vo.log() - beta * x, 1) + alpha / m, Vo); Gs[:, :, :c] *= 1 - rate * s[i, :, j] * real[:, None, None].float(); U[:, t], Y[:, t], on[:, t] = u[i, j], y, real.float()
        felt = felt_of(look, e, a, r, al); q = st[3].view(N, A, A); q[i[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]; whole = whole + V(((1 - (1 - w.store) ** 2) * w.alive)).mean(1) / L
    I.Base.floor = 0.; return (hit / ask.clamp(min=1)).mean().item(), V(w.alive.float()).mean().item(), whole.mean().item()
n, ks, fs = int(A_[0]), A_[1], [f'out/snap/g3b_ADGHKNPR_{b}_u2000.pt' for b in A_[2].split(',')]; p = load(fs); pk = masks(24, .5, names); pk2 = masks(24, .5, names[:-1])
for k in ks:
    for nm, q in (('with what lies beside', pk), ('without it', pk2)):
        print(k, f'{nm:22s}', ' | '.join('B %.0f: alive %.2f whole %.2f fed right %.3f' % (B, *life(p, k, n, 5, 3, B, q, False)[1:], life(p, k, n, 5, 3, B, q, True)[0]) for B in (0., 1., 2., 4., 8.)), flush=True)
