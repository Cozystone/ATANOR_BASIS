# how much of what is never told can be read from one look's input, from two looks, and from the core?  Readers: a straight line (ridge) and a small net (128 cells), fitted on half of the lives, tried on the other half.
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
import torch; from torch import nn; torch.set_num_threads(6); torch.manual_seed(0)
tag = sys.argv[1]; Z = torch.load(f't2_{tag}.pt'); R8 = 'ADGHKNPR'; KINDS = 'ADGHKNPRU'; EP = 1e-3
X, DT, H, kinds = Z['X'], Z['DT'], Z['H'], Z['kinds'].long(); M, T, n = DT.shape; al = (Z['mk'] & 1) > 0; DT = torch.where(al, DT, 0.); now = torch.cumsum(DT, 1) - DT; whole = lambda s: 1 - (1 - s) ** 2
ok = al[:, 1:] & al[:, :-1]; x1, x0, h1, h0 = X[:, 1:], X[:, :-1], H[:, 1:], H[:, :-1]; dt = DT[:, :-1]; sec = lambda q: torch.floor(q + EP); fresh = (sec(now[:, 1:]) > sec(now[:, :-1])); age = now[:, 1:]; room = kinds[:, None].expand(M, T - 1, n)
fed = (X[:, 1:, :, 50] > 0) & (room == 5) & ok; since = torch.full_like(age, float('nan')); last = torch.full((M, n), float('nan'))
for t in range(T - 1): last = torch.where(fed[:, t], age[:, t], last); since[:, t] = age[:, t] - last
life = (torch.arange(M)[:, None, None] * n + torch.arange(n)[None, None]).expand(M, T - 1, n); half = (torch.arange(n) % 2 == 0)[None, None].expand(M, T - 1, n)
# --- the exact reckoning
w0, w1 = whole(x0[..., 32].double()), whole(x1[..., 32].double()); f = x1[..., 50].double() / 10; can = ok & (f.abs() > 1e-4); est = (w1 - w0) / f; err = ((est - dt).abs() / dt)[can]
print(f'{tag}: seconds of the last look = (wholeness now - wholeness a look ago) / what is felt: possible at {float(can.sum() / ok.sum()):.3f} of the looks, right to 1 % at {float((err < .01).double().mean()):.4f} of those; by room', ' '.join(f"{r} {float((can & (room == KINDS.index(r))).sum() / (ok & (room == KINDS.index(r))).sum()):.2f}" for r in R8), flush=True)


def fit(F, y, m, kind, steps=2500):
    """F: features (N f), y: target (N,) numbers or classes, m: training half -> predictions for all"""
    mu, sd = F[m].mean(0), F[m].std(0) + 1e-6; F = ((F - mu) / sd).clamp(-8, 8); cls = kind != 'num'; C = int(y.max()) + 1 if cls else 1; out = []
    # straight line
    A = torch.cat([F, torch.ones(len(F), 1)], 1).double(); At = A[m]; Y = (nn.functional.one_hot(y, C).double() if cls else y[:, None].double()); W = torch.linalg.solve(At.T @ At + 1e-3 * len(At) * torch.eye(A.shape[1], dtype=torch.double), At.T @ Y[m]); out.append((A @ W).float())
    net = nn.Sequential(nn.Linear(F.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, C)); opt = torch.optim.Adam(net.parameters(), 3e-3); idx = m.nonzero()[:, 0]; ym, ys = (0., 1.) if cls else (float(y[m].mean()), float(y[m].std()))
    for s in range(steps):
        for g in opt.param_groups: g['lr'] = 3e-3 * (1 - s / steps) + 1e-5
        b = idx[torch.randint(0, len(idx), (2048,))]; o = net(F[b]); l = nn.functional.cross_entropy(o, y[b]) if cls else ((o[:, 0] - (y[b] - ym) / ys) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): out.append(torch.cat([net(q) for q in F.split(65536)]) * ys + ym)
    return out


def score(p, y, lf, kind, W=None):
    """on held-out lives, with a standard error from lives drawn anew"""
    u, inv = lf.unique(return_inverse=True); g = torch.Generator().manual_seed(1); L = len(u)
    if kind == 'num': e, v = (p[:, 0] - y) ** 2, (y - y.mean()) ** 2; a, b = torch.zeros(L).index_add_(0, inv, e), torch.zeros(L).index_add_(0, inv, v); f = lambda w: 1 - float((a * w).sum() / (b * w).sum())
    elif kind == 'two':      # balanced: mean of the two rates
        h = (p.argmax(1) == y).float(); a = [torch.zeros(L).index_add_(0, inv, h * (y == c)) for c in (0, 1)]; b = [torch.zeros(L).index_add_(0, inv, (y == c).float()) for c in (0, 1)]; f = lambda w: .5 * sum(float((a[c] * w).sum() / (b[c] * w).sum()) for c in (0, 1))
    else: a, b = torch.zeros(L).index_add_(0, inv, (p.argmax(1) == y).float()), torch.bincount(inv, minlength=L).float(); f = lambda w: float((a * w).sum() / (b * w).sum())
    o = torch.ones(L); d = torch.tensor([f(torch.bincount(torch.randint(0, L, (L,), generator=g), minlength=L).float()) for _ in range(100)]); return f'{f(o):.3f} ({float(d.std()):.3f})'


def task(name, y, use, kind, sets, cap=160000):
    i = (use & ok).flatten().nonzero()[:, 0]; g = torch.Generator().manual_seed(2); i = i[torch.randperm(len(i), generator=g)[:cap]]; yy = y.flatten()[i]; yy = yy.long() if kind != 'num' else yy.float(); m = half.reshape(-1)[i]; lf = life.reshape(-1)[i]
    if kind == 'two':      # as many of both in the training half
        pass
    s = f'{name:46s}'
    for nm, F in sets:
        q = fit(F.reshape(-1, F.shape[-1])[i].float(), yy, m, kind); s += f' | {nm} ' + ' / '.join(score(z[~m], yy[~m], lf[~m], kind) for z in q)
    print(s, flush=True)


SETS = [('input', x1), ('two inputs', torch.cat([x0, x1], 3)), ('core before', h0), ('core now', h1)]; al_ = torch.ones_like(ok); N_ = room == 5
print('straight line / small net;  numbers: share of the variance told (R2), rooms: share right (guessing .125), first look of a second: mean of the two rates (guessing .5); standard error (lives) in brackets', flush=True)
if float(DT[ok.any(2, keepdim=True).expand_as(ok).new_zeros(M, T, n).bool()].sum()) == 0 and tag != 'exam_4': task('length of the last look, log2 s, all rooms', torch.log2(dt.clamp(min=.2)), al_, 'num', SETS)
if tag != 'exam_4': task('length of the last look, log2 s, room N', torch.log2(dt.clamp(min=.2)), N_, 'num', SETS); task('.. room N, right after a bite', torch.log2(dt.clamp(min=.2)), fed, 'num', SETS[:1] + SETS[3:])
task('seconds since the last meal, room N', since, N_ & ~since.isnan(), 'num', SETS); task('seconds since birth, all rooms', age, al_, 'num', SETS); task('.. room N', age, N_, 'num', SETS)
if tag != 'exam_1': task('is this the first look of a new second', fresh, al_, 'two', SETS)
task('which room, any look', room - (room > 8).long(), al_, 'room', SETS); early = age < 2.; task('which room, looks before 2 s', room, early, 'room', SETS[:1] + SETS[3:])
t0 = X[:, 0]; r0 = kinds; q = fit(t0.reshape(-1, 51), r0.reshape(-1), (torch.arange(n) % 2 == 0)[None].expand(M, n).reshape(-1), 'room', 1500); mm = ~(torch.arange(n) % 2 == 0)[None].expand(M, n).reshape(-1); print('which room, the very first look of a life:', ' / '.join(score(z[mm], r0.reshape(-1)[mm], (torch.arange(M)[:, None] * n + torch.arange(n)[None]).reshape(-1)[mm], 'room') for z in q))
