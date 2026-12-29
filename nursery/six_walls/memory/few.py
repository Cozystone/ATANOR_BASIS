"""(12-30 03:58, seat 기억, walls 1 and 6) How little must be kept?  The turned rule keeps 1.94 million numbers for a brain of 0.28 million links.  Here only the K hardest-pushed axes of rows and of columns of every matrix are kept; along all the others childhood pushes are taken to be alike.
Nothing is learnt: the brain is held still.  Same question as metric.py: gain for the same harm to the old rooms (whole Fisher, on old rooms not used for the axes), against Adam = 1.
Also: whose rooms must the axes come from?  o = rooms of childhood, w = a wide mix of dream rooms ('~') nobody lives in, h = half and half; the harm is read on childhood rooms AND on kinds that nobody measured (far).
python few.py BRAIN ROOMS_OLD KINDS FAR"""
import sys, os, time; BRAIN, NO, KS, FAR = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp', 'night/live']; sys.argv = ['x', '-']
import torch, anyroom as Y, dreamroom
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
assert not set(KS + FAR) & set('CESzl'), 'closed rooms'; OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; M = 16; th = E.load([BRAIN] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); mu = sd = None
def rec(plan, seed, floors=(.2,)):
    global mu, sd
    X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), plan, OP, seed, act=True, floors=floors, T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]
    if mu is None: mu, sd = al.mean(), al.std()
    return [X, a, LP, ((adv - mu) / sd).contiguous(), adv + V, FE, mk, hand, last, EL, EW]
cnt = torch.full((M,), 64., device=DEV); one = lambda Z, j: E.push(th, *[z.index_select(2, torch.tensor([j], device=DEV)) for z in Z], opts, cnt=cnt).nan_to_num(0, 0, 0)
LAY = [(k, a, b, tuple(s)) for k, a, b, s in torch.load('../memory_seat/shapes.pt')['names'] if len(s) == 2 and min(s) > 1]
class Kept:
    def __init__(s, src):      # src: list of (records, share)
        n = sum(z[1].shape[2] for z, _ in src); s.F = torch.zeros(P, device=DEV); L = [torch.zeros(z[0], z[0], device=DEV) for *_, z in LAY]; R = [torch.zeros(z[1], z[1], device=DEV) for *_, z in LAY]
        for Z, c in src:
            for j in range(Z[1].shape[2]):
                g = one(Z, j) * (c / Z[1].shape[2] / M) ** .5; s.F += (g * g).sum(0)
                for i, (k, a, b, z) in enumerate(LAY): w = g[:, a:b].view(M, *z); L[i] += torch.bmm(w, w.transpose(1, 2)).sum(0); R[i] += torch.bmm(w.transpose(1, 2), w).sum(0)
        s.L, s.R = [[torch.linalg.eigh(x.double())[1].flip(1).float() for x in q] for q in (L, R)]; s.FT = torch.zeros(P, device=DEV)      # hardest first
        for Z, c in src:
            for j in range(Z[1].shape[2]): s.FT += (s.turn(one(Z, j)) ** 2).sum(0) * c / Z[1].shape[2] / M
    def turn(s, g, back=False):
        o = g.clone()
        for (k, a, b, z), l, r in zip(LAY, s.L, s.R): w = g[:, a:b].reshape(-1, *z); o[:, a:b] = (l @ w @ r.T if back else l.T @ w @ r).reshape(-1, b - a)
        return o
    def weights(s, K=None, damp=.01):      # in turned links; K: the axes kept, the others taken as alike
        f = s.FT.clone(); size = 0
        for k, a, b, z in LAY:
            if K is None: size += z[0] ** 2 + z[1] ** 2 + z[0] * z[1]; continue
            w = f[a:b].view(*z).clone(); p, q = min(K, z[0]), min(K, z[1]); size += p * z[0] + q * z[1] + p * q + p + q + 1
            if q < z[1]: w[:p, q:] = w[:p, q:].mean(1, keepdim=True)
            if p < z[0]: w[p:, :q] = w[p:, :q].mean(0, keepdim=True)
            if p < z[0] and q < z[1]: w[p:, q:] = w[p:, q:].mean()
            f[a:b] = w.flatten()
        return (f > 0) / (f + damp * f[f > 0].mean()), size + P - sum(b - a for k, a, b, z in LAY)
old = rec([(k, NO // M // 16) for k in CH], 910001); far = rec([('~', NO // M)], 910002, (0., .2)); KEPT = {'o': Kept([(old, 1.)])}; del old; torch.cuda.empty_cache()
KEPT['w'] = Kept([(far, 1.)]); del far; print('axes ready %.0f s' % (time.time() - t0), flush=True)
def bed(plan, seed): B = rec(plan, seed); return torch.cat([one(B, j).half() for j in range(B[1].shape[2])])
GB = {'childhood': bed([(k, 2) for k in CH], 910002), 'far': bed([(k, 2) for k in FAR], 910003)}; harm = lambda D, w: torch.cat([(q.float() @ D.T) ** 2 for q in GB[w].split(128)]).mean(0)
used = KEPT['o'].F > 0; res = {}
for i, k in enumerate(KS):
    Z = rec([(k, 32)], 920000 + i); gs = torch.cat([one(Z, j).half() for j in range(32)]); m1, m2 = gs[::2].float().mean(0), gs[1::2].float().mean(0); sq = torch.stack([(q.float() ** 2).mean(0) for q in gs.split(64)]).mean(0); some = gs[:128].float()
    def tell(name, f, size=0):
        d1, d2 = f(m1[None])[0], f(m2[None])[0]; gain = float((d1 @ m2 + d2 @ m1) / 2); D = f(some)
        for w in GB: N = float(harm(D, w).mean()); S = float(((GB[w].float() @ d1) * (GB[w].float() @ d2)).mean()); res[k, name, w] = gain / max((N - S) / 800 + S, 1e-30) ** .5; res[name] = size
    c = used / (sq / 4 + 1e-12).sqrt(); tell('adam', lambda g: c * g)
    for x in KEPT:
        for K in (None, 32, 16, 8, 4, 2, 1): wt, size = KEPT[x].weights(K); tell(f'{x} {K or "all"}', lambda g: KEPT[x].turn(wt * KEPT[x].turn(g), True), size)
    wo, ww = KEPT['o'].weights()[0], KEPT['w'].weights()[0]; print(k, '%.0f s' % (time.time() - t0), end=' ', flush=True)
print('\ngain for the same harm after 800 rooms, adam = 1; harm read on childhood | on kinds nobody measured (%s); numbers kept, in brains' % FAR)
for name in dict.fromkeys(q[1] for q in res if isinstance(q, tuple)): print(f'  {name:8s} kept {res[name] / P:5.2f} brains |', ' '.join(f'{k} %.2f' % (res[k, name, 'childhood'] / res[k, 'adam', 'childhood']) for k in KS), '|', ' '.join(f'{k} %.2f' % (res[k, name, 'far'] / res[k, 'adam', 'far']) for k in KS))
print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
