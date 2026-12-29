"""(12-30 04:03, seat 기억, walls 1 and 6) Does a wider bed of rooms, or a brake on the ways nobody uses, guard the skills nobody measured?  (the maker's two words, the lead's mix)
Same question as few.py (gain for the same harm, Adam = 1), brain held still.  Axes from: o childhood, h half childhood and half rooms of a dream; damp: the brake (1 = the ways nobody uses go at most as fast as twice the usual)
python few2.py BRAIN ROOMS KINDS FAR OP"""
import sys; src = open('WORK/memory_seat/few.py', encoding='utf-8').read(); BR, NR, KD, FR, OPT = sys.argv[1:6]; sys.argv = ['x', BR, NR, KD, FR]; exec(src.split('old = rec(')[0].replace('OP = 1901858568', f'OP = {OPT}'))
n_ = NO // M // 16; old = rec([(k, n_) for k in CH], 910001); far = rec([('~', NO // M)], 910002, (0., .2)); KEPT = {'o': Kept([(old, 1.)]), 'h': Kept([(old, .5), (far, .5)])}; del old, far; torch.cuda.empty_cache(); print('axes ready %.0f s' % (time.time() - t0), flush=True)
def bed(plan, seed): B = rec(plan, seed); return torch.cat([one(B, j).half() for j in range(B[1].shape[2])])
GB, GF = bed([(k, 2) for k in CH], 910012), bed([(k, 2) for k in FAR], 910003); used = KEPT['o'].F > 0; H = {}; rows = ['adam']
for i, k in enumerate(KS):
    Z = rec([(k, 32)], 920000 + i); gs = torch.cat([one(Z, j).half() for j in range(32)]); m1, m2 = gs[::2].float().mean(0), gs[1::2].float().mean(0); sq = torch.stack([(q.float() ** 2).mean(0) for q in gs.split(64)]).mean(0); some = gs[:128].float()
    def tell(name, f):
        d1, d2 = f(m1[None])[0], f(m2[None])[0]; gain = float((d1 @ m2 + d2 @ m1) / 2); D = f(some); v = []
        for G in (GB, GF): a, b, d = ((torch.cat([q.float() @ x for q in G.split(128)])) for x in (d1, d2, D.T)); S = a * b; N = (d ** 2).mean(1); v.append((((N - S) / 800 + S) / gain ** 2).view(-1, 2, M).mean((1, 2)) if False else ((N - S) / 800 + S) / gain ** 2)
        o_, f_ = v[0].view(2, M, -1) if False else v[0], v[1]; ko, kf = (x.view(len(p), 2, M).mean((1, 2)) if False else x.view(2 * len(p), M).view(len(p), 2, M).mean((1, 2)) for x, p in ((o_, CH), (f_, FAR))); H[name, k] = (ko, kf); rows.append(name) if name not in rows else None
    c = used / (sq / 4 + 1e-12).sqrt(); tell('adam', lambda g: c * g)
    for x in KEPT:
        for K, dm in ((None, .01), (None, .03), (None, .1), (None, .3), (None, 1.), (16, .01), (16, .1), (16, .3)): wt = KEPT[x].weights(K, dm)[0]; tell(f'{x} {K or "all"} {dm}', lambda g: KEPT[x].turn(wt * KEPT[x].turn(g), True))
    print(k, '%.0f s' % (time.time() - t0), end=' ', flush=True)
print('\ngain for the same harm after 800 rooms (adam = 1), harm meant over kinds | childhood by new kind | far by new kind | far, every kind by itself (mean over the new kinds of the harm):', ' '.join(FAR))
for r in rows:
    a, b = (torch.stack([H[r, k][i] for k in KS]) for i in (0, 1)); A, B_ = (torch.stack([H['adam', k][i] for k in KS]) for i in (0, 1)); q = lambda x, y: ((x.clamp(min=0) + 1e-30) / (y.clamp(min=0) + 1e-30)).sqrt(); print(f'  {r:10s} | ' + ' '.join('%s %5.2f' % (k, v) for k, v in zip(KS, q(A.mean(1), a.mean(1)))) + ' | ' + ' '.join('%s %5.2f' % (k, v) for k, v in zip(KS, q(B_.mean(1), b.mean(1)))) + ' | ' + ' '.join('%5.2f' % v for v in q((B_ / B_.mean(1, keepdim=True)).mean(0), (b / B_.mean(1, keepdim=True)).mean(0))))
print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
