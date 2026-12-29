"""(12-30, seat 기억, wall 6) How soon, and how well, can a life find its own speeds?  The brain is held still; sixteen lives each meet NP pushes of 4 rooms of ONE new kind (200 pushes = a day without the old rooms).
After n pushes the speeds each life has found are judged on the OTHER new kinds and on the same one (the map's untouched half): steady gain for the same shaking of the old, Adam = 1.
Second table: how fast the rule of single links (snr / steady) really goes after n pushes, against the same rule with every link open.   python estim.py KINDS NP"""
import sys, os, time; KS, NP = sys.argv[1], int(sys.argv[2]); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
OP = 1901858568; M = 16; th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV)
Z2 = torch.load('../memory_seat/signal_map2.pt'); sh = torch.load('../memory_seat/shapes.pt'); row, part = sh['row'].to(DEV), sh['part'].to(DEV); nr, np_ = int(row.max()) + 1, int(part.max()) + 1; F = Z2['F'].to(DEV); used = (F > 0).float(); a_ = used / (F + Z2['eps']); S = {k: {q: v.to(DEV) for q, v in s.items()} for k, s in Z2['S'].items()}; NEW = [k for k in S if k != 'old']
vp = {k: S[k]['var'] / 4 + S[k]['m'] ** 2 + 1e-30 for k in NEW}; NUM = torch.stack([a_ * S[k]['test'] for k in NEW], 1); DEN = torch.stack([a_ ** 2 * vp[k] * F for k in NEW], 1); ad = torch.stack([(S[k]['test'] / vp[k].sqrt() * used).sum() / (F * used).sum().sqrt() for k in NEW])
eff = lambda r: (r @ NUM) / (r ** 2 @ DEN).sqrt().clamp(min=1e-30) / ad      # copies x kinds
rs = lambda x, G, n: torch.zeros(len(x), n, device=DEV).index_add_(1, G, x); r2p = torch.zeros(nr, dtype=torch.long, device=DEV); r2p[row] = part; w_r = rs(((a_ * F) ** 2 / 4)[None], row, nr); w_p = rs(((a_ * F) ** 2 / 4)[None], part, np_); LOOK = [x for x in (12, 25, 50, 100, 200, 400) if x <= NP]
res, spd, lev = {}, {}, {}
for ki, k in enumerate(KS):
    m97, m99, tot, v99 = (torch.zeros_like(th) for _ in range(4)); w97 = w99 = u2 = 0.; A97, A99, AS, Dr = (torch.zeros(M, nr, device=DEV) for _ in range(4)); n = 0; opened = torch.zeros_like(th); LA, LS, LV = 0., 0., []
    for s in range(NP // 8 + (NP % 8 > 0)):
        X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), [(q, 2) for q in 'yIL892ADGHKNPRJm'] if k == '-' else [(k, 32)], OP, 880000 + 1000 * ki + s, act=True, floors=(.2,), T=64, rec=True)[1]
        last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * al) / s2(al); ad_ = (adv - mu) / ((s2((adv - mu) ** 2 * al) / s2(al)).sqrt() + 1e-6); Z = (X, a, LP, ad_, adv + V, FE, mk, hand, last, EL, EW)
        for h in range(8):
            q = (torch.arange(0, 32, 8, device=DEV) + h) if k == '-' else torch.arange(4 * h, 4 * h + 4, device=DEV); d = E.push(th, *[x.index_select(2, q) for x in Z], opts, cnt=(mk.index_select(2, q) & 1).sum((1, 2)).float()).nan_to_num(0, 0, 0); n += 1
            if n > 1: x_, y_ = (a_ * d * m97 / w97), (a_ * d * d); LA, LS = LA * .95 + .05 * x_.sum(1), LS * .95 + .05 * y_.sum(1); LV.append((LA / LS).cpu())
            if n > 1: gate = ((m99 / w99) ** 2 - v99 / w99 * (u2 / w99 ** 2)).clamp(min=0) / (v99 / w99 + 1e-30); opened += gate; A97 += rs(a_ * d * m97 / w97, row, nr); A99 += rs(a_ * d * m99 / w99, row, nr); AS += rs(a_ * d * tot / (n - 1), row, nr)
            Dr += rs(a_ ** 2 * d * d * F, row, nr); m97.lerp_(d, .03); w97 = .97 * w97 + .03; m99.lerp_(d, .01); v99.lerp_(d * d, .01); w99 = .99 * w99 + .01; u2 = .99 ** 2 * u2 + 1e-4; tot += d
            if n in LOOK: v_ = LV[-1]; lev.setdefault(k, []).append('%.4f~%.4f' % (v_.mean(), v_.std()))
            if n in LOOK and k != '-':
                pp = lambda x: torch.zeros(M, np_, device=DEV).index_add_(1, r2p, x); al_ = lambda A: (A.sum(1, keepdim=True) / Dr.sum(1, keepdim=True)).clamp(min=1e-6); cell = lambda A, N0: ((A + N0 * al_(A) * w_r) / (Dr + N0 * w_r)).clamp(min=0)
                prt = lambda A, N1=10: ((pp(A) + N1 * al_(A) * w_p) / (pp(Dr) + N1 * w_p)).clamp(min=0)[:, r2p]
                def hier(A, N0): return ((A + N0 * prt(A) * w_r) / (Dr + N0 * w_r)).clamp(min=0)
                gate = ((m99 / w99) ** 2 - v99 / w99 * (u2 / w99 ** 2)).clamp(min=0) / (v99 / w99 + 1e-30); cg = lambda x: x[:, row]
                T = {'cell .97 N0 10': cg(cell(A97, 10)), 'cell .97 N0 50': cg(cell(A97, 50)), 'cell .99 N0 10': cg(cell(A99, 10)), 'cell all N0 10': cg(cell(AS, 10)), 'cell all N0 50': cg(cell(AS, 50)), 'part all': cg(prt(AS)), 'part>cell all 10': cg(hier(AS, 10)), 'part>cell all 30': cg(hier(AS, 30)), 'part>cell all 100': cg(hier(AS, 100)), 'part>cell .99 30': cg(hier(A99, 30)), 'part>cell all 30 root': cg(hier(AS, 30).sqrt()), 'link gate (snr)': gate, 'link gate + its mean': gate + gate.mean(1, keepdim=True), 'part>cell all 30 x (gate + mean)': cg(hier(AS, 30)) * (gate + gate.mean(1, keepdim=True)), 'part>cell all 30 + gate share': cg(hier(AS, 30)) / cg(hier(AS, 30)).mean(1, keepdim=True) + gate / gate.mean(1, keepdim=True)}
                for a_n, b in T.items(): x = eff(b); oth = [i for i, z in enumerate(NEW) if z != k]; res.setdefault(a_n, {}).setdefault(n, []).append((x[:, oth].mean(1).cpu(), x[:, NEW.index(k)].cpu()))
                me = a_ * S[k]['test']; spd.setdefault(n, []).append((float((gate @ me / me.sum()).mean()), float((opened @ me / me.sum()).mean()), float(gate.mean(1).mean()), float(((gate ** 2 @ DEN[:, NEW.index(k)]) / DEN[:, NEW.index(k)].sum()).sqrt().mean())))
    print(k, '%.0f s' % (time.time() - t0), end=' ', flush=True)
print(); print('judged on the OTHER kinds: mean over lives (spread between lives) | on the SAME kind;   every link alike (F alone): %.2f' % float(eff(torch.ones(1, P, device=DEV)).mean())); print('after pushes'.ljust(34), '  '.join(f'{n:>11d}' for n in LOOK), ' | the same kind')
for a_n, q in res.items(): print(a_n.ljust(34), '  '.join('%4.2f (%4.2f)' % (torch.stack([x[0] for x in q[n]]).mean(), torch.stack([x[0] for x in q[n]]).std(1).mean()) for n in LOOK), ' | ', ' '.join('%4.2f' % torch.stack([x[1] for x in q[n]]).mean() for n in LOOK))
print('how steady the pushes of the last 20 are, the whole brain as one (mean over lives ~ between lives), after', LOOK, 'pushes:'); [print('  ', 'childhood' if k == '-' else k, ' '.join(v)) for k, v in lev.items()]; print('the rule of single links after n pushes: its speed against all links open | way made so far, in pushes with all links open | mean gate | shaking against all open'); [print(f'{n:4d}', ' '.join('%7.4f' % (sum(x[i] for x in v) / len(v)) for i in range(4))) for n, v in spd.items()]
print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
