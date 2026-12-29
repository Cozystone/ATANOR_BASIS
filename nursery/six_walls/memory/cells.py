"""(12-30, seat 기억, wall 6) Does a child that has found its own speeds while learning a first new thing learn the next one faster?  One rule, no names of rooms in it:
   every CELL (the links that come into it) keeps, over its whole life, how far its present push agreed with its pushes of the last hours, and how much those pushes shook what it knew; its speed is the first over the second.
   The speeds are always scaled so that the whole brain is shaken as much as with even speeds: a cell can only grow quick because others grow slow.  Faster learning is then better aim, not a bigger step.
Copies live side by side, the same kinds of room at the same time (each copy its own rooms); a span = 8 visits, SHARE of them in old kinds, then 2 pushes of 4 rooms.
arms, name:step*copies   adam  every link the same length (step = rate)   F  a link moves less the more it means to the rooms of childhood, all cells alike   cell  F and the speeds it found, carried from kind to kind
                         cellR the same, but its found speeds are wiped at the door of every new kind (the twin)     snr  F times how steady each single link's last pushes were (nothing carried but the window)     best the speeds fitted beforehand on the seven other kinds (ceiling)
python cells.py NAME KINDS(7ckrnp) SPANS(16) SHARE(.5) ARMS DICE LOOK(4,8,16)"""
import sys, os, time; NAME, KINDS, SPANS, SHARE, ARMS, DICE = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), [x for x in sys.argv[5].split(',')], int(sys.argv[6]); LOOK = [int(x) for x in sys.argv[7].split(',')]
os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; name, step = [], []
for x in ARMS: n, r = x.split(':'); s, c = r.split('*'); name += [n] * int(c); step += [float(s)] * int(c)
M = len(name); arms = list(dict.fromkeys(name)); sel = {n: torch.tensor([i for i, x in enumerate(name) if x == n], device=DEV) for n in arms}; is_ = lambda *n: torch.tensor([x in n for x in name], device=DEV)[:, None]; ST = torch.tensor(step, device=DEV)[:, None]
th = E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE)
Z2 = torch.load('../memory_seat/signal_map2.pt'); sh = torch.load('../memory_seat/shapes.pt'); row = sh['row'].to(DEV); nr = int(row.max()) + 1; F = Z2['F'].to(DEV); used = F > 0; a_ = used / (F + Z2['eps']); w_r = torch.zeros(nr, device=DEV).index_add_(0, row, (a_ * F) ** 2 / 4); rs = lambda x: torch.zeros(len(x), nr, device=DEV).index_add_(1, row, x)
even = lambda r, W: r / ((r ** 2 * W).sum(1, keepdim=True) / W.sum(1, keepdim=True)).sqrt().clamp(min=1e-30)      # the same shaking as even speeds
if 'best' in arms:      # fitted beforehand on all new kinds that are not in this life's list beyond the present one: here simply all kinds but the present, chosen at every door
    S2 = {k: {q: v.to(DEV) for q, v in s.items()} for k, s in Z2['S'].items()}; old_ = S2['old']; vp = {k: (S2[k]['var'] + old_['var']) / 8 + (.5 * (S2[k]['m'] + old_['m'])) ** 2 for k in S2 if k != 'old'}; NK = {k: (rs((a_ * S2[k]['fit'])[None])[0], rs((a_ ** 2 * vp[k] * F)[None])[0]) for k in vp}
    def best(kind): o = [k for k in vp if k != kind]; n, d = sum(NK[k][0] for k in o), sum(NK[k][1] for k in o); return even((n / d.clamp(min=1e-30)).clamp(min=0)[None], w_r[None])
opt = E.Adam(th); LRA = torch.where(is_('adam'), ST, torch.zeros_like(ST)); mine = ~is_('adam'); isS, isC, isR, isB = is_('snr'), is_('cell', 'cellR'), is_('cellR'), is_('best'); A, D = torch.zeros(M, nr, device=DEV), torch.zeros(M, nr, device=DEV); N0 = 10.; B = .97; B2 = .99
m1, w1 = torch.zeros_like(th), 0.; m_, v_, u1, u2 = torch.zeros_like(th), torch.zeros_like(th), 0., 0.
f = lambda v, p=3: f'{float(v.mean()):+.{p}f}~{float(v.std() if len(v) > 1 else 0):.{p}f}'
def exam(kinds, n):      # the old rooms eight copies at a time, every new kind in a call of its own: the same rooms for the same copy whenever it is asked
    out = {}
    if n[0]: b = [Y.lives(E.named(th[m:m + 12]), [(k, 100) for k in CH], OP, 515020, True, floors=(.2,)) for m in range(0, M, 12)]; out = {k: torch.cat([x[k][0] for x in b]) for k in CH}
    for k in kinds: out[k] = Y.lives(E.named(th), [(k, 800)], OP, 515021 + KINDS.index(k), True, floors=(.2,))[k][0]
    torch.cuda.empty_cache(); return out
def speeds(): ab = (A.sum(1, keepdim=True) / D.sum(1, keepdim=True).clamp(min=1e-30)).clamp(min=1e-6); W = (D + N0 * w_r).clamp(min=1e-20); r = ((A + N0 * ab * w_r) / W).clamp(min=0); return even(r, W)
base = exam(KINDS, (150, 0)); old = lambda e: torch.stack([e[k] - base[k] for k in CH]); LOG = dict(name=name, step=step, kinds=KINDS, new=[], old=[], keep=None, base={k: v.cpu() for k, v in base.items()})
print(time.strftime('%H:%M'), NAME, KINDS, 'spans', SPANS, 'share of old', SHARE, 'arms', ARMS, 'dice', DICE, '| old at first %.3f' % float(torch.stack([base[k] for k in CH]).mean()), '| new at first', ' '.join('%s %.2f' % (k, base[k].mean()) for k in KINDS), '| %.0f s' % (time.time() - t0), flush=True); span = 0; no = round(8 * SHARE)
for j, kind in enumerate(KINDS):
    A = torch.where(isR, torch.zeros_like(A), A); D = torch.where(isR, torch.zeros_like(D), D); bb = best(kind) if 'best' in arms else None; row_ = []
    for i in range(1, SPANS + 1):
        span += 1; olds = [CH[(2 * span + q) % 16] for q in range(2)]; X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), [(kind, 8 - no)] + ([(k, no // 2) for k in olds] if no else []), OP, DICE * 1000000 + span, act=True, floors=(.2,), T=64, rec=True)[1]
        last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * al) / s2(al); ad = (adv - mu) / ((s2((adv - mu) ** 2 * al) / s2(al)).sqrt() + 1e-6); Z = (X, a, LP, ad, adv + V, FE, mk, hand, last, EL, EW); nn = 8 - no; pn, po = torch.randperm(nn, generator=g, device=DEV), nn + torch.randperm(max(no, 1), generator=g, device=DEV)
        for h in range(2):
            q = torch.cat([pn[h::2], po[h::2]]) if no else pn[h::2]; d = E.push(th, *[x.index_select(2, q) for x in Z], opts, cnt=(mk.index_select(2, q) & 1).sum((1, 2)).float()); d = torch.where(d.isfinite(), d, torch.zeros_like(d)); d = d * (20. / (d.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.)
            p = torch.where(isC, speeds(), torch.ones(M, nr, device=DEV)) if span > 0 else 1.
            if bb is not None: p = torch.where(isB, bb.expand(M, nr), p)
            gate = ((m_ / u1) ** 2 - v_ / u1 * (u2 / u1 ** 2)).clamp(min=0) / (v_ / u1 + 1e-30) if u1 > 0 else torch.zeros_like(d); fac = torch.where(isS, gate, p[:, row]); was = th.clone(); opt.step(th, d, LRA); th.copy_(torch.where(mine, was - ST * fac * a_ * d, th))
            if w1 > 0: A += rs(a_ * d * m1 / w1); D += rs(a_ ** 2 * d * d * F)      # how far this push agrees with the pushes before it, and how much it shakes what is known
            m1.lerp_(d, 1 - B); w1 = B * w1 + 1 - B; m_.lerp_(d, 1 - B2); v_.lerp_(d * d, 1 - B2); u1 = B2 * u1 + 1 - B2; u2 = B2 * B2 * u2 + (1 - B2) ** 2
        if i in LOOK: e = exam(kind, (0, 0))[kind]; row_.append(e.cpu())
    assert bool(th.isfinite().all()), 'a brain broke'; e = exam(KINDS if j == len(KINDS) - 1 else '', (150, 0)); o = old(e); LOG['new'].append(torch.stack(row_)); LOG['old'].append(o.cpu()); print(f'{time.time() - t0:4.0f}s {j + 1}. {kind} (at first {float(base[kind].mean()):.2f})', *(f'| {n} ' + ' '.join('%.3f' % float(r[sel[n].cpu()].mean()) for r in row_) + f' old {f(o.mean(0)[sel[n]])}' for n in arms), flush=True)
LOG['keep'] = {k: e[k].cpu() for k in KINDS}; print('what is left at the end of every new kind met:', *(f'| {n} ' + ' '.join('%s %.2f' % (k, float(e[k][sel[n]].mean())) for k in KINDS) for n in arms)); LOG['speeds'] = speeds().cpu(); torch.save(LOG, f'../memory_seat/{NAME}.pt'); print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
