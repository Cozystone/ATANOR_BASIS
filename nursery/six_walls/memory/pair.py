"""(12-30, seat 기억, wall 6) The twins.  A child lives a first new thing and finds its own speeds while doing so; at the door of the next new thing it is doubled: the twin has the same brain to the last link, but what its cells had found is wiped.  Who learns the next thing sooner, at what price in the old?
The rule (own): two things are kept.  NOW: how steady the pushes of the last hour or two were in the brain as a whole (is there anything to learn?).  SHARE of every cell, over its whole life: how much steadier than the brain it was whenever there was something to learn; a cell of which little is known leans on its part of the brain.
   step = rate x way of Adam x (NOW / RHO0) x SHARE x push / what the link means to childhood
turn = the same seen along the axes on which childhood pushes (axes.py: rows and columns of every matrix turned to the axes of the old rooms' own pushes, then divided by how hard they push along each; EKFAC, George 2018; as a way to keep the old: Natural Continual Learning, Kao 2021).  Its rate is told as the Adam rate that would learn as fast to the first order.
     .._h  the axes come from half childhood and half rooms of a dream nobody lived (AXESH)      .._d  the brake: the ways nobody uses go at most 1/DAMP2 times the usual (DAMP2=.1; without it 1/DAMP)
     .._g  at the door the kind just lived is added to what is to be kept (as one kind more of childhood's sixteen; turned.py's evening): the axes are found anew, the size stays
     .._l  it leans back all the while to what it was at the last door (1/LEAK of the way a push; the pull of Kao's rule)
     turnnow  turn x how steady the brain's pushes are now      turnsnr  turn x how steady each turned link is
arms (name:rate*copies):  adam   own   even = the same rule, all cells alike for ever   snr = every link by itself, its last hundred pushes (steady*x of flock_life.py)       The twins are added by the program, one for every own.
A span = 8 visits (an eighth of an hour and a bit: 512 looks), OLD of them in rooms of childhood, then 2 pushes of 4 rooms; a day = 100 spans.  All on the card, an empty mind in every room.
python pair.py NAME KINDS(ck) SPANS(100) OLD(0) ARMS DICE LOOK(4,8,16,32,64,100)      env OWN=RHO0,N0,N1,KEEP,HOUR,TOP"""
import sys, os, time; NAME, KINDS, SPANS, OLD, ARMS, DICE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(','), int(sys.argv[6]); LOOK = [int(x) for x in sys.argv[7].split(',')]; assert not set(KINDS) & set('CESzl'), 'closed rooms'
os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
RHO0, N0, N1, KEEP, HOUR, TOP = [float(x) for x in os.environ.get('OWN', '.01,30,30,.999,.95,10').split(',')]; OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; name, step = [], []
for x in ARMS: n, r = x.split(':'); s, c = r.split('*'); name += [n] * int(c); step += [float(s)] * int(c)
kids = [i for i, n in enumerate(name) if n == 'own']; name += ['twin'] * len(kids); step += [step[i] for i in kids]; M = len(name); twins = list(range(M - len(kids), M)); arms = list(dict.fromkeys(name)); sel = {n: [i for i, x in enumerate(name) if x == n] for n in arms}; is_ = lambda *n: torch.tensor([x in n for x in name], device=DEV)[:, None]; ST = torch.tensor(step, device=DEV)[:, None]
th = E.load([os.environ.get('BRAIN', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt')] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE)
Z2 = torch.load('../memory_seat/signal_map2.pt'); sh = torch.load('../memory_seat/shapes.pt'); row, prt = sh['row'].to(DEV), sh['part'].to(DEV); nr, np_ = int(row.max()) + 1, int(prt.max()) + 1; r2p = torch.zeros(nr, dtype=torch.long, device=DEV); r2p[row] = prt; F = Z2['F'].to(DEV); W = (F > 0) / (F + Z2['eps']); used = (F > 0).float(); rs = lambda x: torch.zeros(len(x), nr, device=DEV).index_add_(1, row, x); pp = lambda x: torch.zeros(len(x), np_, device=DEV).index_add_(1, r2p, x)
unit = rs(used[None]) / 4; uni = pp(unit); opt = E.Adam(th); LRA = torch.where(is_('adam'), ST, torch.zeros_like(ST)); isE, isS = torch.tensor([x == 'even' or 'now' in x for x in name], device=DEV)[:, None], is_('snr'); Ag, Sh = torch.zeros(M, nr, device=DEV), torch.zeros(M, nr, device=DEV); LS = unit.sum(1, keepdim=True).expand(M, 1).clone(); LA = LS * RHO0; OM, SM, SV = (torch.zeros_like(th) for _ in range(3)); w3 = w1 = w2 = 0.
DAMP, DAMP2 = float(os.environ.get('DAMP', .01)), float(os.environ.get('DAMP2', .1)); AXF = {'o': os.environ.get('AXES', 'axes_sib1.pt'), 'h': os.environ.get('AXESH', '')}; AXF = {k: torch.load('../memory_seat/' + v) for k, v in AXF.items() if v}; isT = torch.tensor([x.startswith('turn') for x in name], device=DEV)[:, None]; isTS, isTN, isTL, isTG = (torch.tensor([x.startswith('turn') and w in x for x in name], device=DEV)[:, None] for w in ('snr', 'now', '_l', '_g')); LEAK = float(os.environ.get('LEAK', 100)); BED = th.clone(); TT = isT[:, 0].nonzero()[:, 0]; AXN = ['h' if '_h' in name[i] else 'o' for i in TT.tolist()]; UU = [(E.OFF[k][0], E.OFF[k][1], tuple(E.OFF[k][2]), *(torch.stack([AXF[x]['U'][k][q].to(DEV) for x in AXN]) for q in (0, 1))) for k in AXF['o']['U']] if AXN else []; FT = torch.stack([AXF[x]['FT'].to(DEV) for x in AXN]) if AXN else None; WT = (FT > 0) / (FT + torch.tensor([DAMP2 if '_d' in name[i] else DAMP for i in TT.tolist()], device=DEV)[:, None] * FT.sum(1, keepdim=True) / (FT > 0).sum(1, keepdim=True)) if AXN else None; TM, TV = torch.zeros(len(TT), P, device=DEV), torch.zeros(len(TT), P, device=DEV)
def turn(g, back=False):      # copies x links, every matrix seen along the axes of childhood
    o = g.clone()
    for a, b, s, l, r in UU: w = g[:, a:b].reshape(-1, *s); o[:, a:b] = (torch.bmm(torch.bmm(l, w), r.transpose(1, 2)) if back else torch.bmm(torch.bmm(l.transpose(1, 2), w), r)).reshape(-1, b - a)
    return o
GI = [q for q, i in enumerate(TT.tolist()) if '_g' in name[i]]; DLR = [(torch.zeros(len(GI), s[0], s[0], device=DEV), torch.zeros(len(GI), s[1], s[1], device=DEV)) for a, b, s, l, r in UU] if GI else []; ND_ = 0
def grow(weight=1., rooms=4):      # what was kept is C = l diag(sum of FT over the other side) l'; the kind just lived is added to it
    global ND_
    f0 = FT[GI].clone(); tr = lambda x: x.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-30)
    for (a, b, s, l, r), (dl, dr) in zip(UU, DLR):
        l0, r0, F0 = l[GI], r[GI], f0[:, a:b].reshape(-1, *s); dl, dr = dl * rooms / ND_, dr * rooms / ND_; l1 = torch.linalg.eigh((torch.bmm(l0 * F0.sum(2)[:, None], l0.transpose(1, 2)) + weight / 16 * dl).double())[1].float(); r1 = torch.linalg.eigh((torch.bmm(r0 * F0.sum(1)[:, None], r0.transpose(1, 2)) + weight / 16 * dr).double())[1].float()
        f = torch.bmm(torch.bmm(torch.bmm(l1.transpose(1, 2), l0) ** 2, F0), torch.bmm(r0.transpose(1, 2), r1) ** 2); el, er = torch.bmm(l1.transpose(1, 2), torch.bmm(dl, l1)).diagonal(dim1=1, dim2=2), torch.bmm(r1.transpose(1, 2), torch.bmm(dr, r1)).diagonal(dim1=1, dim2=2); f0[:, a:b] = (f + weight / 16 * el[:, :, None] * er[:, None, :] / tr(dl)[:, None, None]).reshape(-1, b - a); l[GI], r[GI] = l1, r1
    FT[GI] = f0; WT[GI] = (f0 > 0) / (f0 + DAMP * f0.sum(1, keepdim=True) / (f0 > 0).sum(1, keepdim=True)); TM[GI] = turn(SM[TT])[GI]; [x.zero_() for q in DLR for x in q]; ND_ = 0      # the running mean push, seen along the new axes
def share():
    q = ((pp(Ag) + N1 * uni) / (pp(Sh) + N1 * uni).clamp(min=1e-20)).clamp(min=0)[:, r2p]; return torch.where(isE, torch.ones_like(q), ((Ag + N0 * q * unit) / (Sh + N0 * unit).clamp(min=1e-20)).clamp(min=0))
now = lambda: (LA / LS / RHO0).clamp(min=0, max=TOP)
def exam(k, n, sheet):      # -> kinds x copies
    out = []
    for m in range(0, M, 12): r = Y.lives(E.named(th[m:m + 12]), [(q, n) for q in k], OP, sheet, True, floors=(.2,)); out.append(torch.stack([r[q][0] for q in k]))
    return torch.cat(out, 1).cpu()
grp = {x: [i for i, y in enumerate(zip(name, step)) if y == x] for x in dict.fromkeys(zip(name, step))}; OLDAT = [int(x) for x in os.environ.get('OLDAT', '').split(',') if x]; between = []
f = lambda v, p=3: f'{float(v.mean()):+.{p}f}'; ds = lambda a, b: f'{float((a - b).mean()):+.3f}~{float((a - b).std() / len(a) ** .5):.3f}'
b_old = exam(CH, 100, 515030); b_new = {k: exam(k, 800, 515031 + i)[0] for i, k in enumerate(KINDS)}; LOG = dict(name=name, step=step, kinds=KINDS, look=LOOK, b_old=b_old, b_new=b_new, new=[], old=[], now=[])
print(time.strftime('%H:%M'), NAME, KINDS, 'spans', SPANS, 'old visits of 8:', OLD, 'arms', ARMS, 'dice', DICE, 'own', (RHO0, N0, N1, KEEP, HOUR, TOP), '| old at first %.3f' % float(b_old.mean()), '| new at first', ' '.join('%s %.2f' % (k, float(b_new[k].mean())) for k in KINDS), '| %.0f s' % (time.time() - t0), flush=True); span = 0
for j, kind in enumerate(KINDS):
    if j and GI: grow()
    if j: BED.copy_(th)      # the evening: what it is now is what it leans on from here
    if j and kids:      # the door
        for x in (th, OM, SM, SV, LA, LS, opt.m, opt.v, opt.t): x[twins] = x[kids]
        Ag[twins] = 0; Sh[twins] = 0
    said, row_ = [], []
    for i in range(1, SPANS + 1):
        span += 1; olds = [CH[(OLD * span + q) % 16] for q in range(OLD)]; plan = [(kind, 8 - OLD)] + [(k, 1) for k in dict.fromkeys(olds)]; X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), plan, OP, DICE * 1000000 + span, act=True, floors=(.2,), T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * al) / s2(al); Z = (X, a, LP, (adv - mu) / ((s2((adv - mu) ** 2 * al) / s2(al)).sqrt() + 1e-6), adv + V, FE, mk, hand, last, EL, EW); od = torch.randperm(8, generator=g, device=DEV)
        for h in range(2):
            q = od[h::2]; d = E.push(th, *[x.index_select(2, q) for x in Z], opts, cnt=(mk.index_select(2, q) & 1).sum((1, 2)).float()).nan_to_num(0, 0, 0); d = d * (20. / (d.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.)
            if w1: kap = (used.sum() / (SV / w1 * W ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt(); gate = ((SM / w1) ** 2 - SV / w1 * (w2 / w1 ** 2)).clamp(min=0) / (SV / w1 + 1e-30); pace = ST * kap * W * torch.where(isS, 8 * gate, (now() * share()).clamp(max=TOP)[:, row])
            else: pace = torch.zeros_like(th)
            if w3: sk, ag, sr = rs(W * d * d), rs(W * d * OM / w3), share(); lam = now(); LA = HOUR * LA + (1 - HOUR) * (sr * ag).sum(1, keepdim=True); LS = HOUR * LS + (1 - HOUR) * (sr ** 2 * sk).sum(1, keepdim=True); Ag = KEEP * Ag + lam * ag / RHO0; Sh = KEEP * Sh + lam ** 2 * sk; said.append((LA / LS)[:, 0].cpu())
            if len(TT):      # the turned rule
                if GI:
                    dg = d[TT][GI]; ND_ += 1
                    for (a, b, s, l, r), (dl, dr) in zip(UU, DLR): w = dg[:, a:b].reshape(-1, *s); dl += torch.bmm(w, w.transpose(1, 2)); dr += torch.bmm(w.transpose(1, 2), w)
                dt = turn(d[TT]); vh = (SV / w1).clamp(min=1e-12)[TT] if w1 else None
                if w1:
                    tm, tv = TM / w1, TV / w1; wt = WT * torch.where(isTS[TT], ((tm ** 2 - tv * (w2 / w1 ** 2)).clamp(min=0) / (tv + 1e-30)), torch.ones_like(tm)); quick = ((SM[TT] / w1) ** 2 / vh.sqrt() * used).sum(1, keepdim=True) / (wt * tm ** 2).sum(1, keepdim=True).clamp(min=1e-30); way = turn(wt * dt, True) * quick * ST[TT] * torch.where(isTN[TT], now()[TT], torch.ones_like(quick)); way = way * (float(os.environ.get('LONG', .3)) / way.norm(dim=1, keepdim=True).clamp(min=1e-12)).clamp(max=1.); th[TT] -= way + isTL[TT] * (th[TT] - BED[TT]) / LEAK
                TM.lerp_(dt, .01); TV.lerp_(dt * dt, .01)
            OM.lerp_(d, .03); w3 = .97 * w3 + .03; SM.lerp_(d, .01); SV.lerp_(d * d, .01); w1 = .99 * w1 + .01; w2 = .99 ** 2 * w2 + 1e-4; opt.step(th, d, LRA); th -= torch.where(is_('adam') | isT, torch.zeros_like(pace), pace) * d
        if i in OLDAT: o = (exam(CH, 100, 515030) - b_old).mean(0); between.append((j, i, o)); print(f'          old after {i}', ' '.join(f'| {n}:{s:.0e} {float(o[q].mean()):+.3f}' for (n, s), q in grp.items()), flush=True)
        if i in LOOK: row_.append(exam(kind, 800, 515031 + j)[0]); print(f'{time.time() - t0:5.0f}s {kind} span {i:3d}', ' '.join(f'| {n}:{s:.0e} {float(row_[-1][q].mean()):.3f}' for (n, s), q in grp.items()), '| steadiness', ' '.join('%.3f' % float(torch.stack(said[-10:])[:, q].mean()) for q in grp.values()), flush=True)
    assert bool(th.isfinite().all()), 'a brain broke'; o = (exam(CH, 100, 515030) - b_old).mean(0); r = torch.stack(row_); LOG['new'].append(r); LOG['old'].append(o); s_ = torch.stack(said); LOG['now'].append(s_); print(f'{time.time() - t0:4.0f}s {j + 1}. {kind} (at first {float(b_new[kind].mean()):.3f}) after spans {LOOK}'); [print(f'     {n:5s} ' + ' '.join('%.3f' % float(x[sel[n]].mean()) for x in r) + f' | old {f(o[sel[n]])} | steadiness by quarters of the time ' + ' '.join('%.4f' % float(q[:, sel[n]].mean()) for q in s_.chunk(4))) for n in arms if j or n != 'twin']
    if j and kids: print('     carried less wiped, by pairs: new ' + ' '.join(ds(x[kids], x[twins]) for x in r) + ' | old ' + ds(o[kids], o[twins]), flush=True)
sys.stdout.flush(); keep = {k: exam(k, 800, 515031 + i)[0] for i, k in enumerate(KINDS)}; print('left at the end:', *(f'| {n} ' + ' '.join('%s %.3f' % (k, float(keep[k][sel[n]].mean())) for k in KINDS) for n in arms)); LOG.update(keep=keep, between=between, share=share().cpu(), th=th.cpu() - 0); torch.save(LOG, f'../memory_seat/{NAME}.pt'); print('%.0f s, card %.2f GB' % (time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30))
