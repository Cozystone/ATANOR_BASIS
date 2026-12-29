"""Uncut lives whose links change while they live, with links that forget less (12-30 02:15, wall 1).  All copies in one process (flock.py), learning on the card meanwhile; nothing lived is kept beyond the last minutes.
A part = PART looks (an eighth of a day of 51,200).  python night/live/flock_life.py TAG PARTS DICE FILE      ARMS='c7/.5/2e-5/plain;c7/0/2e-5/dreamR*4;..'  one arm a copy:  KINDS new kinds in the order met, PER parts each / share of the day in rooms of childhood / step / how the links are kept, words joined by +
  plain        one layer of links, every push stays
  chain        three layers behind one another (Benna & Fusi 2016): what is lived pushes the first, which leans on the second, which leans on the third; CHAIN=tau1,C2,tau2,C3 in pushes
  sieve        every evening each link keeps only as much of its way as is beyond what chance would have moved it (sum of the parts against the sum of their squares, James-Stein)
  dreamF*x     as dreamR, but it hears the older self only at the looks where its way would have turned out better in that dream than its own (12-30 02:55; the dream knows what its things were worth; family: Q-filter, Nair et al. 2018): what it has learnt to do better is not talked back
  half         quick and slow links in the plainest form: every evening the slow ones take over half of the way the quick ones went that day, and in the morning the quick ones start from the slow (Lookahead, Zhang et al. 2019): what comes again every day adds up, what was only jitter does not
  dreamR*x     in every push it also hears what its older self would do in rooms of a dream (dreamroom.py: nobody ever lived them), with weight x; the older self is that of last evening
  steady*x     (seat of memory, 02:45, wall 6) a link moves only as far as its own pushes of the last half day agreed with one another: step = rate x STEADY x how steady (its mean push squared, less what chance alone leaves in it, over its mean square: 0..1, looked up before the present minutes) x push / what the link means to childhood (its mean squared push there, measured once at birth).
               Family: the variance adaptation of SVAG (Balles & Hennig 2018) and vSGD (Schaul, Zhang, LeCun 2013); the division is the diagonal of EWC / natural gradient (Kirkpatrick 2017).  Only new here: it looks at past pushes alone and is used to keep the old.  Goes with every other word (dreamR*1+steady): the gate then sees the sum of both pushes
  own*x        (memory_seat/flock_own.py only, seat of memory, wall 6) the child finds its own speeds while it lives.  Two things are kept: how steady the pushes of the last hour or two were in the brain as a whole (is there anything to learn now?), and for every CELL, over its whole life, how much steadier than the brain it was
               whenever there was something to learn (is this a cell that learns?); a cell of which little is known leans on its part of the brain.   step = rate x way of Adam x (steadiness now / RHO0) x own share of the cell x push / what the link means to childhood
               own+twin: at the door of every new kind it becomes a copy of its fellow (the arm M/2 before it), brain and all, but what its cells had found is wiped      own+even: the cells never find anything, all alike
  dreamK*x     the same in the true rooms of its childhood: the ceiling of a perfect dream       ..@birth: the older self stays that of birth
Read: exam with an empty memory in the same never-seen rooms (sheet EXAM); day 0 must agree between copies."""
import sys, os, time, subprocess, re; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'      # FOOD=1: every copy of the run has na's gift (12-30): a memory sheet is trusted by how well it foretold food in this life, not the child's own opinion
if FOOD: sys.path.append('../na_check'); import gift
from pathlib import Path
import torch, numpy as np, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
src = (Path('fast9') / 'learn.cu').read_text(); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: pulled towards the whole opinion of the older self (its chances of the four acts, packed ten bits each into adv), not towards single acts drawn from it: no noise where the two agree
TAG, PARTS, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3]; PART, SPAN, WARM, LEN, EP = int(os.environ.get('PART', 6144)), 512, 256, 256, int(os.environ.get('EP', 4)); PER = int(os.environ.get('PER', 16)); SHEET = int(os.environ.get('EXAM', 515006)); OP = gift.OP if FOOD else 1901858568; CHILD = 'yIL892ADGHKNPRJm'; EVEN = int(os.environ.get('EVEN', 8)); ND, NB = int(os.environ.get('ND', 128)), int(os.environ.get('NB', 16))
ARMS = os.environ['ARMS'].split(';'); M = len(ARMS); KINDS, OLD, LR, RULE = zip(*[x.split('/') for x in ARMS]); NEW = sorted(set(''.join(KINDS)) - {'-'}); assert not set(NEW) & set('CES' + CHILD); LR = torch.tensor([float(x) for x in LR], device=DEV)[:, None]; has = lambda w: torch.tensor([w in r for r in RULE], device=DEV); many = lambda w: torch.tensor([float((re.search(w + r'\*([\d.]+)', r) or [0, 1])[1]) if w in r else 0. for r in RULE], device=DEV)
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f'../memory_seat/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); FILES = FILE.split(','); WHO = [m * len(FILES) // M for m in range(M)]; th = E.load([FILES[w] for w in WHO])
if FOOD: th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
opt = E.Adam(th); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6
T1, C2, T2, C3 = [float(x) for x in os.environ.get('CHAIN', '200,4,3200,8').split(',')]; chain = has('chain').float()[:, None]; U2, U3 = th.clone(), th.clone(); sieve = has('sieve'); W0, SA, SB, LAST = th.clone(), torch.zeros_like(th), torch.zeros_like(th), th.clone(); lam = many('dreamR') + many('dreamK') + many('dreamF'); Dk, Dr = has('dreamK').nonzero()[:, 0], (has('dreamR') | has('dreamF')).nonzero()[:, 0]; Dx = torch.cat([Dk, Dr]); pick_ = has('dreamF'); older = th.clone(); follow = (~has('@birth')).float()[:, None]; half = has('half'); steady = many('steady')[:, None]; firm = bool((steady > 0).any()); GAIN, B_ = float(os.environ.get('STEADY', 8)), float(os.environ.get('STEADYWIN', .99)); SM, SV, SW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; LRA = torch.where(steady > 0, torch.zeros_like(LR), LR)
def push(w, k, o, **more): return E.push(w, *k[:11], o, **more, **({'FT': k[11]} if len(k) > 11 else {}))
@torch.no_grad()
def worth(n=8):      # what every link means to the rooms of childhood: its mean squared push, room by room, in the brain as it enters this life
    X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th), [(k, n) for k in CHILD], OP, 670001, act=True, floors=(.2,), T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, last, EL, EW, *FT); F = torch.zeros_like(th)
    for j in range(a.shape[2]): F += push(th, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], opts, cnt=torch.full((M,), 64., device=DEV)).nan_to_num(0, 0, 0) ** 2
    F /= a.shape[2]; w = torch.tensor(WHO, device=DEV); F = torch.stack([F[w == w[m]].mean(0) for m in range(M)]); return (F > 0) / (F + .01 * F.sum(1, keepdim=True) / (F > 0).sum(1, keepdim=True) + 1e-30)
own = many('own')[:, None]; mine = own > 0; even_ = has('even')[:, None]; twin = has('twin').nonzero()[:, 0]; LRA = torch.where(mine, torch.zeros_like(LRA), LRA); WORTH = worth() if firm or bool(mine.any()) else None; RHO0, N0, N1, KEEP, HOUR, TOP = [float(x) for x in os.environ.get('OWN', '.01,30,30,.999,.95,10').split(',')]
sh_ = torch.load('../memory_seat/shapes.pt'); row_, prt_ = sh_['row'].to(DEV), sh_['part'].to(DEV); nr, np_ = int(row_.max()) + 1, int(prt_.max()) + 1; r2p = torch.zeros(nr, dtype=torch.long, device=DEV); r2p[row_] = prt_; rs = lambda x: torch.zeros(M, nr, device=DEV).index_add_(1, row_, x); pp = lambda x: torch.zeros(M, np_, device=DEV).index_add_(1, r2p, x); Ag, Sh = torch.zeros(M, nr, device=DEV), torch.zeros(M, nr, device=DEV); OM, OV, OW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; SAID = []
if WORTH is not None: unit = rs((WORTH > 0).float()) / 4; uni = pp(unit); LS = unit.sum(1, keepdim=True); LA = LS * RHO0
def share_():      # of every cell: how much steadier than the brain as a whole
    q = ((pp(Ag) + N1 * uni) / (pp(Sh) + N1 * uni).clamp(min=1e-20)).clamp(min=0)[:, r2p]; return torch.where(even_, torch.ones_like(q), ((Ag + N0 * q * unit) / (Sh + N0 * unit).clamp(min=1e-20)).clamp(min=0))
now_ = lambda: (LA / LS / RHO0).clamp(min=0, max=TOP)
@torch.no_grad()
def exam(n=int(os.environ.get('NOLD', 150)), nn=int(os.environ.get('NNEW', 1000)), sheet=None, reset=False): a = [Y.lives(E.named(th[m:m + 1]), [(k, n) for k in CHILD] + [(k, nn) for k in NEW], OP, sheet or SHEET, True, reset=reset, floors=(.2,)) for m in range(M)]; return torch.stack([torch.cat([x[k][0] for x in a]) for k in CHILD]), {k: torch.cat([x[k][0] for x in a]) for k in NEW}
@torch.no_grad()
def word(p, X):      # what brains p would do, looking out of the dreamer's eyes
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.reshape(m, n, A).softmax(2)); V_.append(v.reshape(m, n)); F_.append(fo.reshape(m, n, A))
    return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
share = []      # of the looks of the dreams, how many the older self was heard at
@torch.no_grad()
def dream(seed):      # rooms nobody lived; the dreamer acts, the older self says what it would have done
    out = []
    for ix, pl in ((Dk, [(k, ND // 16) for k in CHILD]), (Dr, [('~', ND)])):
        if not len(ix): continue
        WO = []; see = (lambda t, ws, _: WO.append(torch.cat([torch.cat([w.v, torch.zeros(w.n, 1, device=DEV)], 1).gather(1, w.wire).view(len(ix), -1, A) for w in ws], 1))) if bool(pick_[ix].any()) else None      # what each act was worth at each look of the dream
        X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th[ix]), pl, OP, seed, act=True, floors=(0., .2), rec=True, watch=see)[1]; q, v, fo = word(E.named(older[ix]), X); al = mk & 1; mk = al | al << 1
        if see: WO = torch.stack(WO, 1); better = ((q - word(E.named(th[ix]), X)[0]) * WO).sum(3) > 1e-6; mk = torch.where(pick_[ix].view(-1, 1, 1, 1)[..., 0] & ~better, mk & 254, mk); share.append(float((mk[pick_[ix]] & 1).float().mean() / al[pick_[ix]].float().mean()))
        mk = mk.contiguous(); q3 = (q[..., :3] * 1023).round().long(); pk = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts[ix] & E.AFTER) > 0).view(-1, 1, 1, 1); EL, EW = E.gone(DT, opts[ix]); out.append((X, a, LP, pk, v, fo.gather(3, a.long()[..., None])[..., 0] / 10, mk, hd, last, EL, EW, *FT))
    return [torch.cat(x) for x in zip(*out)] if out else None
@torch.no_grad()
def learn(L, Dm):
    n = (L.shape[1] - WARM) // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); X, a, r, s, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 58].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
    adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); ad = (adv - mu) / ((s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt() + 1e-6); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, torch.full_like(a, hand), last, EL, EW, *((q[..., 59:75].contiguous(),) if FOOD else ()))
    if firm: w1, w2 = SW; sway = steady * GAIN * LR * WORTH * ((WORTH > 0).sum(1, keepdim=True) / (SV / w1 * WORTH ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt() * (((SM / w1) ** 2 - SV / w1 * (w2 / w1 ** 2)).clamp(min=0) / (SV / w1 + 1e-30)) if w1 else torch.zeros_like(th)      # with every link fully steady the way would be as long as Adam's
    if bool(mine.any()): w3 = OW[1]; pace = own * LR * WORTH * ((WORTH > 0).sum(1, keepdim=True) / (OV / w3 * WORTH ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt() * (now_() * share_()).clamp(max=TOP)[:, row_] if w3 else torch.zeros_like(th)
    for e_ in range(EP):
        for q_ in torch.randperm(n, generator=g, device=DEV).chunk(min(2, n)):
            d = push(th, [x.index_select(2, q_) for x in Z], opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float())
            if Dm is not None: h = torch.randint(0, ND, (NB,), generator=g, device=DEV); k = [x.index_select(2, h) for x in Dm]; d[Dx] += push(th[Dx], k, opts[Dx], clip=-1., cnt=(k[6] >> 1 & 1).sum((1, 2)).float().clamp(min=1) / lam[Dx])
            if bool(mine.any()):
                dd = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(pace * dd)
                if e_ == 0:      # each minute counts once
                    if OW[0]: ag, sk, sh = rs(WORTH * dd * OM / OW[0]), rs(WORTH * dd * dd), share_(); lam_ = now_(); LA.mul_(HOUR).add_((1 - HOUR) * (sh * ag).sum(1, keepdim=True)); LS.mul_(HOUR).add_((1 - HOUR) * (sh ** 2 * sk).sum(1, keepdim=True)); Ag.mul_(KEEP).add_(lam_ * ag / RHO0); Sh.mul_(KEEP).add_(lam_ ** 2 * sk); SAID.append((LA / LS)[:, 0].cpu())
                    OM.lerp_(dd, .03); OW[0] = .97 * OW[0] + .03; OV.lerp_(dd * dd, .01); OW[1] = .99 * OW[1] + .01
            if firm:
                dd = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(sway * dd)
                if e_ == 0: SM.lerp_(dd, 1 - B_); SV.lerp_(dd * dd, 1 - B_); SW[:] = B_ * SW[0] + 1 - B_, B_ * B_ * SW[1] + (1 - B_) ** 2      # each minute counts once
            opt.step(th, d, LRA); f1 = chain * (th - U2) / T1; f2 = chain * (U2 - U3) / T2; th.sub_(f1); U2.add_(f1 / C2 - f2); U3.add_(f2 / C3)
def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); u = torch.rand(V, generator=rg).tolist(); new_ = [KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)] for m in range(M)]; return [''.join(child[j] if new_[m] == '-' or (i + .5) / V < float(OLD[m]) else new_[m] for m in range(M)) for i, j in [(i, o[i]) for i in torch.randperm(V, generator=rg).tolist()]]
brain = lambda: {k: v.contiguous().numpy() for k, v in E.named(th.cpu()).items()}
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, 'night/live/flock.py', pipe, str(M), str(DICE), os.environ.get('THREADS', '4')]); C = hear.accept(); assert C.recv() == 'up'
SEE, EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); base = None
def tell(d, more=''):
    o, z = exam(); dn = o - base[0] if base else None; print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, more, '| broken', int(opt.bad.sum()), flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} childhood {o[:, m].mean():.3f}', '' if dn is None else f'({dn[:, m].mean():+.3f}) worst {" ".join("%s%+.2f" % (CHILD[i], dn[i, m]) for i in dn[:, m].argsort()[:3])}', '|', ' '.join(f'{k} {float(z[k][m]):.3f}' for k in NEW), flush=True)
    torch.save((o.cpu(), {k: v.cpu() for k, v in z.items()}), f'{W}/x{d}.pt'); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'PER', PER, 'PART', PART, 'EP', EP, 'CHAIN', T1, C2, T2, C3, 'ND', ND, 'NB', NB, 'sheet', SHEET, 'files', FILES, flush=True); base = tell(0); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
tail = None; S, V = PART // SPAN, SPAN // 64
for d in range(1, PARTS + 1):
    if len(twin) and d > 1 and (d - 1) % PER == 0:      # at the door of a new kind: the twin becomes its fellow, all but what its cells had found
        for x in (th, OM, OV, LA, LS, opt.m, opt.v, opt.t, LAST, older, W0, SA, SB): x[twin] = x[twin - M // 2]
        Ag[twin] = 0; Sh[twin] = 0; tail[twin.cpu().numpy()] = tail[(twin - M // 2).cpu().numpy()]
    t0 = time.time(); P = plan(d); right, asked, fed, busy, slept = torch.zeros(M, 2), torch.zeros(M, 2), np.zeros(M), 0., 0.; Dm = dream(DICE * 10000 + d) if len(Dx) else None; slept = time.time() - t0
    for i in range(S):
        if i == 0: C.send((brain(), P[:V]))
        L, y = C.recv()
        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V]))      # the next minutes are lived while these are learnt from
        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD])
        for j, w in enumerate((~o_, o_)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1), Dm); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    way = th - LAST; SA += way; SB += way ** 2; LAST.copy_(th)
    if d % EVEN == 0:      # evening
        keep = (W0 + SA * (1 - SB / (SA ** 2).clamp(min=1e-20)).clamp(min=0))[sieve]; th[sieve] = keep; older.lerp_(th, follow * (1 - .5 * half[:, None].float())); th[half] = older[half]; LAST.copy_(th)
    if SAID: print(f'   part {d}: steadiness of the whole brain by the hour, own arms:', ' '.join('%.4f' % float(x) for x in torch.stack(SAID)[:, mine[:, 0].cpu()].mean(0)), f'| {time.time() - t0:.0f} s', flush=True); SAID.clear()
    torch.save(dict(part=d, th=th.cpu(), arms=ARMS, Ag=Ag.cpu(), Sh=Sh.cpu(), share=share_().cpu() if WORTH is not None else None), f'{W}/now.part'); os.replace(f'{W}/now.part', f'{W}/now.pt')
    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} | belly empty {f(fed / PART)} | {time.time() - t0:.0f} s, learning {busy:.0f} s, dreaming {slept:.0f} s' + (f' | older self heard at {sum(share[-8:]) / len(share[-8:]):.2f} of the looks' if share else '')); torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')
C.send(None); ps.wait(); print('END', TAG, flush=True)
