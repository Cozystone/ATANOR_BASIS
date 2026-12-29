"""(seat life, 05:50: home_life8.py and two words.   @places: its outings go to the yard and the house next door (rooms/home_places.py), a stay is STAY minutes, at home thrice as long on the mean, both by lot; no room of childhood is seen again.   +recount: before the first push the brain of now walks the same minutes once more from the empty memory the push starts with, and its own chances stand where those of the living were: else the gap between a whole and a short memory pushes too (found by a reader and by life, 05:36))
(seat life, 05:05: home_life7.py, the night in it, and the lead's one word +news from night/calm/calm_life.py with his turned.py.  -dawn: when she is called in the dream it is the self of that morning who is asked, with the memory of this evening, so that what the day has worn off is not copied; ga and life, 05:06.  TAG/arms.txt goes before ARMS)
(seat life, 04:58: from here on this file is mended itself, not made anew by make_life7.py.  FLOCK=file: another walker, it talks as home_flock2.py does.  A look whose ok, column 56, is -1: the hand could do nothing at that look; it is lived, memory, belly and judge, and the return runs on through it, but nothing is learnt from the act)
(seat life: made by make_life5.py from flock_life.py 69ae9c0e; what is other is told there)
Uncut lives whose links change while they live, with links that forget less (12-30 02:15, wall 1).  All copies in one process (flock.py), learning on the card meanwhile; nothing lived is kept beyond the last minutes.
A part = PART looks (an eighth of a day of 51,200).  python night/live/flock_life.py TAG PARTS DICE FILE      ARMS='c7/.5/2e-5/plain;c7/0/2e-5/dreamR*4;..'  one arm a copy:  KINDS new kinds in the order met, PER parts each / share of the day in rooms of childhood / step / how the links are kept, words joined by +
  plain        one layer of links, every push stays
  chain        three layers behind one another (Benna & Fusi 2016): what is lived pushes the first, which leans on the second, which leans on the third; CHAIN=tau1,C2,tau2,C3 in pushes
  sieve        every evening each link keeps only as much of its way as is beyond what chance would have moved it (sum of the parts against the sum of their squares, James-Stein)
  dreamF*x     as dreamR, but it hears the older self only at the looks where its way would have turned out better in that dream than its own (12-30 02:55; the dream knows what its things were worth; family: Q-filter, Nair et al. 2018): what it has learnt to do better is not talked back
  half         quick and slow links in the plainest form: every evening the slow ones take over half of the way the quick ones went that day, and in the morning the quick ones start from the slow (Lookahead, Zhang et al. 2019): what comes again every day adds up, what was only jitter does not
  dreamR*x     in every push it also hears what its older self would do in rooms of a dream (dreamroom.py: nobody ever lived them), with weight x; the older self is that of last evening
  steady*x     (seat of memory, 02:45, wall 6) a link moves only as far as its own pushes of the last half day agreed with one another: step = rate x STEADY x how steady (its mean push squared, less what chance alone leaves in it, over its mean square: 0..1, looked up before the present minutes) x push / what the link means to childhood (its mean squared push there, measured once at birth).
               Family: the variance adaptation of SVAG (Balles & Hennig 2018) and vSGD (Schaul, Zhang, LeCun 2013); the division is the diagonal of EWC / natural gradient (Kirkpatrick 2017).  Only new here: it looks at past pushes alone and is used to keep the old.  Goes with every other word (dreamR*1+steady): the gate then sees the sum of both pushes
  turn*x       (seat of memory, 03:50, walls 1 and 6; night/live/turned.py says why) every push is seen along the axes on which the rooms of childhood push the brain, divided by how hard they push there, and turned back: the ways that shake the old are not gone.  x: that many times the rate; a rate means here what learns as fast as Adam at that rate would.  The axes are measured once, at birth (AX x 16 lives a copy)
  ..+dreamt    the axes are measured in rooms of a dream nobody ever lived ('~'), not in the rooms of childhood      ..+now   the rate also goes with how steady the pushes of the last hours are (vSGD, one number for the brain): still when there is nothing to learn      ..+grow   every evening the day that was lived is added to what is to be kept (as one kind more), in the same size
               Family: EKFAC (George et al. 2018) as the measure of Natural Continual Learning (Kao et al. 2021); evenings as in online Laplace (Ritter et al. 2018)
  dreamK*x     the same in the true rooms of its childhood: the ceiling of a perfect dream       ..@birth: the older self stays that of birth
Read: exam with an empty memory in the same never-seen rooms (sheet EXAM); day 0 must agree between copies."""
import sys, os, time, subprocess, re; ARG = sys.argv[1:]; sys.path[:0] = ['night/calm', 'fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'      # FOOD=1: every copy of the run has na's gift (12-30): a memory sheet is trusted by how well it foretold food in this life, not the child's own opinion
if FOOD: sys.path.append('../na_check'); import gift
from pathlib import Path
import torch, numpy as np, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
src = (Path('fast9') / 'learn.cu').read_text(); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: pulled towards the whole opinion of the older self (its chances of the four acts, packed ten bits each into adv), not towards single acts drawn from it: no noise where the two agree
TAG, PARTS, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3]; PART, SPAN, WARM, LEN, EP = int(os.environ.get('PART', 6144)), 512, 256, 256, int(os.environ.get('EP', 4)); PER = int(os.environ.get('PER', 16)); SHEET = int(os.environ.get('EXAM', 515006)); OP = gift.OP if FOOD else 1901858568; CHILD = 'yIL892ADGHKNPRJm'; EVEN = int(os.environ.get('EVEN', 8)); ND, NB = int(os.environ.get('ND', 128)), int(os.environ.get('NB', 16))
p_ = f'WORK/life_home/{TAG}/arms.txt'; ARMS = (open(p_, encoding='utf-8').read().strip() if os.path.exists(p_) else os.environ['ARMS']).split(';'); M = len(ARMS); KINDS, OLD, LR, RULE = zip(*[x.split('/') for x in ARMS]); NEWK = [(re.search(r'@new=(.)', r) or [0, ''])[1] for r in RULE]; NEW = sorted(set(''.join(KINDS) + ''.join(NEWK)) - {'-'}); assert not set(NEW) & set('CES' + CHILD); LR = torch.tensor([float(x) for x in LR], device=DEV)[:, None]; has = lambda w: torch.tensor([w in r for r in RULE], device=DEV); many = lambda w: torch.tensor([float((re.search(w + r'\*([\d.]+)', r) or [0, 1])[1]) if w in r else 0. for r in RULE], device=DEV)
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f'WORK/life_home/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); FILES = FILE.split(','); WHO = [m * len(FILES) // M for m in range(M)]; th = E.load([FILES[w] for w in WHO])
if FOOD: th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
opt = E.Adam(th); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6
T1, C2, T2, C3 = [float(x) for x in os.environ.get('CHAIN', '200,4,3200,8').split(',')]; chain = has('chain').float()[:, None]; U2, U3 = th.clone(), th.clone(); sieve = has('sieve'); W0, SA, SB, LAST = th.clone(), torch.zeros_like(th), torch.zeros_like(th), th.clone(); lam = many('dreamR') + many('dreamK') + many('dreamF') + many('dreamC') + many('dreamS'); Dk, Dr = has('dreamK').nonzero()[:, 0], (has('dreamR') | has('dreamF')).nonzero()[:, 0]; Dc, Ds = has('dreamC').nonzero()[:, 0], has('dreamS').nonzero()[:, 0]; Dx = torch.cat([Dk, Dr, Dc, Ds]); pick_ = has('dreamF'); older = th.clone(); follow = (~has('@birth')).float()[:, None]; half = has('half'); steady = many('steady')[:, None]; firm = bool((steady > 0).any()); GAIN, B_ = float(os.environ.get('STEADY', 8)), float(os.environ.get('STEADYWIN', .99)); SM, SV, SW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; LRA = torch.where(steady > 0, torch.zeros_like(LR), LR)
STILL = [slice(*E.OFF[k][:2]) for k in ('bank.trust', 'bank.old', 'pair.pace', 'pair.trust')] if 'pair.pace' in E.OFF else []      # with na's board of pairs (GIFTDIR=pair_learn PAIRS=1 SHEETS=16 FOOD=1): how the voices are believed and how fast the patches write stay as given
def push(w, k, o, **more):
    g_ = E.push(w, *k[:11], o, **more, **({'FT': k[11]} if len(k) > 11 else {}))
    for s_ in STILL: g_[:, s_] = 0.
    return g_
@torch.no_grad()
def worth(n=8):      # what every link means to the rooms of childhood: its mean squared push, room by room, in the brain as it enters this life
    X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th), [(k, n) for k in CHILD], OP, 670001, act=True, floors=(.2,), T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, last, EL, EW, *FT); F = torch.zeros_like(th)
    for j in range(a.shape[2]): F += push(th, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], opts, cnt=torch.full((M,), 64., device=DEV)).nan_to_num(0, 0, 0) ** 2
    F /= a.shape[2]; w = torch.tensor(WHO, device=DEV); F = torch.stack([F[w == w[m]].mean(0) for m in range(M)]); return (F > 0) / (F + .01 * F.sum(1, keepdim=True) / (F > 0).sum(1, keepdim=True) + 1e-30)
WORTH = worth() if firm else None
@torch.no_grad()
def rooms_of(plan, seed, floors):      # pushes of single rooms, one a copy, the brain held still
    X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th), plan, OP, seed, act=True, floors=floors, T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, last, EL, EW, *FT)
    f_ = lambda j: push(th, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], opts, cnt=torch.full((M,), 64., device=DEV)).nan_to_num(0, 0, 0); f_.spread = torch.full((M,), float(al.std()), device=DEV); return f_
turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None
news = has('news'); S0, V0, V1 = torch.zeros(M, 1, 1, device=DEV), torch.zeros_like(th), torch.zeros_like(th)      # +news: the spread of childhood's surprise, and how hard its rooms push every link, four rooms (256 looks) at a time as when living
if bool(news.any()):
    t_ = time.time(); AX = int(os.environ.get('AX', 12)); c_ = rooms_of([(k, AX) for k in CHILD], 910001, (.2,)); S0 = torch.where(news, c_.spread, torch.zeros_like(c_.spread))[:, None, None]; q_ = 4 * AX; clip_ = lambda x, top: x * (top / (x.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); long_ = 0.
    for j in range(q_): x = sum(c_(j + q_ * i) for i in range(4)) / 4; long_ = long_ + x.square().sum(1).sqrt() / q_; V0 += clip_(x, 20.) ** 2 / q_; V1 += clip_(x, 1.) ** 2 / q_
    print(f'childhood: spread of the surprise {float(c_.spread[0]):.3f}, length of a push {float(long_[0]):.3f} ; {time.time() - t_:.0f} s', flush=True); V0, V1 = V0 * news[:, None], V1 * news[:, None]; del c_
class Adam_(type(opt)):      # the engine's Adam, never divided by less than childhood's pushes where +news is said (V1 is nought elsewhere)
    def step(s, th, g, lr, b1=.9, b2=.999): ok = g.square().sum(1, keepdim=True).isfinite(); s.bad += (~ok[:, 0]).float(); g = torch.where(ok, g, torch.zeros_like(g)); assert bool(ok.all()), 'a push that is no number'; s.t += ok.float(); g = g * (1. / (g.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); s.m.lerp_(g, 1 - b1); s.v.mul_(b2).addcmul_(g, g, value=1 - b2); th -= lr * (s.m / (1 - b1 ** s.t.clamp(min=1))) / (torch.maximum(s.v / (1 - b2 ** s.t.clamp(min=1)), V1).sqrt() + 1e-8)
opt = Adam_(th); SAID = dict(spread=torch.zeros(M, device=DEV), push=torch.zeros(M, device=DEV), n=0)
if bool((turn_ > 0).any()):
    import turned; t_ = time.time(); LRA = torch.where(turn_ > 0, torch.zeros_like(LRA), LRA); dreamt = has('dreamt'); AX = int(os.environ.get('AX', 12)); c_, d_ = rooms_of([(k, AX) for k in CHILD], 910001, (.2,)), rooms_of([('~', 16 * AX)], 910002, (0., .2)) if bool(dreamt.any()) else None; called = has('called'); CAX = int(os.environ.get('CAX', 4 * AX)) if bool(called.any()) else 0; s_ = rooms_of([('$', CAX)], 910003, (.2,)) if CAX else None; b_ = c_ if d_ is None else (lambda j: torch.where(dreamt[:, None], d_(j), c_(j))); o_ = b_ if s_ is None else (lambda j: b_(j) if j < 16 * AX else torch.where(called[:, None], s_(j - 16 * AX), b_(j * 7 % (16 * AX)))); who_ = [WHO[m] * 4 + int(dreamt[m]) + 2 * int(called[m]) for m in range(M)]; who_ = [sorted(set(who_)).index(x) for x in who_]
    TURN = turned.Turned(E, 16 * AX + CAX, o_, who_); print(f'turned rule: axes of {max(who_) + 1} kind(s) of brain or room, from {[16 * AX * who_.count(b) for b in range(max(who_) + 1)]} lives of 64 looks; kept for one brain {TURN.size} numbers beside {th.shape[1]} links; {time.time() - t_:.0f} s', flush=True); del c_, d_, b_, o_, s_
@torch.no_grad()
def exam(n=150, nn=int(os.environ.get('EXAMN', 300)), sheet=None, reset=False): a = [Y.lives(E.named(th[m:m + 1]), [(k, n) for k in CHILD] + [(k, nn) for k in NEW], OP, sheet or SHEET, True, reset=reset, floors=(.2,)) for m in range(M)]; return torch.stack([torch.cat([x[k][0] for x in a]) for k in CHILD]), {k: torch.cat([x[k][0] for x in a]) for k in NEW}
@torch.no_grad()
def word(p, X):      # what brains p would do, looking out of the dreamer's eyes
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); L_, V_, F_ = [], [], []
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); L_.append(lg.reshape(m, n, A).softmax(2)); V_.append(v.reshape(m, n)); F_.append(fo.reshape(m, n, A))
    return torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1)
share = []      # of the looks of the dreams, how many the older self was heard at
@torch.no_grad()
def dream(seed):      # rooms nobody lived; the dreamer acts, the older self says what it would have done
    out = []
    for ix, pl in ((Dk, [(k, ND // 16) for k in CHILD]), (Dr, [('~', ND)]), (Dc, [('~', ND // 2), ('$', ND // 2)]), (Ds, [('$', ND)])):
        if not len(ix): continue
        WO = []; see = (lambda t, ws, _: WO.append(torch.cat([torch.cat([w.v, torch.zeros(w.n, 1, device=DEV)], 1).gather(1, w.wire).view(len(ix), -1, A) for w in ws], 1))) if bool(pick_[ix].any()) else None      # what each act was worth at each look of the dream
        X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th[ix]), pl, OP, seed, act=True, floors=(0., .2), rec=True, watch=see)[1]; q, v, fo = word(E.named(older[ix]), X); al = mk & 1; mk = al | al << 1
        if see: WO = torch.stack(WO, 1); better = ((q - word(E.named(th[ix]), X)[0]) * WO).sum(3) > 1e-6; mk = torch.where(pick_[ix].view(-1, 1, 1, 1)[..., 0] & ~better, mk & 254, mk); share.append(float((mk[pick_[ix]] & 1).float().mean() / al[pick_[ix]].float().mean()))
        mk = mk.contiguous(); q3 = (q[..., :3] * 1023).round().long(); pk = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts[ix] & E.AFTER) > 0).view(-1, 1, 1, 1); EL, EW = E.gone(DT, opts[ix]); out.append((X, a, LP, pk, v, fo.gather(3, a.long()[..., None])[..., 0] / 10, mk, hd, last, EL, EW, *FT))
    return [torch.cat(x) for x in zip(*out)] if out else None
OUT_ = has('@out'); PLACES, RECOUNT, STAY = has('@places').tolist(), has('+recount')[:, None, None], int(os.environ.get('STAY', 10)); ROAD = {}
def road(m, V):      # the whole life of a copy, minute by minute: which place
    if m not in ROAD:
        rg = torch.Generator().manual_seed(DICE * 1000 + m); o_ = []
        while len(o_) < PARTS * V: o_ += [KINDS[m][0]] * int(torch.randint(1, 6 * STAY, (1,), generator=rg)) + ['ㅁㅇ'[int(torch.randint(0, 2, (1,), generator=rg))]] * STAY
        ROAD[m] = o_
    return ROAD[m]
@torch.no_grad()
def learn(L, Dm):
    n = (L.shape[1] - WARM) // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); X, a, r, s, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 58].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; mk[OUT_[:, None, None] & ~torch.isin(q[..., 55].round().long(), torch.tensor([ord(c) for c in CHILD], device=DEV))] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
    adv = E.gae(r, v, mk, .95, .95, one); held = q[..., 56] < -.5; m_ = (mk & 1).float() * (~held).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_).clamp(min=1); sd_ = (s2((adv - mu) ** 2 * m_) / s2(m_).clamp(min=1)).sqrt(); SAID['spread'] += sd_.view(M); SAID['n'] += 1; ad = (adv - mu) / (torch.maximum(sd_, S0) + 1e-6); ad = ad.masked_fill(held, 0.); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); lp = torch.where(RECOUNT, word(E.named(th), X)[0].gather(3, a.long()[..., None])[..., 0].clamp(min=1e-8).log(), lp).contiguous() if bool(RECOUNT.any()) else lp; Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, torch.full_like(a, hand), last, EL, EW, *((q[..., 59:].contiguous(),) if FOOD else ()))
    if firm: w1, w2 = SW; sway = steady * GAIN * LR * WORTH * ((WORTH > 0).sum(1, keepdim=True) / (SV / w1 * WORTH ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt() * (((SM / w1) ** 2 - SV / w1 * (w2 / w1 ** 2)).clamp(min=0) / (SV / w1 + 1e-30)) if w1 else torch.zeros_like(th)      # with every link fully steady the way would be as long as Adam's
    for e_ in range(EP):
        for q_ in torch.randperm(n, generator=g, device=DEV).chunk(min(2, n)):
            d = push(th, [x.index_select(2, q_) for x in Z], opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float().clamp(min=1))
            if Dm is not None: h = torch.randint(0, ND, (NB,), generator=g, device=DEV); k = [x.index_select(2, h) for x in Dm]; d[Dx] += push(th[Dx], k, opts[Dx], clip=-1., cnt=(k[6] >> 1 & 1).sum((1, 2)).float().clamp(min=1) / lam[Dx])
            if e_ == 0: SAID['push'] += d.square().sum(1).sqrt() / 2
            if firm:
                dd = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(sway * dd)
                if e_ == 0: SM.lerp_(dd, 1 - B_); SV.lerp_(dd * dd, 1 - B_); SW[:] = B_ * SW[0] + 1 - B_, B_ * B_ * SW[1] + (1 - B_) ** 2      # each minute counts once
            if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, now=calm, floor=V0)      # each minute counts once
            opt.step(th, d, LRA); f1 = chain * (th - U2) / T1; f2 = chain * (U2 - U3) / T2; th.sub_(f1); U2.add_(f1 / C2 - f2); U3.add_(f2 / C3)
def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); turn = torch.randperm(V, generator=rg).tolist(); out = []
    for t, i in enumerate(turn):
        at = (d - 1) * V + t; row = []
        for m in range(M):
            if PLACES[m]: row.append(road(m, V)[at]); continue
            new_, s_ = KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)], float(OLD[m]); off = (at % (EVEN * V)) >= (1 - s_) * EVEN * V if '@once' in RULE[m] else (at % 56) >= (1 - s_) * 56 if '@hour' in RULE[m] else (i + .5) / V < s_; row.append((NEWK[m] if NEWK[m] and o[i] % 2 else child[o[i]]) if off or new_ == '-' else new_)
        out.append(''.join(row))
    return out
sleep = many('night')[:, None]; DAY_, TAKE, ASKS, MANY = [], 24, int(os.environ.get('ASKS', 60)), int(os.environ.get('MANY', 32)); no_names, no_day, dawn, MORN = has('-names'), has('-day'), has('-dawn')[:, None], th.clone(); HOMEKIND = torch.tensor([[ord(c) for c in (KINDS[m] * 2)[:2]] for m in range(M)])
if bool((sleep > 0).any()):
    import nights, talk, eye8, home_room as HR_; from torch.nn import functional as F_; WALK = nights.Walk(TURN); THINGS_ = eye8.look(torch.tensor([[[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]], device=DEV))[0]; VOICE = talk.voices()[1].to(DEV)[[0, 1, 3]]; M0_ = torch.load('body/ear/mean0.pt', map_location=DEV)
def remember(L):      # of these looks at home, some, with the chances she had there; of a copy that was not at home, nothing (told by the last column)
    q = torch.from_numpy(L); at = (q[..., 55].round().long()[..., None] == HOMEKIND[:, None]).any(2).float(); some = at.sum(1) > 0; ix = torch.multinomial(at + (~some)[:, None], TAKE, replacement=True, generator=torch.Generator().manual_seed(DICE * 7 + len(DAY_))); r = q.gather(1, ix[..., None].expand(M, TAKE, q.shape[2])); DAY_.append(torch.cat([r[..., :51], r[..., 59:63], some.float()[:, None, None].expand(M, TAKE, 1)], 2))
def fall_asleep(d):
    S_ = torch.load(os.environ['SAY'] + '_state.pt', map_location=DEV, weights_only=False); assert S_['part'] == d, (S_['part'], d); st_ = tuple(x.to(DEV) for x in S_['st']); D_ = torch.cat(DAY_, 1).to(DEV); DAY_.clear(); gn = torch.Generator(device=DEV).manual_seed(DICE * 1000 + d); mean_, heard_ = torch.zeros(M, 3, 8, device=DEV), torch.zeros(M, 3, device=DEV)
    for (t_, j), v in S_['homes'].items(): mean_[j], heard_[j] = v['mean'].to(DEV), v['heard'].float().to(DEV)
    kn = (heard_ > 0).float(); c_ = heard_.sum(1).clamp(max=60)[:, None]; off = (20 * M0_ + c_ * (mean_ * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c_); h = MANY // 2; own = E.named(torch.where(dawn, MORN, th)); i_ = torch.arange(M, device=DEV)[:, None]
    def dream(k):
        a = D_[i_, torch.randint(0, D_.shape[1], (M, h), generator=gn, device=DEV)]; x1 = torch.zeros(M, h, 51, device=DEV); x1[..., :24], x1[..., 32] = a[..., :24], a[..., 32]; on1 = a[..., 55] * (~no_day.to(DEV)).float()[:, None]
        x2 = torch.zeros(M, h, 51, device=DEV); x2[..., :24] = THINGS_[torch.rand(M, h, 3, generator=gn, device=DEV).argsort(2)].flatten(2); x2[..., 32] = torch.rand(M, h, generator=gn, device=DEV) * .8 + .2; x2[..., 33] = 1.; x2[..., 24:32] = 1.4 * F_.normalize(VOICE[torch.randint(0, 3, (M, h), generator=gn, device=DEV), torch.randint(0, VOICE.shape[1], (M, h), generator=gn, device=DEV)] - off[:, None], dim=2)
        with torch.no_grad(): w2 = nights.beats(J, OP, own, x2[:, None], tuple(x.expand(M, h, *x.shape[2:]) for x in st_))[:, 0].softmax(2)
        return torch.cat([x1, x2], 1)[:, None], torch.cat([a[..., 51:55], w2], 1)[:, None], torch.cat([on1, (~no_names.to(DEV)).float()[:, None].expand(M, h)], 1)[:, None]
    t_ = time.time(); a, b = nights.night(J, OP, E.named, th, TURN, dream, steps=ASKS, rate=sleep.flatten() * 1e-4, which=(sleep > 0).flatten(), walk=WALK); print(time.strftime('%m-%d %H:%M'), TAG, 'night after part', d, '| how far the empty mind was, first and last', ' '.join('%.2f>%.2f' % (x, y) for x, y in zip(a.tolist(), b.tolist())), f'| {time.time() - t_:.0f} s', flush=True); MORN.copy_(th)
brain = lambda: {k: v.contiguous().numpy() for k, v in E.named(th.cpu()).items()}
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, os.environ.get('FLOCK', 'WORK/life_home/home_flock3.py'), pipe, str(M), str(DICE), os.environ.get('THREADS', '4')]); C = hear.accept(); assert C.recv() == 'up'
SEE, EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); base = None
def tell(d, more=''):
    o, z = exam(); dn = o - base[0] if base else None; print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, more, '| broken', int(opt.bad.sum()), flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} childhood {o[:, m].mean():.3f}', '' if dn is None else f'({dn[:, m].mean():+.3f}) worst {" ".join("%s%+.2f" % (CHILD[i], dn[i, m]) for i in dn[:, m].argsort()[:3])}', '|', ' '.join(f'{k} {float(z[k][m]):.3f}' for k in NEW), flush=True)
    torch.save((o.cpu(), {k: v.cpu() for k, v in z.items()}), f'{W}/x{d}.pt'); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'PER', PER, 'PART', PART, 'EP', EP, 'CHAIN', T1, C2, T2, C3, 'ND', ND, 'NB', NB, 'sheet', SHEET, 'files', FILES, flush=True); base = tell(0); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
tail = None; S, V = PART // SPAN, SPAN // 64
for d in range(1, PARTS + 1):
    t0 = time.time(); P = plan(d); right, asked, fed, busy, slept = torch.zeros(M, 2), torch.zeros(M, 2), np.zeros(M), 0., 0.; Dm = dream(DICE * 10000 + d) if len(Dx) else None; slept = time.time() - t0
    for i in range(S):
        if i == 0: C.send((brain(), P[:V]))
        L, y = C.recv()
        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V]))      # the next minutes are lived while these are learnt from
        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD])
        for j, w in enumerate((~o_, o_)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        bool((sleep > 0).any()) and remember(L); t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1), Dm); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    way = th - LAST; print(f'part {d} | spread of the surprise {" ".join("%.3f" % float(x) for x in SAID["spread"] / max(1, SAID["n"]))} | length of a push {" ".join("%.2f" % float(x) for x in SAID["push"] / max(1, SAID["n"]))} | way the links went {" ".join("%.3f" % float(x) for x in way.norm(dim=1))} | {time.time() - t0:.0f} s', flush=True); [SAID[k_].zero_() for k_ in ('spread', 'push')]; SAID['n'] = 0; SA += way; SB += way ** 2; LAST.copy_(th)
    if d % EVEN == 0:      # evening
        if bool((sleep > 0).any()): torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}_eve.pt'); fall_asleep(d)
        if TURN and bool(grow.any()): TURN.evening(grow)
        keep = (W0 + SA * (1 - SB / (SA ** 2).clamp(min=1e-20)).clamp(min=0))[sieve]; th[sieve] = keep; older.lerp_(th, follow * (1 - .5 * half[:, None].float())); th[half] = older[half]; LAST.copy_(th)
    torch.save(dict(part=d, th=th.cpu(), U2=U2.cpu(), U3=U3.cpu(), arms=ARMS), f'{W}/now.part'); os.replace(f'{W}/now.part', f'{W}/now.pt')
    if str(d) in os.environ.get('KEEPD', str(PARTS)).split(','): torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')
    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} | belly empty {f(fed / PART)} | {time.time() - t0:.0f} s, learning {busy:.0f} s, dreaming {slept:.0f} s' + (f' | older self heard at {sum(share[-8:]) / len(share[-8:]):.2f} of the looks' if share else ''))
C.send(None); ps.wait(); print('END', TAG, flush=True)
