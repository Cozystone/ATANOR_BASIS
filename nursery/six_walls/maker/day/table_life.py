"""(seat maker, 12-30 10:00: day/table_life.py is life_home/home_life11.py with one thing changed: copies that begin from the same file count as one kind of brain when each copy has a file of its own)
(seat life, 12-30 07:20: home_life11.py, made by make_life11.py from home_life10.py: her new ear, walker home_flock5.py.  What the ear added to the leaning of her hand is in the lesson (kept_pull.py), and only her brain is pushed)
(seat life, 12-30 06:12: home_life10.py is the lead's night/calm/kept_life.py of 06:07 with two places made open: WHERE, the folder it writes into, and FLOCK, the walker.  Here the walker is life_home/home_flock4.py: her own mouth and the home with a load)
(lead, 12-30 05:44) door_life.py with two words more, about what a lesson begins from (kept_engine.py says why).
  @kept      every stretch that is learnt from begins from the memory the child really had at its first look, not from an empty one
  @nofeel    while living, the lesson 'what does a touch feel like' is left out (kept_engine.py says why)
  @still     (memory's finding, 06:08: of all groups of links only the core's own, cell.*, carries the loss of the call ; put back to birth, the call is back) the core's links stand still while living, all the rest learns
  @recount   it still begins empty, but the chance of every act is counted once more in that emptier mind before the first push: what is compared is then the same mind before and after"""
"""(lead, 12-30 05:26) calm_life.py with three words more, about the door.  @mute: its outings lead only to rooms of childhood without any sound ; @said: only to those with sounds ; @apart: it goes out with an empty memory and finds its home's memory again (door_flock.py), and it is learnt from in the same way: the looks at home as one stream, every outing by itself from an empty memory."""
"""(lead, 12-30 05:00: life's home_life6.py with one word more, +news: neither the surprise of the last minutes nor the step is divided by less than what the brain knew in its childhood's rooms; with as much news as in childhood nothing changes, at a quiet home the brain is pushed only as much as it was surprised.  No number is added: the measure is the brain's own childhood.  Family: Rescorla & Wagner 1972 in place of the habit of normalising advantages)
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
import sys, os, time, subprocess, re; ARG = sys.argv[1:]
SET = f'WORK/life_home/{ARG[0]}.set'      # what a run does is settled when it goes in, not when it takes its place at the door: lines NAME=VALUE ; TAG= PARTS= DICE= for the words after the program's name (life, 12-30 06:35)
for x_ in open(SET, encoding='utf-8').read().split('\n') if os.path.exists(SET) else []:
    if '=' in x_: k_, v_ = x_.split('=', 1); i_ = {'TAG': 0, 'PARTS': 1, 'DICE': 2}.get(k_); ARG.__setitem__(i_, v_) if i_ is not None else os.environ.__setitem__(k_, v_)
sys.path[:0] = ['WORK/life_home', 'night/calm', 'fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'      # FOOD=1: every copy of the run has na's gift (12-30): a memory sheet is trusted by how well it foretold food in this life, not the child's own opinion
if FOOD: sys.path.append('../na_check'); import gift
from pathlib import Path
import torch, numpy as np, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
import kept_pull as kept_engine; src = kept_engine.kernels((Path('fast9') / 'learn.cu').read_text()); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: pulled towards the whole opinion of the older self (its chances of the four acts, packed ten bits each into adv), not towards single acts drawn from it: no noise where the two agree
kept_engine.use(E)
TAG, PARTS, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3]; PART, SPAN, WARM, LEN, EP = int(os.environ.get('PART', 6144)), 512, 256, 256, int(os.environ.get('EP', 4)); PER = int(os.environ.get('PER', 16)); SHEET = int(os.environ.get('EXAM', 515006)); OP = gift.OP if FOOD else 1901858568; CHILD = 'yIL892ADGHKNPRJm'; EVEN = int(os.environ.get('EVEN', 8)); ND, NB = int(os.environ.get('ND', 128)), int(os.environ.get('NB', 16))
ARMS = os.environ['ARMS'].split(';'); M = len(ARMS); KINDS, OLD, LR, RULE = zip(*[x.split('/') for x in ARMS]); NEWK = [(re.search(r'@new=(.)', r) or [0, ''])[1] for r in RULE]; NEW = sorted(set(''.join(KINDS) + ''.join(NEWK)) - {'-'}); assert not set(NEW) & set('CES' + CHILD); LR = torch.tensor([float(x) for x in LR], device=DEV)[:, None]; has = lambda w: torch.tensor([w in r for r in RULE], device=DEV); many = lambda w: torch.tensor([float((re.search(w + r'\*([\d.]+)', r) or [0, 1])[1]) if w in r else 0. for r in RULE], device=DEV)
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f"{os.environ.get('WHERE', 'WORK/life_home')}/{TAG}"; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); FILES = FILE.split(','); WHO = [FILES.index(FILES[m * len(FILES) // M]) for m in range(M)]; th = E.load([FILES[w] for w in WHO])
if FOOD: th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
opt = E.Adam(th); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6
T1, C2, T2, C3 = [float(x) for x in os.environ.get('CHAIN', '200,4,3200,8').split(',')]; chain = has('chain').float()[:, None]; U2, U3 = th.clone(), th.clone(); sieve = has('sieve'); W0, SA, SB, LAST = th.clone(), torch.zeros_like(th), torch.zeros_like(th), th.clone(); lam = many('dreamR') + many('dreamK') + many('dreamF') + many('dreamC') + many('dreamS'); Dk, Dr = has('dreamK').nonzero()[:, 0], (has('dreamR') | has('dreamF')).nonzero()[:, 0]; Dc, Ds = has('dreamC').nonzero()[:, 0], has('dreamS').nonzero()[:, 0]; Dx = torch.cat([Dk, Dr, Dc, Ds]); pick_ = has('dreamF'); older = th.clone(); follow = (~has('@birth')).float()[:, None]; half = has('half'); steady = many('steady')[:, None]; firm = bool((steady > 0).any()); GAIN, B_ = float(os.environ.get('STEADY', 8)), float(os.environ.get('STEADYWIN', .99)); SM, SV, SW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; LRA = torch.where(steady > 0, torch.zeros_like(LR), LR)
STILL = [slice(*E.OFF[k][:2]) for k in ('bank.trust', 'bank.old', 'pair.pace', 'pair.trust')] if 'pair.pace' in E.OFF else []      # with na's board of pairs (GIFTDIR=pair_learn PAIRS=1 SHEETS=16 FOOD=1): how the voices are believed and how fast the patches write stay as given
CORE = torch.zeros(th.shape[1], dtype=torch.bool, device=DEV)
for k_ in E.OFF:
    if k_.startswith('cell.'): CORE[slice(*E.OFF[k_][:2])] = True
FROZEN = has('@still')
def push(w, k, o, **more):
    g_ = E.push(w, *k[:11], o, **more, **({'FT': k[11]} if len(k) > 11 else {}))
    if 'nofeel' in more: g_[FROZEN[:, None] & CORE[None]] = 0.      # only in the lessons of living, not where childhood's axes are measured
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
KEPT_, RECOUNT, NOFEEL = has('@kept'), has('@recount'), has('@nofeel'); HELD, CHECKED = [None, None], []; OUT_ = has('@out'); APART = has('@apart'); os.environ.update(DOORS=''.join('1' if x else '0' for x in APART.tolist()), OUTKINDS=CHILD); MUTE, SAID_ = '8ADGKNPRJm', 'yIL92H'; HOMETAIL = [None]
@torch.no_grad()
def cut(L, T, warm, ats):      # rows of single looks -> what the push needs, T looks a piece
    q = torch.from_numpy(L)[:, ats].transpose(1, 2).to(DEV); X, a, r, s, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 58].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :warm] = 0; r[:, -1] = v[:, -1] / 10
    return X, a, r, s, lp, v, mk, q[..., 63:67].contiguous()
@torch.no_grad()
def learn(L, Dm, states):
    N = L.shape[1] - WARM; n = N // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); ap = np.flatnonzero(APART.cpu().numpy()); L0 = L; use = np.ones((M, WARM + N), bool); away = np.zeros((M, N // 64), bool)
    if len(ap):
        L = L.copy(); let = L0[:, WARM:, 55].astype(int).reshape(M, -1, 64)[:, :, 0]; isout = np.isin(let, [ord(c) for c in CHILD])
        if HOMETAIL[0] is None: HOMETAIL[0] = L0[:, :WARM].copy()
        for m in ap:
            away[m] = isout[m]; home = L0[m, WARM:].reshape(-1, 64, L0.shape[2])[~isout[m]].reshape(-1, L0.shape[2]); row = np.concatenate([HOMETAIL[0][m], home]); L[m, :len(row)] = row; L[m, len(row):] = row[-1]; use[m, len(row):] = False; L[m, len(row) - 1, 52] = L[m, len(row) - 1, 58] / 10 if len(row) < L.shape[1] else L[m, len(row) - 1, 52]; HOMETAIL[0][m] = row[-WARM:]
    X, a, r, s, lp, v, mk, pl = cut(L, WARM + LEN, WARM, at); mk *= torch.from_numpy(use)[:, at].transpose(1, 2).to(DEV).to(torch.uint8); mk = mk.contiguous(); one = torch.ones_like(r); adv = E.gae(r, v, mk, .95, .95, one); parts = [[X, a, r, s, lp, v, mk, adv, one, pl]]
    if len(ap): X, a, r, s, lp, v, mk, pl = cut(L0[:, WARM:], 64, 0, torch.arange(N).view(-1, 64)); mk *= torch.from_numpy(away).to(DEV).to(torch.uint8)[:, None]; mk = mk.contiguous(); one = torch.ones_like(r); parts.append([X, a, r, s, lp, v, mk, E.gae(r, v, mk, .95, .95, one), one, pl])
    s2 = lambda f: sum(f((p[6] & 1).float(), p[7]).sum((1, 2), keepdim=True) for p in parts); cnt = s2(lambda w, x: w).clamp(min=1); mu = s2(lambda w, x: x * w) / cnt; sd_ = (s2(lambda w, x: (x - mu) ** 2 * w) / cnt).sqrt(); SAID['spread'] += sd_.view(M); SAID['n'] += 1; ZZ = []
    for X, a, r, s, lp, v, mk, adv, one, pl in parts:
        ad = (adv - mu) / (torch.maximum(sd_, S0) + 1e-6); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); ZZ.append((X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, torch.full_like(a, hand), last, EL, EW, pl))
    if SAID['n'] == 1 and not ONCE_:      # is the mind that is learnt from the mind that lived?  the chance of every act, lived and lived over again, brain unmoved
        ONCE_.append(1)
        for name, Z in zip(('home and all', 'outings by themselves'), ZZ): print('   counted looks,', name + ':', (Z[6] & 1).sum((1, 2)).tolist(), flush=True)
    START = None if states is None else {k: torch.cat([x[k] for x in states], 1).to(DEV).contiguous() * KEPT_.view(M, *[1] * (states[0][k].dim() - 1)) for k in states[0]}
    if bool(RECOUNT.any()) or not CHECKED:
        X, a, lp = ZZ[0][:3]; again = lambda st0: torch.stack([replay(E.named(th), X, st0, ZZ[0][11]).gather(3, a.long()[..., None])[..., 0]], 0)[0]; empty = again(None)
        if not CHECKED: CHECKED.append(1); al = (ZZ[0][6] & 1) > 0; full = again(states_of(states)); say = lambda y: ' '.join('%.2f' % float((((y[m] - lp[m]).exp() - 1).abs() > .2)[al[m]].float().mean()) for m in range(M)); print(f'   brain unmoved: share of the looks where what was done already looks a fifth more or less likely | relived from empty {say(empty)} | from the memory it had {say(full)} | largest gap then {float(((full - lp).abs() * al).max()):.4f}', flush=True); truth(ZZ[0], states_of(states))
        ZZ[0] = (*ZZ[0][:2], torch.where(RECOUNT.view(M, 1, 1), empty, ZZ[0][2]).contiguous(), *ZZ[0][3:])
    for e_ in range(EP):
        o_ = [torch.randperm(Z[1].shape[2], generator=g, device=DEV).chunk(min(2, n)) for Z in ZZ]
        for q_ in zip(*o_):
            ks = [[x.index_select(2, i_) for x in Z] for Z, i_ in zip(ZZ, q_)]; c_ = sum((k[6] & 1).sum((1, 2)) for k in ks).float().clamp(min=1); d = sum(push(th, k[:11], opts, cnt=c_, nofeel=NOFEEL, pull=k[11], **({'start': {x: y.index_select(1, i_) for x, y in START.items()}} if START and Z_ == 0 else {})) for Z_, (k, i_) in enumerate(zip(ks, q_)))
            if e_ == 0: SAID['push'] += d.square().sum(1).sqrt() / 2
            TURN.step(th, d, turn_ * LR, count=e_ == 0, now=calm, floor=V0); opt.step(th, d, LRA)
ONCE_ = []
def states_of(states): return {k: torch.cat([x[k] for x in states], 1).to(DEV) for k in states[0]}
@torch.no_grad()
def replay(p, X, st0, pl=None):      # the log chance of every act when X is lived over again ; st0: the memory at its first look
    m, T, n, _ = X.shape; st = J.fresh(m, n, opts=OP); out = []
    if st0 is not None: st = (st0['h'], torch.cat([st0['S'], st0['S2']], 2), st[2], st[3], st0['bank'], st0['lately'], st0['leads'].view(m, n, 4, 4))
    for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); out.append((lg.reshape(m, n, A) + (0. if pl is None else pl[:, t])).log_softmax(2))
    return torch.stack(out, 1)
def truth(Z, st0, T=int(os.environ.get('TRUTH', 192))):      # the card's push against torch's own differentiation, copy 0, its first stretch, the first T looks all counted ; once from the memory it had and once from an empty one
    X, a, lp, ad, ret, R, mk, hd, last, EL, EW, pl = [x[:1, :T, :1].contiguous() if torch.is_tensor(x) and x.dim() >= 3 and x.shape[1] >= T else x for x in Z]; print(f'   looks of these at which her ear pulled at her hand: {float((pl.abs().sum(3) > 0).float().mean()):.3f}, by {float(pl.abs().amax()):.2f} at most', flush=True); hd = Z[7][:1, :T, :1].contiguous(); mk = torch.ones_like(mk); s0 = {k: v[:1, :1].contiguous() for k, v in st0.items()}; o1 = opts[:1]
    card = [E.named(E.push(th[:1], X, a, lp, ad, ret, R, mk, hd, last, EL, EW, o1, start=z, pull=pl)) for z in (s0, None)]; own = []
    with torch.enable_grad():
        for z in (s0, None):
            ps = {k: v.detach().clone().requires_grad_() for k, v in E.named(th[:1]).items()}; st = J.fresh(1, 1, opts=OP); st = st if z is None else (z['h'], torch.cat([z['S'], z['S2']], 2), st[2], st[3], z['bank'], z['lately'], z['leads'].view(1, 1, 4, 4)); L_, V_, F_ = [], [], []
            for t in range(T): x = X[:, t]; lg, v, fo, st = J.beat(ps, x[..., :24].reshape(1, 1, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); aa = a[:, t].long()[..., None]; L_.append((lg.reshape(1, 1, A) + pl[:, t]).log_softmax(2).gather(2, aa)[..., 0]); V_.append(v.reshape(1, 1)); F_.append(fo.reshape(1, 1, A).gather(2, aa)[..., 0])
            l_, v_, f_ = torch.stack(L_, 1), torch.stack(V_, 1), torch.stack(F_, 1); k = (l_ - lp).exp(); loss = -torch.min(k * ad, k.clamp(.8, 1.2) * ad).mean() + .5 * ((v_ - ret) ** 2).mean() + ((f_ - R * 10) ** 2).mean(); own.append(dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True))))
    flat = lambda d: {k: (d[k][0] if d[k] is not None else torch.zeros_like(ps[k][0])).flatten() for k in ps}; row = lambda d: torch.cat(list(d.values()))
    for name, c_, o_ in zip(('from the memory it had', 'from an empty one'), map(flat, card), map(flat, own)):
        whole = row(o_).norm(); worst = sorted(ps, key=lambda k: -float((c_[k] - o_[k]).norm()))[:4]; print(f"   the card's push {name} against torch's own: apart by {float((row(c_) - row(o_)).norm() / whole):.4f} of its length ; most of it in " + ', '.join(f'{k} {float((c_[k] - o_[k]).norm() / whole):.3f} of {float(o_[k].norm() / whole):.3f}' for k in worst), flush=True)
    y, w = row(flat(own[0])), row(flat(card[1])); print(f'   the push from empty against the true one from the memory it had: {float((w - y).norm() / y.norm()):.3f} of its length apart, cosine {float((w @ y) / w.norm() / y.norm()):.3f}', flush=True)
def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; mute, said = [MUTE[(j + d * 5) % 10] for j in range(V)], [SAID_[(j + d * 5) % 6] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); turn = torch.randperm(V, generator=rg).tolist(); out = []
    for t, i in enumerate(turn):
        at = (d - 1) * V + t; row = []
        for m in range(M):
            new_, s_ = KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)], float(OLD[m]); off = (at % (EVEN * V)) >= (1 - s_) * EVEN * V if '@once' in RULE[m] else (at % 56) >= (1 - s_) * 56 if '@hour' in RULE[m] else (i + .5) / V < s_; row.append((NEWK[m] if NEWK[m] and o[i] % 2 else (mute if '@mute' in RULE[m] else said if '@said' in RULE[m] else child)[o[i]]) if off or new_ == '-' else new_)
        out.append(''.join(row))
    return out
if os.environ.get('NIGHTOF'):
    import nights; d_ = os.environ['NIGHTOF']; NF, RATE, ASKS, MANY = os.environ.get('NIGHT', 'n'), float(os.environ.get('RATE', 1e-4)), int(os.environ.get('ASKS', 60)), int(os.environ.get('MANY', 32)); born_, _ = exam(); Q_ = torch.load(f'{W}/{d_}.pt', map_location='cpu', weights_only=False); assert len(Q_) == M; y_ = E.named(th)
    for m in range(M): [y_[k][m].copy_(v.to(DEV)) for k, v in Q_[m].items()]
    assert all(float((y_[k][m] - v.to(DEV)).abs().max()) == 0 for m in range(M) for k, v in Q_[m].items()) and float((E.named(th)['cell.weight_hh_l0'][0] - Q_[0]['cell.weight_hh_l0'].to(DEV)).abs().max()) == 0; eve_, _ = exam(); Z_ = np.load(f"{W}/moments_{d_[1:]}.npz"); D_, B_ = torch.from_numpy(Z_['x']).to(DEV).transpose(0, 1), torch.from_numpy(Z_['before'] if 'before' in Z_.files else Z_['x'][..., :51]).to(DEV).transpose(0, 1); own_ = (D_[..., 59:63].clamp(min=1e-9).log() - D_[..., 63:67]).softmax(2); gn = torch.Generator(device=DEV).manual_seed(DICE * 1000 + 7); dk = D_[..., 33] == 0; q_ = torch.stack([(lambda k_: k_[torch.randint(0, len(k_), (len(D_),), generator=gn, device=DEV)])(dk[:, m].nonzero()[:, 0]) for m in range(M)], 1); D_, B_, own_ = (x_.gather(0, q_[..., None].expand(-1, -1, x_.shape[2])) for x_ in (D_, B_, own_)); dream = nights.two_looks(B_, D_[..., :51], own_, MANY, gn) if NF == '2' else nights.of_the_day(D_[..., :51], own_, MANY, gn)      # own_: what her brain alone leant to, without what her ear added
    t_ = time.time(); a, b = nights.night(J, OP, E.named, th, TURN, dream, steps=ASKS, rate=torch.full((M,), RATE), still=FROZEN[:, None] & CORE[None]); aft_, _ = exam(); torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/{d_}{NF}.pt'); print(time.strftime('%m-%d %H:%M'), TAG, 'a night after', d_, '| form', NF, 'rate', RATE, 'asks', ASKS, 'many', MANY, f'| {time.time() - t_:.0f} s', flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} empty mind from the day {float(a[m]):.2f} > {float(b[m]):.2f} | childhood at birth {born_[:, m].mean():.3f}, evening {(eve_ - born_)[:, m].mean():+.3f}, after the night {(aft_ - born_)[:, m].mean():+.3f}, worst ' + ' '.join('%s%+.2f' % (CHILD[i], (aft_ - born_)[i, m]) for i in (aft_ - born_)[:, m].argsort()[:3]), flush=True)
    sys.exit()
brain = lambda: {k: v.contiguous().numpy() for k, v in E.named(th.cpu()).items()}
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, os.environ.get('FLOCK', 'WORK/life_home/home_flock5.py'), pipe, str(M), str(DICE), os.environ.get('THREADS', '4')]); C = hear.accept(); assert C.recv() == 'up'
SEE, EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); base = None
def tell(d, more=''):
    o, z = exam(); dn = o - base[0] if base else None; print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, more, '| broken', int(opt.bad.sum()), flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} childhood {o[:, m].mean():.3f}', '' if dn is None else f'({dn[:, m].mean():+.3f}) worst {" ".join("%s%+.2f" % (CHILD[i], dn[i, m]) for i in dn[:, m].argsort()[:3])}', '|', ' '.join(f'{k} {float(z[k][m]):.3f}' for k in NEW), flush=True)
    torch.save((o.cpu(), {k: v.cpu() for k, v in z.items()}), f'{W}/x{d}.pt'); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'PER', PER, 'PART', PART, 'EP', EP, 'CHAIN', T1, C2, T2, C3, 'ND', ND, 'NB', NB, 'sheet', SHEET, 'files', FILES, flush=True); base = tell(0); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
tail = None; S, V = PART // SPAN, SPAN // 64; MOM = []
for d in range(1, PARTS + 1):
    t0 = time.time(); P = plan(d); right, asked, fed, busy, slept = torch.zeros(M, 2), torch.zeros(M, 2), np.zeros(M), 0., 0.; Dm = dream(DICE * 10000 + d) if len(Dx) else None; slept = time.time() - t0
    for i in range(S):
        if i == 0: C.send((brain(), P[:V]))
        L, y, st_ = C.recv(); st_ = [kept_engine.pack([torch.from_numpy(z_) for z_ in s_]) for s_ in st_]; begin = [st_[0]] if HELD[0] is None else [HELD[0], *st_[:-1]]; HELD[0] = st_[-1]      # the memories at the looks from which the stretches begin: the last quarter-hour of the span before, then this one's
        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V]))      # the next minutes are lived while these are learnt from
        MOM.append((L[:, 7::24].astype(np.float32), L[:, 6::24, :51].astype(np.float32))); fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD])
        for j, w in enumerate((~o_, o_)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1), Dm, begin); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    assert not bool(FROZEN.any()) or float((th - W0)[FROZEN][:, CORE].abs().max()) < 1e-7, 'the core that should stand still has moved'
    way = th - LAST; print(f'part {d} | spread of the surprise {" ".join("%.3f" % float(x) for x in SAID["spread"] / max(1, SAID["n"]))} | length of a push {" ".join("%.2f" % float(x) for x in SAID["push"] / max(1, SAID["n"]))} | way the links went {" ".join("%.3f" % float(x) for x in way.norm(dim=1))} | {time.time() - t0:.0f} s', flush=True); [SAID[k_].zero_() for k_ in ('spread', 'push')]; SAID['n'] = 0; SA += way; SB += way ** 2; LAST.copy_(th)
    if d % EVEN == 0:      # evening
        if TURN and bool(grow.any()): TURN.evening(grow)
        keep = (W0 + SA * (1 - SB / (SA ** 2).clamp(min=1e-20)).clamp(min=0))[sieve]; th[sieve] = keep; older.lerp_(th, follow * (1 - .5 * half[:, None].float())); th[half] = older[half]; LAST.copy_(th)
    torch.save(dict(part=d, th=th.cpu(), U2=U2.cpu(), U3=U3.cpu(), arms=ARMS), f'{W}/now.part'); os.replace(f'{W}/now.part', f'{W}/now.pt')
    if str(d) in os.environ.get('KEEPD', str(PARTS)).split(','): torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt'); np.savez_compressed(f'{W}/moments_{d}.npz', x=np.concatenate([x_ for x_, _ in MOM], 1), before=np.concatenate([b_ for _, b_ in MOM], 1)); MOM.clear()
    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} | belly empty {f(fed / PART)} | {time.time() - t0:.0f} s, learning {busy:.0f} s, dreaming {slept:.0f} s' + (f' | older self heard at {sum(share[-8:]) / len(share[-8:]):.2f} of the looks' if share else ''))
C.send(None); ps.wait(); print('END', TAG, flush=True)
