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
  turn*x       (seat of memory, 03:50, walls 1 and 6; night/live/turned.py says why) every push is seen along the axes on which the rooms of childhood push the brain, divided by how hard they push there, and turned back: the ways that shake the old are not gone.  x: that many times the rate; a rate means here what learns as fast as Adam at that rate would.  The axes are measured once, at birth (AX x 16 lives a copy)
  ..+dreamt    the axes are measured in rooms of a dream nobody ever lived ('~'), not in the rooms of childhood      ..+now   the rate also goes with how steady the pushes of the last hours are (vSGD, one number for the brain): still when there is nothing to learn      ..+grow   every evening the day that was lived is added to what is to be kept (as one kind more), in the same size
               Family: EKFAC (George et al. 2018) as the measure of Natural Continual Learning (Kao et al. 2021); evenings as in online Laplace (Ritter et al. 2018)
  ..+night     (needs turn) every evening the links learn to do with an EMPTY memory what was done at home that day with a full one: NSTEPS pulls (60) of rate NRATE (1e-4), nights.py, the law of the night is ga's; the moments of the day at home are kept till then and no longer.  HOME=.25: that share of the visits is at home, roomTie.py: one of three things hurts there, which one belongs to the copy and stays; SHIFT=n: after n evenings another one
  ..+hand      (needs the board of pairs) every evening how much each voice is believed before anything is felt leans to how much it was believed that day (na's hand.py: ETA .5, MIX .8)
  ..@kept     (joined, 12-30 06:30: the lead's c4, here for na's board of pairs: kept_board.py) every stretch that is learnt from begins from the memory she really had then ; ..@nofeel  the lesson "what does a touch feel like" is left out while living ; ..+news  (the lead's, 05:00) neither the surprise of the last minutes nor the step is divided by less than what this brain knew in the rooms of its childhood ; ..@slow*x  the core's own links go x times as far as the others would let them ; her letting go asks about the thing that was met: GIFTDIR=pair_three MET=1 AWAKE=0 LETNUM=.. (the learner knows nothing of AWAKE)
  ..@still     the core's own links (cell.*) stand still while living, all the rest learns ; ..@nstill  the same by night (12-30 06:20: all that a day costs of coming-when-called sat there)
  dreamK*x     the same in the true rooms of its childhood: the ceiling of a perfect dream       ..@birth: the older self stays that of birth
Read: exam with an empty memory in the same never-seen rooms (sheet EXAM); day 0 must agree between copies."""
import sys, os, time, subprocess, re; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'      # FOOD=1: every copy of the run has na's gift (12-30): a memory sheet is trusted by how well it foretold food in this life, not the child's own opinion
if FOOD: sys.path.append('../na_check'); import gift
from pathlib import Path
import torch, numpy as np, anyroom as Y, rt, dreamroom
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
from multiprocessing.connection import Listener
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 4)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A
import kept_board, kept_engine; src = kept_engine.kernels((Path('fast9') / 'learn.cu').read_text()); old = 'for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }'; new = 'float q_[4] = {0, 0, 0, 0}; if (clip < 0) { unsigned pk = __float_as_uint(adv[row]); q_[0] = (pk & 1023) / 1023.f; q_[1] = (pk >> 10 & 1023) / 1023.f; q_[2] = (pk >> 20 & 1023) / 1023.f; q_[3] = fmaxf(0.f, 1.f - q_[0] - q_[1] - q_[2]); } for (int c = 0; c < 4; c++) { G[c] = clip < 0 ? w * (p[c] - q_[c]) : g * ((c == a) - p[c]); lg += l[c] * G[c]; }'
assert src.count(old) == 1 and not E._four; E._four.append(rt.build(src.replace(old, new), ('-maxrregcount=160', '-DTK=4')))      # clip below 0: pulled towards the whole opinion of the older self (its chances of the four acts, packed ten bits each into adv), not towards single acts drawn from it: no noise where the two agree
kept_board.use(E, J); os.environ.get('ASKMET') == '1' and kept_board.met(J)
TAG, PARTS, DICE, FILE = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3]; PART, SPAN, WARM, LEN, EP = int(os.environ.get('PART', 6144)), 512, 256, 256, int(os.environ.get('EP', 4)); PER = int(os.environ.get('PER', 16)); SHEET = int(os.environ.get('EXAM', 515006)); OP = gift.OP if FOOD else 1901858568; CHILD = 'yIL892ADGHKNPRJm'; EVEN = int(os.environ.get('EVEN', 8)); ND, NB = int(os.environ.get('ND', 128)), int(os.environ.get('NB', 16))
ARMS = os.environ['ARMS'].split(';'); M = len(ARMS); KINDS, OLD, LR, RULE = zip(*[x.split('/') for x in ARMS]); NEW = sorted(set(''.join(KINDS)) - {'-'}); assert not set(NEW) & set('CES' + CHILD); LR = torch.tensor([float(x) for x in LR], device=DEV)[:, None]; has = lambda w: torch.tensor([w in r for r in RULE], device=DEV); many = lambda w: torch.tensor([float((re.search(w + r'\*([\d.]+)', r) or [0, 1])[1]) if w in r else 0. for r in RULE], device=DEV)
f = lambda x: ' '.join('%.2f' % float(v) for v in x); W = f'night/live/{TAG}'; os.makedirs(W, exist_ok=True); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); FILES = FILE.split(','); WHO = [m * len(FILES) // M for m in range(M)]; th = E.load([FILES[w] for w in WHO])
if FOOD: th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
opt = E.Adam(th); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6
T1, C2, T2, C3 = [float(x) for x in os.environ.get('CHAIN', '200,4,3200,8').split(',')]; chain = has('chain').float()[:, None]; U2, U3 = th.clone(), th.clone(); sieve = has('sieve'); W0, SA, SB, LAST = th.clone(), torch.zeros_like(th), torch.zeros_like(th), th.clone(); lam = many('dreamR') + many('dreamK') + many('dreamF'); Dk, Dr = has('dreamK').nonzero()[:, 0], (has('dreamR') | has('dreamF')).nonzero()[:, 0]; Dx = torch.cat([Dk, Dr]); pick_ = has('dreamF'); older = th.clone(); follow = (~has('@birth')).float()[:, None]; half = has('half'); steady = many('steady')[:, None]; firm = bool((steady > 0).any()); GAIN, B_ = float(os.environ.get('STEADY', 8)), float(os.environ.get('STEADYWIN', .99)); SM, SV, SW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; LRA = torch.where(steady > 0, torch.zeros_like(LR), LR)
STILL = [slice(*E.OFF[k][:2]) for k in ('bank.trust', 'bank.old', 'pair.pace', 'pair.trust')] if 'pair.pace' in E.OFF else []      # with na's board of pairs (GIFTDIR=pair_learn PAIRS=1 SHEETS=16 FOOD=1): how the voices are believed and how fast the patches write stay as given
CORE = torch.zeros(1, th.shape[1], dtype=torch.bool, device=DEV); [CORE.__setitem__((slice(None), slice(*E.OFF[k][:2])), True) for k in E.OFF if k.startswith('cell.')]; FROZEN, NFROZEN, BORN = has('@still')[:, None] & CORE, has('@nstill')[:, None] & CORE, th.clone()
AT_ONCE = int(os.environ.get('AT_ONCE', 0))      # so many copies learn at once on the card (left out: all of them); the pushes are the same, only the memory they need is less
def push(w, k, o, **more):
    if 0 < AT_ONCE < len(w): return torch.cat([push(w[i:i + AT_ONCE], [x[i:i + AT_ONCE].contiguous() for x in k], o[i:i + AT_ONCE], **{q: v[i:i + AT_ONCE] if torch.is_tensor(v) else {k_: x_[i:i + AT_ONCE].contiguous() for k_, x_ in v.items()} if isinstance(v, dict) else v for q, v in more.items()}) for i in range(0, len(w), AT_ONCE)])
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
def rooms_of(plan, seed, floors, w=None, o=None):      # pushes of single rooms, one a copy, the brain held still (w, o: other copies than those that live here)
    w, o = (th, opts) if w is None else (w, o); X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(w), plan, OP, seed, act=True, floors=floors, T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((o & E.AFTER) > 0).view(len(w), 1, 1, 1); EL, EW = E.gone(DT, o); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, last, EL, EW, *FT)
    f_ = lambda j: push(w, [x.index_select(2, torch.tensor([j], device=DEV)) for x in Z], o, cnt=torch.full((len(w),), 64., device=DEV)).nan_to_num(0, 0, 0); m_ = (mk & 1).float(); s_ = lambda x: x.sum((1, 2), keepdim=True); mu = s_(adv * m_) / s_(m_); f_.spread = (s_((adv - mu) ** 2 * m_) / s_(m_)).sqrt()[:, 0, 0]; return f_
turn_, grow, calm, TURN = many('turn')[:, None], has('grow'), has('+now'), None; news, S0, V0 = has('+news'), torch.zeros(M, 1, 1, device=DEV), None      # +news: S0 the spread of childhood's surprise, V0 how hard its rooms push every link, four rooms (256 looks) at a time as when living ; both of the brain as it was born into this life
nightly, hands, AT_HOME, SHIFT, NSTEPS, NRATE, HERE_ = has('+night'), has('+hand'), float(os.environ.get('HOME_', 0)), int(os.environ.get('SHIFT', 0)), int(os.environ.get('NSTEPS', 60)), float(os.environ.get('NRATE', 1e-4)), '\u2302'; CH4 = 4 if bool(nightly.any()) else 0; os.environ.update(KEEP='1' if bool(has('@kept').any()) else '0', CHANCES='1' if CH4 else '0', HAND='1' if bool(hands.any()) else '0'); DAYBOOK, WALK, BELIEF = [], None, []
if AT_HOME: import roomTie
if CH4: import nights; assert AT_HOME and bool((turn_[nightly] > 0).all()); ng = torch.Generator().manual_seed(DICE + 5)
if bool(hands.any()):
    at_ = lambda k: slice(*E.OFF[k][:2]); ETA, MIX = float(os.environ.get('ETA', .5)), float(os.environ.get('MIX', .8))
    def voices(): x = torch.cat([th[:, at_('bank.trust')][:, 1:], th[:, at_('pair.trust')]], 1); return torch.cat([x, x.logsumexp(1, keepdim=True) + th[:, at_('bank.old')][:, 1:]], 1)
    BASE = voices().softmax(1); PI = BASE.clone()
    def lean(Q, who): L_ = ((1 - MIX) * BASE + MIX * Q).log(); w_ = who[:, None]; a_, b_, c_ = at_('bank.trust'), at_('pair.trust'), at_('bank.old'); th[:, a_.start + 1:a_.stop] = torch.where(w_, L_[:, :J.GB], th[:, a_.start + 1:a_.stop]); th[:, b_] = torch.where(w_, L_[:, J.GB:J.GV], th[:, b_]); th[:, c_.start + 1:c_.stop] = torch.where(w_, L_[:, J.GV:] - L_[:, :J.GV].logsumexp(1, keepdim=True), th[:, c_.start + 1:c_.stop])
def at_home(tag):      # what the empty mind goes to at home, of its touches: on what hurts there, on what hurts at the next copy's; how often it rests
    q = roomTie.asked(J, OP, E.named(th)).cpu(); i_ = torch.arange(M); b_ = roomTie.bad_of(i_).cpu(); t_ = q[:, :3].sum(1).clamp(min=1e-6); print(f'      at home with an empty mind, {tag}: of the touches on what hurts here {f(q[i_, b_] / t_)} | on what hurts at the next one\'s {f(q[i_, (b_ + 1) % 3] / t_)} (lot .33) | rests {f(q[:, 3])}', flush=True); return q
if bool((turn_ > 0).any()):
    import turned; t_ = time.time(); LRA = torch.where(turn_ > 0, torch.zeros_like(LRA), LRA); dreamt = has('dreamt'); kinds_ = sorted({(WHO[m], int(dreamt[m])) for m in range(M)}); VC = max(16 // len(kinds_), 1) * len(kinds_); vk = [kinds_[i_ % len(kinds_)] for i_ in range(VC)]; vs = [WHO.index(k_[0]) for k_ in vk]; dv = torch.tensor([k_[1] > 0 for k_ in vk], device=DEV); AX = int(os.environ.get('AX', 0)) or -(-288 // (VC // len(kinds_)))      # the measure is taken by sixteen copies side by side, 4,608 lives of every brain, however many copies of it live here (until 05:45: 192 lives for each copy, so that a child alone would have had 192), and then dealt out
    def many_rooms(plan, k, seed, floors): each = sum(n_ for _, n_ in plan); h_ = min(k, max(1, 768 // (VC * each))); ps_ = [rooms_of([(x_, n_ * h_) for x_, n_ in plan], seed + 7 * i_, floors, th[vs], opts[vs]) for i_ in range(-(-k // h_))]; f_ = lambda j: ps_[j // (h_ * each)](j % (h_ * each)); f_.spread = sum(p_.spread for p_ in ps_) / len(ps_); return f_
    c_, d_ = many_rooms([(k, 1) for k in CHILD], AX, 910001, (.2,)), many_rooms([('~', 16)], AX, 910002, (0., .2)) if bool(dreamt.any()) else None; who_ = [kinds_.index(k_) for k_ in vk]
    TURN = turned.Turned(E, 16 * AX, c_ if d_ is None else (lambda j: torch.where(dv[:, None], d_(j), c_(j))), who_).deal([vk.index((WHO[m], int(dreamt[m]))) for m in range(M)]); LIVES_ = [16 * AX * who_.count(b) for b in range(max(who_) + 1)]; print(f'turned rule: axes of {max(who_) + 1} kind(s) of brain or room, from {[16 * AX * who_.count(b) for b in range(max(who_) + 1)]} lives of 64 looks; kept for one brain {TURN.size} numbers beside {th.shape[1]} links; {time.time() - t_:.0f} s', flush=True)
    if bool(news.any()):
        t_ = time.time(); born_ = torch.tensor(who_, device=DEV); of_ = lambda x: torch.stack([x[born_ == b].mean(0) for b in range(len(kinds_))])[[kinds_.index((WHO[m], int(dreamt[m]))) for m in range(M)]]; ro_ = torch.randperm(16 * AX, generator=torch.Generator().manual_seed(5)).tolist(); q_ = min(4 * AX, max(12, 192 * len(kinds_) // VC)); V0, long_ = 0., 0.
        for j in range(q_): x = sum(c_(ro_[4 * j + i]) for i in range(4)) / 4; n_ = x.square().sum(1, keepdim=True).sqrt(); long_ = long_ + n_ / q_; V0 = V0 + (x * (20. / (n_ + 1e-6)).clamp(max=1.)) ** 2 / q_
        S0, V0 = torch.where(news, of_(c_.spread), 0.)[:, None, None], of_(V0) * news[:, None]; print(f'news: childhood\'s surprise has a spread of {f(S0[:, 0, 0])}, a push of 256 looks there is {f(of_(long_)[:, 0])} long, from {q_ * VC // len(kinds_)} pushes a brain ; {time.time() - t_:.0f} s', flush=True)
    del c_, d_
@torch.no_grad()
def exam(n=150, nn=int(os.environ.get('EXAMN', 1000)), sheet=None, reset=False): a = [Y.lives(E.named(th[m:m + 1]), [(k, n) for k in CHILD] + [(k, nn) for k in NEW], OP, sheet or SHEET, True, reset=reset, floors=(.2,)) for m in range(M)]; return torch.stack([torch.cat([x[k][0] for x in a]) for k in CHILD]), {k: torch.cat([x[k][0] for x in a]) for k in NEW}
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
SAID = dict(spread=torch.zeros(M, device=DEV), n=0, push=torch.zeros(M, device=DEV), m=0); KEPT_, NOFEEL, SLOW, CHECKED, HELD = has('@kept'), has('@nofeel'), many('@slow')[:, None], [], [None]; slow_ = bool((SLOW > 0).any())
def living(z):      # the memory at the head of a stretch, as J.beat wants it
    m, n = z['h'].shape[:2]; st = list(J.fresh(m, n, opts=OP)); o = J.O1 + J.GV; st[0], st[1], st[4], st[6] = z['h'], torch.cat([z['S'], z['S2']], 2), z['bank'], z['leads'].view(m, n, A, A); last = st[2].clone(); last[..., 24:25], last[..., 25:33] = z['lamp'], z['sound']; st[2] = last; a5 = st[5].clone(); a5[..., o:o + 8] = z['echo']; a5[..., o + 8:o + 8 + z['board'][0, 0].numel()] = z['board'].flatten(2); st[5] = a5; return tuple(st)
def relive(p, X, st, FT):      # torch's own way through the same looks: J.beat, but every voice is heard as much as it was in the life (FT), and as much is let go
    keep_ = J.as_one, J.let_go; out = [], [], []
    try:
        for t in range(X.shape[1]):
            f5 = FT[:, t]; J.as_one = lambda p_, Lr, Fe: (f5[..., :J.GV], keep_[0](p_, Lr, Fe)[1]); J.let_go = lambda p_, Fe, Pd, felt, did, late, *aw: (f5[..., J.GV:J.GV + 1], late) if f5.shape[-1] > J.GV else (None, late)
            x = X[:, t]; m, n = x.shape[:2]; lg, v, fo, st = J.beat(p, x[..., :24].reshape(m, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); [o.append(y) for o, y in zip(out, (lg.reshape(m, n, A).log_softmax(2), v.reshape(m, n), fo.reshape(m, n, A)))]
    finally: J.as_one, J.let_go = keep_
    return [torch.stack(o, 1) for o in out]
def check(Z, S, who, T=128):      # (the third span, so that there is a memory; who: the links that lived it; its last stretch lies wholly in it) is the mind that is learnt from the mind that lived?  the chance of every act, lived and gone through again with the brain unmoved ; and the card's push against torch's own differentiation (copy 0, the first stretch)
    X, a, lp, ad, ret, R, mk, hd, last, EL, EW, FT = [x[:, :, -1:].contiguous() for x in Z]; al = (mk & 1) > 0; of = lambda st: relive(E.named(who), X, st, FT)[0].gather(3, a.long()[..., None])[..., 0]; say = lambda y: ' '.join('%.2f' % float((((y[m] - lp[m]).exp() - 1).abs() > .2)[al[m]].float().mean()) for m in range(M))
    with torch.no_grad(): e_, k_ = of(J.fresh(M, X.shape[2], opts=OP)), of(living({k: v[:, -1:].contiguous() for k, v in S.items()}))
    print(f'   brain unmoved: share of the looks where what was done already looks a fifth more or less likely | relived from empty {say(e_)} | from the memory it had {say(k_)} | largest gap then {float(((k_ - lp).abs() * al).max()):.4f}', flush=True)
    c = lambda x: x[:1, :T, :1].contiguous(); z = [c(x) for x in Z]; z[6] = torch.ones_like(z[6]); s0 = {k: v[:1, :1].contiguous() for k, v in S.items()}; out = []
    for s_ in (s0, None):
        card = E.named(push(th[:1], z, opts[:1], cnt=torch.full((1,), float(T), device=DEV), start=s_))
        with torch.enable_grad():
            ps = {k: v.detach().clone().requires_grad_() for k, v in E.named(th[:1]).items()}; L_, V_, F_ = relive(ps, z[0], living(s0) if s_ else J.fresh(1, 1, opts=OP), z[11]); aa = z[1].long()[..., None]; l_ = L_.gather(3, aa)[..., 0]; k = (l_ - z[2]).exp(); loss = -torch.min(k * z[3], k.clamp(.8, 1.2) * z[3]).mean() + .5 * ((V_ - z[4]) ** 2).mean() + ((F_.gather(3, aa)[..., 0] - z[5] * 10) ** 2).mean(); own = dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True)))
        still_ = ('bank.trust', 'bank.old', 'pair.pace', 'pair.trust'); a_, b_ = [torch.cat([(d_[k] if d_[k] is not None else torch.zeros_like(ps[k])).detach().flatten() for k in ps if k not in still_]) for d_ in (card, own)]; out.append(f'one way {float((a_ * b_).sum() / a_.norm() / b_.norm()):.4f} as long {float(a_.norm() / b_.norm()):.4f}')
    print(f'   the card\'s push against torch\'s own: from the memory it had {out[0]} | from empty {out[1]}', flush=True)
@torch.no_grad()
def learn(L, Dm, states=None):
    START = None if states is None else {k: torch.cat([x[k] for x in states], 1).to(DEV) for k in states[0]}; START = None if START is None else {k: (v * KEPT_.view(M, *[1] * (v.dim() - 1))).contiguous() for k, v in START.items()}
    n = (L.shape[1] - WARM) // LEN; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = torch.from_numpy(L)[:, at].transpose(1, 2).to(DEV); X, a, r, s, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 58].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
    adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); sd_ = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); ad = (adv - mu) / (torch.maximum(sd_, S0) + 1e-6); SAID['spread'] += sd_[:, 0, 0]; SAID['n'] += 1; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), s, mk, torch.full_like(a, hand), last, EL, EW, *((q[..., 59:q.shape[-1] - CH4].contiguous(),) if FOOD else ()))
    if START and len(CHECKED) < 3:
        CHECKED.append(1)
        if len(CHECKED) == 3: check(Z, START, SENT[-2])
    if firm: w1, w2 = SW; sway = steady * GAIN * LR * WORTH * ((WORTH > 0).sum(1, keepdim=True) / (SV / w1 * WORTH ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt() * (((SM / w1) ** 2 - SV / w1 * (w2 / w1 ** 2)).clamp(min=0) / (SV / w1 + 1e-30)) if w1 else torch.zeros_like(th)      # with every link fully steady the way would be as long as Adam's
    for e_ in range(EP):
        for q_ in torch.randperm(n, generator=g, device=DEV).chunk(min(2, n)):
            d = push(th, [x.index_select(2, q_) for x in Z], opts, cnt=(mk.index_select(2, q_) & 1).sum((1, 2)).float(), nofeel=NOFEEL, start={k: v.index_select(1, q_).contiguous() for k, v in START.items()} if START else None)
            if Dm is not None: h = torch.randint(0, ND, (NB,), generator=g, device=DEV); k = [x.index_select(2, h) for x in Dm]; d[Dx] += push(th[Dx], k, opts[Dx], clip=-1., cnt=(k[6] >> 1 & 1).sum((1, 2)).float().clamp(min=1) / lam[Dx])
            if firm:
                dd = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(sway * dd)
                if e_ == 0: SM.lerp_(dd, 1 - B_); SV.lerp_(dd * dd, 1 - B_); SW[:] = B_ * SW[0] + 1 - B_, B_ * B_ * SW[1] + (1 - B_) ** 2      # each minute counts once
            if bool(FROZEN.any()): d = d.masked_fill(FROZEN, 0.)
            old_ = th[:, CORE[0]] if slow_ else None
            if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, now=calm, floor=V0); SAID['push'] += d.square().sum(1).sqrt().nan_to_num(0, 0, 0) * (e_ == 0); SAID['m'] += e_ == 0      # each minute counts once
            if slow_: th[:, CORE[0]] = old_ + (th[:, CORE[0]] - old_) * torch.where(SLOW > 0, SLOW, torch.ones_like(SLOW))
            opt.step(th, d, LRA); f1 = chain * (th - U2) / T1; f2 = chain * (U2 - U3) / T2; th.sub_(f1); U2.add_(f1 / C2 - f2); U3.add_(f2 / C3)
def plan(d):      # the visits of part d: a letter for every copy at every visit
    V = PART // 64; home_ = lambda vs: vs if not AT_HOME else [HERE_ * M if int((i_ + 1) * AT_HOME) > int(i_ * AT_HOME) else v_ for i_, v_ in enumerate(vs)]; rg = torch.Generator().manual_seed(DICE * 100000 + d); child = [CHILD[(j + d * 5) % 16] for j in range(V)]; o = torch.randperm(V, generator=rg).tolist(); u = torch.rand(V, generator=rg).tolist(); new_ = [KINDS[m][min((d - 1) // PER, len(KINDS[m]) - 1)] for m in range(M)]; return home_([''.join(child[j] if new_[m] == '-' or (i + .5) / V < float(OLD[m]) else new_[m] for m in range(M)) for i, j in [(i, o[i]) for i in torch.randperm(V, generator=rg).tolist()]])
brain = lambda: {k: v.contiguous().numpy() for k, v in E.named(th.cpu()).items()}
pipe = rf'\\.\pipe\{TAG}_{os.getpid()}'; hear = Listener(pipe, family='AF_PIPE'); ps = subprocess.Popen([sys.executable, 'night/live/join_flock.py', pipe, str(M), str(DICE), os.environ.get('THREADS', '4')]); C = hear.accept(); assert C.recv() == 'up'
SEE, EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); base = None
def tell(d, more=''):
    o, z = exam(); dn = o - base[0] if base else None; print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, more, '| broken', int(opt.bad.sum()), flush=True)
    for m in range(M): print(f'   {ARMS[m]:34s} childhood {o[:, m].mean():.3f}', '' if dn is None else f'({dn[:, m].mean():+.3f}) worst {" ".join("%s%+.2f" % (CHILD[i], dn[i, m]) for i in dn[:, m].argsort()[:3])}', '|', ' '.join(f'{k} {float(z[k][m]):.3f}' for k in NEW), flush=True)
    torch.save((o.cpu(), {k: v.cpu() for k, v in z.items()}), f'{W}/x{d}.pt'); return o, z
print(time.strftime('%Y-%m-%d %H:%M'), 'START', ARG, 'PER', PER, 'PART', PART, 'EP', EP, 'CHAIN', T1, C2, T2, C3, 'ND', ND, 'NB', NB, 'sheet', SHEET, 'files', FILES, 'EVEN', EVEN, 'lives behind the axes', LIVES_ if TURN else 0, 'at once', AT_ONCE, 'home', AT_HOME, 'food', FOOD, os.environ.get('GIFTDIR', ''), flush=True); base = tell(0); assert all(float((base[0][:, m] - base[0][:, WHO.index(WHO[m])]).abs().max()) < 1e-6 for m in range(M)), 'the copies of one brain are not alike on day 0: the exam is broken'
tail = None; S, V = PART // SPAN, SPAN // 64; SENT = []
for d in range(1, PARTS + 1):
    t0 = time.time(); P = plan(d); right, asked, fed, busy, slept = torch.zeros(M, 2), torch.zeros(M, 2), np.zeros(M), 0., 0.; Dm = dream(DICE * 10000 + d) if len(Dx) else None; slept = time.time() - t0
    if SHIFT and d == SHIFT * EVEN + 1: C.send(('shift', 1)); roomTie.SHIFT[0] = 1; print('      from here on another thing hurts at home, and what hurt feeds', flush=True)
    home = np.zeros((M, 3)); homen = 0
    for i in range(S):
        if i == 0: C.send((brain(), P[:V])); SENT.append(th.clone())
        L, y, st_, *more_ = C.recv(); BELIEF += more_; st_ = [kept_board.pack([torch.from_numpy(z_) for z_ in s_], J) for s_ in st_]; begin = ([st_[0]] if HELD[0] is None else [HELD[0], *st_[:-1]]) if st_ else None; HELD[0] = st_[-1] if st_ else None      # the memories at the looks from which the stretches begin: the last quarter-hour of the span before, then this one's
        if i + 1 < S: C.send((brain(), P[(i + 1) * V:(i + 2) * V])); SENT[:] = [*SENT[-1:], th.clone()]      # the next minutes are lived while these are learnt from
        fed += y; o_ = np.isin(L[..., 55].astype(int), [ord(c) for c in CHILD]); h_ = L[0, :, 55].astype(int) == ord(HERE_)
        if h_.any(): home += np.stack([L[:, h_, 56].sum(1), (L[:, h_, 51] == 3).sum(1), np.full(M, h_.sum())], 1)
        if h_.any() and CH4: DAYBOOK.append((L[:, h_, :51].copy(), L[:, h_, -4:].copy()))
        for j, w in enumerate((~o_ & ~h_, o_)): right[:, j] += torch.from_numpy((L[..., 56] * L[..., 57] * w).sum(1)); asked[:, j] += torch.from_numpy((L[..., 57] * w).sum(1))
        t1 = time.time(); learn(L if tail is None else np.concatenate([tail, L], 1), Dm, begin); tail = L[:, -WARM:].copy(); busy += time.time() - t1
    way = th - LAST; SA += way; SB += way ** 2; LAST.copy_(th); print(f'      part {d}: spread of the surprise {f(SAID["spread"] / max(SAID["n"], 1))} | length of a push {f(SAID["push"] / max(SAID["m"], 1))} | way the links went {f(way.norm(dim=1))}', flush=True); SAID = dict(spread=torch.zeros(M, device=DEV), n=0, push=torch.zeros(M, device=DEV), m=0)
    if d % EVEN == 0:      # evening
        if TURN and bool(grow.any()): TURN.evening(grow)
        if bool(hands.any()): b_ = torch.from_numpy(np.mean(BELIEF, 0)).to(DEV); BELIEF.clear(); PI = ((1 - ETA) * PI + ETA * b_).clamp(min=1e-3 / PI.shape[1]); PI /= PI.sum(1, keepdim=True); lean(PI, hands); print('      believed most, copy by copy:', ' / '.join(' '.join(f'{([str(z_) for z_ in range(J.GB)] + J.PAT + ["old"])[k_]} {float(PI[m_, k_]):.2f}' for k_ in PI[m_].argsort(descending=True)[:3].tolist()) for m_ in hands.nonzero()[:, 0].tolist()), flush=True)
        if AT_HOME: at_home('before the night')
        if CH4: X_, C_ = (torch.from_numpy(np.concatenate(z_, 1)).transpose(0, 1).to(DEV) for z_ in zip(*DAYBOOK)); DAYBOOK.clear(); WALK = WALK or nights.Walk(TURN); far_ = nights.night(J, OP, E.named, th, TURN, nights.of_the_day(X_, C_, int(os.environ.get('NMANY', 32)), ng), NSTEPS, NRATE, which=nightly, walk=WALK, still=NFROZEN if bool(NFROZEN.any()) else None); print(f'      night, from {len(X_)} looks at home: how far an empty mind is from what was done, first {f(far_[0])} last {f(far_[1])}', flush=True); at_home('after the night'); both_ = FROZEN & NFROZEN; assert not bool(both_.any()) or float((th - BORN)[both_].abs().max()) == 0., 'a core that should stand still has moved'
        keep = (W0 + SA * (1 - SB / (SA ** 2).clamp(min=1e-20)).clamp(min=0))[sieve]; th[sieve] = keep; older.lerp_(th, follow * (1 - .5 * half[:, None].float())); th[half] = older[half]; LAST.copy_(th)
    torch.save(dict(part=d, th=th.cpu(), U2=U2.cpu(), U3=U3.cpu(), arms=ARMS), f'{W}/now.part'); os.replace(f'{W}/now.part', f'{W}/now.pt')
    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d, f'| while living, right in the new {f(right[:, 0] / asked[:, 0].clamp(min=1))} in the old {f(right[:, 1] / asked[:, 1].clamp(min=1))} ' + (f'at home fed {f(home[:, 0] / home[:, 2])} rests {f(home[:, 1] / home[:, 2])} ' if AT_HOME else '') + f'| belly empty {f(fed / PART)} | {time.time() - t0:.0f} s, learning {busy:.0f} s, dreaming {slept:.0f} s' + (f' | older self heard at {sum(share[-8:]) / len(share[-8:]):.2f} of the looks' if share else '')); torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')
C.send(None); ps.wait(); print('END', TAG, flush=True)
