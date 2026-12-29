"""How a home's child learns (life_home/home4.py, RULE=rule_join): the body put together in the night of 12-30 (night/live/join_life2.py, form F1 of join1), for ONE life.  Seat 기억, 07:55 ; step 8 of papers/walls/checks/judge_join.json.
  mind    na's board of pairs (na_check/pair_three): GIFTDIR=pair_three PAIRS=1 SHEETS=16 FOOD=1 MET=1 AWAKE=0 LETNUM=1.33,.23,.836 ; start home4.py through memory_seat/join_home.py, which puts that mind in its place before anything is read
  day     turn*5+grow+news@kept: every 512 looks the last three quarters of a quarter-hour are lived over again, 256 looks from the memory she really had then, 256 learnt from ; what her ear added to the leaning of the hand is known to the lesson and only the brain is pushed ; every push is seen along the axes on which childhood pushes, divided by how hard it pushes there, and neither the surprise nor the step is divided by less than childhood's own
  night   +night: the links learn to do with an EMPTY memory what she leant to at home today with a full one (60 pulls of 1e-4 ; up to KEPT=4096 moments of the day at home, thrown away in the morning).  BED=1: no moment is held ; she dreams of her three things as she sees them this evening, dealt anew, at any belly, and the empty mind learns what she would do there now
  evening the day is added to what is kept (as one kind of childhood out of sixteen), then the night ; if the evening is judged bad both are undone
What is kept of childhood comes from AXES, one file a birth (night/live/axes/pair_three_4286_18.pt: 1,152 lives of 64 looks), and grows no larger ; it lies beside the life from then on (LIFE.axes).
The being must tell it what she held in mind: one_child.Being.look calls day.waking(being) before a look and day.held(being, L) after it."""
import os, sys, time, torch; sys.path[:0] = [x for x in ('night/live',) if x not in sys.path]
import gift, anyroom as Y, turned, nights, kept_board
E, J, DEV, OP, A, D = Y.E, Y.J, Y.DEV, gift.OP, Y.A, Y.J.D; ENV = lambda k, d: type(d)(os.environ.get(k, d)); WARM, LEN, EP, HAND = 256, 256, 4, 0 | 1 << 2 | 2 << 4 | 3 << 6
TIMES, KEPT, ASKS, MANY, NIGHT, BED, AXES = ENV('TIMES', 5.), ENV('KEPT', 4096), ENV('ASKS', 60), ENV('MANY', 32), ENV('NIGHT', 1e-4), ENV('BED', 0), ENV('AXES', '')
if not hasattr(E, 'board_kept'): kept_board.use(E, J, pull=True)
FAST = [slice(*E.OFF[k][:2]) for k in ('bank.trust', 'bank.old', 'pair.pace', 'pair.trust')]      # how the voices are believed and how fast the board writes stay as given
copy_ = lambda v: [x.clone() for x in v] if isinstance(v, list) else v.clone() if torch.is_tensor(v) else v
class Learner:
    off = 0
    @torch.no_grad()
    def __init__(s, file, step, lam=0.):
        s.th = E.load([file]); s.th[:, E.OFF['bank.trust'][0]] = float(torch.tensor(.3).log()); s.file, s.step = file, step; s.older, s.birth = s.th.clone(), s.th.clone(); s.n, s.days, s.on, s.seed, s.t, s.stamp = 0, 0, True, 0, 0, 0; s.g, s.ng_ = torch.Generator(device=DEV).manual_seed(int(time.time())), None; s.opts = torch.full((1,), OP, dtype=torch.int32, device=DEV); s.p = E.named(s.th)
        s.rows, s.more, s.heads, s.book, s.seen, s.walk, s.T, s.told_, s.said, s.was, s.view, s.own = [], [], {}, None, 0, None, None, None, [0., 0., 0], None, None, None
    @property
    def ng(s):      # the night's dice: from the seed the home gives after birth
        if s.ng_ is None: s.ng_ = torch.Generator().manual_seed(s.seed + 5)
        return s.ng_
    # ---- while she lives
    def waking(s, b):      # before a look: the memory at the head of every stretch
        if s.t % LEN == s.off: s.heads[s.t] = {k: v.clone() for k, v in kept_board.pack(b.st, J).items()}; s.heads = {k: v for k, v in s.heads.items() if k > s.t - WARM - 2 * LEN - 1}
    def lived(s, x): s.rows.append(x.reshape(1, -1)); s.rows = s.rows[-(WARM + 2 * LEN):]; s.t += 1
    def held(s, b, L): s.more.append(torch.cat([J.trusted(b.st).reshape(1, -1), (L.lg - L.own_lg).reshape(1, -1)], 1)); s.more = s.more[-(WARM + 2 * LEN):]; s.own = L.own_lg.softmax(1)      # after it: how much every voice was heard, what the ear added to the hand ; the brain's own leaning
    def moment(s, x, chances):      # a look at home ; every moment of the day is as likely as any other to be held for the night, with what her brain alone leant to
        s.view = x.flatten()[:24].clone(); w = s.own if s.own is not None else chances
        if not BED:
            if s.book is None: s.book = torch.zeros(KEPT, 55, device=DEV)
            k = s.seen if s.seen < KEPT else int(torch.randint(0, s.seen + 1, (1,), generator=s.ng))
            if k < KEPT: s.book[k] = torch.cat([x.flatten(), w.flatten()])
        s.seen += 1
    # ---- every 512 looks
    def push(s, k, st, count):
        g = E.push(s.th, *k[:11], s.opts, cnt=count, start=st, FT=k[11], pull=k[12])
        for q in FAST: g[:, q] = 0.
        return g
    @torch.no_grad()
    def learn(s):
        N = min(len(s.rows), WARM + 2 * LEN) // LEN * LEN; n = (N - WARM) // LEN
        if not s.on or n < 1: return
        first = [s.t - N + j * LEN for j in range(n)]
        if any(t not in s.heads for t in first): s.off = s.t % LEN; return      # it was put to a life in the middle of a stretch: the next one is whole
        L = torch.cat([torch.cat(s.rows[-N:]), torch.cat(s.more[-N:])], 1)[None]; at = (torch.arange(n) * LEN)[:, None] + torch.arange(WARM + LEN); q = L[:, at.to(DEV)].transpose(1, 2); X, a, r, sv, lp, v = q[..., :51].contiguous(), q[..., 51].to(torch.uint8).contiguous(), q[..., 52].contiguous(), q[..., 53].contiguous(), q[..., 54].contiguous(), q[..., 55].contiguous(); mk = torch.ones_like(a, memory_format=torch.contiguous_format); mk[:, :WARM] = 0; one = torch.ones_like(r); r[:, -1] = v[:, -1] / 10
        adv = E.gae(r, v, mk, .95, .95, one); m_ = (mk & 1).float(); s2 = lambda x: x.sum((1, 2), keepdim=True); mu = s2(adv * m_) / s2(m_); sd = (s2((adv - mu) ** 2 * m_) / s2(m_)).sqrt(); ad = (adv - mu) / (torch.maximum(sd, s.S0) + 1e-6); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((s.opts & E.AFTER) > 0).view(1, 1, 1, 1); EL, EW = E.gone(one, s.opts)
        Z = (X, a, lp, ad.contiguous(), (adv + v).contiguous(), sv, mk, torch.full_like(a, HAND), last, EL, EW, q[..., 56:-4].contiguous(), q[..., -4:].contiguous()); START = {k: torch.cat([s.heads[t][k] for t in first], 1).to(DEV) for k in s.heads[first[0]]}; s.said[0] += float(sd); s.said[2] += 1
        for e_ in range(EP):
            for q_ in torch.randperm(n, generator=s.g, device=DEV).chunk(min(2, n)):
                d = s.push([x.index_select(2, q_) for x in Z], {k: v_.index_select(1, q_).contiguous() for k, v_ in START.items()}, (mk.index_select(2, q_) & 1).sum((1, 2)).float())
                if e_ == 0: s.said[1] += float(d.square().sum(1).sqrt()) / min(2, n)
                s.T.step(s.th, d, TIMES * s.step, count=e_ == 0, floor=s.V0)
        s.n += 1; s.p = E.named(s.th)
    # ---- in the evening
    @torch.no_grad()
    def bed(s, life=None):      # the day is added to what is kept, and the night is slept
        T = s.T; s.was = {k: copy_(v) for k, v in T.state().items()}; T.evening(torch.ones(1, dtype=torch.bool)); s.walk = s.walk or nights.Walk(T); n = min(s.seen, KEPT)
        if ASKS and n >= MANY:
            if BED:
                full, me, view, g = tuple(x.clone() for x in life['st']), {k: v.clone() for k, v in E.named(s.th).items()}, s.view.view(1, 3, 8), s.g
                def scenes(k): o = torch.rand(1, MANY, 3, generator=g, device=DEV).argsort(2); x = torch.zeros(1, 1, MANY, 51, device=DEV); x[:, 0, :, :24] = view[:, None].expand(1, MANY, 3, 8).gather(2, o[..., None].expand(1, MANY, 3, 8)).flatten(2); x[:, 0, :, 32] = torch.rand(1, MANY, generator=g, device=DEV) * .8 + .2; return x
                dream = nights.as_i_am_now(J, OP, me, full, scenes)
            else: dream = nights.of_the_day(s.book[:n, None, :51], s.book[:n, None, 51:], MANY, s.ng)
            a, b = nights.night(J, OP, E.named, s.th, T, dream, ASKS, NIGHT, walk=s.walk); s.told_ = (float(a[0]), float(b[0]))
        s.p = E.named(s.th)
    @torch.no_grad()
    def night(s, good):      # good: this evening's brain may stay, and what was added to what is kept stays with it ; else both are undone (the links are put back by the home)
        if not good and s.was is not None: s.T.back(s.was); s.T.evening(torch.zeros(1, dtype=torch.bool)); s.walk = None
        s.was, s.seen = None, 0; s.stamp += 1; s.write()
    # ---- what has to outlive the machine
    def axes(s, file):      # called by the home once it knows where the life lies
        s.kept = file; z = torch.load(file, map_location=DEV, weights_only=False) if os.path.exists(file) else None
        if z is not None and not bool((z['birth'] == s.birth).all()): z = None
        if z is None:
            import re; b = re.search(r'_(\d+)_u', s.file); x = AXES or f"night/live/axes/{os.environ.get('GIFTDIR')}_{b.group(1) if b else 'x'}_18.pt"; k = torch.load(x, map_location=DEV); one = lambda v: [y[None].clone() for y in v] if isinstance(v, list) else v[None].clone() if torch.is_tensor(v) else v; z = dict(turn={q: one(v) for q, v in k['turn'].items()}, rest=k['rest'], S0=k['S0'].view(1, 1, 1), V0=k['V0'][None], stamp=0, birth=s.birth); print(f"what childhood holds comes from {x}, {k['lives']} lives", flush=True)
        T = s.T = turned.Turned.__new__(turned.Turned); T.M = 1; [setattr(T, k, v) for k, v in {**z['rest'], **z['turn']}.items()]; T.at = [(a, b, tuple(c)) for a, b, c in T.at]; T.ix = T.ix.to(DEV); s.rest_, s.S0, s.V0, s.stamp = z['rest'], z['S0'], z['V0'], z['stamp']; os.path.exists(file) or s.write()
    def write(s): torch.save(dict(turn=s.T.state(), rest=s.rest_, S0=s.S0, V0=s.V0, stamp=s.stamp, birth=s.birth), s.kept + '.new'); os.replace(s.kept + '.new', s.kept)
    small = ('m', 'v', 'tm', 'w', 'A', 'D')
    def keep(s): cat = lambda x: torch.cat(x) if x else None; return dict(th=s.th, older=s.older, birth=s.birth, n=s.n, days=s.days, on=s.on, t=s.t, off=s.off, stamp=s.stamp, T={k: getattr(s.T, k) for k in s.small}, rows=cat(s.rows), more=cat(s.more), heads=s.heads, book=None if s.book is None else s.book[:min(s.seen, KEPT)], view=s.view, seen=s.seen, walk=None if s.walk is None or s.walk.n == 0 else (s.walk.n, s.walk.m, s.walk.v), dice=(s.g.get_state(), s.ng.get_state()))
    def back(s, z):
        [getattr(s, k).copy_(z[k]) for k in ('th', 'older', 'birth')]; s.n, s.days, s.on, s.t, s.off, s.seen, s.view = [z[k] for k in ('n', 'days', 'on', 't', 'off', 'seen', 'view')]; cut = lambda x: list(x.split(1)) if x is not None else []; s.rows, s.more, s.heads = cut(z['rows']), cut(z['more']), z['heads']; s.p = E.named(s.th); s.g.set_state(z['dice'][0].cpu()); s.ng.set_state(z['dice'][1].cpu())
        if z['book'] is not None: s.book = torch.zeros(KEPT, 55, device=DEV); s.book[:len(z['book'])] = z['book']
        if z['stamp'] == s.stamp: [setattr(s.T, k, z['T'][k]) for k in s.small]
        else: s.T.w = 0.; [getattr(s.T, k).zero_() for k in ('m', 'v', 'tm')]
        if z['walk']: s.walk = nights.Walk(s.T); s.walk.n, s.walk.m, s.walk.v = z['walk']
    def again(s): s.rows, s.more, s.heads, s.on, s.T.w = [], [], {}, True, 0.; [getattr(s.T, k).zero_() for k in ('m', 'v', 'tm')]
    def hour(s): s.write()
    def tell(s): n = max(1, s.said[2]); x = (round(s.said[0] / n, 3), round(s.said[1] / n, 3), round(float((s.th - s.birth).norm()), 3)); s.said = [0., 0., 0]; return x      # since it was last asked: spread of the surprise, length of a push ; how far the links stand from birth
