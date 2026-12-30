"""seat maker, 12-30 05:00, wall 4: ONE body for a whole life.  Two arms at a table, an eye over it, an ear, and what the body finds out for itself: where its hands go, what on the table is a thing, how to know a thing again.  Made once; the rooms come and go and borrow it (a second drawer of pictures in the same program sees nothing: found by the seat of life).
    B = body.Body(n=1, seed=0)      n lives side by side, each with hands and eyes of its own (one child: n = 1).  After infant2, and in the very thread that lives: the drawer belongs to it
    I.WORLDS['#'] = B.room('9')     a room like the others: w = I.WORLDS['#'](n, g, False), w.sense(), w.step(a).  A new room: another cloth on the table, three other things, three other names; the body stays
    B.learn()                       after a visit of 64 looks: the body practises what it has just lived (its own nets only, never the brain's links)
    B.keep(True) once an evening is better than keep(): it wakes with the 200 pictures and 400 pairs it was practising from (11 MB)
    B.ready                         for every life: do its reaches end where they were meant to, more often than not?  Until then the brain's links had better not learn at the table: nothing it wishes for comes true, and that is the hand's fault
    z = B.keep(); B.back(z)         what goes from day to day, 1.5 MB a life; keep(pictures=True) also what it is still practising
    B.frozen = True                 nothing learnt, no straying (exams)
How it learns: my arm went and came back, and in the picture something is gone from ONE place that was there before (changed.py) -> there was a thing, and this arm, told so, gets there.  How my own reaches ended -> how sure I am.
THE CLOTH (06:00): what my push uncovered is bare cloth, and so is what stood open where the thing has gone to: of the table I sit at I keep one picture, how it looks with nothing on it, blank where I do not know yet; a new table, a new blank.  Where a hand that is sure of its way twice met nothing, that is cloth too (a picture printed on it).  And what I pushed stands where it came to rest, until that place looks different.  So (1) where I know the cloth, and where I left something, I see at once whether something stands there, (2) and every picture I kept of this table is told afterwards where something stood and where nothing did: from that the finder learns what a thing looks like on a cloth I do not know yet.  What stands where something stood a moment ago is the same thing, what I see at the same moment somewhere else is another -> the eye.
MY OWN HAND (06:28): one flail in twenty meets a thing, so touching alone taught the hand slowly (95 to 375 lessons in 28 minutes).  An infant of two months looks at its hand while it is out.  So one more picture at the end of the stretch: the lowest end of what is new in it and as dark as my own arms is where my fingers are; and when my joints did not get as far as I told them, they are on something hard: then what I told them is the posture of that place (how the place where I see my fingers lies to the place where a touched thing was seen: a straight map from the few true touches).  What ended on something hard is done again, not quite the same.  Two visits, 51 such looks: the wished thing is met .76 to .83 of the time, by touching alone .28.
MY HAND'S FAULT OR MY EYE'S (06:40): since my fingers can be seen, 'did my hand get there' and 'was something there' are two questions.  How sure I am of my way is learnt from the first; where my fingers stood on something hard and nothing moved, there is bare cloth (twice), and that teaches the finder.  Before, a body that took a wrong place for a thing lost faith in its hand instead, and so never learnt that nothing is there (some copies of a flock stood still like that).
IN VAIN (08:10): at the exam tables one reach in four went to a place where nothing had changed the last time, by the very same act; in half of these places a thing did stand (the hand kept missing it by the same finger's breadth), in half there was nothing (the eye kept taking a stain for a thing, and it stood in the way of a true one).  Two laws of a human body for it (the lead, 08:09), each a switch, True or told for every life apart:
    B.mend   my fingers came down beside the place I meant: by that much I move the measure of this arm around there (prism glasses are unlearnt so); it stays with the body
    B.wear   the place my hand has just gone to stands out less for a while, and slowly comes back; what I felt something at stands out again at once (looking back is held off, from the first months on)
    B.tire   the same mark on the arm: where this arm went and nothing came of it, it is less sure for a while, so that the other one may go
    B.retry  two rules written by hand, as a ceiling only: the other arm or a little beside where I reached in vain; after three ways in vain nothing is there
  Both laws are things people are born with (mending a reach by what it missed by; looking back held off).  WE picked their strengths: .6 of the miss, .94 a look (B.laws lets them differ from life to life: d4_shaken.py asks whether that matters).
  Measured (d2_laws.py, 08:19, dice 43, 16 lives a way, two tables): reaches in vain .215 as it was, .150 with the two rules, .191 mending alone, .138 wearing alone, .152 with both laws: the laws do what the rules did.  What a look brought the belly: .353 as it was, .460 with the rules, .410 with the laws, each sure only to about .035: not decided there, d3_laws.py asks again.
  Fingers that came down beside a thing that truly stood there were 25 dots off (median); misses of 60 dots and more hardly get smaller by mending (the arm is at the end of its way).
Of its touch it is told nothing (05:00; a true arm that presses on meets the table every time, feel.py), and nobody tells it which thing is which (05:35).
The table (05:35, after the reader): things STAY where they are.  Only its own arm pushes them, out and on the way back, and now and then somebody moves one (up to one look in five, drawn anew for every visit), or lays a fallen or lost one back.  body_v1.py: before, they lay anew at every look.
Any part of the lives may sit at the table at one time: w.bodies(ix) right after the room is made says whose bodies these are (without it: all of them, in their order); so a flock of copies can use one body file for all.
A room tells its home two things more:  w.took  seconds this look lasts (give them to J.beat as el),  w.unsure  for every life: its hands do not yet get where they mean to (then the brain should not learn from what it did at this look; its memory and belly go on): step() says so too, right = -1 and nothing asked at such a look.
GIVEN by us: the arms and their three free joints, a stretch of .6 s there and .6 s back (one look at the table is 1.24 s of its life), at most three places, that the arms of one who is not sure move by themselves while it rests, who lays the things there and says their names.  The eye comes from before: films, nobody's brain; it does not go on learning at the table (06:05: what it learnt there was worth nothing, .97 .92 .84 .73 against .97 .93 .86 .70 after 1, 4, 16, 40 looks, and a memory full of what it saw does not like an eye that drifts; eye_grows=True to try again).  TAUGHT (08:00, not found by itself): eye_3.pt went to other tables first (other films, other words) and was told there that what stands where it stood, and what I pushed, is the same thing, also when it is turned: the same thing again .697 -> .807 (told by the simulator .854).  The ear: one_ear.py, nothing learnt; the voices are 160 people who each said each word once (Google Speech Commands v2), nobody cut them."""
import os, sys, copy, importlib, numpy as np, torch, torch.nn as nn, cv2, infant2 as I; from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; NAMES = ('arms', 'hand', 'find', 'changed', 'eye')
def mine():      # my own five files, whatever else is called so in the program that borrows the body (there is another eye.py on the home's road); the names are left as they were found
    old = {k: sys.modules.pop(k) for k in NAMES if k in sys.modules}; sys.path[:0] = [HERE, os.path.abspath(HERE + '../eye')]
    try: return [importlib.import_module(k) for k in NAMES]
    finally: del sys.path[:2]; [sys.modules.pop(k, None) for k in NAMES]; sys.modules.update(old)
A, Hd, Fd, Ch, Ey = mine()
LOOKS = 64; TOOK = (A.SUB + A.STAY) * 2 * .002; NEAR = 24.; EACH = 10; CELL = (12, 14); PRESS = (.85, .9, .95, 1., 1.05, 1.1, 1.15); SURE_AT = 15.; TOUCHES = 2000; FAR = np.full((1, 2), 9.); HARD, ASIDE, MEND, WEAR, FADE, TIRE = .1, .08, .6, 4., .94, .3; KEYS = ('asked', 'right', 'wished', 'reached', 'touched', 'real', 'landed', 'there', 'found', 'taken', 'twitched', 'by_twitch', 'met', 'noticed', 'fancied', 'shifted', 'known', 'watched', 'bare', 'bare_wrong')
GY, GX = np.mgrid[0:100, 0:160].astype(np.float32); CENTRE = np.stack(np.meshgrid(np.arange(16) * 20 + 10., np.arange(10) * 20 + 10.), 2)      # 10 x 16 x 2
class Lin(nn.Module):      # n separate layers side by side
    def __init__(s, n, i, o): super().__init__(); s.w, s.b = nn.Parameter((torch.rand(n, i, o) * 2 - 1) / i ** .5), nn.Parameter((torch.rand(n, 1, o) * 2 - 1) / i ** .5)
    def forward(s, x): return x @ s.w + s.b
def finder(n): c = lambda i, o, k, t, q: nn.Conv2d(n * i, n * o, k, t, q, groups=n); return nn.Sequential(c(3, 16, 5, 2, 2), nn.GELU(), c(16, 32, 5, 2, 2), nn.GELU(), c(32, 48, 3, 1, 1), nn.GELU(), c(48, 48, 3, 1, 1), nn.GELU(), c(48, 1, 1, 1, 0))
class Eyes(nn.Module):      # n copies of one eye (eye.py), each going its own way from here
    def __init__(s, n, sd):
        super().__init__(); s.n = n; c = lambda i, o, k, t, q: nn.Conv2d(n * i, n * o, k, t, q, groups=n); s.see = nn.Sequential(c(3, 16, 5, 2, 2), nn.GELU(), c(16, 32, 3, 2, 1), nn.GELU(), c(32, 48, 3, 2, 1), nn.GELU(), c(48, 64, 3, 1, 0), nn.GELU(), c(64, 8, 1, 1, 0)); s.even = nn.BatchNorm1d(n * 8, affine=False, momentum=.02)
        for a, b in ((0, 0), (2, 2), (4, 4), (6, 7), (8, 9)): w = sd[f'see.{b}.weight']; w = w.view(64, 48, 3, 3) if b == 7 else w[..., None, None] if b == 9 else w; s.see[a].weight.data.copy_(w.repeat(n, 1, 1, 1)); s.see[a].bias.data.copy_(sd[f'see.{b}.bias'].repeat(n))
        s.even.running_mean.copy_(sd['even.running_mean'].repeat(n)); s.even.running_var.copy_(sd['even.running_var'].repeat(n))
    def forward(s, x): n, b = x.shape[:2]; return F.normalize(s.even(s.see(x.transpose(0, 1).reshape(b, n * 3, 24, 24)).view(b, n * 8)).view(b, n, 8).transpose(0, 1), dim=2)      # n x b x 3 x 24 x 24
class Hands(nn.Module):
    def __init__(s, n): super().__init__(); s.net = nn.Sequential(Lin(n, 4, 96), nn.Tanh(), Lin(n, 96, 96), nn.Tanh(), Lin(n, 96, 6)); s.sure = nn.Sequential(Lin(n, 5, 64), nn.Tanh(), Lin(n, 64, 2))
    def post(s, x): return s.net(x).view(*x.shape[:2], 2, 3)
    def how(s, x, y): return s.sure(torch.cat([x, (y[..., None] - 1) * 8], 2))
def take(sd, n, who): return {k: v if v.dim() == 0 else v.view(n, v.shape[0] // n, *v.shape[1:])[who].reshape(-1, *v.shape[1:]) for k, v in sd.items()}      # the lives `who` out of n that were written down together
def crop(pic, b): c, r = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1]) * .55; q = cv2.getRectSubPix(pic, (int(2 * r) + 1,) * 2, (float(c[0]), float(c[1]))); return cv2.resize(q, (24, 24), interpolation=cv2.INTER_AREA if len(q) >= 24 else cv2.INTER_LINEAR)
def films(tag, least): x = np.load(Ey.HERE + tag + 'pic.npy', mmap_mode='r'); l = np.load(Ey.HERE + tag + 'len.npy').astype(int); return x, l, np.where(l.min(1) >= least)[0]
def sayings(exam, dev):      # word x saying x 8: other words and other people for living than for exams
    q = np.load(HERE + '../ear/voices_one.npz'); a, b = np.isin(q['word'], q['exam_words']), np.isin(q['who'], q['exam_people']); ok = q['ok'] & (a & b if exam else ~a & ~b); W = q['word']; rows = [np.where((W == w) & ok)[0] for w in np.unique(W[ok])]; C = np.zeros((len(rows), max(map(len, rows)), 8), np.float32)
    for i, r in enumerate(rows): C[i, :len(r)] = q['z'][r]
    return torch.from_numpy(C).to(dev), torch.tensor([len(r) for r in rows], device=dev)
def fingers(X0, X1):      # where are my fingers, now that my arm is out?  Of what is new in the picture and as dark and grey as my own arms, the lowest end: they hang down (GIVEN: how my arms look, and that)
    d = np.abs(X0.astype(np.int16) - X1).max(2) > 26; hi, lo = X1.max(2).astype(np.int16), X1.min(2).astype(np.int16); on = (d & (hi < 78) & (hi - lo < 24)).astype(np.uint8); on = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); c, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8); big = [q for q in range(1, c) if st[q, 4] >= 60]
    if not big: return None
    v, u = np.where(np.isin(lab, big)); far = v >= v.max() - 4; return np.array([np.median(u[far]), v[far].mean()])
def act(a, z, arm, goal, out=False):      # (out: and how all stood while the arm was out) n tables as they stand (states of the physics), arm n (0 left, 1 right, -1 none), goal n x 3 -> the thing first met (-1 none), and how everything stands when the arm is home again
    n = len(z); hit, end, far = np.full(n, -1), z.copy(), z.copy(); i = np.where(arm >= 0)[0]
    if not len(i): return (hit, end, far) if out else (hit, end)
    go = np.repeat(a.c0[None], len(i), 0); go[np.arange(len(i))[:, None], a.U[arm[i]]] = goal[i]; t = np.arange(1, A.SUB + A.STAY + 1) / A.SUB; w = np.concatenate([np.minimum(1, t), np.maximum(0, 1 - t)])[None, :, None]; st, on = a.pool.rollout(a.m, a.d, z[i], a.c0 + (go - a.c0)[:, None] * w); on = on.reshape(len(i), len(t) * 2, 3, 2)[np.arange(len(i)), :, :, arm[i]] > 0; hit[i] = np.where(on.any((1, 2)), on[np.arange(len(i)), on.any(2).argmax(1)].argmax(1), -1)
    st = st.reshape(len(i), len(t) * 2, -1); far[i] = st[:, len(t) - 1]
    for q in a.q: end[i, 1 + q:8 + q] = st[:, -1, 1 + q:8 + q]
    return (hit, end, far) if out else (hit, end)
class Body:
    def __init__(s, n=1, seed=0, eye='eye_2.pt', ear=True, grown=None, who=None, cap=200, pairs=400, dev=None, live='l2_', exam='e2_', threads=3, eye_grows=False):
        s.n, s.dev, s.cap, s.pairs, s.r, s.eye_grows = n, dev or I.DEV, cap, pairs if eye_grows else 1, np.random.default_rng(seed), eye_grows; s.arms = A.Arms(n, seed, threads=min(threads, max(1, n)), cloth=True); torch.manual_seed(seed); d = s.dev; s.find, s.hand, s.eye = finder(n).to(d), Hands(n).to(d), Eyes(n, torch.load(Ey.HERE + eye, weights_only=True, map_location='cpu')).to(d); s.eye.eval(); s.cf, s.ch = copy.deepcopy(s.find).requires_grad_(False), copy.deepcopy(s.hand).requires_grad_(False)
        s.nx, s.ne, s.tried, s.visits, s.frozen, s.lot, s.calm = np.zeros(n, int), np.zeros(n, int), [[] for _ in range(n)], 0, False, False, False; s.laws, s.steady, s.traces = {}, False, [(0, [])] * n; s.seats, s.seat_ = False, [(0, None, None)] * n; s.mend, s.wear, s.tire, s.retry, s.off, s.weary, s.worn, s.vain = False, False, False, False, np.zeros((n, 2, 10, 16, 2), np.float32), np.zeros((n, 2, 10, 16), np.float32), np.zeros((n, 100, 160), np.float32), np.zeros((n, 100, 160), np.float32)      # lot: the arm goes to a place by lot, not to the one wished for (a twin); calm: the arms never move by themselves (a twin); either may be told for every life apart
        s.X = torch.zeros(n, cap, 3, 100, 160, dtype=torch.uint8, device=d); s.lab = torch.full((n, cap, 25, 40), -1, dtype=torch.int8, device=d); s.cl = np.zeros((n, 100, 160, 3), np.int16); s.kn = np.zeros((n, 100, 160), np.float32); s.at_table = np.full(n, -1); s.stand = [[] for _ in range(n)]; s.nt, s.nh = np.zeros(n, int), np.zeros(n, int); s.T, s.Hh = (torch.zeros(n, TOUCHES, 6, device=d) for _ in range(2)); s.pair = [[] for _ in range(n)]; s.lie = np.zeros((n, 2, 3, 2), np.float32); s.E = torch.zeros(n, pairs, 2, 24, 24, 3, dtype=torch.uint8, device=d); s.whose = torch.zeros(n, pairs, 2, dtype=torch.long, device=d)
        s.ix = torch.arange(n, device=d)[:, None]; s.mid, s.wid = Hd.MID.to(d), Hd.WID.to(d); gy, gx = torch.meshgrid(torch.arange(A.H // 4, device=d) * 4 + 1.5, torch.arange(A.W // 4, device=d) * 4 + 1.5, indexing='ij'); s.grid = torch.stack([gx, gy], 2).view(-1, 2); s.out = (s.grid[:, 1] < Fd.TOP) | (s.grid[:, 1] > Fd.BOT) | (s.grid[:, 0] < Fd.LEFT) | (s.grid[:, 0] > Fd.RIGHT); s.seen_ = ((torch.arange(25, device=d)[:, None] * 8 + 3.5 > Fd.TOP - 6) & (torch.arange(25, device=d)[:, None] * 8 + 3.5 < Fd.BOT + 6) & (torch.arange(40, device=d)[None] * 8 + 3.5 > Fd.LEFT - 6) & (torch.arange(40, device=d)[None] * 8 + 3.5 < Fd.RIGHT + 6)).float(); s.cell = torch.stack([torch.arange(40, device=d).repeat(25) * 8 + 3.5, torch.arange(25, device=d).repeat_interleave(40) * 8 + 3.5], 1)
        s.least = np.tile([[2], [64]], n)      # how many pictures, how many followed pairs one must have lived before its finder and its eye practise
        s.film = {False: films(live, 6), True: films(exam, 12)}; s.talk = {h: sayings(h, I.DEV) for h in (False, True)} if ear else None; s.clock, s.track, s.lately = 0, [(0, [])] * n, [[0, []] for _ in range(n)]; s.workers()
        if grown: z = torch.load(grown if os.path.sep in grown or '/' in grown else HERE + grown, map_location='cpu', weights_only=False); s.back(z, who)
    def workers(s): s.of, s.oh, s.oe = (torch.optim.AdamW(m.parameters(), r, weight_decay=1e-3) for m, r in ((s.find, 2e-3), (s.hand, 2e-3), (s.eye, 7e-4)))
    # ---- what goes from day to day
    def keep(s, pictures=False):
        c = lambda m: {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}; z = dict(n=s.n, find=c(s.cf), hand=c(s.ch), eye=c(s.eye), quick=(c(s.find), c(s.hand)), workers=[copy.deepcopy(o.state_dict()) for o in (s.of, s.oh, s.oe)], nx=s.nx.copy(), ne=s.ne.copy(), nt=s.nt.copy(), T=s.T[:, :max(1, min(TOUCHES, int(s.nt.max())))].cpu().clone(), nh=s.nh.copy(), Hh=s.Hh[:, :max(1, min(TOUCHES, int(s.nh.max())))].cpu().clone(), pair=copy.deepcopy(s.pair), tried=[t[-600:] for t in s.tried], off=s.off.copy(), visits=s.visits, dice=s.r.bit_generator.state)
        if pictures: z['practice'] = {k: getattr(s, k).cpu().clone() for k in ('X', 'lab', 'E', 'whose')}
        return z
    def back(s, z, who=None):      # who: which of the lives written down together these are (none: all, in their order)
        m = len(z['log'][0][1][0]['asked']) if 'n' not in z or 'log' in z else z['n']; who = list(range(m)) if who is None else [who] * s.n if isinstance(who, int) else list(who); assert len(who) == s.n, (len(who), s.n); same = who == list(range(m)); q = z.get('quick', (z['find'], z['hand']))
        for net, sd in ((s.cf, z['find']), (s.ch, z['hand']), (s.eye, z['eye']), (s.find, q[0]), (s.hand, q[1])): net.load_state_dict({k: v.to(s.dev) for k, v in take(sd, m, who).items()})
        if 'nx' in z: s.nx, s.ne, s.tried, s.visits = np.array([z['nx'][i] for i in who]), np.array([z['ne'][i] for i in who]), [[(list(x) + [x[6]])[:8] for x in z['tried'][i]] for i in who], z['visits']
        s.off = z['off'][who].copy() if 'off' in z else np.zeros((s.n, 2, 10, 16, 2), np.float32)
        if 'T' in z: s.nt = np.array([z['nt'][i] for i in who]); s.T.zero_(); s.T[:, :z['T'].shape[1]] = z['T'][who].to(s.dev)
        if 'Hh' in z: s.nh = np.array([z['nh'][i] for i in who]); s.Hh.zero_(); s.Hh[:, :z['Hh'].shape[1]] = z['Hh'][who].to(s.dev); s.pair = [list(z['pair'][i]) for i in who]; s.lie = s.lies()
        s.workers()
        if same and 'workers' in z: [o.load_state_dict(w) for o, w in zip((s.of, s.oh, s.oe), z['workers'])]; s.r.bit_generator.state = z['dice']
        if 'practice' in z and 'lab' in z['practice'] and z['practice']['X'].shape[1] == s.cap and z['practice']['E'].shape[1] == s.pairs and z['practice']['whose'].dim() == 3: [getattr(s, k).copy_(v[who]) for k, v in z['practice'].items()]
        else: s.nx[:] = 0; s.ne[:] = 0; s.least[:] = [[s.cap * 3 // 10], [s.pairs * 3 // 5]]      # the old pictures are gone: were it to practise at once, one tablecloth would push out all the others (asked by the reader, finder_wakes.py); so it only lives for some visits first
    ready = property(lambda s: np.array([len(t) >= 40 and np.mean([x[7] for x in t[-60:]]) > .5 for t in s.tried]))
    young = property(lambda s: s.nt + s.nh < 50)      # hardly knows yet where its hands go
    # ---- seeing and reaching
    where = lambda s, xy: Hd.where(Fd.box(xy.reshape(-1, 2).cpu().numpy())).view(*xy.shape[:-1], 4).to(s.dev)
    half = lambda s, X: F.avg_pool2d(torch.from_numpy(X).to(s.dev).permute(0, 3, 1, 2).float(), 2)      # n x 3 x 100 x 160
    def full(s, x, me):      # what a part of the lives has -> as if all were there, blanks for those who are not
        if me is None or len(me) == s.n and (np.asarray(me) == np.arange(s.n)).all(): return x
        y = np.zeros((s.n, *x.shape[1:]), x.dtype); y[me] = x; return y
    mine = staticmethod(lambda x, me: x if me is None else x[me])
    @torch.no_grad()
    def look(s, X, me=None, by=None):      # pictures -> the three places where it most expects its hand to meet something, each moved to the middle of what is likely around it; how likely (below nought: rather not).  by: where the cloth is known, what stands out from it (n x 50 x 80, nan: not known)
        X = s.full(X, me); m = s.cf(s.half(X).div(255).sub(.45).mul(3).reshape(1, s.n * 3, 100, 160))[0]; q = F.interpolate(m[:, None], (A.H // 4, A.W // 4), mode='bilinear', align_corners=False).flatten(1); b = None if by is None else torch.from_numpy(s.full(by, me)).to(s.dev).flatten(1).float(); q = ((q if b is None else torch.where(b.isnan(), q, b)) - torch.from_numpy(s.worn[:, ::2, ::2].copy()).to(s.dev).flatten(1)).masked_fill(s.out, -1e9); left, pk, v = q.clone(), [], []; g = s.grid[None]
        for _ in range(3): h, i = left.max(1); c = s.grid[i]; pk.append(c); v.append(h); left = left.masked_fill((g - c[:, None]).norm(dim=2) < 28, -1e9)
        pk, v = torch.stack(pk, 1), torch.stack(v, 1); d = (g[:, None] - pk[:, :, None]).norm(dim=3); w = q.sigmoid()[:, None] * (d < 22) * (d.argmin(1, keepdim=True) == torch.arange(3, device=s.dev)[None, :, None]); return s.mine(((w[..., None] * g[:, None]).sum(2) / w.sum(2, keepdim=True).clamp(min=1e-6)).cpu().numpy(), me), s.mine(v.cpu().numpy(), me)
    @torch.no_grad()
    def reach(s, xy, me=None):      # each arm aims beside by what it has lately missed there
        if not s.off.any() and not s.weary.any(): return s.reach_(xy, me)
        xy = np.asarray(xy, float); who = np.arange(s.n) if me is None else np.asarray(me); c = np.clip((xy / 20).astype(int), 0, [15, 9]); two = [s.reach_(xy + s.off[who[:, None], a, c[..., 1], c[..., 0]], me) for a in (0, 1)]; g, v, y = (np.stack([x[:, :, 0], y[:, :, 1]], 2) for x, y in zip(*two)); return g, v - TIRE * np.stack([s.weary[who[:, None], a, c[..., 1], c[..., 0]] for a in (0, 1)], 2), y
    @torch.no_grad()
    def reach_(s, xy, me=None):      # n x m places -> for either arm what to tell it, how sure, how far to press on (n x m x 2 ..)
        x = s.where(torch.as_tensor(s.full(xy, me))); g = s.ch.post(x) * s.wid + s.mid; q = torch.stack([s.ch.how(x, torch.full(x.shape[:2], y, device=s.dev)) for y in PRESS], 3).sigmoid(); v, k = q.max(3); y = torch.tensor(PRESS, device=s.dev)[k]; return tuple(s.mine(q.cpu().numpy(), me) for q in (g, v, y))
    @torch.no_grad()
    def codes(s, C, me=None): z = s.eye(((torch.from_numpy(s.full(C, me)).to(s.dev).float() / 255 - .45) * 3).permute(0, 1, 4, 2, 3)); return z if me is None else z[torch.as_tensor(me, device=s.dev)]      # n x 3 x 24 x 24 x 3 -> n x 3 x 8
    small = staticmethod(lambda x: cv2.resize(x, (160, 100), interpolation=cv2.INTER_AREA))
    disc = staticmethod(lambda p, r: (GX - p[0] / 2 + .25) ** 2 + (GY - p[1] / 2 + .25) ** 2 < r * r)      # the dots of the half picture around a place
    def sit(s, i, visit):      # a new table: nothing known of its cloth, nothing pushed yet
        if s.at_table[i] != visit: s.at_table[i] = visit; s.kn[i] = 0; s.vain[i] = 0; s.worn[i] = 0; s.weary[i] = 0; s.lately[i] = [0, []]; s.stand[i] = []
    def still(s, i, h):      # what I left standing: does its place still look so?
        s.worn[i] *= s.law(i, 'FADE', FADE); s.weary[i] *= FADE ** .5
        for e in s.stand[i]: m = s.disc(e[0], 8); x = h[m]; e[2] += 9 * int((np.abs(x.astype(np.int16) - e[1]).max(1) > 30).mean() > .5); e[1] = x.astype(np.int16)
        s.stand[i] = [e for e in s.stand[i] if e[2] < 2]
    def known(s, i, h):      # before any guess: how likely something stands here, by the cloth I know and by what I left; nan where I know nothing (50 x 80)
        k = (s.kn[i] >= 1).astype(np.float32); on = (np.abs(h.astype(np.int16) - s.cl[i]).max(2) > 20) * k; k_ = cv2.blur(k, CELL); c = np.where(k_ > .7, cv2.blur(on.astype(np.float32), CELL) / np.maximum(k_, 1e-6), np.nan); q = c[::2, ::2] * 12 - 5
        for e in s.stand[i]: d = ((GX[::2, ::2] - e[0][0] / 2 + .25) ** 2 + (GY[::2, ::2] - e[0][1] / 2 + .25) ** 2) ** .5; q = np.where(d < 7, np.fmax(q, 5 - (d / 7) ** 2 * 4), q)
        return c, q
    def told(s, i, e):      # a kept picture e = [where kept, picture, where something stood]: something stood here (1), nothing (0), I do not know (-1)
        j, h, stood = e; c = s.known(i, h)[0][2::4, 2::4]; l = np.where(c > .5, 1, np.where(c < .08, 0, -1))
        for p in stood: l[(GX[2::4, 2::4] - p[0] / 2 + .25) ** 2 + (GY[2::4, 2::4] - p[1] / 2 + .25) ** 2 < 4.5 ** 2] = 1
        s.lab[i, j] = torch.from_numpy(l.astype(np.int8)).to(s.dev)
    def keeps(s, i, h):      # of every table ten pictures are kept, any ten: the two hundred it practises from hold twenty tables
        v = s.lately[i]; v[0] += 1; stood = [e[0] for e in s.stand[i]]
        if len(v[1]) < EACH: j = s.nx[i] % s.cap; s.nx[i] += 1; e = [j, h, stood]; v[1].append(e)
        elif s.r.random() < EACH / v[0]: a = s.r.integers(EACH); e = v[1][a] = [v[1][a][0], h, stood]
        else: return
        s.X[i, e[0]] = torch.from_numpy(h).to(s.dev).permute(2, 0, 1); s.told(i, e)
    def uncovered(s, i, h0, h1, p0, p1):      # my arm is back: something stood at p0 and is at p1 now (none: it is gone altogether).  What is open now where it stood, and what was open where it stands, is cloth; and in every picture of this table where p0 looks as it did before my push, it stood there too
        d0, d1 = (s.disc(p, 10) if p is not None else np.zeros((100, 160), bool) for p in (p0, p1)); a, b = d0 & ~d1, d1 & ~d0; s.cl[i][a], s.cl[i][b] = h1[a], h0[b]; s.kn[i][a | b] = 1; far = [np.hypot(*(e[0] - p0)) for e in s.stand[i]]; s.stand[i] = [e for e, f in zip(s.stand[i], far) if not (f == min(far) and f < 18)]
        if p1 is not None: s.stand[i] = [e for e in s.stand[i] if np.hypot(*(e[0] - p1)) > 12] + [[np.asarray(p1, float), h1[s.disc(p1, 8)].astype(np.int16), 0]]
        if not s.frozen:
            m = s.disc(p0, 8); was = h0[m].astype(np.int16)
            for e in s.lately[i][1]: e[2] = e[2] + ([np.asarray(p0, float)] if (np.abs(e[1][m] - was).max(1) > 30).mean() < .35 else []); s.told(i, e)
    def nothing(s, i, h, p):      # a hand that is sure of its way went there, and nothing changed.  Twice: then that is how the cloth looks there, and nothing I left stands there
        d = s.disc(p, 9); s.kn[i][d] = np.where(s.kn[i][d] >= 1, .5, s.kn[i][d] + .5); s.cl[i][d] = h[d]; near = [e for e in s.stand[i] if np.hypot(*(e[0] - p)) < 14]      # and where it held something to stand on a cloth it knew, it knows it no more
        for e in near: e[2] += 1
        if not s.frozen: [s.told(i, e) for e in s.lately[i][1]]
    def law(s, i, name, usual): return usual if name not in s.laws else float(s.laws[name][i])      # the strengths of the two laws, for every life apart (only to see whether the picked numbers matter)
    def so(s, i, h, p, q, to, seen, arm):      # what came of reaching for p: nothing (q none), or something was gone from q and stands at `to` now; seen: where a thing would be that my fingers, seen on something hard, touch
        on = lambda x: np.broadcast_to(x, s.n)[i]
        if on(s.mend) and q is None and seen is not None and np.hypot(*(p - seen)) < 60: s.off[i, arm] += s.law(i, 'MEND', MEND) * np.exp(-((CENTRE - p) ** 2).sum(2) / 2 / 25. ** 2)[..., None] * (p - seen)
        if on(s.tire): f_ = np.exp(-((CENTRE - p) ** 2).sum(2) / 2 / 25. ** 2); s.weary[i, arm] = s.weary[i, arm] + f_ if q is None else s.weary[i, arm] * (1 - f_)
        if on(s.wear):
            s.worn[i][s.disc(p, 9)] += s.law(i, 'WEAR', WEAR)
            for x in (q, to): x is None or np.put(s.worn[i], np.flatnonzero(s.disc(x, 9)), 0)
        if on(s.retry) and q is None:
            s.vain[i][s.disc(p, 7)] += 1
            if s.vain[i][int(p[1] / 2), int(p[0] / 2)] >= 3: s.nothing(i, h, p); s.nothing(i, h, p); s.vain[i][s.disc(p, 9)] = 0      # three ways in vain: that is how the cloth looks there
        if q is not None: [x is None or np.put(s.vain[i], np.flatnonzero(s.disc(x, 9)), 0) for x in (q, to)]
    def regard(s, i, xy, told, arm): s.Hh[i, s.nh[i] % TOUCHES] = torch.tensor([*xy, *told, float(arm)], device=s.dev).float(); s.nh[i] += 1      # my fingers were seen there, on something hard, and I had told this arm so
    def lies(s):      # n x 2 x 3 x 2: how the place where I see my fingers lies to the place where the thing was that I touched
        M_ = np.zeros((s.n, 2, 3, 2), np.float32)
        for i in range(s.n):
            for a in (0, 1):
                q = np.array([x for x in s.pair[i][-300:] if x[4] == a], float)
                if len(q): Q = np.c_[q[:, :2] / 100, np.ones(len(q))]; M_[i, a] = np.linalg.solve(Q.T @ Q + np.diag([3., 3., .1]), Q.T @ (q[:, 2:4] - q[:, :2]))
        return M_
    def meant(s, i, fg, arm): return fg + np.r_[fg / 100, 1.] @ s.lie[i, arm]      # where a thing would be that my fingers, seen there, touch
    def touched(s, i, xy, told, arm): s.T[i, s.nt[i] % TOUCHES] = torch.tensor([*xy, *told, float(arm)], device=s.dev).float(); s.nt[i] += 1
    def follow(s, i, visit, XY, C):      # what stands where something stood a moment ago (each the other's nearest, nearer than NEAR dots) is the same thing
        old = s.track[i][1] if s.track[i][0] == visit else []; new = [[XY[j], [C[j].copy()], s.clock] for j in range(len(XY))]; told = set(); store = s.eye_grows and not s.frozen and s.r.random() < .35
        if old and new:
            d = np.linalg.norm(np.array([t[0] for t in old])[:, None] - np.array(XY)[None], axis=2)
            for a, b in zip(*np.where((d < NEAR) & (d <= d.min(0)[None]) & (d <= d.min(1)[:, None]))):
                was = old[a][1]; told.add(a); new[b][1] = (was + new[b][1])[-8:]
                if store: j = s.ne[i] % s.pairs; s.E[i, j, 0], s.E[i, j, 1] = torch.from_numpy(was[s.r.integers(len(was))]).to(s.dev), torch.from_numpy(C[b].copy()).to(s.dev); s.whose[i, j, 0], s.whose[i, j, 1] = s.clock, visit; s.ne[i] += 1
        s.track[i] = (visit, new + [t for a, t in enumerate(old) if a not in told and s.clock - t[2] <= 2])
    def seat(s, i, visit, q):      # B.seats (09:55): which of my three places each thing I see belongs to (q: where I see them, left to right).  The one whose place is where it stands; what stands where nothing stood takes an empty one, so that left to right is kept if it can be; none empty: the one whose thing I have not seen for longest.  All that is kept is where on the table each of the three places is, until the next table; a place whose thing I do not see now is told to nobody and cannot be reached for
        if not np.broadcast_to(s.seats, s.n)[i]: return list(range(len(q)))
        if s.seat_[i][0] != visit: s.seat_[i] = (visit, np.full((3, 2), np.nan), np.full(3, -1))
        _, P, when = s.seat_[i]; D = np.nan_to_num(np.linalg.norm(q[:, None] - P[None], axis=2), nan=1e9); js = [-1] * len(q)
        while D.min() < NEAR: a, b = np.unravel_index(D.argmin(), D.shape); js[a] = int(b); D[a] = 1e9; D[:, b] = 1e9
        for a in range(len(q)):
            if js[a] >= 0: continue
            free = [b for b in range(3) if b not in js]; empty = [b for b in free if np.isnan(P[b, 0])]; js[a] = min(empty, key=lambda b: (sum((P[c, 0] < q[a, 0]) != (c < b) for c in range(3) if c != b and not np.isnan(P[c, 0])), abs(b - a))) if empty else min(free, key=lambda b: when[b]); P[js[a]] = q[a]
        for a, b in enumerate(js): P[b] = q[a]; when[b] = s.clock
        return js
    def steadied(s, me, visit, XY, sees, z):      # B.steady (08:57, eye/trace_np.py): what stands where it stood, or where I pushed it, is seen as one thing with what I saw of it before: the eight numbers of a place are a running mean along it, not those of this glance alone.  A glance that looks quite another way begins anew ; what has not been seen for six looks is forgotten
        z = z.clone(); on = np.broadcast_to(s.steady, s.n)
        for m, i in enumerate(me):
            if not on[i]: continue
            v, th = s.traces[i]; th = [h for h in th if s.clock - h[3] <= 6] if v == visit else []; js = np.where(sees[m])[0]; P = np.asarray(XY[m][js], float); new = []; d = np.linalg.norm(P[:, None] - np.array([h[0] for h in th])[None], axis=2) if len(P) and th else None
            for j in range(len(P)):
                c = z[m, js[j]].cpu().numpy().astype(float); h = None if d is None else int(d[j].argmin()); q = None if h is None else th[h]
                if q is not None and d[j, h] < SURE_AT and int(d[:, h].argmin()) == j and q[1] @ c > .3 * np.linalg.norm(q[1]) * np.linalg.norm(c): q[2] += 1; q[1] = q[1] + max(.15, 1 / q[2]) * (c - q[1]); q[0], q[3] = P[j].copy(), s.clock; z[m, js[j]] = torch.from_numpy(q[1] / max(np.linalg.norm(q[1]), 1e-9) * np.linalg.norm(c)).to(z)
                else: new.append([P[j].copy(), c, 1, s.clock])
            s.traces[i] = (visit, th + new)
        return z
    def went(s, i, visit, a, b):      # I pushed it from a to b: it is still the same thing
        if s.seat_[i][0] == visit:
            P = s.seat_[i][1]; d = np.nan_to_num(np.linalg.norm(P - a, axis=1), nan=1e9)
            if d.min() < SURE_AT: P[d.argmin()] = np.nan if b is None else b
        if s.traces[i][0] == visit and s.traces[i][1] and b is not None:
            d = [np.linalg.norm(h[0] - a) for h in s.traces[i][1]]
            if min(d) < SURE_AT: s.traces[i][1][int(np.argmin(d))][0] = np.asarray(b, float).copy()
        if s.track[i][0] == visit and s.track[i][1]:
            d = [np.linalg.norm(t[0] - a) for t in s.track[i][1]]; t = s.track[i][1][int(np.argmin(d))]
            if min(d) < SURE_AT and b is not None: t[0] = np.asarray(b, float)
    def learn(s, steps=60, hands=400):      # hands: they learn cheaply (2 ms a step), the finder does not (06:32: with ninety steps a visit the hand lagged far behind what it had seen of itself)
        if s.frozen or max(s.nt.max(), s.nh.max()) < 2: return False
        n, d, ix = s.n, s.dev, s.ix; nx, ne, nt = (torch.tensor(np.minimum(x, c), device=d)[:, None] for x, c in ((s.nx, s.cap), (s.ne, s.pairs), (s.nt, TOUCHES))); s.tried = [t[-600:] for t in s.tried]; many = torch.tensor([len(t) for t in s.tried], device=d)[:, None]; T = torch.zeros(n, max(1, int(many.max())), 8, device=d); [T[i, :len(t)].copy_(torch.tensor(np.array(t), device=d)) for i, t in enumerate(s.tried) if t]; nh = torch.tensor(np.minimum(s.nh, TOUCHES), device=d)[:, None]; own = (nh[:, 0] >= 8).float(); s.lie = s.lies(); fit = torch.from_numpy(s.lie).to(d); lx, le = torch.tensor(s.least, device=d); has, tried, sees, seen = ((x[:, 0] >= q).float() for x, q in ((nt, 2), (many, 9), (ne, le), (nx, lx)))      # who has lived enough for which lesson
        pick = lambda k, top: (torch.rand(n, k, device=d) * top).long(); slow = lambda c, m, r: [a.data.lerp_(b.data, r) for a, b in zip(c.parameters(), m.parameters())]
        with torch.enable_grad():
            for u in range(steps if (seen * has).any() else 0):      # would my hand meet something there?  Told by what my own pushes uncovered; where I never saw the cloth: most likely not
                k = pick(20, nx); x, l = s.X[ix, k].float() / 255, s.lab[ix, k].float(); m = torch.rand(n, 20, device=d) < .5; x[m], l[m] = x[m].flip(3), l[m].flip(2); x = ((x * (.75 + .5 * torch.rand(n, 20, 3, 1, 1, device=d))).clamp(0, 1) - .45) * 3; q = s.find(x.transpose(0, 1).reshape(20, n * 3, 100, 160)).transpose(0, 1); on, off = (l > .5).float(), (l > -.5).float() * (l < .5) * s.seen_; near_ = F.max_pool2d(on.view(n * 20, 1, 25, 40), 7, 1, 3).view(n, 20, 25, 40); dark = (l < -.5).float() * (1 - near_) * s.seen_; mean = lambda e, w: (e * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp(min=1)
                loss = ((mean(F.softplus(-q), on) + 2 * mean(F.softplus(q), off) + 1.5 * mean(F.softplus(q), dark)) * has * seen).sum(); s.of.zero_grad(); loss.backward(); s.of.step(); slow(s.cf, s.find, .02)
            for u in range(hands):      # this arm, told so, met what was there
                t_ = s.T[ix, pick(96, nt)]; h_ = s.Hh[ix, pick(96, nh)]; to = torch.einsum('nbi,nbij->nbj', torch.cat([h_[..., :2] / 100, torch.ones_like(h_[..., :1])], 2), fit[ix, h_[..., 5].long()]); h_ = torch.cat([h_[..., :2] + to, h_[..., 2:]], 2); looked = (torch.rand(n, 96, device=d) < (own / (own + has).clamp(min=1))[:, None])[..., None]; t_ = torch.where(looked, h_, t_)      # half of the lessons from what it touched, half from watching its own hand
                g = s.hand.post(s.where(t_[..., :2]))[ix, torch.arange(96, device=d)[None], t_[..., 5].long()]; loss = (F.smooth_l1_loss(g, (t_[..., 2:5] - s.mid) / s.wid, reduction='none').mean((1, 2)) * torch.maximum(has, own)).sum()
                if tried.any(): z = T[ix, pick(96, many)]; loss = loss + .1 * (F.binary_cross_entropy_with_logits(s.hand.how(z[..., :4], z[..., 4]).gather(2, z[..., 5:6].long())[..., 0], z[..., 6], reduction='none').mean(1) * tried).sum()
                s.oh.zero_grad(); loss.backward(); s.oh.step(); slow(s.ch, s.hand, .01)
            if s.eye_grows and sees.any():
                s.eye.train(); q8 = [x.clone() for x in (s.eye.even.running_mean, s.eye.even.running_var)]
                for u in range(steps):      # what I followed is the same thing, and not the others
                    k = pick(24, ne); k = torch.cat([k, (k + 1) % ne.clamp(min=1)], 1); x = s.E[ix, k]; g = Ey.wander(((x.flatten(0, 2).float() / 255 - .45) * 3).permute(0, 3, 1, 2).to(Ey.DEV), None).to(d).view(n, 48, 2, 3, 24, 24); z = s.eye(torch.cat([g[:, :, 0], g[:, :, 1]], 1)); a, b = z[:, :48], z[:, 48:]; w = a @ b.transpose(1, 2) / .15; (when, vis) = s.whose[ix, k].unbind(2); same = ~((when[:, :, None] == when[:, None]) | (vis[:, :, None] != vis[:, None])) | (k[:, :, None] == k[:, None]); same = same & ~torch.eye(48, dtype=torch.bool, device=d); w = w.masked_fill(same, -1e9); y = torch.arange(48, device=d).repeat(n); loss = ((F.cross_entropy(w.reshape(-1, 48), y, reduction='none') + F.cross_entropy(w.transpose(1, 2).reshape(-1, 48), y, reduction='none')).view(n, 48).mean(1) / 2 * sees).sum(); s.oe.zero_grad(); loss.backward(); s.oe.step()
                s.eye.eval(); [x.copy_(torch.where(sees.repeat_interleave(8) > 0, x, o)) for x, o in zip((s.eye.even.running_mean, s.eye.even.running_var), q8)]      # whoever has followed too little yet keeps the eye it came with
        return True
    # ---- a room that borrows the body
    def room(B, k='9'):
        class Table(I.WORLDS[k]):
            body = B
            def start(s):
                r, n = B.r, s.n; s.me = np.arange(n) if n <= B.n else None; assert s.me is not None, f'this body is made for {B.n} lives side by side, not {n}'; s.here, s.X = False, None; h = bool(s.hid); s.F, L, good = B.film[h]; f = good[r.integers(len(good), size=(n, 3))]; s.one = r.random(n) < .5; s.f3 = np.where(s.one[:, None], f[:, :1], f); s.end = np.minimum(L[s.f3, np.arange(3)], s.F.shape[2] - 1); s.near_by = 4 if h else 2; s.fr = (r.random((n, 3)) * (s.end + 1)).astype(int); s.lap = [Fd.printed(r, c, s.F[:len(L)], FAR)[0] if r.random() < .6 else c for c in (Fd.cloth(r, s.F[:len(L)]) for _ in range(n))]; s.count = {q: np.zeros(n) for q in KEYS}
                s.z, s.on, s.moves = np.repeat(B.arms.z0[None], n, 0), np.zeros((n, 3), bool), np.full(n, .1) if h else .2 * r.random(n); B.visits += 1; s.visit = B.visits; super().start(); s.stay = torch.zeros_like(s.stay)      # the room looks at its table while it is being made: cloth and things come first
                if B.talk and k == '9': s.C8, s.nC = B.talk[h]; s.word = torch.rand(n, len(s.nC), generator=s.g, device=I.DEV).argsort(1)[:, :3]
            def bodies(s, ix): s.me = np.asarray(ix).copy(); assert len(s.me) == s.n and s.me.max() < B.n and s.X is None, 'say who is at the table before the first look'
            def lay(s, i, t):      # somebody lays this thing where nothing is
                q, near = B.arms.q, [s.z[i, 1 + B.arms.q[u]:3 + B.arms.q[u]] for u in range(3) if u != t and s.on[i, u]]
                for _ in range(200):
                    p = A.AREA[:, 0] + B.r.random(2) * (A.AREA[:, 1] - A.AREA[:, 0])
                    if all(np.linalg.norm(p - o) > .095 for o in near): break
                a = B.r.uniform(-.5, .5); s.z[i, 1 + q[t]:8 + q[t]] = [*p, A.HALF, np.cos(a / 2), 0, 0, np.sin(a / 2)]; s.on[i, t] = True
            skins = lambda s, i: [s.F[s.f3[i, j], j, s.fr[i, j]] for j in range(3)]
            def order(s):      # a new look at the table -> which thing is in which of the places it takes for things, left to right
                if not s.here: s.here = True; return torch.arange(3, device=I.DEV).expand(s.n, 3).contiguous()      # the room is only being made: nobody sits there yet
                n, r, q = s.n, B.r, B.arms.q; B.clock += 1; there = s.know.cpu().numpy() > 0; [s.lay(i, t) for i, t in zip(*np.where(there & ~s.on))]
                for i in np.where(r.random(n) < s.moves)[0]: s.lay(i, r.choice(np.where(s.on[i])[0])); s.count['shifted'][i] += 1
                S = Hd.spot(np.stack([s.z[:, 1 + a:3 + a] for a in q], 1)); s.X = np.stack([(B.arms.lay(s.lap[i]), B.arms.picture(None, s.skins(i), s.z[i]))[1] for i in range(n)]); s.half = [B.small(x) for x in s.X]; assert s.X[0].std() > 1, 'the drawer of pictures has gone blind (another one in this program?)'; [B.sit(m, s.visit) for m in s.me]; [B.still(m, h) for m, h in zip(s.me, s.half)]; by = np.stack([B.known(m, h)[1] for m, h in zip(s.me, s.half)]); s.count['known'] += np.isfinite(by).mean((1, 2)); xy, v = B.look(s.X, s.me, by); [B.keeps(m, h) for m, h in zip(s.me, s.half) if not B.frozen]; s.nb = np.zeros(n, int); s.sees, s.nth = np.zeros((n, 3), bool), np.zeros((n, 3), int); s.XY = np.zeros((n, 3, 2)); s.C = np.zeros((n, 3, 24, 24, 3), np.uint8); s.near = np.full((n, 3), -1); out = np.zeros((n, 3), int)
                for i in range(n):
                    q = xy[i][v[i] >= min(0., v[i].max())]; q = q[np.argsort(q[:, 0])]; b = Fd.box(q); s.nb[i] = len(q); left = [0, 1, 2]; js = B.seat(s.me[i], s.visit, q); s.sees[i, js] = True; s.nth[i, :len(q)] = js
                    for a_, j in enumerate(js):
                        s.XY[i, j] = q[a_]; s.C[i, j] = crop(s.X[i], b[a_]); d = np.array([np.linalg.norm(S[i, t] - q[a_]) if there[i, t] and t in left else 1e9 for t in range(3)])
                        if d.min() < SURE_AT: s.near[i, j] = out[i, j] = d.argmin(); left.remove(d.argmin())
                    left.sort(key=lambda t: -int(there[i, t]))
                    for j in range(3):
                        if s.near[i, j] < 0: out[i, j] = left.pop()
                    B.follow(s.me[i], s.visit, s.XY[i, js], s.C[i, js])
                s.count['there'] += there.sum(1); s.count['found'] += (s.near >= 0).sum(1); s.count['taken'] += s.nb; return torch.tensor(out, device=I.DEV)
            def sense(s):
                s.took, s.unsure = TOOK, torch.tensor(~B.ready[s.me], device=I.DEV); x = np.abs(s.fr + B.r.integers(-s.near_by, s.near_by + 1, (s.n, 3))); s.fr = np.maximum(np.where(x > s.end, 2 * s.end - x, x), 0); met = s.met.clone() if k == '9' else None; super().sense(); on = torch.tensor(s.sees, device=I.DEV).float()[..., None]; z8 = B.codes(s.C, s.me); s.look = (B.steadied(s.me, s.visit, s.XY, s.sees, z8) if np.any(B.steady) else z8).to(I.DEV) * on
                if B.talk and k == '9': on = (s.sound.abs().sum(1) > 0).float(); said = torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met).clamp(min=0); w = s.word[s.i, said]; s.sound = 1.4 * s.C8[w, (s.r(s.n) * s.nC[w]).long()] * on[:, None]
            def eff(s, a):      # the arm goes; what it met first is what happened, whatever was wished for
                r, n = B.r, s.n; i = np.arange(n); a_ = a.cpu().numpy().copy(); wish = a_.copy()
                a_ = np.where((a_ < 3) & np.broadcast_to(B.lot, B.n)[s.me], s.nth[i, (r.random(n) * s.nb).astype(int)], a_)
                go = s.went = (a_ < 3) & s.sees[i, np.minimum(a_, 2)]; G, V, Y = B.reach(s.XY, s.me); sees = s.sees; can = (V.max(2) * sees).sum(1) / np.maximum(s.nb, 1); new = B.young[s.me]; free = not B.frozen; twitch = ~go & free & ~np.broadcast_to(B.calm, B.n)[s.me] & (new | (r.random(n) > can)); j = np.minimum(a_, 2); g, sure, y = G[i, j], V[i, j], Y[i, j]
                arm = np.where((r.random(n) < .15 * free) | new & free, r.integers(0, 2, n), sure.argmax(1)); w = s.XY[i, j]; vain = B.vain[s.me, np.clip(w[:, 1] / 2, 0, 99).astype(int), np.clip(w[:, 0] / 2, 0, 159).astype(int)] * go * np.broadcast_to(B.retry, B.n)[s.me]; arm = np.where((vain % 2 == 1) & (sure[i, 1 - arm] > .3), 1 - arm, arm); sr = np.where(new, 0., sure[i, arm]); flail = ((r.random(n) < (1 - sr) * .5) | new) & free | twitch; arm = np.where(twitch, r.integers(0, 2, n), arm); y = np.where((r.random(n) < .3) & free, r.uniform(PRESS[0], PRESS[-1], n), y[i, arm])
                goal = np.where(flail[:, None], A.LO + r.random((n, 3)) * (A.HI - A.LO), A.REST + y[:, None] * (g[i, arm] - A.REST) + free * r.normal(size=(n, 3)) * (.03 + .2 * (1 - sr))[:, None] + (vain > 0)[:, None] * r.normal(size=(n, 3)) * ASIDE); 
                for m in np.where(flail)[0]:      # what made something happen once is done again, not quite the same (06:10; an infant does so from its second month on, Piaget 1936); three times in ten anything at all
                    b = s.me[m]; k, Q_ = (min(int(B.nh[b]), TOUCHES), B.Hh) if B.nh[b] > B.nt[b] else (min(int(B.nt[b]), TOUCHES), B.T)
                    if k and r.random() < .7: t_ = Q_[b, r.integers(k)].cpu().numpy(); goal[m] = t_[2:5] + r.normal(size=3) * .25; arm[m] = int(t_[5])
                goal = np.clip(goal, A.LO - .5, A.HI + .5); z0 = s.z; hit, s.z, far = act(B.arms, z0, np.where(go | twitch, arm, -1), goal, out=True); stuck = np.abs(far[i[:, None], 1 + B.arms.J[arm]] - goal).max(1) > HARD; o = s.o.cpu().numpy(); e = np.where(hit >= 0, (o == hit[:, None]).argmax(1), 3)
                s.met_at = np.full(n, 3); saw = np.zeros(n, bool)      # which of the places it had seen is the one that changed: all it is told of what it met
                for m in np.where(go | twitch)[0]:      # the arm is back; is something gone from a place where it was before?  (of its touch it is told nothing: an arm that presses on always meets the table too, feel.py)
                    B.arms.lay(s.lap[m]); b, aimed = s.me[m], go[m] and not flail[m]; X1 = B.arms.picture(None, s.skins(m), s.z[m]); xy, _ = Ch.gone(s.X[m], X1); to = None; fg = fingers(s.X[m], B.arms.picture(None, s.skins(m), far[m])) if stuck[m] and (free or xy is None) else None; seen = None if fg is None else B.meant(b, fg, arm[m])
                    if xy is not None: to, _ = Ch.gone(X1, s.X[m]); B.uncovered(b, s.half[m], B.small(X1), xy, to); B.went(b, s.visit, xy, to); d = np.where(s.sees[m], np.linalg.norm(s.XY[m] - xy, axis=1), 1e9); s.met_at[m] = d.argmin() if d.min() < SURE_AT + 5 else 3; saw[m] = True
                    elif seen is not None: B.nothing(b, s.half[m], seen); s.count['bare'][m] += 1; s.count['bare_wrong'][m] += min([np.hypot(*(Hd.spot(z0[m][None, None, 1 + q:3 + q])[0, 0] - seen)) for t, q in enumerate(B.arms.q) if s.on[m, t]] + [99.]) < 12
                    if free and fg is not None and Fd.LEFT - 25 < fg[0] < Fd.RIGHT + 25 and Fd.TOP - 25 < fg[1] < Fd.BOT + 25: B.regard(b, fg, goal[m], arm[m]); s.count['watched'][m] += 1; xy is not None and B.pair[b].append([*fg, *xy, int(arm[m])])
                    if free and xy is not None: B.touched(b, xy, goal[m], arm[m])
                    if aimed and (xy is not None or not B.young[b]): B.so(b, s.half[m], w[m], xy, to, seen, arm[m])
                    came = xy is not None and np.linalg.norm(xy - w[m]) < SURE_AT
                    if free and aimed: B.tried[b].append([*B.where(torch.tensor(w[m])[None])[0].tolist(), y[m], arm[m], float(came or seen is not None and np.linalg.norm(seen - w[m]) < SURE_AT), float(came)])
                for t, q in enumerate(B.arms.q): p = s.z[:, 1 + q:4 + q]; c_ = Hd.spot(p[:, None, :2])[:, 0]; s.on[:, t] &= (c_[:, 0] > Fd.LEFT - 2) & (c_[:, 0] < Fd.RIGHT + 2) & (c_[:, 1] > Fd.TOP) & (c_[:, 1] < Fd.BOT + 2) & (p[:, 2] > .012)      # what fell off or slid out of reach somebody lays back at the next look
                near = np.where(go, s.near[i, j], -1); ask, best = s.probe.cpu().numpy(), s.best.cpu().numpy(); c = s.count; jw = np.minimum(wish, 2); c['asked'] += ask; c['right'] += ask & (e == best); c['wished'] += ask & (wish < 3) & s.sees[i, jw] & (s.near[i, jw] >= 0) & (o[i, jw] == o[i, np.minimum(best, 2)]); c['reached'] += go; c['touched'] += go & (hit >= 0); c['real'] += near >= 0; c['landed'] += (near >= 0) & (hit == near); c['twitched'] += twitch; c['by_twitch'] += twitch & (hit >= 0); c['met'] += hit >= 0; c['noticed'] += saw & (hit >= 0); c['fancied'] += saw & (hit < 0); return torch.tensor(e, device=I.DEV)
            def felt(s, look, e, a, r, al):      # what the brain is told of what it did (12-30 11:15; as J.felt_of, and one lie less): an arm that went out and changed nothing says 'I went there and felt nothing' (that place, nought), not 'I rested' (e = 3 is the mark of a rest, found by life).  At the seen tables eight frozen brains of eight eat more for it (.538 -> .551) and find the one that is left .52 -> .60
                v = torch.tensor(s.went, device=look.device) & (e == 3); E = torch.eye(4, device=look.device); return torch.cat([torch.cat([look, torch.zeros_like(look[:, :1])], 1)[s.i, e], E[torch.where(v, a, e)], E[a], r[:, None] * 10], 1) * al[:, None]
            def step(s, a): out = super().step(a); return (out[0], torch.tensor(s.met_at, device=I.DEV), torch.where(s.unsure, -1., out[2].float()), out[3] & ~s.unsure, *out[4:])      # what feeds or harms is what the arm truly met; what it FEELS it met is what its eye saw change
        return Table
def tale(counts, n):      # counts of many visits -> one line
    s = {k: sum(c[k].sum() for c in counts) for k in KEYS}; d = lambda a, b: s[a] / max(1, s[b]); L = LOOKS * n * len(counts); return f"called, meets the right one first {d('right', 'asked'):.3f} (of {int(s['asked'])}; wished right {d('wished', 'asked'):.3f}) | reaches at {s['reached'] / L:.2f} of the looks, touches something {d('touched', 'reached'):.3f}, goes to a real thing {d('real', 'reached'):.3f} and meets that one first {d('landed', 'real'):.3f} | arms move by themselves {s['twitched'] / L:.2f} | of the things there it sees {d('found', 'there'):.3f}, of what it takes for things {d('found', 'taken'):.3f} are, knows {s['known'] / L:.2f} of the cloth | saw its own fingers on something hard at {s['watched'] / L:.2f} of the looks | took {s['bare'] / L:.2f} for bare cloth, wrongly {d('bare_wrong', 'bare'):.2f} of them | of what its arms met it saw {d('noticed', 'met'):.3f} change, and fancied {int(s['fancied'])} more"
