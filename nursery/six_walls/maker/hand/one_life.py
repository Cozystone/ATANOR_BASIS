"""seat maker, 12-30, wall 4 (with 3 and 6): one life in a newborn body.
A copy of the child (its brain not touched) wakes in two arms before a table.  It does not know where its hands go, nor what on the table is a thing.  Every eighty seconds somebody lays another cloth on the table, puts three other things there and gives them other names; the things feed, harm or do nothing, as in its room 9; people call for the one that feeds.
All that teaches the body happens in this one life, out of reaches the brain itself wished for:
  what is a thing     my arm felt something, and in the picture something is gone from ONE place that was there before: that place (changed.py).  A net that sees the whole picture learns to say where in it that will happen.
  where my hand goes  there, when this arm had been told so.  And how sure I am, from how my own reaches ended (did it change where I wished?).
  the small eye       what I follow is the same thing a moment later (it has watched films before this life, never this table).
  and its arms move by themselves while it rests, as a newborn's do, the less the surer it is of its hands.  (04:33: without this the child gives up.  Its hand always obeyed it in childhood; here nothing answers, and after a few tries in every room it rests: it reaches at .10 of the looks, with its memory wiped at .98.)
Given by us: these movements, by lot; that an arm feels a touch and which arm it was; that the eye follows a thing while someone moves it; the three free joints and the length of a stretch (.6 s there, .6 s back); three places at most; the brain and the ear come from before.
python one_life.py ROOMS LIVES_A_BRAIN DICE BRAINS(,) EYE EAR TAG        one room = 64 looks = 80 s of life
env LOT=1: the twin whose arm goes to a place by lot while it learns, not to the one the brain wishes (at the end it does what the brain wishes, as the other does)   STILL=1: the twin that never learns   CALM=1: the twin whose arms never move by themselves   AFTER=rooms of the last exam   CAP PAIRS=how many of its last touches (followed things) the body still learns from"""
import sys, os, time, copy; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE, HERE + '../eye', HERE + '../ear']; sys.argv = ['x', '-']
import torch, numpy as np, cv2, torch.nn as nn, anyroom as Y, eye as Ey, arms as A, hand as Hd, find as Fd, changed as Ch, room_hear as RH; from torch.nn import functional as F
DUMMY = os.environ.get('DUMMY') == '1'      # no brain at all, only to try the program out on the processor: it chooses by lot
if not DUMMY: torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
I, J, DEV = Y.I, Y.J, Y.DEV; OP = 1901858568; ROOMS, n, DICE, B, EYE, EAR, TAG = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3].split(','), ARG[4], ARG[5], ARG[6]; M = len(B); N = M * n; LOT, STILL, CALM = (os.environ.get(k) == '1' for k in ('LOT', 'STILL', 'CALM'))
p = None if DUMMY else J.load([f'out/snap/{x}.pt' for x in B]); FILM = np.load(Ey.HERE + 'e2_pic.npy', mmap_mode='r'); LEN = np.load(Ey.HERE + 'e2_len.npy').astype(int); FILM = FILM[:len(LEN)]; GOOD = np.where(LEN.min(1) >= 12)[0]; torch.manual_seed(DICE); torch.set_num_threads(4)
SURE_AT, CAP, PAIRS = 15., int(os.environ.get('CAP', 600)), int(os.environ.get('PAIRS', 1500))      # how many of its last touches, and of the things it followed, the body learns from; older ones are gone
ix = torch.arange(N, device=DEV)[:, None]
class Lin(nn.Module):      # N separate layers side by side
    def __init__(s, i, o): super().__init__(); s.w, s.b = nn.Parameter((torch.rand(N, i, o) * 2 - 1) / i ** .5), nn.Parameter((torch.rand(N, 1, o) * 2 - 1) / i ** .5)
    def forward(s, x): return x @ s.w + s.b
def finder(): c = lambda i, o, k, t, q: nn.Conv2d(N * i, N * o, k, t, q, groups=N); return nn.Sequential(c(3, 16, 5, 2, 2), nn.GELU(), c(16, 32, 5, 2, 2), nn.GELU(), c(32, 48, 3, 1, 1), nn.GELU(), c(48, 48, 3, 1, 1), nn.GELU(), c(48, 1, 1, 1, 0)).to(DEV)
class Eyes(nn.Module):      # N copies of one eye, each going its own way from here
    def __init__(s, sd):
        super().__init__(); c = lambda i, o, k, t, q: nn.Conv2d(N * i, N * o, k, t, q, groups=N); s.see = nn.Sequential(c(3, 16, 5, 2, 2), nn.GELU(), c(16, 32, 3, 2, 1), nn.GELU(), c(32, 48, 3, 2, 1), nn.GELU(), c(48, 64, 3, 1, 0), nn.GELU(), c(64, 8, 1, 1, 0)); s.even = nn.BatchNorm1d(N * 8, affine=False, momentum=.02)
        for a, b in ((0, 0), (2, 2), (4, 4), (6, 7), (8, 9)): w = sd[f'see.{b}.weight']; w = w.view(64, 48, 3, 3) if b == 7 else w[..., None, None] if b == 9 else w; s.see[a].weight.data.copy_(w.repeat(N, 1, 1, 1)); s.see[a].bias.data.copy_(sd[f'see.{b}.bias'].repeat(N))
        s.even.running_mean.copy_(sd['even.running_mean'].repeat(N)); s.even.running_var.copy_(sd['even.running_var'].repeat(N))
    def forward(s, x): b = x.shape[1]; return F.normalize(s.even(s.see(x.transpose(0, 1).reshape(b, N * 3, 24, 24)).view(b, N * 8)).view(b, N, 8).transpose(0, 1), dim=2)      # N x b x 3 x 24 x 24
class Hands(nn.Module):
    def __init__(s): super().__init__(); s.net = nn.Sequential(Lin(4, 96), nn.Tanh(), Lin(96, 96), nn.Tanh(), Lin(96, 6)); s.sure = nn.Sequential(Lin(5, 64), nn.Tanh(), Lin(64, 2))
    def post(s, x): return s.net(x).view(*x.shape[:2], 2, 3)
    def how(s, x, y): return s.sure(torch.cat([x, (y[..., None] - 1.12) * 8], 2))
MID, WID, REST = Hd.MID.to(DEV), Hd.WID.to(DEV), torch.tensor(A.REST).float().to(DEV); where = lambda xy: Hd.where(Fd.box(xy.reshape(-1, 2).cpu().numpy())).view(*xy.shape[:-1], 4).to(DEV); half = lambda X: F.avg_pool2d(torch.from_numpy(X).to(DEV).permute(0, 3, 1, 2).float(), 2)      # n x 3 x 100 x 160
gy, gx = torch.meshgrid(torch.arange(A.H // 4, device=DEV) * 4 + 1.5, torch.arange(A.W // 4, device=DEV) * 4 + 1.5, indexing='ij'); GRID = torch.stack([gx, gy], 2).view(-1, 2); OUT = ((GRID[:, 1] < Fd.TOP) | (GRID[:, 1] > Fd.BOT) | (GRID[:, 0] < Fd.LEFT) | (GRID[:, 0] > Fd.RIGHT)); CELL = torch.stack([torch.arange(40, device=DEV).repeat(25) * 8 + 3.5, torch.arange(25, device=DEV).repeat_interleave(40) * 8 + 3.5], 1)
def places(m):      # maps (n x 25 x 40) -> the three places where most is expected, and how much of all is expected there
    q = F.interpolate(m[:, None], (A.H // 4, A.W // 4), mode='bilinear', align_corners=False).flatten(1).masked_fill(OUT, -1e9).softmax(1); left, xy, v = q.clone(), [], []
    for _ in range(3):
        c = GRID[left.argmax(1)]
        for _ in range(3): w = left * (-((GRID[None] - c[:, None]) ** 2).sum(2) / 2 / 11. ** 2).exp(); c = (w[..., None] * GRID).sum(1) / w.sum(1, keepdim=True).clamp(min=1e-12)
        d = (GRID[None] - c[:, None]).norm(dim=2); xy.append(c); v.append((q * (d < 18)).sum(1)); left = left * (d > 24)
    return torch.stack(xy, 1), torch.stack(v, 1)
class Body:
    def __init__(s):
        s.find, s.hand, s.eye = finder(), Hands().to(DEV), Eyes(torch.load(Ey.HERE + EYE, weights_only=True, map_location='cpu')).to(DEV); s.cf, s.ch = copy.deepcopy(s.find).requires_grad_(False), copy.deepcopy(s.hand).requires_grad_(False); s.eye.eval(); s.of, s.oh, s.oe = (torch.optim.AdamW(m.parameters(), r, weight_decay=1e-3) for m, r in ((s.find, 2e-3), (s.hand, 2e-3), (s.eye, 7e-4)))
        s.X = torch.zeros(N, CAP, 3, 100, 160, dtype=torch.uint8, device=DEV); s.at = torch.zeros(N, CAP, 2, device=DEV); s.told = torch.zeros(N, CAP, 3, device=DEV); s.arm = torch.zeros(N, CAP, dtype=torch.long, device=DEV); s.nx = np.zeros(N, int); s.tried = [[] for _ in range(N)]; s.E = torch.zeros(N, PAIRS, 2, 24, 24, 3, dtype=torch.uint8, device=DEV); s.who = torch.zeros(N, PAIRS, dtype=torch.long, device=DEV); s.ne = np.zeros(N, int); s.r = np.random.default_rng(DICE); s.frozen = STILL; s.lot = LOT; s.room = 0
    @torch.no_grad()
    def look(s, X): return places(s.cf(half(X).div(255).sub(.45).mul(3).reshape(1, N * 3, 100, 160))[0])
    @torch.no_grad()
    def reach(s, xy):      # N x 2 places wished for -> for either arm what to tell it, how sure, how far to press on
        x = where(xy[:, None]); g = s.ch.post(x)[:, 0] * WID + MID; q = torch.stack([s.ch.how(x, torch.full((N, 1), y, device=DEV))[:, 0] for y in Hd.PRESS], 2).sigmoid(); v, k = q.max(2); y = torch.tensor(Hd.PRESS, device=DEV)[k]; return g.cpu().numpy(), v.cpu().numpy(), y.cpu().numpy()
    def touched(s, i, pic, xy, told, arm): j = s.nx[i] % CAP; s.X[i, j] = half(pic[None])[0].round().byte(); s.at[i, j] = torch.tensor(xy, device=DEV).float(); s.told[i, j] = torch.tensor(told, device=DEV).float(); s.arm[i, j] = int(arm); s.nx[i] += 1
    def followed(s, i, a, b, who): j = s.ne[i] % PAIRS; s.E[i, j, 0], s.E[i, j, 1] = torch.from_numpy(a).to(DEV), torch.from_numpy(b).to(DEV); s.who[i, j] = who; s.ne[i] += 1
    def learn(s, steps=60):
        if s.frozen or s.nx.min() < 2: return
        nx, ne = (torch.tensor(np.minimum(x, c), device=DEV)[:, None] for x, c in ((s.nx, CAP), (s.ne, PAIRS))); T = [torch.tensor(np.array(t[-600:]), device=DEV).float() for t in s.tried]; pick = lambda k, top: (torch.rand(N, k, device=DEV) * top).long(); f = lambda c, m, r: [a.data.lerp_(b.data, r) for a, b in zip(c.parameters(), m.parameters())]
        with torch.enable_grad():
            for u in range(steps):      # where in this picture was the place my touch changed?
                k = pick(20, nx); x = s.X[ix, k].float() / 255; at = s.at[ix, k].clone(); m = torch.rand(N, 20, device=DEV) < .5; x[m] = x[m].flip(3); at[m] = torch.stack([A.W - 1 - at[m][:, 0], at[m][:, 1]], 1); x = ((x * (.75 + .5 * torch.rand(N, 20, 3, 1, 1, device=DEV))).clamp(0, 1) - .45) * 3
                q = s.find(x.transpose(0, 1).reshape(20, N * 3, 100, 160)).transpose(0, 1).flatten(2).log_softmax(2); w = (-((CELL[None, None] - at[:, :, None]) ** 2).sum(3) / 2 / 6. ** 2).exp(); w = w / w.sum(2, keepdim=True); loss = -(w * q).sum(2).mean(1).sum(); s.of.zero_grad(); loss.backward(); s.of.step(); f(s.cf, s.find, .02)
            for u in range(steps * 3):      # this arm, told so, met what was there
                k = pick(96, nx); g = s.hand.post(where(s.at[ix, k]))[ix, torch.arange(96, device=DEV)[None], s.arm[ix, k]]; loss = F.smooth_l1_loss(g, (s.told[ix, k] - MID) / WID, reduction='none').mean((1, 2)).sum()
                if min(map(len, T)) > 8: z = torch.stack([t[torch.randint(0, len(t), (96,), device=DEV)] for t in T]); loss = loss + .1 * F.binary_cross_entropy_with_logits(s.hand.how(z[..., :4], z[..., 4]).gather(2, z[..., 5:6].long())[..., 0], z[..., 6], reduction='none').mean(1).sum()
                s.oh.zero_grad(); loss.backward(); s.oh.step(); f(s.ch, s.hand, .01)
            if s.ne.min() > 64:
                s.eye.train()
                for u in range(steps):      # what I followed is the same thing, and not the others
                    k = pick(48, ne); x = s.E[ix, k]; g = Ey.wander(Ey.pic(x.flatten(0, 2)), None).view(N, 48, 2, 3, 24, 24); z = s.eye(torch.cat([g[:, :, 0], g[:, :, 1]], 1)); a, b = z[:, :48], z[:, 48:]; w = a @ b.transpose(1, 2) / .15; same = (s.who[ix, k][:, :, None] == s.who[ix, k][:, None]) & ~torch.eye(48, dtype=torch.bool, device=DEV); w = w.masked_fill(same, -1e9); y = torch.arange(48, device=DEV).repeat(N); loss = (F.cross_entropy(w.reshape(-1, 48), y) + F.cross_entropy(w.transpose(1, 2).reshape(-1, 48), y)) / 2 * N; s.oe.zero_grad(); loss.backward(); s.oe.step()
                s.eye.eval()
def crop(pic, b): c, r = (b[:2] + b[2:]) / 2, max(b[2] - b[0], b[3] - b[1]) * .55; q = cv2.getRectSubPix(pic, (int(2 * r) + 1,) * 2, (float(c[0]), float(c[1]))); return cv2.resize(q, (24, 24), interpolation=cv2.INTER_AREA if len(q) >= 24 else cv2.INTER_LINEAR)
BODY, TABLE = Body(), A.Arms(N, DICE, cloth=True); FAR = np.full((1, 2), 9.); KEYS = ('asked', 'right', 'reached', 'touched', 'landed', 'there', 'found', 'taken', 'wished', 'real', 'twitched', 'by_twitch')
class Life(I.WORLDS['9']):
    def start(s):
        r = BODY.r; f = GOOD[r.integers(len(GOOD), size=N)]; s.f3 = np.repeat(f[:, None], 3, 1) if r.random() < .5 else GOOD[r.integers(len(GOOD), size=(N, 3))]; s.end = np.minimum(LEN[s.f3, np.arange(3)], 39); s.at = (r.random((N, 3)) * (s.end + 1)).astype(int); s.lap = [Fd.printed(r, c, FILM, FAR)[0] if r.random() < .6 else c for c in (Fd.cloth(r, FILM) for _ in range(N))]; s.c = {k: np.zeros(N) for k in KEYS}; s.before = {}; s.look_no = 0; super().start(); s.stay = torch.zeros_like(s.stay)
    def order(s):
        s.look_no += 1; s.P = TABLE.places(N); there = s.know.cpu().numpy() > 0; s.Q = s.P.copy(); s.Q[~there] = np.nan; S = Hd.spot(s.P); s.X = np.stack([(TABLE.lay(s.lap[i]), TABLE.picture(s.Q[i], [FILM[s.f3[i, j], j, s.at[i, j]] for j in range(3)]))[1] for i in range(N)]); xy, v = (z.cpu().numpy() for z in BODY.look(s.X)); s.nb = np.zeros(N, int); s.XY = np.zeros((N, 3, 2)); s.C = np.zeros((N, 3, 24, 24, 3), np.uint8); s.near = np.full((N, 3), -1); out = np.zeros((N, 3), int)
        for i in range(N):
            ok = v[i] >= min(.1, v[i].max()); q = xy[i][ok]; q = q[np.argsort(q[:, 0])]; b = Fd.box(q); s.nb[i] = len(q); left = [0, 1, 2]
            for j in range(len(q)):
                s.XY[i, j] = q[j]; s.C[i, j] = crop(s.X[i], b[j]); d = np.array([np.linalg.norm(S[i, k] - q[j]) if there[i, k] and k in left else 1e9 for k in range(3)])
                if d.min() < 15: s.near[i, j] = out[i, j] = d.argmin(); left.remove(d.argmin())
            left.sort(key=lambda k: -int(there[i, k]))
            for j in range(3):
                if s.near[i, j] < 0: out[i, j] = left.pop()
            for j in range(3):      # what the eye followed from the look before
                k = s.near[i, j]
                if k >= 0:
                    if (i, k) in s.before and s.before[i, k][0] == s.look_no - 1 and not BODY.frozen: BODY.followed(i, s.before[i, k][1], s.C[i, j].copy(), BODY.room * 3 + k)
                    s.before[i, k] = s.look_no, s.C[i, j].copy()
        s.c['there'] += there.sum(1); s.c['found'] += (s.near >= 0).sum(1); s.c['taken'] += s.nb; return torch.tensor(out, device=DEV)
    def sense(s):
        d = BODY.r.integers(-4, 5, (N, 3)); x = np.abs(s.at + d); s.at = np.maximum(np.where(x > s.end, 2 * s.end - x, x), 0); super().sense(); on = torch.tensor(np.arange(3)[None] < s.nb[:, None], device=DEV).float()[..., None]
        with torch.no_grad(): s.look = BODY.eye(Ey.pic(torch.from_numpy(s.C).reshape(-1, 24, 24, 3)).view(N, 3, 3, 24, 24)) * on
    def eff(s, a):
        r, i = BODY.r, np.arange(N); a_ = a.cpu().numpy(); wish = a_.copy()
        if BODY.lot: a_ = np.where(a_ < 3, (r.random(N) * s.nb).astype(int), a_)
        go = (a_ < 3) & (a_ < s.nb); sees = np.arange(3)[None] < s.nb[:, None]; can = (np.stack([BODY.reach(torch.tensor(s.XY[:, j]))[1].max(1) for j in range(3)], 1) * sees).sum(1) / np.maximum(s.nb, 1); twitch = ~go & (not (BODY.frozen or CALM)) & ((BODY.nx < 12) | (r.random(N) > can)); w = s.XY[i, np.minimum(a_, 2)]; g, sure, y = BODY.reach(torch.tensor(w)); new = BODY.nx < 12; arm = np.where((r.random(N) < (0 if BODY.frozen else .15)) | new, r.integers(0, 2, N), sure.argmax(1)); sr = np.where(new, 0., sure[i, arm]); flail = ((r.random(N) < (1 - sr) * .5) | new) & (not BODY.frozen) | twitch; arm = np.where(twitch, r.integers(0, 2, N), arm); y = np.where((r.random(N) < .3) & (not BODY.frozen), r.uniform(1, 1.25, N), y[i, arm]); shake = 0. if BODY.frozen else 1.
        goal = np.where(flail[:, None], A.LO + r.random((N, 3)) * (A.HI - A.LO), A.REST + y[:, None] * (g[i, arm] - A.REST) + shake * r.normal(size=(N, 3)) * (.03 + .2 * (1 - sr))[:, None]); goal = np.clip(goal, A.LO - .5, A.HI + .5); hit, told, end = TABLE.stretch(s.Q, np.where(go | twitch, arm, -1), goal, True); o = s.o.cpu().numpy(); e = np.where(hit >= 0, (o == hit[:, None]).argmax(1), 3); ask, best = s.probe.cpu().numpy(), s.best.cpu().numpy()
        if not BODY.frozen:
            for k in np.where(go | twitch)[0]:
                xy = None
                if hit[k] >= 0: TABLE.lay(s.lap[k]); xy, _ = Ch.gone(s.X[k], TABLE.picture(None, [FILM[s.f3[k, j], j, s.at[k, j]] for j in range(3)], end[k]))
                if xy is not None: BODY.touched(k, s.X[k], xy, told[k], arm[k])
                if not flail[k] and (hit[k] < 0 or xy is not None): BODY.tried[k].append([*where(torch.tensor(w[k])[None])[0].tolist(), y[k], arm[k], float(xy is not None and np.linalg.norm(xy - w[k]) < SURE_AT)])
        near = np.where(go, s.near[i, np.minimum(a_, 2)], -1); c = s.c; c['asked'] += ask; c['right'] += ask & (e == best); c['wished'] += ask & (wish < s.nb) & (s.near[i, np.minimum(wish, 2)] >= 0) & (o[i, np.minimum(wish, 2)] == o[i, np.minimum(best, 2)]); c['reached'] += go; c['touched'] += go & (hit >= 0); c['real'] += near >= 0; c['landed'] += (near >= 0) & (hit == near); c['twitched'] += twitch; c['by_twitch'] += twitch & (hit >= 0); return torch.tensor(e, device=DEV)
def day(k, wiped=False):
    made = []; R = RH.said_by_people(Life, EAR, V=VOICES)
    class Kept(R):
        def start(s): super().start(); made.append(s)
    old = I.WORLDS['9']; I.WORLDS['9'] = Kept; BODY.room = k
    try:
        with torch.no_grad():
            if DUMMY:
                g = torch.Generator(device=DEV).manual_seed(DICE * 10000 + k); w = Kept(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n
                for _ in range(64): w.sense(); w.lived = w.alive; w.step(torch.randint(0, 3, (N,), generator=g, device=DEV))
            else: Y.lives(p, [('9', n)], OP, DICE * 10000 + k, True, reset=wiped, floors=(.2,))
    finally: I.WORLDS['9'] = old
    return made[0].c
def tell(cs, head):
    t = {k: sum(c[k] for c in cs) for k in KEYS}; by = [t['right'].reshape(M, n)[m].sum() / max(t['asked'].reshape(M, n)[m].sum(), 1) for m in range(M)]; s = {k: v.sum() for k, v in t.items()}
    print(f"{time.strftime('%T')} {head} | called, meets the right one first {s['right'] / max(s['asked'], 1):.3f} (of {int(s['asked'])}; births {' '.join('%.2f' % x for x in by)}; wished the right one {s['wished'] / max(s['asked'], 1):.3f}) | reaches at {s['reached'] / (64 * N * len(cs)):.2f} of the looks, touches something {s['touched'] / max(s['reached'], 1):.3f}; its arms move by themselves at {s['twitched'] / (64 * N * len(cs)):.2f} (touch {s['by_twitch'] / max(s['twitched'], 1):.3f}); goes to a real thing {s['real'] / max(s['reached'], 1):.3f} and meets that one first {s['landed'] / max(s['real'], 1):.3f} | of the things there it sees {s['found'] / max(s['there'], 1):.3f}, of what it takes for things {s['found'] / max(s['taken'], 1):.3f} are | touches so far a life {BODY.nx.mean():.0f} (least {BODY.nx.min()}) | {time.time() - t0:.0f} s" + (f' (a look {np.mean([c[0] for c in CLOCK[-3:]]) / 64 * 1000:.0f} ms, learning after a room {np.mean([c[1] for c in CLOCK[-3:]]):.1f} s)' if CLOCK else ''), flush=True)
VOICES = RH.voices(EAR); t0 = time.time(); print(time.strftime('%F %T'), 'lives', N, 'brains', B, 'eye', EYE, 'ear', EAR, 'dice', DICE, 'by lot' if LOT else '', 'never learns' if STILL else '', flush=True); LOG, few, CLOCK = [], [], []
for k in range(ROOMS):
    t1 = time.time(); few.append(day(k)); t2 = time.time(); BODY.learn(); CLOCK.append((t2 - t1, time.time() - t2))
    if (k + 1) % 4 == 0 or k == ROOMS - 1: tell(few, f'{(k + 1) * 64 * 1.24 / 60:4.0f} minutes old'); LOG.append((k + 1, few)); few = []; torch.save(dict(find=BODY.cf.state_dict(), hand=BODY.ch.state_dict(), eye=BODY.eye.state_dict(), log=LOG, brains=B, n=n), HERE + f'life_{TAG}.pt')
BODY.frozen = True
for name, w, lot in (('grown, nothing more learnt', False, False), ('the same, memory wiped at every look', True, False), ('the same, told by lot where to reach', False, True)): BODY.lot = lot; BODY.r = np.random.default_rng(DICE + 999); last = [day(9000 + k, w) for k in range(int(os.environ.get('AFTER', 8)))]; tell(last, name); LOG.append((name, last))
torch.save(dict(find=BODY.cf.state_dict(), hand=BODY.ch.state_dict(), eye=BODY.eye.state_dict(), log=LOG, brains=B, n=n), HERE + f'life_{TAG}.pt')
