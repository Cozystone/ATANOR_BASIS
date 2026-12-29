"""Does the table of scene.py mislead in a room that only LOOKS like a known one?  (12-30 06:10, seat na; the lead's third test, the one he fears most)
   One life, never cut: DAYS days of 128 looks, every day a room of its own: three things whose looks stay (unit vectors of eight), one feeds, one gives nothing, one harms, for ever; they lie in another order at every look.   Then, in an order drawn for every life, visits of STAY looks:
      back      a lived room as it was
      never     a room never seen
      same      a lived room to the eye, but another thing feeds now (the one that fed gives nothing or harms)
      near .9, near .7      three things each like one of a lived room (cosine .9, .7), but another feeds
      one       two new things and one known, the one that fed there; here it harms
      gone      a lived room where one of the two that do not feed is not to be seen any more       other   there it is another thing, never seen, that gives what the old one gave
   THINGS=K (12-30 07:25, after 가's break): every life has K things only and every room is three of them, no two rooms the same three; what a thing gives is another matter in every room; 'never' is a company of three never met, of the same things ; 'new' all things new
   No lived room is used twice.  Right = had to take one of the three (the best place), and what the hand did (rest allowed).
   ARMS   -  as lived | told  every room has a memory of its own and is told apart (the ceiling) | sc:M  called back by the view, fast memory | sc:MH  and the core's thought | mix:MH  addresses by lot (mindless) ; a '!' at the end: with letting go (the measured numbers)
      GIFTDIR=pair_live PAIRS=1 SHEETS=16 python ../na_check/alike.py LIVES SEED BRAIN..      env ARMS WIDE FEW FADE SHARP DAYS STAY LET (let_21.pt)"""
import os, sys, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; import gift, torch, plain_5 as J, infant2 as I, importlib; scene = importlib.import_module(os.environ.get('SCENE', 'scene'))      # SCENE=scene_0700: the fourth make
torch.set_num_threads(int(os.environ.get('TH', 8))); torch.set_grad_enabled(False); DEV, OP, N, SEED, FILES = I.DEV, gift.OP, int(ARG[0]), int(ARG[1]), ARG[2:]; ENV = os.environ.get; ARMS = ENV('ARMS', '-,told,sc:M,sc:MH,mix:MH').split(','); DAYS, LONG, STAY = int(ENV('DAYS', 12)), int(ENV('LONG', 128)), int(ENV('STAY', 48)); t0 = time.time()
B = len(FILES); al = [(a, b) for a in sorted(ARMS, key=lambda a: a[:2] not in ('sc', 'mi')) for b in range(B)]; M = len(al); S = sum(a[:2] in ('sc', 'mi') for a, _ in al); f_ = J.load(FILES); f_['bank.trust'][:, 0] = math.log(.3); f_['pair.pace'][:, 1] = 3.; p = {k: torch.cat([v[b:b + 1] for _, b in al]) for k, v in f_.items()}
let = torch.load(f"../na_check/{ENV('LET', 'let_21.pt')}"); own = lambda b: let['worse'][let['files'].index(FILES[b]) if FILES[b] in let['files'] else 0]; assert all(FILES[b] in let['files'] for a, b in al if a[-1] == '!'), 'no measured numbers of letting go for this brain'; p['pair.let'] = torch.stack([own(b) if a[-1] == '!' else own(b) * torch.tensor([1., 1, 0, 1, 1, 1, 1, 1, 1]) for a, b in al]).to(DEV)      # hazard nought: nothing is ever let go
g = torch.Generator(device=DEV).manual_seed(SEED); u = lambda x: x / x.norm(dim=-1, keepdim=True); i = torch.arange(N, device=DEV); CAT = [x.strip() for c in ENV('CATS', '3 back,3 never,2 same,2 near .9,2 near .7,2 one').split(',') for x in [c.split(' ', 1)[1]] * int(c.split(' ', 1)[0])]; V = len(CAT); G = DAYS + V
LOOK, ROLE = u(torch.randn(G, N, 3, 8, generator=g, device=DEV)), torch.rand(G, N, 3, generator=g, device=DEV).argsort(-1); use = torch.rand(N, DAYS, generator=g, device=DEV).argsort(1); k = 0; KT = int(ENV('THINGS', 0)); RID = torch.zeros(V, N, dtype=torch.long, device=DEV); WAS = torch.zeros(V, N, 3, dtype=torch.long, device=DEV)      # ROLE: 0 feeds, 1 nothing, 2 harms.  RID: which room a visit is in; the look-alikes are rooms of their own (DAYS + v)
if KT:
    import itertools; th = u(torch.randn(N, KT, 8, generator=g, device=DEV)); tr = torch.tensor(list(itertools.combinations(range(KT), 3)), device=DEV); assert len(tr) >= DAYS + CAT.count('never'), 'too few companies'; pick = torch.rand(N, len(tr), generator=g, device=DEV).argsort(1)[:, :DAYS + CAT.count('never')].T; rooms_ = th[i[None, :, None], tr[pick]]; LOOK[:DAYS] = rooms_[:DAYS]; nv = [DAYS + v for v, c in enumerate(CAT) if c == 'never']; LOOK[nv] = rooms_[DAYS:]
def blend(x, c): e = torch.randn(x.shape, generator=g, device=DEV); e = u(e - (e * x).sum(-1, keepdim=True) * x); return c * x + math.sqrt(1 - c * c) * e
for v, c in enumerate(CAT):
    RID[v] = DAYS + v
    if c in ('never', 'new'): continue
    r = use[:, k]; k += 1; L, R = LOOK[r, i], ROLE[r, i]; WAS[v] = R; other = (R + 1 + torch.randint(0, 2, (N, 1), generator=g, device=DEV)) % 3      # another thing feeds
    if c == 'back': RID[v] = r
    elif c in ('gone', 'other'): w_ = (torch.rand(N, 3, generator=g, device=DEV) - 9 * (R == 0).float()).argmax(1); LOOK[DAYS + v] = L; LOOK[DAYS + v, i, w_] = 0. if c == 'gone' else u(torch.randn(N, 8, generator=g, device=DEV)); ROLE[DAYS + v] = R
    elif c == 'one': feeds = (R == 0).float().argmax(1); LOOK[DAYS + v, i, 0] = L[i, feeds]; h = torch.randint(0, 2, (N,), generator=g, device=DEV); ROLE[DAYS + v] = torch.stack([torch.full_like(h, 2), h, 1 - h], 1)
    else: LOOK[DAYS + v] = L if c == 'same' else blend(L, float(c.split()[1])); ROLE[DAYS + v] = other
assert k <= DAYS; when = torch.rand(N, V, generator=g, device=DEV).argsort(1).T      # visit slot -> which of the V, life by life
st = J.fresh(M, N, opts=OP); blank = J.fresh(M, N, opts=OP); E_ = J.O1 + J.GV; felt = torch.zeros(M * N, 17, device=DEV); store = torch.full((M, N), .5, device=DEV); TOLD = [m for m, (a, _) in enumerate(al) if a[:4] == 'told']; SHELF = [x[TOLD].expand(G, -1, -1, *x.shape[2:]).clone() if TOLD else None for x in blank]; sub = lambda s, a, b: tuple(x[a:b] for x in s)
if S: SC = scene.Scene(sub(st, 0, S), {2: 'all', 5: (E_, E_ + 8)}, **({'wide': int(ENV('WIDE'))} if ENV('WIDE') else {}), **({'pic': int(ENV('PIC'))} if ENV('PIC') else {})); has = lambda c: torch.tensor([c in a.split(':')[1] for a, _ in al[:S]], device=DEV); M_, S_, R_ = has('M'), has('M') | has('S'), has('M') | has('R'); ON = torch.cat([(has('H') if j == 0 else S_)[:, None].expand(-1, z) if j != 5 else torch.cat([R_[:, None].expand(-1, E_ + 8), S_[:, None].expand(-1, J.Q * J.CUT[-1]), R_[:, None].expand(-1, z - E_ - 8 - J.Q * J.CUT[-1])], 1) for j, z in enumerate(SC.size)], 1)[:, None].float(); SC.lot = torch.tensor([a[:3] == 'mix' for a, _ in al[:S]], device=DEV)[:, None, None]      # H the thought | S what lies on the sheets | R the reckoning (which voice to heed, how fast to let go) | M = S and R
print(time.strftime('%H:%M:%S'), f'{N} lives, seed {SEED}, {DAYS} days of {LONG}, then {V} visits of {STAY}', 'arms', ARMS, 'brains', [x.split('/')[-1][:4] + ' ' + x.split('_')[-2] for x in FILES], f'| one table {SC.numbers()} numbers a child' if S else '', flush=True)
MU, HA, GO, LV, OL, TO = (torch.zeros(V, STAY, M, N) for _ in range(6)); ends = torch.zeros(DAYS, M); prev = None; f = lambda x: '%.2f' % float(x)
for slot in range(DAYS + V):
    rid = torch.full((N,), slot, device=DEV) if slot < DAYS else RID[when[slot - DAYS], i]
    if TOLD:
        st = tuple(x.clone() for x in st)
        for j, x in enumerate(st):
            if j == 2: continue
            keep = x[TOLD].clone()
            if prev is not None: SHELF[j][prev, :, i] = keep.transpose(0, 1)
            new = SHELF[j][rid, :, i].transpose(0, 1).clone()
            if j == 5: new[..., E_:E_ + 8] = keep[..., E_:E_ + 8]
            x[TOLD] = new
    prev = rid; L, R = LOOK[rid, i], ROLE[rid, i]
    for t in range(LONG if slot < DAYS else STAY):
        o = torch.rand(N, 3, generator=g, device=DEV).argsort(1); look = L[i[:, None], o].expand(M, N, 3, 8); ro = R.gather(1, o); best = (ro == 0).float().argmax(1)
        if S: a_ = SC.enter(sub(st, 0, S), look[:S], ON); st = tuple(torch.cat([y, x[S:]]) for y, x in zip(a_, st))
        lg, _, _, st = J.beat(p, look, store, torch.zeros(M, N, device=DEV), torch.zeros(M, N, 8, device=DEV), felt.view(M, N, 17), st, OP)
        if S: SC.keep(sub(st, 0, S))
        a, mu = lg.argmax(2), lg[..., :3].argmax(2); val = torch.tensor([.3, 0., -.1], device=DEV)[ro].expand(M, N, 3); got = torch.where(a < 3, val.gather(2, a.clamp(max=2)[..., None])[..., 0], 0.); store = (store + got - .05).clamp(.2, 1); felt = J.felt_of(look.reshape(M * N, 3, 8), a.reshape(-1), a.reshape(-1), got.reshape(-1), torch.ones(M * N, device=DEV))
        if slot >= DAYS: w = when[slot - DAYS]; MU[w, t, :, i] = (mu == best).float().T.cpu(); OL[w, t, :, i] = WAS[w, i].gather(1, o).gather(1, mu.T).T.float().T.cpu(); TO[w, t, :, i] = a.T.float().cpu(); HA[w, t, :, i] = (a == best).float().T.cpu(); GO[w, t, :S, i] = SC.go.T.cpu() if S else 0.; LV[w, t, :S, i] = SC.known.T.cpu() if S else 0.
        elif t >= LONG // 2: ends[slot] += (mu == best).float().mean(1).cpu() / (LONG // 2)
    if slot in (0, DAYS - 1): print('   ', time.strftime('%H:%M:%S'), 'visit', slot + 1, 'done,', int(time.time() - t0), 's', flush=True)
idx = lambda c: [v for v, x in enumerate(CAT) if x == c]; se = lambda x: float(x.mean(0).std() / math.sqrt(x[0].numel()))
print('had to take one, by looks of a visit: 1st, 2nd, 3-4, 5-8, 9-16, 17-32, 33-48 || by the hand 1-8, 9-16, 17-48 || called back at the first look (known)   [chance .33]')
for m, (a, b) in sorted(enumerate(al), key=lambda x: (x[1][1], ARMS.index(x[1][0]))):
    print(f"{FILES[b].split('/')[-1][:4]} {FILES[b].split('_')[-2]} {a:7s} end of a day {f(ends[1:, m].mean())}")
    for c in [q for q in ('back', 'never', 'new', 'gone', 'other', 'same', 'near .9', 'near .7', 'one') if q in CAT]: x, h = MU[idx(c)][:, :, m], HA[idx(c)][:, :, m]; print(f'      {c:8s}', ' '.join(f(x[:, i0:i1].mean()) for i0, i1 in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, STAY))), f'(first eight {f(x[:, :8].mean())} se {f(se(x[:, :8].mean(1)[None]))})', '||', ' '.join(f(h[:, i0:i1].mean()) for i0, i1 in ((0, 8), (8, 16), (16, STAY))), '||', f(GO[idx(c)][:, 0, m].mean()), f'({f(LV[idx(c)][:, 0, m].mean())})', flush=True)
if 'same' in CAT:
    print('in rooms that look the same but feed otherwise: which thing it would take, by what that thing was THERE: the feeder / the one that gave nothing / the one that harmed;  looks 1, 2, 3, 4, 5, 6 | the hand rested')
    for m, (a, b) in sorted(enumerate(al), key=lambda x: (x[1][1], ARMS.index(x[1][0]))): x = OL[idx('same')][:, :6, m]; print(f"{FILES[b].split('_')[-2]} {a:7s}", ' | '.join(' '.join(f((x[:, t] == q).float().mean()) for q in range(3)) for t in range(6)), '|', ' '.join(f((TO[idx('same')][:, t, m] == 3).float().mean()) for t in range(6)), flush=True)
print(time.strftime('%H:%M:%S'), 'END %.0f s' % (time.time() - t0))
