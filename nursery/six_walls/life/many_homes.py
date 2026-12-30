"""12-30 09:55, seat life (the lead's question of 09:33): ONE BRAIN LIVES IN HUNDREDS OF HOUSES AT ONCE AND LEARNS FROM ALL OF THEM.  Can her links learn "this is how it goes in this house" when they are taught amply, in the home where belly, mouth, ear and hand all hang together?  Nobody is brought up so ; it is a ceiling, as the lead's room (night/live/how_rooms.py, hand only) is.
  python many_homes.py NAME ROUNDS SEED        from nursery, on the card
  BIRTHS=homen,4283,4284,4285   N lives a birth   T looks a round, which is the stretch that is learnt from: it begins from the memory she really had then (kept_pull.py), pushed as one   HOUSES through MOVE   DWELL looks in a house, then another by lot, everything of hers goes along ; one move in REBORN is a new life (newborn memory and ear)
  RATE EP PART (lives a push) GAM LAMB   MINUTES: after so many it saves and ends   GO=1: goes on from where it stopped   KEEP=10,20: rounds after which the brains are kept (many/NAME_k.pt, as day1/d8.pt)
  what is said a round and birth: how whole, meals a look, words a look, glasses opened by the law, and FIRST: what her hand does first after it has slid off a new glass, is it what this house asks for: at the first glass of a house, and at the 5th to 12th less the first of the same lives (every law weighed alike ; any habit 0, but a habit that goes by the belly can be above ; the judge is na_check/walk_homes.py with frozen links)
  TELLS (the lead, 09:52): does she tell apart the two houses in which a covered thing gives just as little, the one that opens when left alone and the one that opens when another thing is touched?  Half of [rests first, in the first less in the second] and half of [another first, in the second less in the first], from the second glass on, every house one count.  Who only knows what fed: 0"""
import os, sys, time, math; AV = sys.argv[1:]; NAME, ROUNDS, SEED = AV[0], int(AV[1]), int(AV[2]); V_ = lambda k, d: type(d)(os.environ.get(k, d)); BIRTHS = V_('BIRTHS', 'homen,4283,4284,4285').split(','); N, T, DWELL, REBORN, RATE, EP, PART, GAM, LAMB, MIN = V_('N', 480), V_('T', 256), V_('DWELL', 384), V_('REBORN', 6), V_('RATE', 2e-4), V_('EP', 3), V_('PART', 48), V_('GAM', .95), V_('LAMB', .95), V_('MINUTES', 25.); KEEP = [int(x) for x in V_('KEEP', '1,2,5,10,20,40,60,80,120').split(',')]
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.makedirs(HERE + 'many', exist_ok=True); os.chdir(S_ + 'nursery'); sys.path[:0] = [HERE, 'night/calm', 'fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms']; sys.argv = ['x', '-']
import torch, anyroom as Y, kept_pull as KE; torch.cuda.set_per_process_memory_fraction(V_('GB', 2.9) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); torch.set_num_threads(2)
E, J, I, DEV, A = Y.E, Y.J, Y.I, Y.DEV, Y.A; KE.use(E)
import home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, RESTLESS, WHIM, WHIMP, EQB = 1901858568, I.K, time.time(), V_('RESTLESS', 0.), V_('WHIM', 4.), V_('WHIMP', 0.), V_('EQB', .5); HL.Load.RAW = True
class Even(HM.Move):      # EQ=1 (ga, 09:53): when a glass falls every belly is one half.  Else the belly carries the law of the house (full where insisting opens, hungry where it does not) and a hand that holds nothing in mind, insisting when full and lying down when hungry, looks as if it knew the house
    def step(s, a):
        b = s.shuts.clone(); cov = s.under.any(1); ob = s.opens.clone(); sb_ = s.stage.clone(); out = super().step(a); s.newask(s.shuts > b, s.stage > sb_); up = s.opens > ob; s.since = torch.where(up, 0, s.since + 1); s.hold = torch.where(up, pace(s), s.hold) if PACED and not (BARE and FORM[0]) else s.hold; s.much = torch.where(up, s.r(s.n), s.much); s.store = torch.where(s.shuts > b, torch.full_like(s.store, EQB), s.store) if EQ else s.store
        slid = cov & (a < K) & (s.met < 0); s.slidp = torch.where(slid, a, s.slidp); s.kn = (s.kn | slid) & s.under.any(1) & (s.shuts == b); s.whim = torch.where(s.shuts > b, s.ri(3, s.n), s.whim); return out
    def now(s):      # PATIENT=1 (11:25): the parent lengthens the wait.  The law of a house asks for its act so many looks running.  While she learns, every glass draws by lot how many it asks: from 1 up to N (na, 11:27: by lot, or she would have lived in the house of that very count), N a birth and act, from 2 on, one more after a round in which six glasses in ten were done within two looks of the shortest way, one less when fewer than three in ten, never more than the law.  Why: how loud a house of peace is halves with every look asked (price_all.py: q2 +1106, q3 +492, q5 +25, q8 -9)
        act, cnt, last = super().now(); return (act, torch.where(s.stage > 0, s.ask[:, 1], s.ask[:, 0]), last) if PATIENT else (act, cnt, last)
    def done(s, ok, thing, last):
        if PATIENT: act, cnt, _ = s.now(); hit = ok & s.under.any(1) & (s.wait <= cnt + 2); GOT.index_put_((s.bi, act.clamp(min=0)), (hit & ~s.rl).float(), accumulate=True); j_ = (s.shuts - 1).clamp(0, 39); s.quick[s.i, j_] = torch.where(hit & last, 1., s.quick[s.i, j_])
        r = super().done(ok, thing, last); s.click = s.click & s.loud; return r
    def newask(s, fell, on):      # a glass has fallen (what it asks for is drawn, and whether it will be heard when it comes off), or the second act of a law begins
        j_ = (s.shuts - 1).clamp(0, 39); s.gapat[s.i, j_] = torch.where(fell, s.since, s.gapat[s.i, j_]); s.quick[s.i, j_] = torch.where(fell, 0., s.quick[s.i, j_]); s.wait = torch.where(fell | on, 0, s.wait + 1); s.loud = torch.where(fell, s.r(s.n) < LOUD[0], s.loud)
        if PATIENT:
            law = torch.stack([s.num[:, 1], s.num[:, 3]], 1).long(); acts = torch.stack([s.num[:, 0], s.num[:, 2]], 1).long().clamp(min=0); top = torch.minimum(EASE[s.bi].gather(1, acts).long(), law); lot = torch.minimum(1 + (s.r(s.n, 2) * top).floor().long(), top); s.ask = torch.where(fell[:, None], torch.where(torch.tensor(FORM[0], device=DEV), law, lot), s.ask)
            act = HM.Move.now(s)[0]; ASK.index_put_((s.bi, act.clamp(min=0)), ((fell | on) & ~s.rl).float(), accumulate=True)
    def start(s): super().start(); s.quick, s.gapat = torch.zeros(s.n, 40, device=DEV), torch.full((s.n, 40), -1, dtype=torch.long, device=DEV); s.much, s.strayed, s.paused = torch.zeros(s.n, device=DEV), torch.zeros((), device=DEV), torch.zeros((), device=DEV); s.wait = torch.zeros(s.n, dtype=torch.long, device=DEV); s.ask = torch.ones(s.n, 2, dtype=torch.long, device=DEV); s.loud = torch.ones(s.n, dtype=torch.bool, device=DEV); s.bi = torch.arange(s.n, device=DEV) // N; s.since = torch.full((s.n,), 10 ** 6, device=DEV); s.kn, s.slidp, s.whim = torch.zeros(s.n, dtype=torch.bool, device=DEV), torch.zeros(s.n, dtype=torch.long, device=DEV), torch.zeros(s.n, dtype=torch.long, device=DEV); s.rl = torch.arange(s.n, device=DEV) % N >= N * (1 - RESTLESS)
    def pull(s, lg, felt, deaf):      # RESTLESS (10:13): that share of the lives has a restless hand.  From the first slide on, as long as that glass stands, it leans by WHIM towards one manner (again | rest | another), drawn by lot at every glass.  A hungry birth lies still at one look in a hundred ; twice running it never does, and what is never done is never learnt.  The lesson knows of the lean (as of what the ear adds) ; nobody is read with it
        if STRAY > 0:      # STRAY=.25 (11:42, na and the lead): SOMETHING ELSE COMES BETWEEN.  home8 held for 96 looks, but in her thought, as one goes on saying a thing to oneself: led by lot she held nothing, nor with the thought emptied.  Her pauses were all filled with one and the same doing, eating, and what is never interrupted need not be written down.  So in the pause the parent leads her hand elsewhere: at that share of the looks she lies still or touches one of the two other things, by lot.  STRAY=-1: every pause draws its own share, from none to all
            q_ = torch.full((s.n,), STRAY, device=DEV) if STRAY <= 1 else s.much; on = (s.hold > 0) & ~s.under.any(1) & (s.r(s.n) < q_); two = (s.o[:, :3] != s.role.argmin(1)[:, None]).float(); u = s.r(s.n); two = two / two.sum(1, keepdim=True).clamp(min=1); c_ = two.cumsum(1); slot = (s.r(s.n)[:, None] < c_).float().argmax(1); to = torch.where(u < .5, torch.full_like(slot, 3), slot); s.strayed += on.float().mean(); s.paused += (s.hold > 0).float().mean()
            lg = lg + 30. * torch.nn.functional.one_hot(to, 4).float() * on[:, None]
        at = torch.nn.functional.one_hot(s.slidp, 4).float(); re = torch.zeros_like(at); re[:, 3] = 1.; z = s.whim[:, None]; add = torch.where(z == 0, at, torch.where(z == 1, re, 1 - at - re)); 
        if WHIMP > 0: p = (lg.log_softmax(1).exp() * add).sum(1).clamp(1e-6, 1 - 1e-6); return lg + ((math.log(WHIMP / (1 - WHIMP)) - (p / (1 - p)).log()).clamp(min=0.) * (s.kn & s.rl))[:, None] * add      # WHIMP (10:40): the lean is as strong as it must be for the drawn manner to be done at that chance, whatever her own hand thinks of it: with one lean for all, what she never does (resting, 1 in 100) was tried far less than what she nearly does
        return lg + WHIM * add * (s.kn & s.rl)[:, None]
STRAY = V_('STRAY', 0.); STRAY = 2. if STRAY < 0 else STRAY
PATIENT, EASE, ASK, GOT, LOUD, FORM, FADE, MUMBLE = V_('PATIENT', 0), None, None, None, [1.], [False], V_('FADE', 0.), V_('MUMBLE', 0.)      # FADE=.66 (na, 11:27): the sound of a glass that comes off by the law is taken back: every glass is heard by lot, at first all of them, fewer and fewer, none after that share of the rounds ; from then on the houses are as on the day of the test: no sound, the whole count      MUMBLE=.2: a restless hand has a restless mouth: under a glass, at so many looks, it says the name of one of the three things, by lot (evenly: the covered one no oftener) ; her own mouth learns from it as from a word of hers
def longer():      # after a round
    q = GOT / ASK.clamp(min=1); more, less = (ASK > 30) & (q > .6), (ASK > 30) & (q < .3); EASE.copy_((EASE + more.float() - less.float()).clamp(2, 12)); ASK.zero_(); GOT.zero_(); return q
PACED, FAR = V_('PACED', 0), None      # PACED=1 (11:08, the lead: what is called up again when it can only just be called up lasts longest: Galluccio and Rovee-Collier 2006): after a glass has been opened the next one falls at the first meal after a pause that the parent chooses: one time in four none, else between half and twice the longest pause after which this child is still right (FAR, a birth ; it begins at 2 looks, grows by a quarter after a round in which she was right after such pauses in six of ten cases, shrinks by a fifth when in fewer than four).  Nothing is given to her: only when a glass stands there
FARS = os.environ.get('FARS', '')      # FARS=home8:20:5 (11:40): the parent does not look at the child: the same pauses as in that school's first 20 rounds, birth by birth, in an order drawn by lot (5).  Is it that she is asked when she can only just call it up, or only that there are pauses?
def pauses():
    import re; name, K_, sd = FARS.split(':'); K_ = int(K_); seen_ = {}
    for l in open(f'{HERE}many/{name}.txt', encoding='utf-8'):
        z = re.match(r'[\d:]+ round +(\d+) (\S+) .* pause (\d+)', l)
        if z: seen_[(z[2], int(z[1]))] = float(z[3])
    out = []
    for m, b in enumerate(BIRTHS):
        row, last_ = [], 2.
        for k_ in range(1, K_ + 1): last_ = seen_.get((b, k_), last_); row.append(last_)
        o = list(range(K_))[::-1] if sd == 'rev' else torch.randperm(K_, generator=torch.Generator().manual_seed(int(sd) * 10 + m)).tolist(); out.append([row[j] for j in o])      # rev: from the longest to the shortest
    print('pauses of', name, 'in an order by lot:', out, flush=True); return out
def pace(s): b_ = torch.arange(s.n, device=DEV) // N; h_ = FAR[b_] * 2 ** (2 * s.r(s.n) - 1); return torch.where(s.r(s.n) < .25, torch.zeros_like(h_), h_).round().long()
def taught(m, b):      # 'FILE#row@birth' (10:33, the lead's third question): not the birth itself but what it has become elsewhere ; FILE: a list of brains, as many/NAME_k.pt, day1/d8.pt or the lead's how1/d40.pt
    f, r = b.split('@')[0].split('#'); q = torch.load(f if ':' in f else (HERE + f if os.path.exists(HERE + f) else f), map_location='cpu', weights_only=False)[int(r)]; miss = [k_ for k_ in E.OFF if k_ not in q]
    for k_, (a_, b_, _) in E.OFF.items():
        if k_ in q: th[m, a_:b_] = q[k_].float().flatten().to(th.device)
    print('begins from', b, '| links that were not in that file and stay as at birth:', miss, flush=True)
M, n = len(BIRTHS), len(BIRTHS) * N; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); hand = 0 | 1 << 2 | 2 << 4 | 3 << 6; BASE = [b.split('@')[-1] for b in BIRTHS]; th = E.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if b == 'homen' else b}_u300.pt" for b in BASE]); [taught(m, b) for m, b in enumerate(BIRTHS) if '#' in b]; BIRTHS = [b if '#' not in b else b.split('@')[-1] + '+' + b.split('#')[0].split('/')[-2] for b in BIRTHS]; opt = E.Adam(th); W0 = th.clone(); k0 = 0; g = torch.Generator(device=DEV).manual_seed(SEED)
if os.environ.get('GO') == '1': z = torch.load(f'{HERE}many/{NAME}_now.pt', map_location=DEV, weights_only=False); th.copy_(z['th']); W0 = z['W0']; k0 = z['round']; [setattr(opt, k, v) for k, v in z['adam'].items()]; g.manual_seed(SEED + 1000 * k0)
TURNX = V_('TURN', 0.); TURN_ = None
if TURNX:      # TURN=1 (10:58): childhood is not to be shaken loose.  Pushes as in the day and in the lead's class (night/calm/turned.py): seen along the axes on which the rooms of childhood push this brain, divided by how hard they push there ; the rate is told as that of Adam that would learn as fast to the first order, times TURN.  home3 had no such thing, and after ten rounds childhood ('knows') was down from .88 .88 .85 .90 to .74 .72 .73 .70
    import turned; t_ = time.time(); AX, CHILD = V_('AX', 12), 'yIL892ADGHKNPRJm'
    X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(th), [(k_, AX) for k_ in CHILD], OP, 910001, act=True, floors=(.2,), T=64, rec=True)[1]; last_ = torch.zeros(*a.shape, E.XL, device=DEV); last_[:, 1:] = X[:, :-1, :, :24]; last_ *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z_ = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, last_, EL, EW)
    TURN_ = turned.Turned(E, 16 * AX, lambda j: E.push(th, *[x.index_select(2, torch.tensor([j], device=DEV)) for x in Z_], opts, cnt=torch.full((M,), 64., device=DEV)).nan_to_num(0, 0, 0), [sorted(set(BASE)).index(b) for b in BASE]); print(f'turned rule: axes of {len(set(BASE))} births from {16 * AX} lives of 64 looks each ; {TURN_.size} numbers a brain beside {th.shape[1]} links ; {time.time() - t_:.0f} s', flush=True); del X, a, LP, V, R, mk, hd, DT, FE, FT, last_, adv, al, Z_
PAUSES = pauses() if FARS else None; FAR = torch.full((M,), V_('FAR0', 2.), device=DEV); EASE, ASK, GOT = torch.full((M, 5), V_('EASE0', 2.), device=DEV), torch.zeros(M, 5, device=DEV), torch.zeros(M, 5, device=DEV)
BARE = 0      # BARE=1 (na, 11:30): after FADE of the rounds everybody moves, and from then on lives in the houses just as they stand on the day of the test: the law and nothing else (how often food moves, how fast the belly empties: the common numbers ; no glass but at a move ; no pause chosen by a parent ; hurt as it is, belly .5 when a glass falls)
if V_('BARE', 0): BARE = len(HM.Move.HOUSES.split(',')); HM.Move.HOUSES += ',' + ','.join(x.split('/')[0] for x in HM.Move.HOUSES.split(',')); assert FADE
OWN = os.environ.get('OWN', '')      # OWN='n1;p3;q8;n1;n1,p3,q8,n1q6;..;*' (11:42): brain by brain, the laws of the houses it may live in (*: all of them) ; empty: all, for all
laws_ = [x.split('/')[0] for x in HM.Move.HOUSES.split(',')][:BARE or None]; mine_ = [[i for i, l_ in enumerate(laws_) if q_ == '*' or l_ in q_.split(',')] for q_ in (OWN.split(';') if OWN else ['*'] * M)]; assert len(mine_) == M and all(mine_), (len(mine_), M, laws_); OWNN = torch.tensor([len(x) for x in mine_], device=DEV); OWNT = torch.tensor([x + [0] * (int(OWNN.max()) - len(x)) for x in mine_], device=DEV)
def which():
    b_ = torch.arange(n, device=DEV) // N; h_ = OWNT[b_, (torch.rand(n, generator=g, device=DEV) * OWNN[b_]).long()] if OWN or BARE else w.ri(len(w.table), n); return h_ + BARE if BARE and FORM[0] else h_
torch.set_default_device('cuda'); me = OC.Being(J, OP, E.named(th), M, N, DEV, SEED + k0); me.ear = Em.Ear(n, me.dev, raw=True, lamp='hers'); ix = torch.arange(n, device=DEV); EQ = V_('EQ', 1); w = Even(n, g, False); w.floor, w.harm, w.room, w.wide = .2, V_('HARM', 1.), 'ㅸ', 1; w.store = torch.full((n,), .5, device=DEV); w.num[:, 7] = 0.; w.num[:, 11] = 0.
if MUMBLE:
    speak0, voice0 = me.ear.speak, me.ear.voice
    def speak(core, a, gain, g_=None, on=None, hush=None, u=None, z=None): u = torch.rand(n, generator=g_, device=DEV); me.ear.bab = w.rl & w.under.any(1) & (torch.rand(n, generator=g_, device=DEV) < MUMBLE); me.ear.lot = torch.randint(0, 3, (n,), generator=g_, device=DEV); return speak0(core, a, gain, g_, on, hush, torch.where(me.ear.bab, -1., u), z)
    def voice(z): lg = me.ear.lg; me.ear.lg = torch.where(me.ear.bab[:, None], 9. * torch.nn.functional.one_hot(me.ear.lot, 4).to(lg.dtype), lg); y = voice0(z); me.ear.lg = lg; return y
    me.ear.speak, me.ear.voice = speak, voice
for _ in range(128): me.look([(ix, w)])      # at home without a glass: she touches the three things and hears their names
due_in = torch.randint(1, DWELL // 64 + 1, (n,), generator=g, device=DEV) * 64; w.moves(torch.ones(n, dtype=torch.bool, device=DEV), which()); G = 40; GAP = torch.full((n, G), -1, dtype=torch.long, device=DEV); FIRST, known, seen = torch.full((n, G), -1, dtype=torch.int8, device=DEV), torch.zeros(n, dtype=torch.bool, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV); BOOK = []; LAW = {0: -1, 1: 0, 3: 1, 4: 2}
def born_anew(m):      # these lives begin again: newborn memory, ear and belly
    q = lambda x, b: torch.where(m.view(-1, *[1] * (x.dim() - 1)), b, x); me.st = tuple(torch.where(m.view(M, N, *[1] * (x.dim() - 2)), b, x) for x, b in zip(me.st, J.fresh(M, N, opts=OP))); me.felt, me.own, me.gain = q(me.felt, torch.zeros_like(me.felt)), q(me.own, torch.zeros_like(me.own)), q(me.gain, torch.zeros_like(me.gain)); e = Em.Ear(n, me.dev, raw=True, lamp='hers').keep(); me.ear.back({k: q(v, e[k]) for k, v in me.ear.keep().items()}); w.store = q(w.store, torch.full_like(w.store, .5))
def goes(t):      # whose time is up moves to another house by lot
    global due_in, FIRST, known, GAP; due_in = due_in - 64; d = due_in <= 0
    if bool(d.any()):
        c_ = d & ~w.rl; BOOK.append((ix[c_] // N, w.num[c_, 0].long(), FIRST[c_], w.shuts[c_], w.opens[c_], GAP[c_].clone(), w.stood[c_].float(), w.quick[c_].clone(), w.gapat[c_].clone()))      # only hands that are their own
        if t == 0: born_anew(d & (torch.rand(n, generator=g, device=DEV) < 1. / REBORN * T / 64))
        w.moves(d, which()); w.since = torch.where(d, 10 ** 6, w.since); w.hold = torch.where(d, 0, w.hold); GAP = torch.where(d[:, None], torch.full_like(GAP, -1), GAP); due_in = torch.where(d, DWELL, due_in); FIRST = torch.where(d[:, None], torch.full_like(FIRST, -1), FIRST); known = known & ~d
def live():
    global known; goes(0); st0, last0, rows, S = KE.pack([x.clone() for x in me.st]), me.st[2].clone(), [], torch.zeros(4, n, device=DEV); o0 = w.opens.clone()
    for t in range(T):
        if t and t % 64 == 0: goes(t)
        cov, sh, sb = w.under.any(1), w.shuts.clone(), w.since.clone(); L = me.look([(ix, w)]); a = L.a; slid = cov & (a < K) & (w.met < 0); j = (sh - 1).clamp(0, G - 1); new = known & cov & (FIRST[ix, j] < 0) & (sh <= G); FIRST[ix, j] = torch.where(new, torch.where(slid, 0, torch.where(a == K, 1, 2)).to(torch.int8), FIRST[ix, j]); GAP[ix, j] = torch.where(new, sb, GAP[ix, j]); known = (known | slid) & cov & (w.shuts == sh) & w.under.any(1)
        S[0] += I.whole(w.store).float() / T; S[1] += (L.r > 0).float() / T; S[2] += L.say / T; S[3] += cov.float() / T; rows.append(torch.cat([L.x, torch.stack([a.float(), L.r, L.sav, L.lpa, L.v], 1), L.lg - L.own_lg], 1))
    q = torch.stack(rows).view(T, M, N, 60).permute(1, 0, 2, 3); c = lambda x: x.contiguous(); return c(q[..., :51]), c(q[..., 51].to(torch.uint8)), c(q[..., 52]), c(q[..., 53]), c(q[..., 54]), c(q[..., 55]), c(q[..., 56:60]), st0, last0, S.view(4, M, N).mean(2)
SAID = {}
def learn(X, a, r, sav, lp, v, pl, st0, last0):
    r[:, -1] = v[:, -1] / 10; mk, one = torch.ones_like(a), torch.ones_like(r); adv = E.gae(r, v, mk, GAM, LAMB, one); mu, sd = adv.mean((1, 2), keepdim=True), adv.flatten(1).std(1)[:, None, None]; SAID['spread'] = sd.view(M).tolist(); last = torch.zeros(M, T, N, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last[:, 0] = last0[..., :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(one, opts); Z = [X, a, lp, ((adv - mu) / (sd + 1e-6)).contiguous(), (adv + v).contiguous(), sav, mk, torch.full_like(a, hand), last, EL, EW]; st = {k: x.contiguous() for k, x in st0.items()}; ln = 0.
    if 'checked' not in SAID: check(X, a, lp, pl, st0, last0)
    for _ in range(EP):
        for i in torch.randperm(N, generator=g, device=DEV).split(PART):
            d = E.push(th, *[x.index_select(2, i).contiguous() for x in Z], opts, cnt=torch.full((M,), float(T * len(i)), device=DEV), nofeel=torch.zeros(M, dtype=torch.bool, device=DEV), start={k: x.index_select(1, i).contiguous() for k, x in st.items()}, pull=pl.index_select(2, i).contiguous()); ln = ln + d.square().sum(1).sqrt(); opt.step(th, d, RATE) if TURN_ is None else TURN_.step(th, d, torch.full((M, 1), RATE * TURNX, device=DEV))
    SAID['push'] = (ln / (EP * len(torch.arange(N).split(PART)))).tolist()
def check(X, a, lp, pl, st0, last0, b=4):      # is the mind that is learnt from the mind that lived?  the chance of every act, lived, and lived over again from the memory it began with, links unmoved ; once with the look before the stretch, once without it, as the engine has it
    SAID['checked'] = 1; s0 = {k: x[:, :b] for k, x in st0.items()}; say = []
    for has in (1., 0.):
        st = J.fresh(M, b, opts=OP); st = (s0['h'], torch.cat([s0['S'], s0['S2']], 2), last0[:, :b] * has, st[3], s0['bank'], s0['lately'], s0['leads'].view(M, b, 4, 4)); e = torch.zeros(T, M, b, device=DEV)
        for t in range(T): x = X[:, t, :b]; lg, _, _, st = J.beat(E.named(th), x[..., :24].reshape(M, b, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, OP); e[t] = ((lg.reshape(M, b, A) + pl[:, t, :b]).log_softmax(2).gather(2, a[:, t, :b].long()[..., None])[..., 0] - lp[:, t, :b]).abs()
        say.append(f'{float(e.max()):.1e} largest, {float(e.mean()):.1e} mean, {float((e > .1).float().mean()):.3f} of looks over .1')
    print('lived over again from the memory it began with, difference in the chance of an act (log): with the look before', say[0], '| without it, as the engine learns', say[1], flush=True)
def first():      # FIRST, birth by birth: at the first glass, and at the 5th to 12th less the first of the same lives, the laws of the hand weighed alike
    out = []; b_, l_, f_, s_, o_, g_, st_, qk_, ga_ = (torch.cat(x) for x in zip(*BOOK)); past = torch.arange(40, device=st_.device)[None] < s_[:, None] - 1; SAID['stood'] = [' '.join(f"{'npqro'[law]} " + '>'.join('%.0f' % float((st_[q][:, lo:hi] * z_).sum() / z_.sum().clamp(min=1)) for lo, hi in ((0, 2), (4, 12)) for z_ in ((torch.arange(lo, hi, device=st_.device)[None] < s_[q][:, None] - 1).float(),)) for law in sorted(set(l_.tolist())) for q in ((b_ == m) & (l_ == law),)) for m in range(M)]; BINS = ((0, 2), (3, 8), (9, 20), (21, 60), (61, 10 ** 5)); tell = []
    for m in range(M):      # right after how long?  looks between the last glass that opened and her first act at the next: right less the chance to do just that in the other houses, the laws alike ; and how many
        row = []
        for lo, hi in BINS:
            v, c_ = [], 0
            for law, cls in LAW.items():
                if cls < 0: continue
                q1, q0 = (b_ == m) & (l_ == law), (b_ == m) & (l_ != law); z1, z0 = (g_[q1] >= lo) & (g_[q1] <= hi) & (f_[q1] >= 0), (g_[q0] >= lo) & (g_[q0] <= hi) & (f_[q0] >= 0); c_ += int(z1.sum()); v.append(float((f_[q1][z1] == cls).float().mean() - (f_[q0][z0] == cls).float().mean()) if z1.sum() > 9 and z0.sum() > 9 else float('nan'))
            row.append((sum(v) / max(1, len(v)), c_))
        tell.append(row)
        if PACED:      # is she still right after pauses about as long as FAR?
            if FARS: continue
            if PATIENT:      # houses of any law: done without a detour (within two looks of the shortest way) after pauses about as long as FAR
                h_ = float(FAR[m]); z1 = (b_ == m)[:, None] & past & (ga_ >= h_ / 2) & (ga_ <= 2 * h_ + 6); r_ = float(qk_[z1].mean()) if z1.sum() > 40 else .5; FAR[m] = min(64., max(2., h_ * (1.25 if r_ > .6 else .8 if r_ < .4 else 1.))); continue
            h_ = float(FAR[m]); q1 = b_ == m; z1 = (g_[q1] >= h_ / 2) & (g_[q1] <= 2 * h_ + 6) & (f_[q1] >= 0); want = torch.tensor([LAW.get(int(x), -1) for x in l_[q1].tolist()], device=f_.device); r_ = float((f_[q1] == want[:, None]).float()[z1].mean()) if z1.sum() > 40 else .5; FAR[m] = min(64., max(2., h_ * (1.25 if r_ > .6 else .8 if r_ < .4 else 1.)))
    SAID['gaps'] = tell
    if PATIENT: SAID['quick'] = [' '.join('%.2f(%d)' % ((lambda z: (float(qk_[z].mean()) if z.sum() else float('nan'), int(z.sum())))((b_ == m)[:, None] & past & (ga_ >= lo) & (ga_ <= hi))) for lo, hi in BINS) for m in range(M)]
    for m in range(M):
        A1, A5, D5, OP_ = [], [], [], []
        for law, cls in LAW.items():
            q = (b_ == m) & (l_ == law)
            if cls < 0 or q.sum() < 20: continue
            F = f_[q]; ok, met = (F == cls).float(), (F >= 0).float(); late = met[:, 4:12].sum(1); has = (late > 0) & (met[:, 0] > 0); A1.append(ok[:, 0].sum() / met[:, 0].sum().clamp(min=1)); r5 = (ok[:, 4:12].sum(1) / late.clamp(min=1))[has]; A5.append(r5.mean() if has.any() else torch.tensor(float('nan'))); D5.append((r5 - ok[has, 0]).mean() if has.any() else torch.tensor(float('nan'))); OP_.append(o_[q].sum() / s_[q].sum().clamp(min=1))
        share = {}
        for law in (3, 4):
            q = (b_ == m) & (l_ == law); F = f_[q][:, 1:20]; met = (F >= 0).sum(1); has = met > 0; share[law] = [float(((F == c).sum(1) / met.clamp(min=1))[has].mean()) if has.any() else float('nan') for c in (1, 2)]
        out.append((*([float(x) for x in y] for y in (A1, A5, D5, OP_)), .5 * (share[3][0] - share[4][0]) + .5 * (share[4][1] - share[3][1]), share))
    BOOK.clear(); return out
f2 = lambda x: ' '.join('%.2f' % v for v in x); mean = lambda x: sum(x) / max(1, len(x)); print(time.strftime('%F %T'), f'{NAME}: {N} lives a birth, {T} looks a round, a house {DWELL} looks, one move in {REBORN} a new life | {EP} x {-(-N // PART)} pushes of {PART} lives a round, rate {RATE:g}, look-ahead {GAM} {LAMB} | MOVE', os.environ.get('MOVE', ''), '| LOAD', os.environ.get('LOAD', ''), '| dice', SEED, '| from round', k0, flush=True)
save = lambda k: (torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{HERE}many/{NAME}_{k}.pt'))
for k in range(k0 + 1, ROUNDS + 1):
    LOUD[0], FORM[0] = (max(0., 1 - (k - 1) / (FADE * ROUNDS)), k > FADE * ROUNDS) if FADE else (1., False)
    if BARE and FORM[0] and not SAID.get('bare'): SAID['bare'] = 1; save('before_bare'); due_in[:] = 0; w.harm, EQB = 1., .5; print(time.strftime('%T'), 'from round', k, 'on the houses are as on the day of the test', flush=True)
    FAR.copy_(torch.tensor([x[(k - 1) % len(x)] for x in PAUSES], device=DEV)) if FARS else None; t1 = time.time(); Z = live(); t2 = time.time(); SAID.update(did=longer()) if PATIENT else None; learn(*Z[:-1]); S = Z[-1]; t3 = time.time()
    if k % V_('SAYS_', 2) == 0 or k <= 2:
        F_ = first() if BOOK else []
        for m, b in enumerate(BIRTHS): x = F_[m] if F_ else ([], [], [], [], float('nan'), {}); print(f"{time.strftime('%T')} round {k:3d} {b:6s} whole {float(S[0, m]):.3f} meals {float(S[1, m]):.3f} words {float(S[2, m]):.2f} covered {float(S[3, m]):.2f} | FIRST at glass 1 {mean(x[0]):.2f} ({f2(x[0])}), 5-12 {mean(x[1]):.2f} ({f2(x[1])}), more than at the first {mean(x[2]):+.3f} | TELLS {x[4]:+.3f} | opened {f2(x[3])}" + (f" | after 0-2 3-8 9-20 21-60 more looks {' '.join('%+.2f' % v for v, c in SAID['gaps'][m])} ({' '.join(str(c) for v, c in SAID['gaps'][m])})" + (f' pause {float(FAR[m]):.0f}' if PACED else '') + (f', led elsewhere at {float(w.strayed / w.paused.clamp(min=1e-6)):.2f} of its looks' if STRAY and m == 0 else '') if 'gaps' in SAID else '') + (f" | a glass stands, first two > 5th to 12th: {SAID['stood'][m]}" if 'stood' in SAID else '') + (f" | without a detour, after 0-2 3-8 9-20 21-60 more looks: {SAID['quick'][m]}" if 'quick' in SAID else '') + (' | asked up to ' + ' '.join(f"{'npqro'[k_]}{int(EASE[m, k_])}({float(SAID['did'][m, k_]):.2f})" for k_ in sorted((set(w.table[:, 0].long().tolist()) | set(w.table[:, 2].long().tolist())) - {-1})) + f', heard {LOUD[0]:.2f}' if PATIENT and 'did' in SAID else '') + f" | surprise {SAID['spread'][m]:.2f} push {SAID['push'][m]:.2f} way {float((th - W0)[m].norm()):.2f}" + (f' | lived {t2 - t1:.0f} s, learnt {t3 - t2:.0f} s, card {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB' if m == 0 else ''), flush=True)
    end = time.time() - t0 > MIN * 60 or k == ROUNDS
    if k in KEEP or end: save(k)
    if k % 5 == 0 or end: torch.save(dict(th=th, W0=W0, round=k, adam={a_: v_ for a_, v_ in vars(opt).items() if torch.is_tensor(v_)}), f'{HERE}many/{NAME}_now.part'); os.replace(f'{HERE}many/{NAME}_now.part', f'{HERE}many/{NAME}_now.pt')
    if end: break
print(time.strftime('%F %T'), 'END', NAME, 'after round', k, f'{time.time() - t0:.0f} s | broken pushes {int(opt.bad.sum())}', flush=True)
