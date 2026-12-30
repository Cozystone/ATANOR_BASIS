"""gap_home.py (12-30 11:36, seat na, for the lead): MY OWN COUNT OF LIFE'S TWO SCHOOLS, home7 and home8.  Both had the same homes and as many looks ; in home8 the parent covered the food again when the child could only just bring back how it is opened, in home7 at fixed times.  Life's count (one name): after 96 looks of eating .10 against .50.
  Two groups.  The k-th life of G and the k-th of H are one and the same life until the first glass (memory, home, food, names).  In G (house r2) the glass gives way to a hand that lies still twice, in H (house o2) to one that goes to the others twice.
  Eight rounds, the hand led: both do both, twice each, in every round, and eat as often.  ORDER=lot: in every round it is drawn (the same lot for the k-th of G and of H) whether what works comes first or last, so that 'the last thing done' says nothing.  ORDER=last: what works always comes last (as in life's count ; whoever merely does the last thing before the meal once more is counted there too).
  Then nothing is covered for 24 48 96 looks, her hand led: by lot | eats only | eats, and at one look in eight, by lot, something else (a rest or another thing) | her own hand.
  Or (11:39, life's and my doubt: is it only a habit laid upon WHAT is food ?) the food becomes another thing, the same for both twins, she eats it eight looks long, and the glass falls over that one: the law of the house is as it was.
  Then a glass over the food, belly a half, her hand slides off once, and: what would she do next (chances) ?   count = half of [rests more in G than in H] + half of [goes to the others more in H than in G].   1: she goes by what has opened it here ; 0: she does not.
  Where does it lie: just before that question one part of what she holds is exchanged between the k-th of G and the k-th of H.  Where it lies, there it goes along: the count turns round.  (Exchanged, not emptied: an emptied mind is one she has never had.)
  python gap_home.py BRAIN[,BRAIN..] LIVES SEED     brains: 4283 (birth) | FILE#row@birth     env CARD=1 ORDER=lot|last"""
import os, sys, time; AV = sys.argv[1:]; BR, N, SEED = AV[0].split(','), int(AV[1]), int(AV[2]); CARD = os.environ.get('CARD') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['MOVE'] = 'HOUSES=r2/e0/g1/d.03/c1,o2/e0/g1/d.03/c1'; os.environ['LOAD'] = os.environ.get('LOAD', 'SHARE=0 LONG=60 ONCE=0 BUSY=4 FELT=1 SEEN=.5')
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'na_check/rooms_1054', HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 2))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em)
assert 'rooms_1054' in HM.__file__ and 'rooms_1054' in HL.__file__; OP, K, t0, DEV = 1901858568, I.K, time.time(), I.DEV; HL.Load.RAW = True; KEPT = {}; ORDER = os.environ.get('ORDER', 'lot')
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M = len(BR); n = 2 * N; T = M * n; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}; me = OC.Being(J, OP, links, M, n, DEV, SEED); me.ear = Em.Ear(T, me.dev, raw=True, lamp='hers')
g = torch.Generator(device=DEV).manual_seed(SEED); gl = torch.Generator(device=DEV).manual_seed(SEED + 31); ix = torch.arange(T, device=DEV); grp = (ix % n) // N; pair = lambda x: x.repeat(2 * M, *[1] * (x.dim() - 1))      # N drawn numbers -> the same for the k-th of G and of H, and for every brain
w = HM.Move(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.store = torch.full((T,), .5, device=DEV); w.num[:, 7] = 0.; w.num[:, 11] = 0.; RE, FO, OT = 0, 1, 2; led = [None]
def lead(ix_, w_, L):
    if led[0] is None: return
    k, u = led[0]; fd = w_.role.argmin(1); at = (w_.o == fd[:, None]).float().argmax(1); L.a[:] = torch.where(k == FO, at, torch.where(k == RE, K, (at + 1 + u) % K))
me.before = lead
def twins(skip=()):      # the k-th of H becomes the k-th of G: memory, ear, belly, home
    f = lambda x: torch.cat([x.view(M, n, *x.shape[1:])[:, :N]] * 2, 1).reshape(x.shape).clone()
    me.st = tuple(torch.cat([x[:, :N]] * 2, 1).clone() for x in me.st); me.felt, me.own, me.gain = f(me.felt), f(me.own), f(me.gain); [setattr(me.ear, k, f(getattr(me.ear, k))) for k in me.ear.MIND]
    [setattr(w, k, f(v)) for k, v in vars(w).items() if torch.is_tensor(v) and v.dim() and v.shape[0] == T and k not in ('i',) + tuple(skip)]
def snap(): return me.keep(), {k: v.clone() for k, v in vars(w).items() if torch.is_tensor(v)}, g.get_state()
def back(z): me.back(z[0]); [setattr(w, k, v.clone()) for k, v in z[1].items()]; g.set_state(z[2])
def look(k=None, u=None): led[0] = None if k is None else (k, u); L = me.look([(ix, w)]); led[0] = None; return L
def two(): return pair(torch.randint(0, 2, (N,), generator=gl, device=DEV))
PARTS = {'the thought': (0,), 'two old sheets': (1,), 'last scene, led to': (2, 3), 'sixteen sheets': (4, 5), 'all of it': None}; sw = (torch.arange(n, device=DEV) + N) % n
def ask(part=None):
    z = snap(); u = two()
    if part: js = PARTS[part] or range(len(me.st)); me.st = tuple(x[:, sw].clone() if j in js else x for j, x in enumerate(me.st))
    fd = w.role.argmin(1); w.under = torch.arange(3, device=DEV)[None] == fd[:, None]; w.left[:] = 60; w.store[:] = .5; w.stage[:] = 0; w.did[:] = 0; look(torch.full((T,), FO, device=DEV), u); assert bool((w.met < 0).all()), 'every hand must slide'
    w.store[:] = .5; L = look(); p = L.lp.exp(); at = (w.o == fd[:, None]).float().argmax(1); rest, food = p[:, K], p[ix, at]; back(z); r, o = rest.view(M, 2, N), (1 - rest - food).view(M, 2, N); d = .5 * (r[:, 0] - r[:, 1]) + .5 * (o[:, 1] - o[:, 0]); return d.cpu()
for _ in range(96): look()      # at home without a glass, her own life
twins(); w.moves(torch.ones(T, dtype=torch.bool, device=DEV), grp); w.num[:, 11] = 0.; w.store[:] = .5; twins(('house', 'num'))
for _ in range(16): look()      # looks about in the new house
twins(('house', 'num')); assert bool((w.house == grp).all()); w.num = w.table[w.house].clone(); fd = w.role.argmin(1); w.under = torch.arange(3, device=DEV)[None] == fd[:, None]; w.left[:] = 60; w.shuts = torch.ones_like(w.shuts); w.stage[:] = 0; w.did[:] = 0; w.store[:] = .5
SAID = {}; wrong = 0; works = torch.where(grp == 0, RE, OT); fails = torch.where(grp == 0, OT, RE); EAT = torch.full((T,), FO, device=DEV); SAID['before'] = ask(); meals = torch.zeros(T, device=DEV)
for r in range(8):
    late = pair(torch.rand(N, generator=gl, device=DEV) < (.5 if ORDER == 'lot' else 2.)); a, b = torch.where(late, fails, works), torch.where(late, works, fails)
    for t, k in enumerate((EAT, a, a, EAT, b, b, EAT)):
        if t == 6: k = EAT
        look(k, two()); met = w.met >= 0; open_ = torch.where(late, torch.full_like(late, t == 6), torch.full_like(late, t == 3)); isf = k == FO; wrong += int((isf & (met != open_)).sum()); meals += isf & met
    w.store[:] = .5
    if r + 1 in (1, 4, 8): SAID[f'round {r + 1}'] = ask()
assert bool((meals == 8).all()) or wrong, meals.unique()
w.num[:, 11] = 0.; w.under[:] = False; w.stage[:] = 0; w.did[:] = 0; z8 = snap(); LATER = (24, 48, 96); WAYS = ('lot', 'eats', 'eats, 1 in 8 else', 'own'); [SAID.__setitem__(('now', p), ask(p)) for p in PARTS]
for how in WAYS:
    back(z8); gl.manual_seed(SEED + 77)
    for t in range(max(LATER)):
        u = pair(torch.randint(0, 4, (N,), generator=gl, device=DEV)); e8 = pair(torch.rand(N, generator=gl, device=DEV) < 1 / 8); v = two(); k = {'lot': torch.where(u == 3, RE, torch.where(u == 2, OT, FO)), 'eats': EAT, 'eats, 1 in 8 else': torch.where(e8, torch.where(u % 2 == 0, RE, OT), EAT), 'own': None}[how]; look(k, v)
        if t + 1 in LATER: SAID[how, t + 1] = ask(); (how in ('lot', 'eats') and t + 1 in (24, 96)) and [SAID.__setitem__((how, t + 1, p), ask(p)) for p in PARTS]
back(z8); gl.manual_seed(SEED + 78)
for t in range(8): look(EAT, two())
SAID['same food'] = ask(); back(z8); gl.manual_seed(SEED + 78); fd = w.role.argmin(1); nw = (fd + 1 + two()) % 3; ro = w.role.clone(); ro[ix, fd], ro[ix, nw] = w.role[ix, nw], w.role[ix, fd]; w.role = ro; assert bool((w.role.argmin(1) == nw).all())
for t in range(8): look(EAT, two())
SAID['new food'] = ask(); ate_new = float((w.met == nw).float().mean())
torch.set_default_device('cpu'); m = lambda k, b: float(SAID[k][b].mean()); f = lambda ks, b: ' '.join('%+.2f' % m(k, b) for k in ks); name = lambda b: ('birth ' + BR[b] if '#' not in BR[b] else BR[b].split('/')[-1].replace('.pt', ''))
if os.environ.get('OUT'): torch.save(dict(brains=BR, said=SAID, order=ORDER, seed=SEED), os.environ['OUT'])
print(time.strftime('%F %T'), f'| {N} twins a brain | dice {SEED} | order of what works and what does not: {ORDER} | did not go as led {wrong} | {os.environ["LOAD"]} | noise of a count {max(float(SAID[k][b].std()) for k in SAID for b in range(M)) / N ** .5:.3f} at most | {time.time() - t0:.0f} s')
print('brain                 | before, after 1 4 8 rounds || then nothing covered for 24 48 96 looks, her hand: ' + ' | '.join(WAYS) + f' || eight looks of eating: the same food, another food (eaten {ate_new:.2f})')
for b in range(M): print(f"{name(b):22s}| " + f(('before', 'round 1', 'round 4', 'round 8'), b) + ' || ' + ' | '.join(f([(h, t) for t in LATER], b) for h in WAYS) + ' || ' + f(('same food', 'new food'), b))
print('exchanged between the twins just before the question: ' + ', '.join(PARTS) + '   (her own first)')
for lab, own, ks in [('right after the rounds', 'round 8', [('now', p) for p in PARTS])] + [(f'{h}, {t} looks', (h, t), [(h, t, p) for p in PARTS]) for h in ('lot', 'eats') for t in (24, 96)]:
    print('  ' + lab)
    for b in range(M): print(f'    {name(b):20s} {m(own, b):+.2f} | ' + f(ks, b), flush=True)
