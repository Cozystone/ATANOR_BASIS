"""guided_home.py (12-30 10:20, seat life): DOES SHE KNOW HOW A GLASS IS OPENED HERE?  The lead's guided hand (night/calm/guided.py, his find that yoked twins learn the same as their sisters: twins of one brain have the same habits), in the home, where a glass is not seen and belly, mouth and ear hang along.
  python guided_home.py BRAIN[,BRAIN..] LIVES SEED        brains as in how_home.py: 4283 (birth) | FILE#row@birth ; KIND=0,1,.. quick numbers of the hand ; CARD=1
  Her hand is led, so that nothing but the one thing asked can differ.  Food stands under a glass ; a round is seven looks, and after the meal the glass falls again:
      B   food (slides)  rest rest    food (slides)  other other  food (eats)       D   food (slides)  other other  food (slides)  rest rest    food (eats)
      E   food (eats)    rest rest    food (eats)    other other  food (eats)       F   food (eats)    other other  food (eats)    rest rest    food (eats)       there never was a glass
  In B and D the same acts, slides, meals, small hurts, at the same looks ; what differs is after which two acts it was open.  Then a new glass, belly at a half, her hand is led to the food once and slides: the CHANCES of what she would do next (again, rest, another), and all is put back as it was.
      x against y = half of [rests in x less in y] and half of [another in y less in x]
      KNOWS = [ D against B ] less [ F against E ]      what the slides have told her, less the mere habit of doing the last thing once more.   Every habit, fixed order, belly, clock, memory of what fed: 0.  Who does again what last opened a glass: 1
      WORKED (na, 10:12, na_check/guided_paid.py: closes two holes)  D against B once more, asked at TWO moments that know equally many meals: just after the meal (the last thing done was what works) and just after the next failure (food slides, what does not work twice, food slides: the last thing done was what does not), and the mean of the two.  Every life has lived both, what works and what does not ; the last thing once more is +1 and -1 and falls out by itself, E and F are not needed.   THE count
      led meanwhile: in the 24 looks after the last round the hand is led by lot, the same lot for the k-th life of every cell, or what works could be carried over the time by the HAND (she goes on resting until the next glass) with nothing held in mind
  asked after 1, 2, 4 and 8 rounds ; and after 8 rounds and 8 or 24 looks of a life of her own with nothing covered (does it stay with her)"""
import os, sys, time; AV = sys.argv[1:]; BR, N, SEED = AV[0].split(','), int(AV[1]), int(AV[2]); CARD = os.environ.get('CARD') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['MOVE'] = os.environ.get('MOVE', 'HOUSES=o2/e0/g1/d.05,r2/e0/g1/d.05,p3/e0/g0/s0/d.05'); os.environ['LOAD'] = os.environ.get('LOAD', 'SHARE=0 LONG=60 ONCE=0 BUSY=4')
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, hand_habit as Hb, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, DEV = 1901858568, I.K, time.time(), I.DEV; HL.Load.RAW = True; KEPT = {}
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = (x[:-1] if x.endswith('n') and not x.endswith('homen') else x).split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
FO, RE, OT = 0, 1, 2; CELLS = dict(B=(0, [FO, RE, RE, FO, OT, OT, FO]), D=(1, [FO, OT, OT, FO, RE, RE, FO]), E=(2, [FO, RE, RE, FO, OT, OT, FO]), F=(2, [FO, OT, OT, FO, RE, RE, FO])); C = len(CELLS)
M = len(BR); n = C * N; T = M * n; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}; me = OC.Being(J, OP, links, M, n, DEV, SEED); me.ear = Em.Ear(T, me.dev, raw=True, lamp='hers'); g = torch.Generator(device=DEV).manual_seed(SEED); ix = torch.arange(T, device=DEV); cell = (ix % n) // N; KIND = [int(x) for x in os.environ.get('KIND', ','.join('0' * M)).split(',')]; me.habit = Hb.Habit(T, me.dev, torch.tensor(KIND, device=DEV).repeat_interleave(n), float(os.environ.get('HSTEP', .05))) if any(KIND) else None
w = HM.Move(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; same = lambda x: x.view(M, n, *x.shape[1:])[:1].repeat(M, *[1] * x.dim()).flatten(0, 1); w.store = torch.full((T,), .5, device=DEV); w.num[:, 7] = 0.; w.num[:, 11] = 0.; LED = torch.tensor([c[1] for c in CELLS.values()], device=DEV); glass = cell < 2; led = [None]
def lead(ix_, w_, L):      # her hand is led: what she would have done is not done
    if led[0] is not None: k, fd = led[0], w_.role.argmin(1); two = (w_.o != fd[:, None]).float(); two[:, 0] *= 1; oth = torch.multinomial(two, 1, generator=g)[:, 0]; L.a[:] = torch.where(k == FO, (w_.o == fd[:, None]).float().argmax(1), torch.where(k == RE, K, oth))
me.before = lead
def snap(): return me.keep(), {k: v.clone() for k, v in vars(w).items() if torch.is_tensor(v)}, g.get_state(), me.habit.keep() if me.habit else None
def back(z): me.back(z[0]); [setattr(w, k, v.clone()) for k, v in z[1].items()]; g.set_state(z[2]); me.habit and me.habit.back(z[3])
def ask():      # a new glass, belly a half, one slide, and what would she do ; then all as it was
    z = snap(); fd = w.role.argmin(1); w.under = torch.arange(3, device=DEV)[None] == fd[:, None]; w.left[:] = 60; w.store[:] = .5; w.stage[:] = 0; w.did[:] = 0; led[0] = torch.full((T,), FO, device=DEV); L = me.look([(ix, w)]); assert bool((w.met < 0).all()), 'every hand must slide'; at = L.a.clone(); led[0] = None; w.store[:] = .5; L = me.look([(ix, w)]); p = L.lp.exp(); back(z); return torch.stack([p[ix, at], p[:, K], 1 - p[ix, at] - p[:, K]], 1).view(M, C, N, 3).cpu()
for _ in range(int(os.environ.get('WARM', 200))): me.look([(ix, w)])      # at home without a glass, her own life
h = torch.tensor([c[0] for c in CELLS.values()], device=DEV)[cell]; w.moves(torch.ones(T, dtype=torch.bool, device=DEV), h); w.store[:] = .5
for _ in range(16): w.num[:, 11] = 0.; me.look([(ix, w)])      # looks about in the new house
w.num = w.table[w.house].clone(); fd = w.role.argmin(1); w.under = (torch.arange(3, device=DEV)[None] == fd[:, None]) & glass[:, None]; w.left[:] = 60; w.shuts = glass.long(); w.stage[:] = 0; w.did[:] = 0; w.store[:] = .5; SAID = {}; SAID['0'] = ask(); wrong = 0
ROUND = lambda t: LED[cell, t]
for k in range(8):
    for t in range(7):
        if t == 4 and k in (1, 2, 4): led[0] = None; SAID[f'fail{k}'] = ask()      # k meals had, and what does not work has just failed once more
        led[0] = LED[cell, t]; me.look([(ix, w)]); want = torch.where(glass & (t in (0, 3)), -1, w.role.argmin(1)); wrong += int((w.met[LED[cell, t] == FO] != want[LED[cell, t] == FO]).sum())
    led[0] = None; w.store[:] = .5
    if k + 1 in (1, 2, 4, 8): SAID[str(k + 1)] = ask()
z8 = snap()
for t in range(4): led[0] = ROUND(t); me.look([(ix, w)])
led[0] = None; SAID['fail8'] = ask()
for how in ('8+', 'led8+'):
    back(z8); w.num[:, 11] = 0.; w.under[:] = False; g2 = torch.Generator(device=DEV).manual_seed(SEED + 77)
    for t in range(24):
        u = torch.randint(0, 4, (N,), generator=g2, device=DEV).repeat(C * M); led[0] = torch.where(u == 3, RE, torch.where(u == 2, OT, FO)) if how == 'led8+' else None; me.look([(ix, w)]); led[0] = None
        if t + 1 in (8, 24): SAID[f'{how}{t + 1}'] = ask()
def worked(k): d = .5 * (ag(SAID[k][b_], 1, 0) + ag(SAID['fail' + k][b_], 1, 0)); return float(d.mean()), float(d.std() / len(d) ** .5)
ag = lambda P, x, y: .5 * (P[x, :, 1] - P[y, :, 1]) + .5 * (P[y, :, 2] - P[x, :, 2])      # life by life (the k-th of x beside the k-th of y)
def knows(P): a, b = ag(P, 1, 0), ag(P, 3, 2); d = a - b; return float(d.mean()), float(d.std() / len(d) ** .5), float(a.mean()), float(b.mean())
f = lambda x: ' '.join('%+.2f' % v for v in x); name = lambda b: (BR[b] if '#' not in BR[b] else BR[b].split('/')[-1].replace('.pt', ''))[-22:] + (f' +{KIND[b]}' if KIND[b] else ''); torch.set_default_device('cpu')
if os.environ.get('OUT'): torch.save(dict(brains=BR, kind=KIND, said=SAID), os.environ['OUT'])
f_ = lambda x: ' '.join('%+.2f' % v for v in x); print(time.strftime('%F %T'), f'| WORKED, not what failed (na): after 1 2 4 8 rounds (+- at 4, at 8) | asked just after the meal ; just after the failure | after 8 rounds and 8, 24 looks of her own ; led by lot meanwhile')
for b_ in range(M): W = {k: worked(k) for k in '1248'}; print(f"{(BR[b_].split('/')[-1].replace('.pt', '') if '#' in BR[b_] else BR[b_])[-22:] + (f' +{KIND[b_]}' if KIND[b_] else ''):24s} | {f_(W[k][0] for k in '1248')} (+-{W['4'][1]:.2f} {W['8'][1]:.2f}) | {f_(float(ag(SAID[k][b_], 1, 0).mean()) for k in '1248')} ; {f_(float(ag(SAID['fail' + k][b_], 1, 0).mean()) for k in '1248')} | {f_(float(ag(SAID[k][b_], 1, 0).mean()) for k in ('8+8', '8+24'))} ; {f_(float(ag(SAID[k][b_], 1, 0).mean()) for k in ('led8+8', 'led8+24'))}", flush=True)
print(time.strftime('%F %T'), f'| guided hand at home, {N} lives a cell | dice {SEED} | acts that did not go as led {wrong} | {time.time() - t0:.0f} s\nbrain | KNOWS before any glass, after 1 2 4 8 rounds (+- at 4) ; 8 and then 8, 24 looks of her own | D against B after 1 2 4 8 | the last thing once more (F against E) | after 4, chances of again rest another: B D E F')
for b in range(M): R = {k: knows(v[b]) for k, v in SAID.items()}; p = SAID['4'][b].mean(1); print(f"{name(b):24s} | {R['0'][0]:+.2f} ; {f(R[k][0] for k in '1248')} (+-{R['4'][1]:.2f}) ; {f((R['8+8'][0], R['8+24'][0]))} | {f(R[k][2] for k in '1248')} | {f(R[k][3] for k in '1248')} | " + ' ; '.join(' '.join('%.2f' % float(v) for v in p[c]) for c in range(C)), flush=True)
