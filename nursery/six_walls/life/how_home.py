"""how_home.py (12-30 10:15, seat life): DOES SHE CARRY FROM GLASS TO GLASS HOW IT GOES IN THIS HOUSE?  The lead's ruler (night/calm/how_read.py) in the home, where belly, mouth, ear and hand hang together.  Frozen links ; the processor, or CARD=1.
  python how_home.py BRAIN[,BRAIN..] LIVES HOUSES STAY SEED       brains as in na_check/walk_homes.py: 4283 (birth) | FILE#row@birth ; MOVE='HOUSES=p3/..,r2/..,o2/..' ; LOAD ; KIND=0,1,.. one a brain: quick numbers of the hand (hand_habit.py) ; OUT=file.pt
  A glass falls, her hand slides off it for the first time: the CHANCES of what she does next are written down (again | rests | goes to another thing), not the act itself.  When a glass falls every belly is one half.
  right      the chance of what this house asks for, every law weighed alike: at the first glass of a house, at the 5th to 12th, and the second less the first of the same lives (any habit: 0)
  TELLS      half of [rests: in resting houses less in houses that ask for another thing] and half of [another: the other way round], glasses 2 to 20.  In both kinds the covered thing gives just as little.  Any habit, and whoever only knows what fed: 0 ; whoever does again what last worked: 1
  yoked      the same brain in the same houses, but its glasses open by the clock: the k-th after as many looks as the k-th of its sister stood, whatever it does (the old design of Seligman and Maier 1967, brought here by the lead).  It eats as well and as badly, and nothing it does opens anything.
  HOW        TELLS less TELLS of the yoked twin: what it has by its own doing"""
import os, sys, time; AV = sys.argv[1:]; BR, N, HN, STAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:5]); CARD = os.environ.get('CARD') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, hand_habit as Hb, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, DEV, G = 1901858568, I.K, time.time(), I.DEV, 40; HL.Load.RAW = True; KEPT = {}
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
class Two(HM.Move):      # the second half of every brain's lives is yoked to the first
    def start(s): super().start(); s.yoke = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.sister = s.i.clone()
    def done(s, ok, thing, last): return super().done(ok & ~s.yoke, thing, last)
    def step(s, a):
        b = s.shuts.clone(); out = super().step(a); s.store = torch.where(s.shuts > b, torch.full_like(s.store, .5), s.store); j, fd = (s.shuts - 1).clamp(0, G - 1), s.role.argmin(1); own, stood = s.own[s.sister], s.stood[s.sister]
        k = torch.where((own[s.i, j] > 0) | (s.shuts[s.sister] > s.shuts), j, (own * (torch.arange(G, device=DEV)[None] + 1)).amax(1) - 1); wait = torch.where((k >= 0) & (own[s.i, k.clamp(min=0)] > 0), stood[s.i, k.clamp(min=0)], 999)      # as long as the same glass of its sister stood ; if she has not got so far, as her last one ; if she never opened it: never
        op = s.yoke & s.under[s.i, fd] & (s.stood[s.i, j] >= wait); s.under = s.under & ~op[:, None]; return out
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = (x[:-1] if x.endswith('n') and not x.endswith('homen') else x).split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M = len(BR); n = 2 * N; T = M * n; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}; me = OC.Being(J, OP, links, M, n, DEV, SEED); me.ear = Em.Ear(T, me.dev, raw=True, lamp='hers'); g = torch.Generator(device=DEV).manual_seed(SEED); ix = torch.arange(T, device=DEV); KIND = [int(x) for x in os.environ.get('KIND', ','.join('0' * M)).split(',')]; me.habit = Hb.Habit(T, me.dev, torch.tensor(KIND, device=DEV).repeat_interleave(n), float(os.environ.get('HSTEP', .05))) if any(KIND) else None
w = Two(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.store = torch.full((T,), .5, device=DEV); w.num[:, 7] = 0.; w.num[:, 11] = 0.; w.yoke = ix % n >= N; w.sister = torch.where(w.yoke, ix - N, ix); L = me.look([(ix, w)])
for _ in range(int(os.environ.get('WARM', 200))): L = me.look([(ix, w)])
m, OUT = len(w.table), []
for h_ in range(HN):
    r = torch.rand(N, m, generator=g, device=DEV); h = r.argmax(1).repeat(2 * M); w.moves(torch.ones(T, dtype=torch.bool, device=DEV), h); P = torch.full((T, G, 3), float('nan'), device=DEV); slid, wh = torch.zeros(T, dtype=torch.bool, device=DEV), 0.      # the same houses for every brain, and for the twins
    for t in range(STAY):
        sh, a0 = w.shuts.clone(), L.a; L = me.look([(ix, w)]); p = L.lp.exp(); j = (sh - 1).clamp(0, G - 1); ask = slid & (sh > 0) & (sh <= G) & P[ix, j, 0].isnan(); again, rest = p[ix, a0.clamp(max=K - 1)], p[:, K]; P[ix, j] = torch.where(ask[:, None], torch.stack([again, rest, 1 - again - rest], 1), P[ix, j]); slid = (L.a < K) & (w.met < 0) & w.under.any(1) & (w.shuts == sh); wh = wh + I.whole(w.store).float() / STAY
    OUT.append({k: v.cpu() for k, v in dict(P=P, law=w.table[h, 0].long(), whole=wh, own=w.own, stood=w.stood, shuts=w.shuts, opens=w.opens).items()}); print(f"{time.strftime('%T')} house {h_ + 1} of {HN}, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
if os.environ.get('OUT'): torch.save(dict(brains=BR, kind=KIND, lives=N, stay=STAY, seed=SEED, out=OUT), os.environ['OUT'])
torch.set_default_device('cpu'); PH = {1: 0, 3: 1, 4: 2}; av = lambda x: x[~x.isnan()]; ms = lambda x: (float(x.mean()), float(x.var() / max(1, len(x))) if len(x) > 1 else float('nan')) if len(x) else (float('nan'),) * 2
def life(P, lo, hi, c): x = P[:, lo:hi, c]; ok = ~x.isnan(); return torch.where(ok.any(1), torch.nan_to_num(x).sum(1) / ok.sum(1).clamp(min=1), float('nan'))      # one number a life: its mean chance over those glasses
def read(b, yoke):
    r = slice(b * n + yoke * N, b * n + yoke * N + N); P, law = torch.cat([o['P'][r] for o in OUT]), torch.cat([o['law'][r] for o in OUT]); laws = [x for x in PH if (law == x).any()]; right = lambda lo, hi: [ms(av(life(P[law == x], lo, hi, PH[x]))) for x in laws]; up = [ms(av(life(P[law == x], 4, 12, PH[x]) - P[law == x][:, 0, PH[x]])) for x in laws]; q = lambda x, c: ms(av(life(P[law == x], 1, 20, c))); mean = lambda z: (sum(x[0] for x in z) / len(z), sum(x[1] for x in z) ** .5 / len(z))
    a_, b_, c_, d_ = (q(3, 1), q(4, 1), q(4, 2), q(3, 2)) if {3, 4} <= set(laws) else ((float('nan'),) * 2,) * 4; return right(0, 1), right(4, 12), mean(up), (.5 * (a_[0] - b_[0]) + .5 * (c_[0] - d_[0]), .5 * sum(x[1] for x in (a_, b_, c_, d_)) ** .5), [ms(av(life(P[law == x], 1, 20, c)))[0] for x in laws for c in range(3)], laws
s2 = lambda z: ' '.join('%.2f' % x for x in z); name = lambda b: (BR[b] if '#' not in BR[b] else BR[b].split('/')[-1].replace('.pt', ''))[-22:] + (f' +{KIND[b]}' if KIND[b] else '')
print(time.strftime('%F %T'), f'| {N} lives and {N} yoked twins a brain, {HN} houses of {STAY} looks | MOVE {os.environ.get("MOVE", "")} | LOAD {os.environ.get("LOAD", "")} | dice {SEED} | {time.time() - t0:.0f} s\nbrain | right at the first glass (law by law) | at the 5th to 12th | more than at the first (+-) | TELLS (+-) | yoked (+-) | HOW (+-) | glasses 2 to 20, chance of again rest another in houses of again ; rest ; another | opened by herself, of the glasses | whole, yoked')
for b in range(M):
    F, S5, up, te, pr, laws = read(b, 0); _, _, uy, ty, _, _ = read(b, 1); m0 = lambda z: sum(x[0] for x in z) / len(z); op = lambda y: sum(float((o['own'][b * n + y * N: b * n + y * N + N] > 0).sum()) for o in OUT) / max(1., sum(float(o['shuts'][b * n + y * N: b * n + y * N + N].sum()) for o in OUT)); wl = lambda y: sum(float(o['whole'][b * n + y * N: b * n + y * N + N].mean()) for o in OUT) / HN
    print(f"{name(b):24s} | {m0(F):.2f} ({s2(x[0] for x in F)}) | {m0(S5):.2f} ({s2(x[0] for x in S5)}) | {up[0]:+.3f} (+-{up[1]:.3f}) | {te[0]:+.3f} (+-{te[1]:.3f}) | {ty[0]:+.3f} (+-{ty[1]:.3f}) | {te[0] - ty[0]:+.3f} (+-{(te[1] ** 2 + ty[1] ** 2) ** .5:.3f}) | {' ; '.join(s2(pr[3 * k:3 * k + 3]) for k in range(len(laws)))} | {op(0):.2f} | {wl(0):.3f} {wl(1):.3f}", flush=True)
