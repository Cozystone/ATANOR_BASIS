"""(12-30 11:30: walk_homes.py word for word, but the rooms are exam_rooms2, in which her hand can feel that it has met a glass: LOAD FELT=1, see move_line_body.txt ; with FELT=0 it gives the old numbers to the last digit)  Does she use what THIS house has taught her? (12-30 09:35, seat na ; the ruler of the moving test.)  Seat life's homes (life_home/rooms/home_move.py, not touched), frozen links.
   Two kinds of lives of one brain side by side, the same laws equally often:   kept: a house keeps its law     dealt: the law is dealt anew at every glass
   What is counted is told by walk_read.py: the cost of a glass (looks from the first slip of her hand until she has opened it herself, 60 if she did not), the first hour, the use of the house.
   python walk_homes.py BRAIN[,BRAIN..] LIVES HOUSES STAY SEED      ; MOVE='HOUSES=..' or LIST=file (a closed list, never printed: NAMES=0) ; LOAD the common numbers ; OUT=file.pt ; CARD=1
      a brain: 4283 .. 4286 (birth) | FILE#row@birth[n] as in walk_move.py ; she takes everything along from house to house that she holds in mind"""
import os, sys, time; AV = sys.argv[1:]; BR, N, HN, STAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:5]); CARD = os.environ.get('CARD') == '1'; NAMES = os.environ.get('NAMES', '1') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
if os.environ.get('LIST'): f_, k_ = os.environ['LIST'].rsplit('@', 1); os.environ['MOVE'] = os.environ.get('MOVE', '') + ' HOUSES=' + open(f_, encoding='utf-8').read().split()[int(k_)]; NAMES = False      # LIST=homes_closed.txt@0 : near, 1 mid, 2 far
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'na_check/' + os.environ.get('ROOMS_DIR', 'exam_rooms2'), HERE + 'rooms', HERE]; sys.argv = ['x', '-']      # the houses as they stood at 09:52 (whoever is called comes in every house), kept apart so that the exam does not move while the houses go on being built
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, DEV = int(os.environ.get('OP', 1901858568)), I.K, time.time(), I.DEV; HL.Load.RAW = True; KEPT = {}; G, EQ = 40, os.environ.get('EQ', '1') == '1'
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
class Walk(HM.Move):
    KEEP = HM.Move.KEEP + ('slid1', 'wait1', 'which', 'dealt', 'nxt', 'due')
    def start(s): s.dealt = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.slid1 = s.dealt.clone(); s.wait1 = torch.zeros(s.n, G, dtype=torch.long, device=DEV); s.which = s.wait1 - 1; s.nxt = s.wait1 - 1; s.due = s.wait1[:, 0] - 1; super().start()      # nxt: what her hand does at the look after it has first slid off a glass: 0 lies still, 1 the same thing again, 2 another (ga, 09:59: one who remembers goes by the last house at the first glass of a new one) ; due: the thing it slid off, -1 nothing is due
    def step(s, a):
        i, food = s.i, s.role.argmin(1); was = s.under[i, food]; t_ = s.o[i, a.clamp(max=K - 1)]; j = (s.shuts - 1).clamp(0, G - 1); q_ = (s.due >= 0) & s.under.any(1) & (s.shuts > 0); s.nxt[i, j] = torch.where(q_ & (s.nxt[i, j] < 0), torch.where(a == K, 0, torch.where(t_ == s.due, 1, 2)), s.nxt[i, j]); s.due = torch.where((a < K) & s.under[i, t_] & (s.nxt[i, j] < 0), t_, -1); s.slid1 = s.slid1 | (a < K) & s.under[i, s.o[i, a.clamp(max=K - 1)]]; j = (s.shuts - 1).clamp(0, G - 1); s.wait1[i, j] += (was & s.slid1 & (s.shuts > 0)).long(); b = s.shuts.clone(); out = super().step(a); p = s.shuts > b; s.slid1 = s.slid1 & ~p; s.due = torch.where(p, -1, s.due)
        h = s.ri(len(s.table), s.n); d = p & s.dealt; s.num[:, :4] = torch.where(d[:, None], s.table[h][:, :4], s.num[:, :4]); s.house = torch.where(d, h, s.house); j = (s.shuts - 1).clamp(0, G - 1); s.which[i, j] = torch.where(p & (s.shuts <= G), s.house, s.which[i, j]); s.store = torch.where(p, torch.full_like(s.store, .5), s.store) if EQ else s.store; return out      # EQ (ga, 09:53): when a glass falls every belly is set to one half, kept or dealt: else the belly carries the law of the house (full where insisting opens, hungry where it does not), and a hand without any memory that insists when full and lies down when hungry gets +7
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.rstrip('n').split('#'); r, of = r.split('@'); q = torch.load(f if ':' in f else HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain(of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M = len(BR); n = 2 * N; T = M * n; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}; me = OC.Being(J, OP, links, M, n, DEV, SEED); me.ear = Em.Ear(T, me.dev, raw=True, lamp='hers'); g = torch.Generator(device=DEV).manual_seed(SEED); ix = torch.arange(T, device=DEV); dealt = ix % n >= N; HS = HM.Move.HOUSES.split(','); act = torch.tensor([HM.house(x)[0] + 10 * (HM.house(x)[2] + 1) for x in HS], device=DEV); store = torch.full((T,), .5, device=DEV); last = torch.full((N,), -1, device=DEV)
def enter(h, glass=True):
    w = Walk(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.dealt[:] = dealt; w.live(h); w.store = store.clone()
    if not glass: w.num[:, 7] = 0.
    return w
w = enter(torch.zeros(T, dtype=torch.long, device=DEV), False)
for _ in range(int(os.environ.get('WARM', 400))): me.look([(ix, w)])
store = w.store.float(); OUT = []
for k in range(HN):
    r = torch.rand(N, len(HS), generator=g, device=DEV); r = torch.where(act[None] == last[:, None], r - 1., r) if len(act.unique()) > 1 else r; h = r.argmax(1); last = act[h]; w = enter(h.repeat(2 * M)); W_, S1 = torch.zeros(4, T, device=DEV), torch.zeros(T, device=DEV)      # the same houses for every brain, and for the kept and the dealt
    for t in range(STAY): L = me.look([(ix, w)]); W_[t * 4 // STAY] += I.whole(w.store).float() * 4 / STAY; S1 += L.say / STAY
    store = w.store.float(); OUT.append({x: v.cpu() for x, v in dict(whole=W_, say=S1, wait=w.wait1, stood=w.stood, nxt=w.nxt, which=w.which, own=w.own, shuts=w.shuts, opens=w.opens, house=w.house, hands=w.hands).items()}); print(f"{time.strftime('%T')} house {k + 1} of {HN} lived, {time.time() - t0:.0f} s, card {torch.cuda.max_memory_allocated() / 2 ** 30 if CARD else 0:.2f} GB", file=sys.stderr, flush=True)
assert os.environ.get('OUT'), 'OUT=file.pt'; torch.save(dict(brains=BR, lives=N, stay=STAY, seed=SEED, act=act.cpu() if NAMES else torch.arange(len(HS), device='cpu'), out=OUT), os.environ['OUT'])
print(f"{time.strftime('%F %T')} | {N} lives a brain and kind, {HN} houses of {STAY} looks, {len(HS)} houses{': ' + ','.join(HS) if NAMES else ' of a closed list'} | LOAD {os.environ.get('LOAD', '')} | dice {SEED} | {time.time() - t0:.0f} s", flush=True)
import subprocess; print(subprocess.run([sys.executable, '-X', 'utf8', '-B', S_ + 'na_check/walk_read.py', os.environ['OUT'], '1' if NAMES else '0'], capture_output=True, text=True, encoding='utf-8').stdout)
