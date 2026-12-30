"""Does she use what THIS house has taught her? (12-30 09:35, seat na ; the ruler of the moving test.)  Seat life's homes (life_home/rooms/home_move.py, not touched), frozen links.
   Two kinds of lives of one brain side by side, the same laws equally often:   kept: a house keeps its law     dealt: the law is dealt anew at every glass
   wait = how many looks a glass goes on standing over the food after her hand has first slid off it.     USE OF THE HOUSE = wait(dealt) - wait(kept), law by law.  Whoever always does the same, however well: 0.  Whoever begins with what opened the last one: above 0 (price_blind.py: +4.1 looks where n1 p3 q8 are mixed, +10.5 with all counts).
   python walk_homes.py BRAIN[,BRAIN..] LIVES HOUSES STAY SEED      ; MOVE='HOUSES=..' or LIST=file (a closed list, never printed: NAMES=0) ; LOAD the common numbers ; OUT=file.pt ; CARD=1
      a brain: 4283 .. 4286 (birth) | FILE#row@birth[n] as in walk_move.py ; she takes everything along from house to house that she holds in mind"""
import os, sys, time; AV = sys.argv[1:]; BR, N, HN, STAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:5]); CARD = os.environ.get('CARD') == '1'; NAMES = os.environ.get('NAMES', '1') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
if os.environ.get('LIST'): f_, k_ = os.environ['LIST'].rsplit('@', 1); os.environ['MOVE'] = os.environ.get('MOVE', '') + ' HOUSES=' + open(f_, encoding='utf-8').read().split()[int(k_)]; NAMES = False      # LIST=homes_closed.txt@0 : near, 1 mid, 2 far
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0, DEV = int(os.environ.get('OP', 1901858568)), I.K, time.time(), I.DEV; HL.Load.RAW = True; KEPT = {}; G = 40
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
class Walk(HM.Move):
    KEEP = HM.Move.KEEP + ('slid1', 'wait1', 'which', 'dealt')
    def start(s): s.dealt = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.slid1 = s.dealt.clone(); s.wait1 = torch.zeros(s.n, G, dtype=torch.long, device=DEV); s.which = s.wait1 - 1; super().start()
    def step(s, a):
        i, food = s.i, s.role.argmin(1); was = s.under[i, food]; s.slid1 = s.slid1 | (a < K) & s.under[i, s.o[i, a.clamp(max=K - 1)]]; j = (s.shuts - 1).clamp(0, G - 1); s.wait1[i, j] += (was & s.slid1 & (s.shuts > 0)).long(); b = s.shuts.clone(); out = super().step(a); p = s.shuts > b; s.slid1 = s.slid1 & ~p
        h = s.ri(len(s.table), s.n); d = p & s.dealt; s.num[:, :4] = torch.where(d[:, None], s.table[h][:, :4], s.num[:, :4]); s.house = torch.where(d, h, s.house); j = (s.shuts - 1).clamp(0, G - 1); s.which[i, j] = torch.where(p & (s.shuts <= G), s.house, s.which[i, j]); return out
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
    store = w.store.float(); OUT.append({x: v.cpu() for x, v in dict(whole=W_, say=S1, wait=w.wait1, which=w.which, own=w.own, shuts=w.shuts, opens=w.opens, house=w.house, hands=w.hands).items()}); print(f"{time.strftime('%T')} house {k + 1} of {HN} lived, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
os.environ.get('OUT') and torch.save(dict(brains=BR, lives=N, stay=STAY, seed=SEED, act=act.cpu(), out=OUT), os.environ['OUT'])
A_ = act.cpu(); acts = sorted(set(A_.tolist())); GR = ((0, 1), (1, 3), (3, 6), (6, 12), (12, 24)); f_ = lambda x, s='%.1f': s % float(x)
def lives(o, b, d, lo, hi):      # -> per life and act: how long the glasses lo..hi waited (only those that are over)
    s_ = slice(b * n + d * N, b * n + d * N + N); x, c, sh = o['wait'][s_].float(), o['which'][s_], o['shuts'][s_]; j = torch.arange(G)[None]; q = (j >= lo) & (j < hi) & (j < sh[:, None] - 1) & (c >= 0); a_ = A_[c.clamp(min=0)]; R = []
    for u in acts: m = q & (a_ == u); R.append(torch.where(m.any(1), (x * m).sum(1) / m.sum(1).clamp(min=1), torch.full((N,), float('nan'))))
    return torch.stack(R)      # acts x lives
print(f"{time.strftime('%F %T')} | {N} lives a brain and kind, {HN} houses of {STAY} looks, {len(HS)} houses{': ' + ','.join(HS) if NAMES else ' of a closed list'} | LOAD {os.environ.get('LOAD', '')} | dice {SEED} | {time.time() - t0:.0f} s\nbrain | FIRST HOUR: wait at glasses 1-24, kept | wait at glass 1, 2-3, 4-6, 7-12, 13-24, kept || dealt | USE OF THE HOUSE (dealt less kept, glasses 7-24) (+-)" + (' ; by law ' + ' '.join(sorted({x.split('/')[0] for x in HS})) if NAMES else '') + ' | whole kept, dealt | words a look | she opened')
nm = lambda x: x.nanmean(1).nanmean(0); ALL = []
for b, name in enumerate(BR):
    cat = lambda d, lo, hi: torch.cat([lives(o, b, d, lo, hi) for o in OUT], 1); K_, D_ = cat(0, 6, 24), cat(1, 6, 24); mean, var = (lambda x: x.nanmean(1)), (lambda x: torch.tensor([float(y[~y.isnan()].var() / max(1, int((~y.isnan()).sum()))) for y in x])); by = mean(D_) - mean(K_); se = (var(K_) + var(D_)).sum() ** .5 / len(acts); s0 = lambda d: slice(b * n + d * N, b * n + d * N + N); ALL.append(float(by.mean()))
    E_ = cat(0, 0, 24); ease, eas_ = nm(E_), (var(E_).sum() ** .5 / len(acts))      # the first hour: all glasses up to the 24th, every law weighs the same
    print(f"{name[-22:]:22s} | FIRST HOUR {f_(ease, '%.2f')} (+-{f_(eas_, '%.2f')}) | {' '.join(f_(nm(cat(0, *q))) for q in GR)} || {' '.join(f_(nm(cat(1, *q))) for q in GR)} | {f_(by.mean(), '%+.2f')} (+-{f_(se, '%.2f')})" + (' ; ' + ' '.join(f_(x, '%+.1f') for x in by) if NAMES else '') + f" | {f_(torch.stack([o['whole'][:, s0(0)].mean() for o in OUT]).mean(), '%.3f')} {f_(torch.stack([o['whole'][:, s0(1)].mean() for o in OUT]).mean(), '%.3f')} | {f_(torch.stack([o['say'][s0(0)].mean() for o in OUT]).mean(), '%.3f')} | {f_(sum(o['opens'][s0(0)].sum() for o in OUT) / sum(o['shuts'][s0(0)].sum() for o in OUT).clamp(min=1), '%.2f')}", flush=True)
print('mean of the brains, use of the house: %+.2f looks' % (sum(ALL) / len(ALL)))
