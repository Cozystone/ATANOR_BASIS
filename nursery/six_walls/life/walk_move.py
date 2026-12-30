"""12-30 09:25, seat life.  THE MOVING TEST (the lead, 09:12 and 09:17): lives that move from house to house of a family (rooms/home_move.py) in which everything looks the same and a glass opens another way in every house: to a name, to a push, when left in peace.
   python walk_move.py BRAIN,BRAIN,.. LIVES HOUSES STAY SEED THREADS        from nursery ; CARD=1 on the card ; LOAD and MOVE set the houses ; frozen links
      a brain: homen 4283 .. (birth), day1/d8.pt#8@4284n        a life: WARM looks at home without any glass (she touches the three things and hears their names), then HOUSES houses, STAY looks each
      MEMORY=keep (she takes everything along that she holds in mind: links are not touched anyway) | new (she comes to every house with a newborn mind and ear, after a warming of its own)
      LAWS=all: every life draws its houses by lot, never the same way of opening twice running
   what is counted, by way of opening: how whole she is in the first ten minutes (600 looks) of a house and in each of the following | looks until she first opened a glass the way this house opens (median ; a life that never does counts as STAY) | how long the first, second, third .. glass stood
   to be read against price_move.py: hands without a brain in the same houses"""
import os, sys, time; AV = sys.argv[1:]; BR, N, HN, STAY, SEED, TH = AV[0].split(','), *(int(x) for x in AV[1:6]); CARD = os.environ.get('CARD') == '1'
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE]; sys.argv = ['x', '-']
import torch; torch.set_num_threads(TH); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, home_move as HM, one_child as OC, hand_habit as Hb, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0 = int(os.environ.get('OP', 1901858568)), I.K, time.time(); HL.Load.RAW = True; KEPT = {}; DEV = I.DEV
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.rstrip('n').split('#'); r, of = r.split('@'); q = torch.load(HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain('homen' if of == '4286' else of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M, T, WARM, KEEP = len(BR), len(BR) * N, int(os.environ.get('WARM', 400)), os.environ.get('MEMORY', 'keep') == 'keep'; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}
HABIT = [x for x in os.environ.get('HABIT', '').split(',') if x]      # which of the brains in the list have the hand's quick numbers (habit.py)
def born(): b = OC.Being(J, OP, links, M, N, DEV, SEED); b.ear = Em.Ear(T, b.dev, raw=True, lamp='hers'); b.habit = Hb.Habit(T, b.dev, torch.tensor([int(str(j) in HABIT) for j in range(M)], device=DEV).repeat_interleave(N), float(os.environ.get('HSTEP', .05))) if HABIT else None; return b
me, g = born(), torch.Generator(device=DEV).manual_seed(SEED); ix = torch.arange(T, device=DEV); store = torch.full((T,), .5, device=DEV); NAMES = HM.Move.HOUSES.split(','); acts = torch.tensor([HM.house(x)[0] + 10 * (HM.house(x)[2] + 1) for x in NAMES], device=DEV); last = torch.full((T,), -1, device=DEV); BIN = 600
def house(h=None):      # h: which house each life comes to ; None: at home without any glass
    w = HM.Move(T, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.live(w.house if h is None else h); w.store = store.clone()
    if h is None: w.num[:, 7] = 0.
    return w
def warm():
    global store; w = house()
    for _ in range(WARM): me.look([(ix, w)])
    store = w.store.float()
warm(); OUT = []
for j in range(HN):
    if not KEEP and j: me = born(); me.g.manual_seed(SEED + 100 * j); me.gv.manual_seed(SEED + 100 * j + 5); warm()
    r = torch.rand(T, len(NAMES), generator=g, device=DEV); r = torch.where(acts[None] == last[:, None], r - 1., r); h = r.argmax(1); w = house(h); last = acts[h]; B = torch.zeros(STAY // BIN, T, device=DEV); sp = torch.zeros(STAY // BIN, T, device=DEV); on = torch.zeros(STAY // BIN, T, device=DEV); say_c = torch.zeros(STAY // BIN, T, device=DEV)
    for t in range(STAY):
        c0 = w.under.any(1); L = me.look([(ix, w)]); b = min(t // BIN, len(B) - 1); B[b] += I.whole(w.store).float() / BIN; sp[b] += L.say / BIN; on[b] += c0.float() / BIN; say_c[b] += L.say * c0 / BIN
    store = w.store.float(); OUT.append({k: v.cpu() for k, v in dict(B=B, sp=sp, on=on, sc=say_c, house=w.house, act=last, first=w.first, firsth=w.firsth, slips=w.slips, stood=w.stood, hands=w.hands, own=w.own, shuts=w.shuts, opens=w.opens).items()})
    print(f"{time.strftime('%T')} house {j + 1} of {HN} lived, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
torch.set_default_device('cpu'); os.environ.get('SAVE') and torch.save(dict(brains=BR, lives=N, stay=STAY, seed=SEED, houses=NAMES, out=OUT), os.environ['SAVE'])
print(f"{time.strftime('%F %T')} | {N} lives a brain, {HN} houses of {STAY} looks, memory {'taken along' if KEEP else 'new in every house'} | LOAD {os.environ.get('LOAD', '')} | MOVE {os.environ.get('MOVE', '')} | dice {SEED} | {time.time() - t0:.0f} s"); print('brain, house | opens | whole in the first ten minutes, then every ten (+-) | words a look, first and last ten | looks under a glass | opened by its law first after (median looks ; slips of her hand) | how long the 1st, 2nd-3rd, 4th-6th, 7th-10th, 11th-16th, 17th-24th glass stood | of these she opened herself | slips of her hand at each')
f3 = lambda x: '%.3f' % float(x); GR = ((0, 1), (1, 3), (3, 6), (6, 10), (10, 16), (16, 24)); SHORT = {}
for i, x in enumerate(NAMES): SHORT.setdefault(int(acts[i]), x.split('/')[0])
def by_glass(o, s_, m, k, f):      # a number for each group of glasses, only glasses that are over
    x, sh = o[k][s_][m].float(), o['shuts'][s_][m]; r = []
    for a_, b_ in GR: j = torch.arange(40)[None]; q = (j >= a_) & (j < b_) & (j < sh[:, None] - 1); r.append(f % float(x[q].mean()) if q.sum() > 5 else '-')
    return ' '.join(r)
for b, nm in enumerate(BR):
    s_ = slice(b * N, b * N + N)
    for j, o in enumerate(OUT):
        for q in (*sorted(SHORT), None):
            m = torch.ones(N, dtype=torch.bool) if q is None else o['act'][s_] == q
            if m.sum() < 2: continue
            X = o['B'][:, s_][:, m]; fi, fh = o['first'][s_][m], o['firsth'][s_][m]; no = fi < 0
            print(f"{nm + ('+habit' if str(b) in HABIT else ''):22s} {j + 1:2d} | {'all' if q is None else SHORT[q]:6s} | {' '.join(f3(x.mean()) for x in X)} (+-{f3(X[-1].std() / m.sum() ** .5)}) | {f3(o['sp'][0, s_][m].mean())} {f3(o['sp'][-1, s_][m].mean())} | {f3(o['on'][:, s_][:, m].mean())} | {float(torch.where(no, STAY, fi).float().median()):.0f} ; {float(torch.where(no, o['slips'][s_][m], fh).float().median()):.0f} (never {int(no.sum())} of {int(m.sum())}) | {by_glass(o, s_, m, 'stood', '%.0f')} | {by_glass(o, s_, m, 'own', '%.2f')} | {by_glass(o, s_, m, 'hands', '%.0f')}", flush=True)
