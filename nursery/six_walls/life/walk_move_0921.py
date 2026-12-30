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
import plain_5 as J, infant2 as I, home_room as H, home_load as HL, home_move as HM, one_child as OC, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, K, t0 = int(os.environ.get('OP', 1901858568)), I.K, time.time(); HL.Load.RAW = True; KEPT = {}; DEV = I.DEV
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
def brain(x):
    if x in KEPT: return KEPT[x]
    if '#' in x: f, r = x.rstrip('n').split('#'); r, of = r.split('@'); q = torch.load(HERE + f, map_location='cpu', weights_only=False)[int(r)]; z = {k: (q[k].float()[None] if k in q else v) for k, v in brain('homen' if of == '4286' else of).items()}
    else: z = {k: v.float().cpu() for k, v in J.load([f"out/snap/one5_yIL892ADGHKNPRJm_{'4286' if x == 'homen' else x}_u300.pt"]).items()}
    KEPT[x] = z; return z
M, T, WARM, KEEP = len(BR), len(BR) * N, int(os.environ.get('WARM', 400)), os.environ.get('MEMORY', 'keep') == 'keep'; links = {k: torch.cat([brain(b)[k] for b in BR]).to(DEV) for k in brain(BR[0])}
def born(): b = OC.Being(J, OP, links, M, N, DEV, SEED); b.ear = Em.Ear(T, b.dev, raw=True, lamp='hers'); return b
me, g = born(), torch.Generator(device=DEV).manual_seed(SEED); ix = torch.arange(T, device=DEV); store = torch.full((T,), .5, device=DEV); share, laws = HL.Load.SHARE, torch.tensor(HM.Move.HOUSES, device=DEV); last = torch.full((T,), -1, device=DEV); BIN = 600
def house(share_, h=None):
    HL.Load.SHARE = share_; w = HM.Move(T, g, False); HL.Load.SHARE = share; w.floor, w.harm, w.room, w.wide = .2, 1., 'ㅸ', 1; w.store = store.clone(); w.SHARE = share_
    if h is not None: w.house, w.way, w.law = h, laws[h, 0], laws[h, 1]
    return w
def warm():
    global store; w = house(0.)
    for _ in range(WARM): me.look([(ix, w)])
    store = w.store.float()
warm(); OUT = []
for j in range(HN):
    if not KEEP and j: me = born(); me.g.manual_seed(SEED + 100 * j); me.gv.manual_seed(SEED + 100 * j + 5); warm()
    r = torch.rand(T, len(laws), generator=g, device=DEV); r = torch.where(laws[None, :, 0] == last[:, None], -1., r); h = r.argmax(1); w = house(share, h); last = laws[h, 0]; B = torch.zeros(STAY // BIN, T, device=DEV); sp = torch.zeros(STAY // BIN, T, device=DEV); on = torch.zeros(STAY // BIN, T, device=DEV); say_c = torch.zeros(STAY // BIN, T, device=DEV)
    for t in range(STAY):
        c0 = w.under.any(1); L = me.look([(ix, w)]); b = min(t // BIN, len(B) - 1); B[b] += I.whole(w.store).float() / BIN; sp[b] += L.say / BIN; on[b] += c0.float() / BIN; say_c[b] += L.say * c0 / BIN
    store = w.store.float(); OUT.append({k: v.cpu() for k, v in dict(B=B, sp=sp, on=on, sc=say_c, way=w.way, law=w.law, first=w.first, stood=w.stood, shuts=w.shuts, opens=w.opens).items()})
    print(f"{time.strftime('%T')} house {j + 1} of {HN} lived, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
os.environ.get('SAVE') and torch.save(dict(brains=BR, lives=N, stay=STAY, seed=SEED, out=OUT), os.environ['SAVE'])
print(f"{time.strftime('%F %T')} | {N} lives a brain, {HN} houses of {STAY} looks, memory {'taken along' if KEEP else 'new in every house'} | LOAD {os.environ.get('LOAD', '')} | MOVE {os.environ.get('MOVE', '')} | dice {SEED} | {time.time() - t0:.0f} s"); print('brain, house | opens | whole in the first ten minutes, then every ten (+-) | words a look, first and last ten | looks under a glass | opened by its way first after (median looks) | the 1st 2nd 3rd 5th 8th 12th glass stood')
f3 = lambda x: '%.3f' % float(x)
for b, nm in enumerate(BR):
    s_ = slice(b * N, b * N + N)
    for j, o in enumerate(OUT):
        for q, name in ((0, 'a name'), (1, 'a push'), (2, 'peace'), (-1, 'all')):
            m = torch.ones(N, dtype=torch.bool) if q < 0 else o['way'][s_] == q
            if m.sum() < 2: continue
            X = o['B'][:, s_][:, m]; fi = o['first'][s_][m]; st = o['stood'][s_][m]; sh = o['shuts'][s_][m]
            print(f"{nm:22s} {j + 1:2d} | {name:6s} | {' '.join(f3(x.mean()) for x in X)} (+-{f3(X[-1].std() / m.sum() ** .5)}) | {f3(o['sp'][0, s_][m].mean())} {f3(o['sp'][-1, s_][m].mean())} | {f3(o['on'][:, s_][:, m].mean())} | {float(torch.where(fi < 0, STAY, fi).float().median()):.0f} | {' '.join('%.0f' % float(st[sh > k_, k_].float().mean()) if (sh > k_).sum() > 2 else '-' for k_ in (0, 1, 2, 4, 7, 11))} (n {int(m.sum())})", flush=True)
