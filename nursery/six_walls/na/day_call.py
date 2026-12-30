"""A whole day with outings, and the first call on coming home (12-30 09:55, seat na ; step nine of judge_join.json, the lead's line Z6).
   The child as one function (life_home/one_child.py), the table of places in its socket (scene.py, sixth make, nothing learnt, links never changed).  First WARM visits at home from an empty memory, then a day of DAY visits of 64 looks: at every visit one life in four is somewhere else (a room of childhood, by lot), the others are at home.
   At the second look of every visit at home food is moved and its name is called with the lamp.  Counted: the chance that her hand goes there at that very look (chance 1/3 and less, she may rest), when she has just come back / when she was at home before.
   arms: none (as she lives) | scene (the table) | lots (the same table, addresses drawn by lot: the mindless twin) | stay (no table, never goes out)
          sceneD | lotsD (10:28)  the same two, but what comes up weaker than DOUBT (.5) is not taken back at all: is it the weak, mixed callings (mostly home, since most of life is home) that help the twin?
   LINE (Z6, not moved): in the last quarter of the day, just back: scene .9 of stay or more ; lots no more than .05 above none ; four births, new dice
   python day_call.py BIRTH[,BIRTH..] LIVES DAY SEED      EAR=1 her ear's sheet and mouth as she has them now, 0 the brain alone"""
import os, sys, time; AV = sys.argv[1:]; BR, n, DAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:4]); CARD = os.environ.get('CARD') == '1'; EAR = os.environ.get('EAR', '1') == '1'; ARMS = os.environ.get('ARMS', 'none,scene,lots,stay').split(','); WARM, OUTS = int(os.environ.get('WARM', 24)), float(os.environ.get('OUTS', .25))
if not CARD: os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['LOAD'] = os.environ.get('LOAD', '') + ' SHARE=0'; S_ = 'WORK/'; HERE = S_ + 'life_home/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [HERE + 'rooms', HERE, S_ + 'na_check']; sys.argv = ['x', '-']
import torch, numpy as np; torch.set_num_threads(int(os.environ.get('TH', 4))); torch.set_grad_enabled(False); CARD and torch.cuda.set_per_process_memory_fraction(2.9 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
import plain_5 as J, infant2 as I, home_load as HL, one_child as OC, scene, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, importlib.util as U_; q_ = U_.spec_from_file_location('ear_memory', S_ + 'mouth/ear_memory.py'); Em = U_.module_from_spec(q_); q_.loader.exec_module(Em); OP, t0, DEV, CHILD = int(os.environ.get('OP', 1901858568)), time.time(), I.DEV, 'yIL892ADGHKNPRJm'; HL.Load.RAW = EAR
CARD and (I.WORLDS['^'](1, torch.Generator(device=DEV).manual_seed(0), True), torch.set_default_device('cuda'))
def brain(x): return {k: v.float().cpu() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{x}_u300.pt']).items()}
B = {x: brain(x) for x in BR}; ROWS = [(b, a) for b in BR for a in ARMS]; M, T = len(ROWS), len(ROWS) * n; links = {k: torch.cat([B[b][k] for b, _ in ROWS]).to(DEV) for k in B[BR[0]]}; me = OC.Being(J, OP, links, M, n, DEV, SEED); me.ear = Em.Ear(T, me.dev, raw=True, lamp='hers') if EAR else None
class Places:      # the table, only for the rows that have one
    def __init__(s, st, rows, lots, doubt):
        s.r = torch.tensor(rows, device=DEV)
        with torch.device('cpu'): s.sc = scene.Scene(tuple(x[s.r] for x in st), {2: 'all'}, pic=64)
        s.sc.lot = torch.tensor(lots, device=DEV)[:, None, None] if any(lots) else None; s.sc.doubt = torch.tensor(doubt, device=DEV)[:, None].expand(len(rows), n).clone(); s.go = torch.zeros(M, n, device=DEV)
    def enter(s, st, look):
        with torch.device('cpu'): new = s.sc.enter(tuple(x[s.r] for x in st), look[s.r])
        s.go[s.r] = s.sc.go; out = []
        for x, y in zip(st, new): x = x.clone(); x[s.r] = y.to(x.dtype); out.append(x)
        return tuple(out)
    def keep(s, st): s.sc.keep(tuple(x[s.r] for x in st))
with_ = [j for j, (_, a) in enumerate(ROWS) if a[:4] in ('scen', 'lots')]; me.places = Places(me.st, with_, [ROWS[j][1][:4] == 'lots' for j in with_], [float(os.environ.get('DOUBT', '.5')) if ROWS[j][1][-1] == 'D' else 0. for j in with_]) if with_ else None
g = torch.Generator(device=DEV).manual_seed(SEED); rng = np.random.default_rng(SEED); full = HL.Load(T, g, False); full.floor, full.harm, full.room, full.wide = .2, 1., '^', 1; KEEP = [x for x in dict.fromkeys((*full.KEEP, 'base', 'store')) if torch.is_tensor(getattr(full, x, None)) and len(getattr(full, x)) == T]; bank = {x: getattr(full, x)[:n].repeat(M, *[1] * (getattr(full, x).dim() - 1)).clone() for x in KEEP}      # one and the same home for the k-th life of every row
goes = torch.tensor([a != 'stay' for _, a in ROWS], device=DEV)[:, None].expand(M, n); V = WARM + DAY; GO, BACK, CALLED = (torch.full((V, T), float('nan'), device=DEV) for _ in range(3)); was = torch.zeros(T, dtype=torch.bool, device=DEV); R_ = torch.zeros(2, T, device=DEV); every = torch.arange(T, device=DEV)
for v in range(V):
    o_ = torch.tensor(rng.random(n) < OUTS, device=DEV) if v >= WARM else torch.zeros(n, dtype=torch.bool, device=DEV); planned = o_[None].expand(M, n).reshape(T); out = (o_[None] & goes).reshape(T); k = CHILD[rng.integers(16)]; ho, ou = every[~out], every[out]; w = HL.Load(len(ho), g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '^', 1; [setattr(w, x, bank[x][ho].clone()) for x in KEEP]; rooms = [(ho, w)]
    if len(ou): u = I.WORLDS[k](len(ou), g, False); u.floor, u.harm, u.room, u.wide = .2, 1., k, 1; u.store = bank['store'][ou].clone(); rooms.append((ou, u))
    for t in range(64):
        if t == 1: new = (w.role.argmin(1) + 1 + v % 2) % 3; w.do('feed', new); w.do('call', new)
        L = me.look(rooms)
        if t == 0 and with_: CALLED[v] = me.places.go.reshape(T)
        if t == 1: GO[v, ho] = (L.lp[ho, :3].exp() * (w.o == new[:, None])).sum(1); BACK[v] = was.float()
        if len(ou): R_ += torch.stack([L.ok * L.pr * out, L.pr * out])
    for x in KEEP: bank[x][ho] = getattr(w, x).to(bank[x].dtype)
    if len(ou): bank['store'][ou] = u.store.to(bank['store'].dtype)
    was = planned      # for those who never go out: the same moments
    if (v + 1) % 32 == 0: print(f'{time.strftime("%T")} visit {v + 1} of {V}, {time.time() - t0:.0f} s', file=sys.stderr, flush=True)
GO, BACK, CALLED, R_ = (x.cpu().numpy() for x in (GO.reshape(V, M, n), BACK.reshape(V, M, n), CALLED.reshape(V, M, n), R_.reshape(2, M, n)))
np.savez_compressed(S_ + f"na_check/day_call_{'ear' if EAR else 'brain'}_{SEED}_{OUTS}.npz", go=GO.astype(np.float16), back=BACK.astype(np.float16), called=CALLED.astype(np.float16), rows=np.array([f'{b} {a}' for b, a in ROWS]), warm=WARM)
def m_(j, lo, hi, back):      # mean over lives of what each life does at such calls, and its spread
    x = np.where(BACK[lo:hi, j] == back, GO[lo:hi, j], np.nan); y = np.array([np.nanmean(q) if (~np.isnan(q)).any() else np.nan for q in x.T]); return np.nanmean(y), np.nanstd(y, ddof=1) / max(1, (~np.isnan(y)).sum()) ** .5, int((~np.isnan(x)).sum())
print(f"{time.strftime('%F %T')} | {n} lives a row, {WARM} visits at home, then a day of {DAY}, one in {1 / max(OUTS, 1e-9):.0f} outside | {'her ear as she has it' if EAR else 'the brain alone'} | dice {SEED} | {time.time() - t0:.0f} s\nbirth, arm | called just back: last quarter of the day (+-, calls) ; first quarter ; whole day (+-) | called when she was at home before, last quarter | how much was called back at the first look of a return, and of a visit after a visit at home | right in the rooms outside"); SUM, ALL = {}, {}
q4, q1 = (WARM + DAY * 3 // 4, V), (WARM, WARM + DAY // 4)
for j, (b, a) in enumerate(ROWS):
    x, y, z, o = m_(j, *q4, 1), m_(j, *q1, 1), m_(j, *q4, 0), m_(j, WARM, V, 1); SUM[b, a] = x[0]; ALL[b, a] = o; c = lambda k: np.nanmean(np.where(BACK[WARM:, j] == k, CALLED[WARM:, j], np.nan)) if a[:4] in ('scen', 'lots') else float('nan'); print(f'{b} {a:6s} | {x[0]:.3f} (+-{x[1]:.3f}, {x[2]}) ; {y[0]:.3f} ; {o[0]:.3f} (+-{o[1]:.3f}) | {z[0]:.3f} | {c(1):.2f} {c(0):.2f} | {R_[0, j].sum() / max(1, R_[1, j].sum()):.3f}', flush=True)
for c, l in (('scene', 'lots'), ('sceneD', 'lotsD')):      # (10:32, before this was run) the second half of the line is read over the whole day: four times the calls, half the noise
    if set(('none', c, l, 'stay')) <= set(ARMS):
        print(f"{c} and {l}:"); [print(f"   {b}: {c} / stay, last quarter {SUM[b, c] / SUM[b, 'stay']:.2f} (line .90) ; {l} - none, whole day {ALL[b, l][0] - ALL[b, 'none'][0]:+.3f} (+-{(ALL[b, l][1] ** 2 + ALL[b, 'none'][1] ** 2) ** .5:.3f}, line .05) ; {c} - {l}, whole day {ALL[b, c][0] - ALL[b, l][0]:+.3f} ; none / stay {SUM[b, 'none'] / SUM[b, 'stay']:.2f}") for b in BR]
def split(j): x, c = GO[WARM:, j][BACK[WARM:, j] == 1], CALLED[WARM:, j][BACK[WARM:, j] == 1]; ok = ~np.isnan(x) & ~np.isnan(c); x, c = x[ok], c[ok]; return ' '.join(f'{len(q)}:{q.mean():.2f}' if len(q) else '0:-' for q in (x[c < .02], x[(c >= .02) & (c < .3)], x[(c >= .3) & (c < .8)], x[c >= .8]))
print('just back, calls : how often right, by how much had been called back (under .02, .02 to .3, .3 to .8, over .8)'); [print(f'   {b} {a:6s} {split(j)}') for j, (b, a) in enumerate(ROWS) if a[:4] in ('scen', 'lots')]
