"""alike.py with the light copies of brain and table (12-30 06:58, seat na): after DAYS places really lived (LONG looks each), rooms known, new, looking the same but feeding otherwise, looking alike.   python alike_np.py LIVES DICE BRAIN DAYS LONG STAY ARMS CATS     ARMS -,sc,sc3 (third make),mix,fast (fast memory only)"""
import sys, time, math, numpy as np, port3 as Q3, scene_np as SN; f32 = np.float32; N, DICE, SEED, DAYS, LONG, STAY = (int(x) for x in sys.argv[1:7]); ARMS = sys.argv[7].split(','); CAT = [x.strip() for c in sys.argv[8].split(',') for x in [c.split(' ', 1)[1]] * int(c.split(' ', 1)[0])]; E4 = np.eye(4, dtype=f32); i = np.arange(N); V = len(CAT); t0 = time.time(); port = Q3.brain(SEED, Q3.TEN); port['LAMP'] = 0.; print(f'{N} lives, dice {DICE}, brain {SEED}: {DAYS} places of {LONG} looks, then {V} visits of {STAY}', flush=True)
def world(g):
    u = SN.un; G = DAYS + V; LOOK, ROLE = u(g.normal(size=(G, N, 3, 8))), g.random((G, N, 3)).argsort(-1); use = g.random((N, DAYS)).argsort(1); RID, WAS, AGE = np.zeros((V, N), int), np.zeros((V, N, 3), int), np.zeros((V, N), int); k = 0
    for v, c in enumerate(CAT):
        RID[v] = DAYS + v
        if c == 'never': continue
        r = use[:, k]; k += 1; L, R = LOOK[r, i], ROLE[r, i]; WAS[v], AGE[v] = R, DAYS - r; other = (R + 1 + g.integers(0, 2, (N, 1))) % 3
        if c == 'back': RID[v] = r
        elif c == 'one': LOOK[DAYS + v, i, 0] = L[i, (R == 0).argmax(1)]; h = g.integers(0, 2, N); ROLE[DAYS + v] = np.stack([np.full(N, 2), h, 1 - h], 1)
        else: co = float(c.split()[1]) if c != 'same' else 1.; e = g.normal(size=L.shape); e = u(e - (e * L).sum(-1, keepdims=True) * L); LOOK[DAYS + v] = co * L + math.sqrt(1 - co * co) * e; ROLE[DAYS + v] = other
    return LOOK.astype(f32), ROLE, RID, WAS, AGE, g.random((N, V)).argsort(1).T
f = lambda x: '%.2f' % float(x); cuts = [c for c in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 24), (24, 48)) if c[1] <= STAY]; print('had to take one, by looks ' + ' '.join(f'{a + 1}-{b}' for a, b in cuts) + ' (first eight) || by the hand, first eight, rest || called back, known at the first look || old half of the rooms: first look, first eight')
for arm in ARMS:
    g = np.random.default_rng(DICE); LOOK, ROLE, RID, WAS, AGE, when = world(g); st = port['fresh2'](N); mem = SN.Mem(st); sc = None if arm == '-' else SN.Scene(N, mem.V, pic=0 if arm == 'sc3' else 64, lot=arm == 'mix'); on = 1.
    if arm == 'fast': on = np.ones(mem.V, f32); on[:mem.h] = 0
    store, felt = np.full(N, .5, f32), np.zeros((N, 17), f32); MU, HA, GO, KN, OL = (np.zeros((V, STAY, N)) for _ in range(5)); ends = 0.
    for slot in range(DAYS + V):
        rid = np.full(N, slot) if slot < DAYS else RID[when[slot - DAYS], i]; L, R = LOOK[rid, i], ROLE[rid, i]
        for t in range(LONG if slot < DAYS else STAY):
            o = g.random((N, 3)).argsort(1); look = L[i[:, None], o]; ro = np.take_along_axis(R, o, 1)
            if sc: a_ = sc.enter(mem.flat(st), look, on); st = mem.back(a_, st) if sc.go.any() else st
            lg, st = port['beat2'](look, store, np.zeros((N, 8), f32), felt, st)
            if sc: sc.keep(mem.flat(st))
            a, mu = lg.argmax(1), lg[:, :3].argmax(1); best = (ro == 0).argmax(1); r = np.where(a < 3, np.array([.3, 0., -.1])[ro[i, a.clip(max=2)]], 0.); store = (store + r - .05).clip(.2, 1).astype(f32); felt = np.concatenate([np.where((a < 3)[:, None], look[i, a.clip(max=2)], 0), E4[a], E4[a], (r * 10)[:, None]], 1).astype(f32)
            if slot >= DAYS:
                w = when[slot - DAYS]; MU[w, t, i], HA[w, t, i] = mu == best, a == best; OL[w, t, i] = np.take_along_axis(WAS[w, i], o, 1)[i, mu]
                if sc: GO[w, t, i], KN[w, t, i] = sc.go, sc.known
            elif slot > DAYS // 2 and t >= LONG // 2: ends += (mu == best).mean() / (LONG - LONG // 2) / (DAYS - 1 - DAYS // 2)
    print(f'{arm:4s} end of a day {f(ends)} | numbers of the table {0 if sc is None else sc.T[0].size + sc.P[0].size} | {time.time() - t0:.0f} s')
    for c in dict.fromkeys(CAT):
        ix = [v for v, x in enumerate(CAT) if x == c]; x, h = MU[ix], HA[ix]; old = AGE[ix] > np.median(AGE[ix]); print(f'    {c:8s}', ' '.join(f(x[:, a:b].mean()) for a, b in cuts), f'({f(x[:, :8].mean())} se {f(x[:, :8].mean(1).std() / math.sqrt(x[:, 0].size))}) || {f(h[:, :8].mean())} {f(h[:, 8:].mean())} || {f(GO[ix][:, 0].mean())} {f(KN[ix][:, 0].mean())}' + ('' if c == 'never' else f' || {f(x[:, 0][old].mean())} {f(x[:, :8].mean(1)[old].mean())}'), flush=True)
    if 'same' in CAT: x = OL[[v for v, y in enumerate(CAT) if y == 'same']]; print('      same: takes what fed / gave nothing / harmed THERE, looks 1..6:', ' | '.join(' '.join(f((x[:, t] == q).mean()) for q in range(3)) for t in range(6)), flush=True)
