"""move_house2.py (ga, 12-30 10:12): as move_house.py, and   dumb: the others are touched but nobody says their names (what is it that pays, the name or having felt that it does not feed?)      hold: one sentence is lent to the hand and to the name at every other look (a draw of its own): where the hand was stopped, that thing is wanted, until it has been touched open
move_house.py (ga, 12-30 09:50; the lead 09:28 and 09:36): HER BRAIN IN A HOME THAT MOVES EVERY TWO MINUTES.   Is she better off when she has touched the other two things (and heard their names) while she was full?   ear_break13_0850.py (numpy, frozen brain, the ear's one sheet) unchanged, and:
   HL=120   every HL looks another house: three things of new colours, three NEW words for them, which one feeds is drawn anew.  Her mind, her ear, her readiness to call go on living.  At the first look her hand is led to the thing that feeds (so she knows it and has heard its name)
   led while full, looks 1 to 8 of a house (nothing moves, no glass falls) ; after them every belly is full:
     (nothing)   she does as she likes            food      her hand is led to the food at all eight            oth1 oth2 oth4   to each of the other two once, twice, four times, the rest of the eight to the food
   LOADN='belly move long share' ONCE BUSY TALK as there.   A glass on a thing never touched in this house: she has never heard what it is called, and under the glass it cannot be touched any more
   python move_house.py LIVES LOOKS SEED"""
import os; S = 'WORK/'; B9 = 'recall ear one news2'; os.environ.setdefault('WAYS', '|'.join(B9 + w for w in ('', ' hold', ' oth4', ' oth4 hold', ' oth4 dumb', ' oth4 dumb hold'))); txt = open(S + 'ga_wall3/ear_break13_0850.py', encoding='utf-8').read(); cut = "compile(src, 'ear_break', 'exec'); exec("; assert txt.count(cut) == 1; exec(txt.split(cut)[0])
rep("return un(x - OFF()) * on[:, None]", "return np.where(nm[:, None], un(W_[i, np.clip(said, 0, 2)] + DV[rs.randint(0, len(DV), n)]), un(x - OFF())) * on[:, None]")
rep("true_ = tw[i[:, None], NM[lis_]];", "true_ = W_[lis_];"); rep("cn = np.einsum('nd,nkd->nk', unit(y), tw[i[:, None], NM[nxt]]);", "cn = np.einsum('nd,nkd->nk', unit(y), W_[nxt]);")
rep("F0 = fresh(n)\nfor t in range(T):", """F0 = fresh(n); HL = int(E('HL', 120)); FP = 8; W_ = np.zeros((n, 3, 8), f32); q9 = unit(VA - M0); DV = (q9 - unit(q9.mean(1, keepdims=True))).reshape(-1, 8); SEEN = np.zeros((n, 3), int); FOODL, OTH = has('food'), np.where(has('oth4'), 4, np.where(has('oth2'), 2, np.where(has('oth1'), 1, 0))); GLS = []; op9 = np.full(n, -1); DUMB, HOLD9 = has('dumb'), has('hold'); stop9 = np.full(n, -1); R9 = np.random.RandomState(SEED + 905); mute9 = np.zeros(n, bool); W9 = np.zeros(n); n9 = 0; TF = np.zeros((n, 2)); HH = []; PH = np.zeros((n, HL)); cPH = np.zeros(HL)
def wds9(r):      # three words of a house: unlike one another
    while True:
        x = unit(r.randn(3, 8)); c = x @ x.T
        if max(c[0, 1], c[0, 2], c[1, 2]) < .5: return x
for t in range(T):
    h9 = t % HL
    if h9 == 0:
        r9 = np.random.RandomState(SEED * 1000 + t); nc_ = r9.rand(N, 3, 3); base = np.tile(eye(nc_ / np.maximum(nc_.max(2, keepdims=True), 1e-3)), (M, 1, 1)).astype(np.float32); W_ = np.tile(np.stack([wds9(r9) for _ in range(N)]), (M, 1, 1)).astype(f32); role = np.tile(r9.rand(N, 3).argsort(1), (M, 1)); o_fix = np.tile(r9.rand(N, 3).argsort(1), (M, 1)); under[:] = False; left[:] = 0; tell[:] = -1; near[:] = 0; busy[:] = 0; met[:] = -1; felt[:] = 0; SEEN[:] = 0; op9[:] = -1; stop9[:] = -1; mute9[:] = False; oth9 = np.stack([(role.argmin(1) + 1) % 3, (role.argmin(1) + 2) % 3], 1)""")
rep("tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); j =", "ld9 = (h9 == 0) | (FOODL | (OTH > 0)) & (h9 <= FP); tg9 = np.where((h9 > 0) & (h9 <= 2 * OTH), oth9[:, h9 % 2], food); a = np.where(ld9, (o == tg9[:, None]).argmax(1), a); hk = hk * ~ld9[:, None]; tch = (np.abs(felt[:, :8]).sum(1) > 0).astype(float); j =")
rep("    if COMMON: said = np.where(~lamp & (met >= 0) & one(COMMON), 3, said)", "    if COMMON: said = np.where(~lamp & (met >= 0) & one(COMMON), 3, said)\n    said = np.where(mute9 & ~lamp, -1, said)")
rep("lg[:, :3] += (gh * lb).sum(1)[:, None] * hk;", "lg[:, :3] += (gh * lb).sum(1)[:, None] * hk; on9 = HOLD9 & (stop9 >= 0) & (np.tile(R9.rand(N), M) < .5); pz9 = (o == stop9[:, None]).argmax(1); lg[i[on9], pz9[on9]] = lg.max(1)[on9] + 4;")
rep("moved = one(HZ)", "moved = (h9 > FP) & one(HZ)"); rep("miss = ONCE & (t >= START)", "miss = ONCE & (h9 > FP)")
rep("    for k, x in dict(belly=whole(store)", """    ate9 = dv > 0; sl9 = (a < 3) & (e == 3); stop9 = np.where(ate9 | (met >= 0) & (met == stop9), -1, np.where(sl9, th_, stop9)); mute9 = DUMB & ld9 & (tg9 != food) & (h9 > 0)
    SEEN[i[met >= 0], met[met >= 0]] += 1; store = np.where(h9 == FP, np.float32(1.), store)
    if t >= T // 2:
        W9 += whole(store) * (h9 > FP); n9 += h9 > FP; PH[:, h9] += whole(store); cPH[h9] += 1
        if h9 == HL - 1: HH.append((SEEN > 0).sum(1))
    nw9 = role.argmin(1); st9 = (gl | miss) & (left > 0); fin = (op9 >= 0) & (~under[i, nw9] | (h9 == HL - 1)); 
    for z in np.where(fin)[0]: GLS[op9[z]][4] = h9 - GLS[op9[z]][3]; GLS[op9[z]][5] = int(lifted[z]); op9[z] = -1
    for z in np.where(st9)[0]: op9[z] = len(GLS); GLS.append([z // N, t >= T // 2, SEEN[z, nw9[z]], h9, -1, 0, HL - 1 - h9])
    for k, x in dict(belly=whole(store)""")
src += """
g9 = np.array(GLS); wh = (W9 / n9).reshape(M, N); print(f'MOVE HL {HL} | {N} lives, {T} looks = {T // HL} houses, the second half counted')
for m_, k in enumerate(WAYS):
    z = (g9[:, 0] == m_) & (g9[:, 1] == 1) & (g9[:, 6] >= 20); r = []
    for lo, hi, nm in ((0, 0, 'never touched'), (1, 1, 'touched once'), (2, 3, '2-3'), (4, 999, '4+')): y = z & (g9[:, 2] >= lo) & (g9[:, 2] <= hi); r.append(f"{nm}: {y.sum() / N / (T // HL / 2):.2f} a house" + (f", open within 5 looks {((g9[y, 4] <= 5) & (g9[y, 5] == 1)).mean():.2f}, within 20 {((g9[y, 4] <= 20) & (g9[y, 5] == 1)).mean():.2f}" if y.sum() > 9 else ''))
    print('HOUSE', f"{k[21:] or 'free':5s} | whole {wh[m_].mean():.3f} (against free {(wh[m_] - wh[0]).mean():+.3f} +-{(wh[m_] - wh[0]).std() / N ** .5:.3f}) | things touched by the end of a house {np.stack(HH)[:, m_ * N:m_ * N + N].mean():.2f} of 3 | glasses on a thing " + ' | '.join(r))
"""
compile(src, 'move_house', 'exec'); exec(compile(src, 'move_house', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
