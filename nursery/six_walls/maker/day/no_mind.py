"""no_mind.py: WHAT DO HANDS WITH NOTHING BEHIND THEM GET IN LIFE'S SCHOOL?  (12-30 11:52, seat maker, asked for by the lead: what does the number of the first hill mean)
The houses of life_home/rooms/home_move.py for the hand alone (p3 pushes, r2 rests, o2 goes elsewhere), the falls, the pauses a parent chooses and the leading elsewhere of life_home/many_homes.py (Even, pace, PACED=1, STRAY), written once more in numpy: no brain, no torch, no card.  Every hand is told which thing is food, and goes to it first at every new glass ; what differs is only what it carries from one glass to the next:
  again     whatever it did at the look before, once more (four times in five)
  posture   what it did last that was not going for the food: rest or other ; nothing but going for the food since the last glass fell: again
  say1 say.5 say.25    it says over to itself what opened the last glass ; at every look at which it is led elsewhere it loses it with that chance ; nothing is written down
  fade.05   the same, but it is lost by the clock (one look in twenty), led or not
  note      a note of the one thing: what opened the last glass ; nothing takes it away
  lot       by lot
Two readings.  SCHOOL: right at the first act after the first slide on a new glass, as many_homes.first(), here also by how often it was led elsewhere since the last opening.  RULER: life_home/guided_long.py: D against B after eight rounds and 8 24 48 96 looks with nothing covered (her own hand, by lot, lies still, the others, eats).
   python no_mind.py [LIVES 480] [ROUNDS 60] [DICE 1207]      STRAY=.25 (-1: every pause its own share)  FAR=  (empty: the parent adapts, as in the school ; a number: held there)"""
import os, sys, numpy as np
A_ = sys.argv[1:]; N, ROUNDS, SEED = (int(A_[i]) if len(A_) > i else d for i, d in enumerate((480, 60, 1207))); E_ = lambda k, d: type(d)(os.environ.get(k, d)); STRAY, FARX, HAZ, SHARE, LONG, DWELL, T, NEED = E_('STRAY', .25), os.environ.get('FAR', ''), E_('HAZ', .03), E_('SHARE', .75), E_('LONG', 20), E_('DWELL', 384), 256, dict(p=3, r=2, o=2)
HANDS = os.environ.get('HANDS', 'again,posture,say1,say.5,say.25,fade.05,note,lot').split(','); M, n = len(HANDS), len(HANDS) * N; b = np.arange(n) // N; g = np.random.default_rng(SEED); LAWS = 'pro'; HOUSES = [(l, f) for f in (1., .4, .2) for l in range(3)]; need = np.array([NEED[x] for x in LAWS]); z = lambda v=0, t=int: np.full(n, v, t)
loses = np.array([float(h[3:]) if h.startswith('say') else 0. for h in HANDS])[b]; clock = np.array([float(h[4:]) if h.startswith('fade') else 0. for h in HANDS])[b]; kind = np.array([dict(again=0, posture=1, lot=3).get(h, 2) for h in HANDS])[b]
law, falls = z(), z(0., float); under, left, did, hold, since, shuts, much = z(0, bool), z(), z(), z(), z(10 ** 6), z(), z(0., float); last, post, held, now, spent, tried, wentat = z(3), z(0), z(-1), z(-1), z(), np.zeros((n, 3), bool), z(0, bool); led = z(); due = (1 + g.integers(DWELL // 64, size=n)) * 64
FAR = np.full(M, float(FARX) if FARX else 2.); G = 40; FIRST = np.full((n, G), -1, np.int8); GAP = np.full((n, G), -1); LED = np.full((n, G), -1); BOOK = []; known = z(0, bool)
def move(d):      # to another house by lot ; what the hand carries goes along
    global law, falls; k = g.integers(len(HOUSES), size=n); law = np.where(d, np.array([h[0] for h in HOUSES])[k], law); falls = np.where(d, np.array([h[1] for h in HOUSES])[k], falls)
    for x, v in ((under, False), (left, 0), (did, 0), (hold, 0), (since, 10 ** 6), (shuts, 0), (known, False), (led, 0)): x[d] = v
    FIRST[d], GAP[d], LED[d] = -1, -1, -1
move(np.ones(n, bool))
def look():      # one look.  acts: 0 goes for the food (a push, when it is covered), 1 rests, 2 goes to another thing
    global last, post, held, now, spent, since, hold, did, left, led, under, known, much
    cov = under.copy(); u = g.random(n); lot = g.integers(3, size=n)
    # what the hand would do of itself
    fresh = cov & ~wentat; start = cov & wentat & (now < 0); own = np.where(kind == 0, np.where(g.random(n) < .8, last % 3, lot), np.where(kind == 1, post, np.where((kind == 2) & (held >= 0), held, lot))); now = np.where(start, own, now); spent = np.where(start, 0, spent)
    worn = cov & ~start & (now >= 0) & (spent >= 3); left_ = np.where(tried.all(1)[:, None], True, ~tried); left_[np.arange(n), np.maximum(now, 0)] &= ~worn; pick = (left_ * g.random((n, 3))).argmax(1); now = np.where(worn, pick, now); spent = np.where(worn, 0, spent)
    a = np.where(cov, np.where(fresh, 0, np.where(kind == 0, np.where(start, now, own), np.maximum(now, 0))), 0)      # nothing covered: it eats
    # led elsewhere in the pause
    q = much if STRAY < 0 else STRAY; on = (hold > 0) & ~cov & (u < q); a = np.where(on, np.where(g.random(n) < .5, 1, 2), a)
    # the reading, as in many_homes.live
    j = np.minimum(np.maximum(shuts - 1, 0), G - 1); new = known & cov & (FIRST[np.arange(n), j] < 0) & (shuts <= G); i = np.nonzero(new)[0]; FIRST[i, j[i]], GAP[i, j[i]], LED[i, j[i]] = a[i], since[i], led[i]
    slid = cov & (a == 0); wentat[:] = (wentat | slid) & cov
    # the house
    does = cov & (a == np.array([0, 1, 2])[law]); did = np.where(does, did + 1, 0); op = does & (did >= need[law]); touch = (a != 1) & ~slid; turned = touch & ~cov & (g.random(n) < HAZ); after = under & ~op
    put = turned & (g.random(n) < SHARE) & (hold <= 0); fall = ~turned & ~cov & (a == 0) & (g.random(n) < falls) & (hold <= 0); shut = put | fall; under = np.where(turned, put, after | fall); left = np.where(shut, LONG, left - 1); off = under & (left <= 0); under = under & ~off; did = np.where(shut | turned, 0, did)
    known = (known | slid) & cov & ~shut & under; shuts[shut] += 1; hold = np.maximum(hold - 1, 0); led = np.where(op, 0, led + on)
    # what the hand carries on
    gone = cov & ~under; held = np.where(gone & (kind == 2), a, held); drop = (on & (g.random(n) < loses)) | (g.random(n) < clock); held = np.where(drop & ~gone, -1, held); spent = spent + (cov & (a == now)); tried[np.arange(n), a] |= cov & (now >= 0); post = np.where(a == 0, np.where(slid & (now == 0) & ~start | gone, 0, post), a); last = a
    clear = ~under; now[clear] = -1; wentat[clear] = False; tried[clear] = False; much = np.where(op, g.random(n), much)
    h_ = FAR[b] * 2 ** (2 * g.random(n) - 1); since = np.where(op, 0, since + 1); hold = np.where(op, np.where(g.random(n) < .25, 0, np.round(h_)).astype(int), hold)
CL = np.array([0, 1, 2]); BINS = ((0, 2), (3, 8), (9, 20), (21, 60), (61, 10 ** 5)); LB = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 10 ** 5))
def right(q, F, L, X, bins):      # right less the chance to do just that in the other houses, the laws alike ; how many
    row = []
    for lo, hi in bins:
        v, c = [], 0
        for l in range(3): z1, z0 = q & (L == l)[:, None] & (X >= lo) & (X <= hi) & (F >= 0), q & (L != l)[:, None] & (X >= lo) & (X <= hi) & (F >= 0); c += int(z1.sum()); v.append((F[z1] == l).mean() - (F[z0] == l).mean() if z1.sum() > 9 and z0.sum() > 9 else np.nan)
        row.append((float(np.mean(v)), c))
    return row
def tells(q, F, L): s = {l: [float(np.mean((lambda f_, m_: ((f_ == c).sum(1) / np.maximum(m_, 1))[m_ > 0])(F[q & (L == l)][:, 1:20], (F[q & (L == l)][:, 1:20] >= 0).sum(1)))) for c in (1, 2)] for l in (1, 2)}; return .5 * (s[1][0] - s[2][0]) + .5 * (s[2][1] - s[1][1])
keep = []
for k in range(ROUNDS):
    BOOK.clear()
    for t in range(T):
        if t % 64 == 0:
            due -= 64; d = due <= 0
            if d.any(): BOOK.append((b[d], law[d], FIRST[d].copy(), GAP[d].copy(), LED[d].copy())); move(d); due[d] = DWELL
        look()
    if k >= ROUNDS // 3: keep += list(BOOK)
    if BOOK and not FARX:
        B, L, F, GA, LE = (np.concatenate(x) for x in zip(*BOOK))
        for m in range(M): h = FAR[m]; q = B == m; z1 = q[:, None] & (GA >= h / 2) & (GA <= 2 * h + 6) & (F >= 0); r = float((F == L[:, None])[z1].mean()) if z1.sum() > 40 else .5; FAR[m] = min(64., max(2., h * (1.25 if r > .6 else .8 if r < .4 else 1.)))
B, L, F, GA, LE = (np.concatenate(x) for x in zip(*keep)); f = lambda r: ' '.join('  -  ' if np.isnan(v) else f'{v:+.2f}' for v, _ in r)
print(f'SCHOOL {N} lives a hand, {ROUNDS} rounds of {T} looks (read from round {ROUNDS // 3} on) | led elsewhere at {"a share of its own in every pause" if STRAY < 0 else STRAY} of the looks of a pause | pause {"held at " + FARX if FARX else "as the parent adapts it"} | dice {SEED}')
print('hand     | TELLS | right at glass 1, 5-12 | pause at the end | right less the other houses after 0-2 3-8 9-20 21-60 61- looks | the same after it was led elsewhere 0  1  2-3  4-7  8- times | pauses of 9 looks and more only')
for m, h in enumerate(HANDS):
    q = (B == m)[:, None]; ok = lambda s_: float(np.mean([(F[(B == m) & (L == l)][:, s_][F[(B == m) & (L == l)][:, s_] >= 0] == l).mean() for l in range(3)])); lo = right(q & (GA < 10 ** 5), F, L, LE, LB); lo9 = right(q & (GA >= 9) & (GA < 10 ** 5), F, L, LE, LB)
    print(f'{h:8s} | {tells(B == m, F, L):+.2f} | {ok(slice(0, 1)):.2f} {ok(slice(4, 12)):.2f} | {FAR[m]:4.0f} | {f(right(q, F, L, GA, BINS[:4]))} | {f(lo)}  ({" ".join(str(c) for _, c in lo)}) | {f(lo9)}')
# the ruler: its led hand is the same for every hand, so what each carries follows from the acts alone
FO, RE, OT = 0, 1, 2; g2 = np.random.default_rng(SEED + 77); LAT = (8, 24, 48, 96); Q = 4000
def carry(kindname, seq, opened, last_opening, rng):      # seq: Q x t acts of the pause after the meal ; opened: what opened it ; -> what each of Q hands does at the next glass (3 lot)
    t = seq.shape[1]; out = np.full(Q, opened)
    if kindname == 'again': return np.full(Q, 0)      # its hand has just been led to the food and has slid
    if kindname == 'lot': return np.full(Q, 3)
    if kindname == 'note': return out
    if kindname == 'posture':
        for k in range(t): out = np.where(seq[:, k] != FO, seq[:, k], out)
        return out
    p = float(kindname[3:]) if kindname.startswith('say') else 0.; c = float(kindname[4:]) if kindname.startswith('fade') else 0.; el = (seq != FO).sum(1) if p else 0; keepp = (1 - p) ** el * (1 - c) ** t; return np.where(rng.random(Q) < keepp, out, 3)
def dvb(name, how, t):      # D (another opened it) against B (rest... in life's cells: B opens at 'other', D at 'rest')
    P = {}
    u = g2.integers(4, size=(Q, t)); seq = {'own': np.zeros((Q, t), int), 'lot': np.where(u == 3, RE, np.where(u == 2, OT, FO)), 'rests': np.full((Q, t), RE), 'others': np.full((Q, t), OT), 'eats': np.zeros((Q, t), int)}[how]
    for c, w in (('B', OT), ('D', RE)): r = carry(name, seq, w, 0, g2); P[c] = [float(((r == k) + (r == 3) / 3).mean()) for k in range(3)]
    return .5 * (P['D'][1] - P['B'][1]) + .5 * (P['B'][2] - P['D'][2])
print('\nRULER (guided_long): D against B after eight rounds and then 8 24 48 96 looks with nothing covered, for: its own hand (eats) ; led by lot ; lies still ; the others ; eats')
for h in HANDS: print(f'{h:8s} | ' + ' ; '.join(' '.join(f'{dvb(h, w, t):+.2f}' for t in LAT) for w in ('own', 'lot', 'rests', 'others', 'eats')))
