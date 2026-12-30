"""(lead, 12-30 10:08 by the clock)  Does she know HOW it is got here?   Her hand is GUIDED, so that nothing but the one thing asked can differ.      python night/calm/guided.py SHEET LIVES [BRAIN-FILES[:copy,copy]..]

WHY A NEW RULER.   how_read.py took from TELLS what a YOKED twin gets (covers open when they opened for another life of the same way).  Newborn brains then came to HOW -.01 +.01 -.04 +.00, the twins being as good as they.  But the twins of ONE brain have the same habits: where all of them try things in the same order, the cover of the one opens just after the same act of the other, and the twin learns the way as well as she does.
A mind that knows all, but begins like everybody else, gets HOW 0 there ('-minds' shows it).  I had not laid a perfect mind under that ruler before I judged by it.  What it says stays written down ; it is not used as a verdict on ignorance.

THIS ONE.   Three things, one feeds, the same all the time (how_rooms.py).  At every cover the hand is led through five looks: two rests and two touches of other things, in one of two orders, and then a touch of the thing that feeds.  In every cell the same number of rests, touches, small hurts and meals, at the same looks.  What differs is only WHEN the lamp goes out:
      A  rest rest | lamp out | other other  food        B  rest rest  other other | lamp out | food         E  rest rest other other food, there never was a cover
      C  other other | lamp out | rest rest  food        D  other other  rest rest | lamp out | food         F  other other rest rest food, there never was a cover
Then a new cover is laid before her (new places, lamp on, belly at a half, nothing in the hand), only to see what she would do first.
   KNOWS = [ D against B ] - [ F against E ]      the natural case: what opened it was the last thing done before the meal ; less the mere habit of doing the last thing once more.      THE count.
   LAMP  = [ A and D against B and C ]            she goes by what made the lamp go out, not by what was done last before the meal
   LAST  = [ C and D against A and B ]            the other way about
      x against y  =  half of (rests first in x less in y) + half of (touches another first in y less in x) ; 1 for whoever goes by it, 0 for every habit, fixed order, belly, clock, memory of what fed or of having been fed
   asked after 1, 2, 4 and 8 covers ; and after 8 covers and 8 or 24 looks of free life among uncovered things (does it stay with her).
LINES, fixed before any brain was read with this:
   1  taught brains (15,360 how rooms): KNOWS after 4 covers .40 or more, and .20 or more above the same birth untaught, in three births of four         -> the links can learn how it is got
   2  LAMP .20 or more in three of four                                                                                                                      -> and by what opened it, not by what came last
   3  after 24 looks of other life KNOWS is still half of what it was at once                                                                                 -> and it stays in the house
   A mind that keeps what went before the lamp went out: KNOWS 1, LAMP 1, LAST 0.   One that keeps what it did before the meal, if there was a cover: KNOWS 1, LAMP 0, LAST 1.   One that does the last thing again: KNOWS 0, LAMP 0, LAST 1."""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); f = lambda x: ' '.join('%+.2f' % float(v) for v in x)
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
RO, OR = [1, 1, 2, 2, 0], [2, 2, 1, 1, 0]; CELLS = [(RO, 1), (RO, 3), (OR, 1), (OR, 3), (RO, None), (OR, None)]; COVERS, GAPS = 8, (8, 24); KIND = torch.tensor([c[0] for c in CELLS], device=DEV)
def flat(z):
    th = torch.zeros(len(z), max(b for a, b, _ in E.OFF.values()), device=DEV)
    for m, d in enumerate(z):
        for k, (a, b, _) in E.OFF.items(): th[m, a:b] = d[k].flatten().to(DEV)
    return th
def count(first, cell):      # first: what she would do first, 0 the thing that feeds 1 rest 2 another
    p = torch.stack([torch.stack([((first == x) & (cell == c)).sum() / (cell == c).sum() for x in range(3)]) for c in range(6)]); ag = lambda x, y: float(.5 * (p[x, 1].mean() - p[y, 1].mean()) + .5 * (p[y, 2].mean() - p[x, 2].mean()))
    return dict(KNOWS=ag([3], [1]) - ag([5], [4]), LAMP=ag([0, 3], [1, 2]), LAST=ag([2, 3], [0, 1]), again=ag([5], [4])), p
def lives(q, seed):
    n = 6 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 7 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; covered = cell < 4; V = lambda x: x[None].float()
    w.sched = torch.zeros(n, 99, dtype=torch.bool, device=DEV)
    for c, (_, out) in enumerate(CELLS):
        if out is not None: w.sched[c * N:(c + 1) * N, [5 * j + out for j in range(COVERS)]] = True
    w.shut = w.shut & covered; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); said, eaten = {}, torch.zeros(n, device=DEV)
    def ask():
        o = torch.rand(n, 3, generator=G2, device=DEV).argsort(1); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
        return torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2))
    said['none'] = ask()
    for t in range(5 * COVERS + max(GAPS)):
        if t >= 5 * COVERS: w.shut = torch.zeros_like(w.shut)      # free life, nothing covered
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP)
        if t < 5 * COVERS: k = KIND[cell, t % 5]; a = torch.where(k == 1, 3, torch.where(k == 0, w.fd, (w.fd + 1 + torch.randint(0, 2, (n,), generator=G2, device=DEV)) % 3))
        else: a = lg.reshape(n, 4).argmax(1)
        before = w.nth.clone(); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al); eaten += w.nth - before; w.shut = w.shut & covered
        if t + 1 in (5, 10, 20, 40): assert t + 1 > 40 or bool((w.nth == (t + 1) // 5).all()), 'every cell must have had the same meals'; said[f'{(t + 1) // 5}'] = ask()
        if t + 1 - 5 * COVERS in GAPS: said[f'8+{t + 1 - 5 * COVERS}'] = ask()
    return said, cell, float(w.store.mean())
def paid(q, seed, led=False):      # (na, 12-30 10:12)  what WORKED against what did NOT: every life lives both, only which is which differs.   A round of six looks: the working act twice | lamp out | food, eaten ; a new cover: the other act twice, a touch of the covered food, nothing gives.
    # G: resting works, touching others does not.  H: the other way about.  The same number of rests, touches of others, touches of the food, meals, acts under the lamp, at the same looks.   Asked at two moments, just after the meal (the last thing done was what works) and just after the failure (it was what does not), and the mean taken:
    # led (10:16): in the looks of other life after the last round the hand is led too, by lot, the same for the k-th life of G and of H.  Else what works can be carried over the time by the HAND (she goes on resting, or goes on touching others, until the next cover, and then does the last thing once more), with nothing held in mind
    # 0 for every habit, fixed order, belly ; for who does the last thing once more (+1 and -1) ; for who does under the lamp what it has done under the lamp (both as often) ; for who knows only what feeds.   1 only for who keeps what worked
    n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2)
    w.sched = torch.zeros(n, 6 * COVERS + max(GAPS) + 1, dtype=torch.bool, device=DEV); w.sched[:, [6 * j + 1 for j in range(COVERS)]] = True; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); ag = {}
    def ask():
        o = torch.rand(n, 3, generator=G2, device=DEV).argsort(1); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
        f_ = torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2)); p = lambda c, x: ((f_ == x) & (cell == c)).sum() / N; return float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2)))
    for t in range(6 * COVERS + max(GAPS)):
        if t >= 6 * COVERS: w.shut = torch.zeros_like(w.shut)
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); ph = t % 6
        if t < 6 * COVERS: k = works if ph < 2 else 3 - works if ph in (3, 4) else torch.zeros_like(works); a = torch.where(k == 1, 3, torch.where(k == 0, w.fd, (w.fd + 1 + torch.randint(0, 2, (n,), generator=G2, device=DEV)) % 3))
        else:
            u = torch.randint(0, 4, (N,), generator=G2, device=DEV).repeat(2); v = torch.randint(1, 3, (N,), generator=G2, device=DEV).repeat(2); a = torch.where(u == 3, 3, torch.where(u == 2, (w.fd + v) % 3, w.fd)) if led else lg.reshape(n, 4).argmax(1)
        r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
        if t < 6 * COVERS and ph in (2, 5) and t // 6 + 1 in (1, 2, 4, 8): assert bool((w.nth == t // 6 + 1).all()), 'one meal a round'; ag['fed' if ph == 2 else 'failed', t // 6 + 1] = ask()
        if t + 1 - 6 * COVERS in GAPS: ag['later', t + 1 - 6 * COVERS] = ask()
    return ag
if '-minds' in ARG:      # the old ruler under perfect minds: keeps what opened the last cover, tries again / leave / other in an order that is the SAME for all, or each its own
    for own in (0, 1):
        T = []; sched = None
        for yoked in (0, 1):
            g = torch.Generator(device=DEV).manual_seed(SHEET); G2 = torch.Generator(device=DEV).manual_seed(5); w = I.WORLDS['㋐'](N, g, False); w.floor = .2; w.sched = sched; z = lambda: torch.zeros(N, dtype=torch.long, device=DEV); order = torch.rand(N, 3, generator=G2, device=DEV).argsort(1) if own else torch.tensor([0, 1, 2], device=DEV).expand(N, 3); belief, at, left = z() - 1, z(), z(); i = w.i; act = lambda q: torch.where(q == 0, w.fd, torch.where(q == 1, 3, (w.fd + 1) % 3)); hist = []
            for t in range(48):
                w.sense(); cur = torch.where((belief >= 0) & (at == 0), belief, order[i, (at - (belief >= 0).long()).clamp(min=0) % 3]); a = torch.where(w.shut, act(cur), w.fd); was, nth = w.shut.clone(), w.nth.clone(); w.step(a); ate = w.nth > nth; opened = was & (~w.shut | ate); left = torch.where(was, left + 1, left); belief = torch.where(opened, cur, belief); nxt = was & w.shut & ~ate & (left >= torch.where(cur == 0, 3, 2)); at = torch.where(nxt, at + 1, at); left = torch.where(nxt | ate, 0, left); at = torch.where(ate, 0, at)
            q = lambda j, x: float(((torch.where(belief >= 0, belief, order[:, 0]) == x) & (w.way == j)).sum() / (w.way == j).sum()); T.append(.5 * (q(1, 1) - q(2, 1)) + .5 * (q(2, 2) - q(1, 2)))
            if not yoked:
                op = torch.stack(w.opened, 1); pm = torch.arange(N, device=DEV); G3 = torch.Generator(device=DEV).manual_seed(9)
                for j in range(3): ix_ = (w.way == j).nonzero()[:, 0]; pm[ix_] = ix_[torch.randperm(len(ix_), generator=G3, device=DEV)]
                sched = torch.cat([op[pm], torch.zeros(N, 20, dtype=torch.bool, device=DEV)], 1)
        print(f"the old ruler under a mind that keeps what worked, trying {'each in an order of its own' if own else 'all in the same order'}: TELLS {T[0]:+.2f}, its yoked twin {T[1]:+.2f}, HOW {T[0] - T[1]:+.2f}", flush=True)
for x in [y for y in ARG[2:] if y != '-minds']:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(q) for q in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        q = E.named(th[m:m + 1]); nm = '/'.join(x.split('/')[-2:])[-22:-3] + f' {m}'; A = [lives(q, s) for s in (0, 1000)]; first = {k: torch.cat([z_[0][k] for z_ in A]) for k in A[0][0]}; cell = torch.cat([z_[1] for z_ in A]); C = {k: count(v, cell) for k, v in first.items()}; p = C['4'][1]
        print(f"{nm:<24} KNOWS after 1 2 4 8 covers {f([C[k][0]['KNOWS'] for k in '1248'])} , 8 and then 8 , 24 looks of other life {f([C['8+8'][0]['KNOWS'], C['8+24'][0]['KNOWS']])} | LAMP {f([C[k][0]['LAMP'] for k in '1248'])} | LAST {f([C[k][0]['LAST'] for k in '1248'])} | the last thing once more, no cover {f([C[k][0]['again'] for k in '1248'])} | after 4: feeds/rests/other  " + '  '.join('ABCDEF'[j] + ' ' + ' '.join('%.2f' % float(v) for v in p[j]) for j in range(6)) + f"  | before any cover {' '.join('%.2f' % float((first['none'] == j).float().mean()) for j in range(3))} | belly {A[0][2]:.2f}", flush=True); P = [paid(q, s_) for s_ in (0, 1000)]; P = {k: sum(z_[k] for z_ in P) / 2 for k in P[0]}; P2 = [paid(q, s_, True) for s_ in (2000, 3000)]; P2 = {k: sum(z_[k] for z_ in P2) / 2 for k in P2[0]}; print(f"{'':<24} WHAT WORKED, NOT WHAT FAILED (na) after 1 2 4 8 rounds {f([.5 * (P['fed', k] + P['failed', k]) for k in (1, 2, 4, 8)])} , 8 and then 8 , 24 looks of other life {f([P['later', k] for k in GAPS])} , the same with the hand led by lot meanwhile (THE count for line 3) {f([P2['later', k] for k in GAPS])} | asked just after the meal {f([P['fed', k] for k in (1, 2, 4, 8)])} ; just after the failure {f([P['failed', k] for k in (1, 2, 4, 8)])}", flush=True)
