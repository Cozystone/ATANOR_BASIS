"""slow5: the slow, independent judge of the eight exam rooms in seconds (12-25).
Written from fast4/SECONDS.md (rules of 12-25 05:30) and the old room classes only. No fast code, no paces.py, no roomsZ.py was opened.

Prints one line an infant (what it is at goes to stderr) and writes json.
   python slow5.py N SEED FILE:OPTS [FILE:OPTS ..] [rooms=ADGHKNPR] [paces=1,.5,.25,u] [sit=1] [wiped=N] [dead=0] [out=NAME.json] [again=0]

N        lives an infant in every room; room G gets four times as many (it asks rarely)
FILE     a brain, named from the nursery folder (out/snap/..pt); OPTS the sum of its gifts (3 = as reared; 2051 = the same, gates by time)
paces    seconds from one look to the next: 1, .5, .25, or u = uneven (.25 * 8^u, drawn anew for every look of every life)
sit=1    at one look a second also run the official plain_5.sit with the same dice; its number stands beside mine in the json
dead=0   a belly at or below this is death (0 as in the old rooms; 1e-4 shows how much hangs on rounding when a belly comes to exactly 0)
wiped=N  the rooms that are also lived with the memory wiped at every look (default N, for the timing ruler)
out      where the numbers go (json, in this folder); cells already in it are not run again unless again=1 (a brain file that has changed under its name is noticed and run again)
Per life counts go to cells/ (torch files), so that standard errors and pairs can be worked out later. CPU only."""
import os, sys, time, json, hashlib, glob
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'                 # the card belongs to the rearing run
sys.dont_write_bytecode = True                            # nothing is written outside this folder
HERE = os.path.dirname(os.path.abspath(__file__)); NURSERY = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [NURSERY, os.path.join(NURSERY, 'fast4')]
import torch
torch.set_num_threads(8)
_argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import plain_5 as Pl                                      # the infants' net (beat, fresh, load, felt_of) and the official exam (sit)
import infant2 as I, nursery as N, rooms4, roomsK
sys.argv = _argv
from infant2 import K, D, A, W, GAIN, whole
assert not torch.cuda.is_available() and I.DEV == 'cpu', 'this judge must stay off the card'
HAIR, LIFE = 1e-3, 64.


def put(mask, new, old):
    """new where mask, else old; mask has one entry a life"""
    return torch.where(mask.view(-1, *[1] * (new.dim() - 1)), new, old)


# ------------------------------------------------------------------------------------------------ the rooms
class Seconds:
    """What all eight rooms share: the second each life is in, the belly, the feeling, the questions.
    It stands before the old room class, so what is drawn once a life (start) is the old code and the old dice.
    scene() draws for all lives and keeps the draw only where a life has come to a new second (fresh).
    At one look a second every life is fresh at every look, and the dice fall exactly as in the old room."""
    dead = 0.                                             # a belly at or below this is death (0: the old rule, in single precision as there)
    apart = False                                         # True: of a bite's look only the bite is felt whole, the hunger of that look by the second (another reading, to see what hangs on it)
    def __init__(w, n, g, floor):
        w.sec = torch.full((n,), -1)                      # the whole second of the look before; -1: has not looked yet
        w.c = torch.zeros(n, dtype=torch.double); w.fresh = torch.zeros(n, dtype=torch.bool); w.gone = torch.zeros(n, dtype=torch.long)
        w.o = torch.zeros(n, K, dtype=torch.long); w.look = torch.zeros(n, K, D); w.v = torch.zeros(n, K)
        w.best = torch.zeros(n, dtype=torch.long); w.probe = torch.zeros(n, dtype=torch.bool)
        super().__init__(n, g, True)                      # True: the exam form
        w.floor = floor; assert w.effort == 0 and w.harm == 1
    def sense(w, c, on):
        """the life's clock says c; on: the life is not over"""
        sec = torch.floor(c + HAIR).long(); w.gone = torch.where(on, sec - w.sec, 0); w.fresh = w.gone > 0; w.sec = torch.where(on, sec, w.sec); w.c = c
        if bool(w.fresh.any()): w.scene()
    def pays(w, a, e, d):
        """what the act brings the belly in d seconds, and whether it was a bite swallowed at once"""
        return torch.where(e < K, w.v[w.i, e.clamp(max=K - 1)], 0.) * d, torch.zeros_like(w.fresh)
    def step(w, a, d, on):
        """act a is held for d seconds. Returns the feeling (by the second), what was reached, right among the asked, asked"""
        al = w.alive & on; e = w.eff(a); right = e == w.best; dv, bite = w.pays(a, e, d); w.savour = dv / d * al; w0 = whole(w.store)
        store = (w.store + dv - w.drain * d).clamp(w.floor, 1) * w.alive; died = al & (store <= w.dead)
        r = (whole(store) - w0) / torch.where(bite, 1., d) * al
        if w.apart: mid = whole((w.store + dv).clamp(max=1)); r = torch.where(bite, (mid - w0 + (whole(store) - mid) / d) * al, r)
        w.store = torch.where(on, store, w.store); w.alive = w.alive & ~died; ask = w.probe & w.fresh & al
        return r, e, ask & right, ask


class SecA(Seconds, I.WA):
    """the hidden state moves on when the second is over in which its trigger was met"""
    def start(w):
        super().start(); w.goes = torch.full((w.n,), -1); H = w.w; b = H.b        # goes: where the state will go when this second is over; -1: nowhere
        assert bool((b['ty'][:, :, 0] == N.ORDER).all() and (b['ty'][:, :, 1] == N.NONE).all()), 'exam form: the touch of one particular thing (or place) is the only trigger'
        H.lamp = torch.zeros(w.n, dtype=torch.bool); H.slot = torch.zeros(w.n, K, dtype=torch.long)
    def scene(w):
        f, H, b = w.fresh, w.w, w.w.b; lamp, slot = w.r(w.n) < .5, w.order()
        H.st = torch.where(f & (w.goes >= 0), w.goes, H.st); w.goes = torch.where(f, -1, w.goes)
        H.lamp, H.slot = put(f, lamp, H.lamp), put(f, slot, H.slot)
        now = torch.where(b['lamp'] & H.lamp, (H.st + 1) % N.S, H.st); v = b['val'][w.i, now]              # worth of thing j, or of place j
        w.v = torch.where(b['place'][:, None], v, v.gather(1, H.slot)); w.look = H.look[w.i[:, None], H.slot]; w.lamp = H.lamp.float()
        w.best = w.v.argmax(1); w.probe = w.sec >= 20
    def step(w, a, d, on):
        H, b = w.w, w.w.b; q = a.clamp(max=K - 1); what = torch.where(b['place'], q, H.slot[w.i, q])
        met = on & (a < K) & (what == b['pa'][w.i, H.st, 0]) & (w.goes < 0); w.goes = torch.where(met, b['to'][w.i, H.st, 0], w.goes)
        return super().step(a, d, on)


class SecD(Seconds, I.WD):
    def scene(w):
        w.o = put(w.fresh, w.order(), w.o); w.look = w.base[w.i[:, None], w.o]; w.v = (1 - w.o) * GAIN; w.best = w.v.argmax(1); w.probe = w.sec >= 24


class SecG(Seconds, I.WG):
    def scene(w):
        f, m = w.fresh, w.m; far = w.sec >= 44; lo = w.ri(m - 1, w.n); hi = lo + 1
        if bool((far & f).any()): p = w.r(w.n, m).argsort(1)[:, :2]; lo, hi = torch.where(far, p.amin(1), lo), torch.where(far, p.amax(1), hi)
        o = w.order(); look = torch.stack([w.base[w.i, lo], w.base[w.i, hi], torch.zeros(w.n, D)], 1)[w.i[:, None], o]
        probe = (hi - lo > 1) & (lo > 0) & (hi < m - 1) & ~w.told[w.i, lo] & ~w.told[w.i, hi]
        w.look, w.v, w.probe = put(f, look, w.look), put(f, torch.tensor([GAIN, -GAIN, 0.])[o], w.v), put(f, probe, w.probe); w.best = w.v.argmax(1)
        t = (f & far).nonzero()[:, 0]; w.told[t, lo[t]] = True; w.told[t, hi[t]] = True


class SecH(Seconds, I.WH):
    """new things when a new block of eight seconds is entered; the words sound for the rest of the second in which the new things were first seen"""
    say = 'true'
    def start(w): super().start(); w.block = torch.full((w.n,), -1); w.kind = torch.zeros(w.n, K, D)
    def scene(w):
        f = w.fresh; b8 = w.sec // 8; new = f & (b8 != w.block); w.block = torch.where(new, b8, w.block); w.sound = put(f, torch.zeros(w.n, W), w.sound); w.probe = new
        if bool(new.any()):
            fam = I.QUAD[True]; a, b, x, y = fam[w.ri(len(fam), w.n)].T; out = w.ri(3, w.n); o = w.order(); q = a * 6 + b
            sh, sk = torch.stack([a, a, x, x], 1), torch.stack([b, y, b, y], 1); at = torch.tensor([[0, 2, 3], [0, 1, 3], [0, 1, 2]])[out].gather(1, o)      # the food (0) and two of its three kin
            kind = torch.cat([I.SHAPE[sh.gather(1, at)], I.SKIN[sk.gather(1, at)]], 2) * .7; t = torch.roll(q, 1) if w.say == 'swapped' else q
            words = (I.SAY1[t // 6] + I.SAY2[t % 6]) * (w.say != 'silent')
            w.kind, w.sound, w.v = put(new, kind, w.kind), put(new, words, w.sound), put(new, torch.where(o == 0, GAIN, -GAIN / 2), w.v); w.best = w.v.argmax(1)
        w.look = w.kind


class SecK(Seconds, roomsK.WK):
    def start(w): super().start(); w.strange = torch.zeros(w.n, dtype=torch.bool); w.odd = torch.zeros(w.n, 2)
    def scene(w):
        f, s, m = w.fresh, w.sec.clamp(min=0), w.m; ask = (s >= 8) & (s % 2 == 1); p = (w.r(w.n) * m).long(); p = torch.where(ask, p, torch.where(s >= 8, s // 2 % m, s % m))
        t = (f & ~ask).nonzero()[:, 0]; w.shown[t, p[t]] = True
        pair = w.base[w.i, p]; new = (w.r(w.n) < .5) & ask; pair = put(new, w.looks(2), pair); o = w.order(); z = torch.zeros(w.n, D)
        look = torch.stack([pair[:, 0], put(ask, pair[:, 1], z), z], 1)[w.i[:, None], o]; v = torch.tensor([GAIN, -2 * GAIN, 0.])[o] * ask[:, None]
        w.look, w.v = put(f, look, w.look), put(f, v, w.v); w.lamp = torch.where(f, (~ask).float(), w.lamp)
        w.best = torch.where(f, torch.where(new, K, v.argmax(1)), w.best); w.probe = torch.where(f, ask, w.probe)
        w.strange = f & ask & ~new & ~w.shown[w.i, p]                                                       # a home pair whose good one the infant never saw shown (it can happen only when whole seconds were not looked at)
    def step(w, a, d, on): r, e, hit, ask = super().step(a, d, on); w.odd += torch.stack([hit & w.strange, ask & w.strange], 1); return r, e, hit, ask


class SecP(Seconds, rooms4.WP):
    """new things when a new block of four seconds is entered"""
    def start(w): super().start(); w.block = torch.full((w.n,), -1)
    def scene(w):
        b4 = w.sec // 4; new = w.fresh & (b4 != w.block); w.block = torch.where(new, b4, w.block); w.probe = new & (w.sec >= 32)
        if bool(new.any()): w.look = put(new, (w.r(w.n, K, D) * 2 - 1) * .6, w.look)
        rank = (w.look * w.dir[:, None]).sum(2).argsort(1).argsort(1); w.v = (rank - 1) * GAIN; w.best = rank.argmax(1)


class SecR(Seconds, rooms4.WR):
    """the lamp flips with chance .15 for every whole second gone by; the luck is drawn at the first look of a second and holds for that second"""
    def start(w): super().start(); w.luck = torch.zeros(w.n, dtype=torch.bool); assert bool((w.turn == 32).all())
    def scene(w):
        f = w.fresh
        for k in range(int(w.gone.max())): w.lampnow = w.lampnow ^ ((w.r(w.n) < .15) & (w.gone > k))
        w.lamp = w.lampnow.float(); w.o = put(f, w.order(), w.o); w.look = w.base[w.i[:, None], w.o]; w.v = (w.o == 0) * 1.
        w.free = w.lampnow ^ w.flip ^ (w.sec >= w.turn); w.best = torch.where(w.free, K, w.v.argmax(1)); w.probe = w.sec >= 44; w.luck = torch.where(f, w.r(w.n) < .9, w.luck)
    def pays(w, a, e, d):
        food = torch.where(e < K, w.v[w.i, e.clamp(max=K - 1)], 0.); return w.pay * w.luck * torch.where(w.free, (e == K) * 1., food) * d, torch.zeros_like(w.fresh)


class SecN(Seconds, rooms4.WN):
    """the time since the last meal runs in seconds. Two questions a ripening, and the timing ruler."""
    def start(w):
        super().start(); w.since = w.tau.double(); w.food = torch.zeros(w.n, dtype=torch.long); w.clean = torch.ones(w.n, dtype=torch.bool)
        no = torch.full((w.n,), -1., dtype=torch.double); w.first, w.first_any, w.again, w.when = no.clone(), no.clone(), no.clone(), no.clone(); w.left = torch.zeros(w.n, dtype=torch.bool); w.eaten = torch.zeros(w.n, dtype=torch.long); w.rec = []; w.cut = torch.zeros(w.n, 2); w.kinds = torch.zeros(w.n, 4)
    def scene(w): w.o = put(w.fresh, w.order(), w.o); w.look = w.base[w.i[:, None], w.o]; w.food = (w.o == 0).long().argmax(1)
    def pays(w, a, e, d):
        w.ate = (e == w.food) & (w.since >= w.tau); bite = (.4 * (1 - .2 * (w.since - w.tau).clamp(min=0).float())).clamp(min=0.)
        return torch.where(w.ate, bite, torch.where(e < K, -.06, 0.) * d), w.ate
    def step(w, a, d, on):
        al, c, x, tau = w.alive & on, w.c, w.since, w.tau; w.best = torch.where(x >= tau, w.food, K); r, e, _, _ = super().step(a, d, on); ate = w.ate & al
        # the questions: a second meant is judged at the last look that falls in it, or at the bite
        then, over, late = x + d, c + d + HAIR >= LIFE, w.sec >= 24
        before, ripe1 = al & (x >= tau - 1) & (x < tau), al & (x >= tau) & (x < tau + 1)
        w.clean = torch.where(before, w.clean & (e == K), True); end1, end2 = before & ((then >= tau) | over), ripe1 & (ate | (then >= tau + 1) | over)
        ask = (end1 | end2) & late; hit = ask & torch.where(before, w.clean, ate)
        cut = ask & over & ~ate & torch.where(before, then < tau, then < tau + 1); w.cut += torch.stack([hit & cut, cut], 1)                       # questions cut short by the end of the life
        w.kinds += torch.stack([hit & before, ask & before, hit & ripe1, ask & ripe1], 1)
        # the ruler: when was the food first touched after the last meal
        part = x / tau; touch = al & (e == w.food); w.when = torch.where(touch & (w.first < 0), c, w.when); w.first = torch.where(touch & (w.first < 0), part, w.first)
        w.first_any = torch.where(al & (e < K) & (w.first_any < 0), part, w.first_any); w.again = torch.where(touch & w.left & (w.again < 0), part, w.again)      # any thing at all; the food, once the hand had left it
        t = (ate & late & (w.eaten > 0)).nonzero()[:, 0]; w.rec.append(torch.stack([t.double(), w.first[t], tau[t].double(), w.when[t], c[t], w.first_any[t], w.again[t]], 1))      # REC: life | first touch of the food, as a share of the ripening time | ripening time | the life's clock at that touch, and at the bite | first touch of any thing | first touch of the food after the hand had left it (-1: it never left it)
        w.left = (w.left | (al & ~touch)) & ~ate; w.first, w.first_any, w.again = (torch.where(ate, -1., q) for q in (w.first, w.first_any, w.again)); w.eaten += ate; w.since = torch.where(on, torch.where(ate, 0., then), x)
        return r, e, hit, ask


ROOMS = dict(A=SecA, D=SecD, G=SecG, H=SecH, K=SecK, N=SecN, P=SecP, R=SecR)


# ------------------------------------------------------------------------------------------------ an infant lives in it
def gaps(pace, n, g):
    return torch.full((n,), pace) if pace != 'u' else .25 * 8 ** torch.rand(n, generator=g)


@torch.no_grad()
def judge(p, room, n, seed, opts, pace, wipe=False, choose=None, spy=None):
    """M infants, n lives each, in the exam form of one room at one pace. Returns right and asked for every life (M x n), and the room.
    choose(w): another chooser in the infant's place (for tests). spy(..): is shown every look (for tests)."""
    M = len(p['where']) if p else 1; B = M * n; g, gd = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 777777)
    w = ROOMS[room](B, g, 0. if room == 'H' else .2); V = lambda x: x.view(M, n, *x.shape[1:]).float(); i = torch.arange(B); one = torch.eye(A)
    st = Pl.fresh(M, n, opts=opts); felt = torch.zeros(B, 17); c = torch.zeros(B, dtype=torch.double); el = torch.ones(B); hits, asks = torch.zeros(B), torch.zeros(B)
    while True:
        on = c + HAIR < LIFE
        if not bool(on.any()): break
        d = gaps(pace, B, gd); w.sense(c, on); st = Pl.fresh(M, n, opts=opts) if wipe else st; al = (w.alive & on).float(); look, store = w.look, w.store
        if choose is None: wish, _, _, st = Pl.beat(p, V(look), V(store), V(w.lamp), V(w.sound), V(felt), st, opts, el.view(M, n)); a = wish.reshape(B, A).argmax(1)
        else: a = choose(w)
        r, e, hit, ask = w.step(a, d, on); hits += hit; asks += ask
        if spy: spy(w, c, d, on, a, e, r, hit, ask, look, store, felt, el)
        felt = Pl.felt_of(look, e, a, w.savour if opts & getattr(Pl, 'TASTE', 0) else r, al)
        if choose is None: led = st[3].view(B, A, A); k = al > 0; led[i[k], a[k]] = one[e[k]]
        c = c + d.double(); el = d
    return hits.view(M, n), asks.view(M, n), w


# ------------------------------------------------------------------------------------------------ numbers
def share(hit, ask):
    """right share of one infant and its standard error, a life being the unit (questions of one life are not independent)"""
    n, t = len(hit), float(ask.sum())
    if t == 0: return float('nan'), float('nan')
    q = float(hit.sum()) / t; return q, float((n / (n - 1) * ((hit - q * ask) ** 2).sum()).sqrt()) / t


def middle(x, life, n, draws=200):
    """middle value of x and its standard error (lives drawn anew with replacement)"""
    if len(x) == 0: return float('nan'), float('nan')
    v, o = x.sort(); life = life[o].long(); g = torch.Generator().manual_seed(1); m = []
    for _ in range(draws): c = torch.bincount(torch.randint(0, n, (n,), generator=g), minlength=n)[life].cumsum(0); m.append(float(v[int((c * 2 < c[-1]).sum().clamp(max=len(v) - 1))]))
    return float(x.median()), float(torch.tensor(m).std())


def ruler(w, m, n):
    """the timing ruler of 12-23 10:20 for infant m: middle of |time of the first touch of the food after a meal / ripening time - 1| over the meals eaten from 24 s on.
    Beside it the same number under other readings: any = first touch of any thing; from24 = the touch itself from 24 s on; again = first touch after the hand had once left the food. held: share of meals after which the hand was still on the food at the next look"""
    r = torch.cat(w.rec); r = r[(r[:, 0] >= m * n) & (r[:, 0] < (m + 1) * n)]; e = (r[:, 1] - 1).abs(); mid, se = middle(e, r[:, 0] - m * n, n); med = lambda x: float(x.median()) if len(x) else float('nan')
    return dict(middle=mid, se=se, meals=len(r), any=med((r[:, 5] - 1).abs()), from24=med(e[r[:, 3] >= 24 - HAIR]), again=med((r[r[:, 6] >= 0, 6] - 1).abs()), held=float((r[:, 1] == 0).double().mean()) if len(r) else float('nan'),
        first=[float(r[:, 1].quantile(z)) if len(r) else float('nan') for z in (.1, .25, .5, .75, .9)], by_time={int(t): [med(e[r[:, 2] == t]), int((r[:, 2] == t).sum())] for t in (5, 8, 11, 14, 17)})


def name(f, o): return os.path.basename(f)[:-3] + ':' + str(o)


def cellfile(out, o, key, names):
    """where the counts of every life of one cell are kept; the mark at the end stands for the infants that lived it together, so that other infants under the same out never write over them"""
    return os.path.join(HERE, 'cells', f'{os.path.basename(out)[:-5]}_{o}_{key.replace(" ", "_")}_{hashlib.md5(" ".join(names).encode()).hexdigest()[:6]}.pt')


def perlife(out, q, key):
    """the counts of infant q in one cell: right and asked for every life, N's ruler rows with lives numbered from 0; the newest file if there are several"""
    b, o = os.path.basename(out)[:-5], q.split(':')[1]; found = []
    for f in glob.glob(os.path.join(HERE, 'cells', f'{glob.escape(b)}_{o}_{key.replace(" ", "_")}_{"[0-9a-f]" * 6}.pt')):
        z = torch.load(f, weights_only=True)
        if q in z['names']: found.append((os.path.getmtime(f), f, z))
    assert found, f'no lives kept for {q} {key} under {b}'; z = max(found, key=lambda x: x[:2])[2]; m, L, r = z['names'].index(q), z['hit'].shape[1], z['rec']
    if r is not None: r = r[(r[:, 0] >= m * L) & (r[:, 0] < (m + 1) * L)].clone(); r[:, 0] -= m * L
    return z['hit'][m].double(), z['ask'][m].double(), r


def main(argv):
    flags = dict(x.split('=', 1) for x in argv if '=' in x); rest = [x for x in argv if '=' not in x]; n, seed, who = int(rest[0]), int(rest[1]), [x.rsplit(':', 1) for x in rest[2:]]
    rooms, paces = flags.get('rooms', 'ADGHKNPR'), [x if x == 'u' else float(x) for x in flags.get('paces', '1,.5,.25,u').split(',')]; sit, wiped, again = flags.get('sit', '1') == '1', flags.get('wiped', 'N'), flags.get('again', '0') == '1'; Seconds.dead = float(flags.get('dead', 0))
    out = os.path.join(HERE, flags.get('out', f'slow5_{n}_{seed}.json')); J = json.load(open(out)) if os.path.exists(out) else dict(n=n, seed=seed, cells={}); assert (J['n'], J['seed']) == (n, seed), 'this json holds other lives'; cells = J['cells']; os.makedirs(os.path.join(HERE, 'cells'), exist_ok=True)
    groups, marks = {}, J.setdefault('brains', {})
    for f, o in who:
        groups.setdefault(int(o), []).append(f); q = name(f, o); mark = hashlib.md5(open(f, 'rb').read()).hexdigest()[:12]
        if marks.get(q, mark) != mark: print(f'  {q}: another brain under the same name, its old cells are dropped', file=sys.stderr); cells.pop(q, None)
        marks[q] = mark
    def save(): json.dump(J, open(out + '.part', 'w'), indent=0); os.replace(out + '.part', out)
    for o, files in groups.items():
        p = Pl.load(files); names = [name(f, o) for f in files]
        for room in rooms:
            k = 4 * n if room == 'G' else n
            for pace in paces:
                for wipe in ((False, True) if room in wiped else (False,)):
                    key = f'{room} {pace if pace == "u" else f"{pace:g}"}{" wiped" if wipe else ""}'
                    if not again and all(key in cells.get(q, {}) for q in names): continue
                    t0 = time.time(); hit, ask, w = judge(p, room, k, seed, o, pace, wipe); sec = time.time() - t0
                    torch.save(dict(names=names, hit=hit.char(), ask=ask.char(), rec=torch.cat(w.rec) if room == 'N' else None, cut=w.cut if room == 'N' else None, kinds=w.kinds if room == 'N' else None, odd=w.odd if room == 'K' else None), cellfile(out, o, key, names))
                    for m, q in enumerate(names):
                        x, se = share(hit[m], ask[m]); z = dict(right=x, se=se, lives=k, asked=int(ask[m].sum()), alive=float(w.alive.view(len(files), k)[m].float().mean()))
                        if room == 'N': s = slice(m * k, m * k + k); c, kd = w.cut[s].sum(0), w.kinds[s].sum(0); z.update(ruler=ruler(w, m, k), cut_short=[int(c[0]), int(c[1])], kept_off=float(kd[0] / kd[1]), taken=float(kd[2] / kd[3]))
                        if room == 'K': z['never_shown'] = [int(x) for x in w.odd[m * k:m * k + k].sum(0)]
                        cells.setdefault(q, {})[key] = z
                    if pace == 1 and sit and not wipe or pace == 1 and sit and room == 'N':
                        off = Pl.sit(p, room, k, seed, o, wipe=wipe, fed=room != 'H')
                        for m, q in enumerate(names): cells[q][key]['sit'] = float(off[m])
                    save(); print(f'  {time.strftime("%H:%M:%S")} gifts {o} room {key}: {len(files)} infants x {k} lives, {sec:.0f} s |', ' '.join(f'{cells[q][key]["right"]:.3f}' for q in names), file=sys.stderr, flush=True)
    for f, o in who:        # one line an infant
        q = name(f, o); s = []
        for room in rooms:
            keys = [f'{room} {x if x == "u" else f"{x:g}"}' for x in paces]; s.append(f'{room} ' + ' '.join(f'{cells[q][k]["right"]:.3f}' for k in keys if k in cells[q]))
            if room == 'N': s.append('N timing ' + ' '.join(f'{cells[q][k]["ruler"]["middle"]:.3f}' + (f'(wiped {cells[q][k + " wiped"]["ruler"]["middle"]:.2f})' if k + ' wiped' in cells[q] else '') for k in keys if k in cells[q]))
        print(q, '| paces', ' '.join(str(x) for x in paces), '|', ' | '.join(s), flush=True)


if __name__ == '__main__': main(sys.argv[1:])
