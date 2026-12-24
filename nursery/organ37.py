"""One common ground for all cells (12-24 21:05). organ36, but the brain's cells are not dealt out 128 to a sheet: all M x C of them are one pool, and the least needed cell of the whole brain gives way.
Why: in lives of 40 rooms of four mixed kinds what is lost is lost by want of room (names the good thing in rooms 1-3 ago .81-.86, 4-20 ago .69-.72, older .62; never seen .57). A sheet that hears what matters needs 6-12 cells a room, so 128 cells last 10-20 rooms,
while sheets that hear too much burn a new cell at nearly every event for nothing.
  need     log(1 + times used) - .5 log(1 + beats since) + GM x log(merit of its sheet)      merit = how loud the sheet has been over its life (use / age), never below FLOOR / M
  a newborn cell gets a place only from a cell needed less than itself
  PGJ      the four senses of 'just now' are drawn into a guess with this chance (the others PG)
  BG       a cell is born only when the shelf as a whole had not foretold what happened (squared error above BG; 0: whenever a sheet did not know). What others already foretell need not be written down again (12-24 21:10)
  REV=1    (12-24 21:25) spontaneous recovery: a cell keeps what it said when it was last put to the test (S). While awake and untested its word fades (the span of its sheet), so that a being tries again where a rule keeps turning;
           but when it wakes from a sleep longer than REST its word is back as it was.   Why: of 512 cells a sheet, with spans 1-1024 the answers for rooms 13-40 ago were named .62/.50, with spans 256-4096 .90/.75: half of the sheets had let them fade within 32 beats.
  POOL=0: organ36
------ organ36:
What has just happened, taken apart (12-24 20:55). organ35, but the sense 'felt' (17 numbers in one bundle: the look of what was reached, where it was, the act, how it felt) is four senses, so that a guess can hear one without the others.
  SPLIT=0: organ35.   Measured on rules that turn on what was just eaten (after_look, after_place), where the bundle gave .35-.50 / .51-.75.
------ organ35:
On waking from a long sleep, everybody who knows is heard alike (12-24 20:45). organ28 with one more rule, inside the organ (the being is told nothing).
  A place left long ago wakes cells that slept for long. When at least WAKE of all answers come from such cells, the voice is dealt out anew: exp(-TR x mean error of the cells now awake) for each sheet, whatever it had been before.
  Everything else (a place never seen, a place one stays in) is as in organ28.   env as organ28, and WAKE (2 = never: organ28)  REST  TR
  DAWN=1: after a night every cell has slept long, so a being that wakes up where it fell asleep hears again those who know the place
------ organ28:
A shelf on which a guess must earn its seat (12-24 19:45).
Measured before this: with the four right guesses put on the shelf by hand, a life whose rooms alternate between four kinds does .77-.81 in the first 24 beats of a room (random shelf .73-.75, one who knows all four kinds .87).
So choosing can give .05 there, and organ26/27 lost instead of won because one night turned two thirds of the shelf over to the first room's concept.

The parts
  cell     takes an unknown situation in whole, in one stroke; a known one only mends what the cell says; ages as much as it is awake; the least needed cell gives way (how often, how lately)
  sheet    a handful of the senses = a guess at what matters here
  voice    multiplied by exp(-BETA error^2) at every event; ALPHA of all voice flows back to what the nights have found (the prior), not to everybody alike
  stretch  a run of scenes kept whole, from when the being fails to foretell until it foretells again: SLOTS stretches of at most LEN scenes, a random old one gives way
  night    guesses (the shelf, children of what explained some stretch best, wholly new ones) re-live the stretches from empty. A stretch is explained by the one guess that would have known soonest.
           A guess gets a seat only if it lowers what is left unexplained by more than PRICE (greedy facility location). Seats nobody earned stay as they were; TURN of them get a new guess each night.
           Prior voice = the share of stretches a guess explains (A0 = weight of 'something else yet').
python organ28.py WIRE rooms|life     env M C KAP TH RATE BETA ALPHA SPAN NIGHT GEN KIDS SLOTS LEN GATE PRICE TURN A0 MUT FRESH KEEPB SLEEP ROOMS KIND1 N NOV SHELF PG NOISE"""
import os, sys, math
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
WIRE, WHAT = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, KAP, TH, RATE, BETA, ALPHA = E('M', 24), E('C', 128), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 1.), E('ALPHA', .01); LO, HI = [float(x) for x in os.environ.get('SPAN', '4,4096').split(',')]
SLEEP, NIGHT, GEN, KIDS, SLOTS, LEN, GATE, PRICE, TURN, A0, MUT, FRESH, KEEPB = E('SLEEP', 1), E('NIGHT', 256), E('GEN', 2), E('KIDS', 24), E('SLOTS', 16), E('LEN', 32), E('GATE', .06), E('PRICE', 1.), E('TURN', 2), E('A0', 2.), E('MUT', .15), E('FRESH', .25), E('KEEPB', .25)
ROOMS, KD, n, NOV, SHELF, PG, NOISE = E('ROOMS', 12), os.environ.get('KIND1'), E('N', 48), E('NOV', .5), E('SHELF', 'dice'), E('PG', .5), E('NOISE', 0.); WAKE, REST, TR = E('WAKE', .25), E('REST', 64.), E('TR', 16.); DAWN = E('DAWN', 1); POOL, GM, FLOOR, PGJ = E('POOL', 1), E('GM', 1.), E('FLOOR', .2), E('PGJ', .2); BG = E('BG', 0.); REV = E('REV', 1)
torch.set_default_device(DEV); r2 = 2 ** .5; SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, **(dict(ate=D, came=A, went=A, feel=1) if os.environ.get('SPLIT', '1') == '1' else dict(felt=D + 2 * A + 1))); G = len(SZ); EYE = torch.eye(A); own = torch.repeat_interleave(torch.arange(G), torch.tensor(list(SZ.values()))); dim = len(own); ar = torch.arange
RIGHT = [x + [0] * (G - 6) for x in ([1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 1, 0])]


PGS = torch.tensor([PGJ if k in ('ate', 'came', 'went', 'feel') else PG for k in SZ])
def draw(B, m, g):
    span = LO * (HI / LO) ** torch.rand(B, m, generator=g)
    if SHELF == 'four': return torch.tensor(RIGHT).float()[ar(m) % 4].expand(B, -1, -1).clone(), span
    pk = (torch.rand(B, m, G, generator=g) < PGS).float(); pk[..., 0] = torch.where(pk.sum(2) == 0, 1., pk[..., 0]); return pk, span


class Memory:
    PARTS = ('pk', 'span', 'P', 'P2', 'V', 'cnt', 'last', 'L', 'pri', 'use', 'age', 'X', 'N', 'W', 'S')

    def __init__(s, pk, span):
        B, m = pk.shape[:2]; s.pk, s.span, s.B, s.m, s.b, s.born = pk, span, B, m, ar(B), 0.
        s.P, s.P2, s.V, s.cnt, s.last = torch.zeros(B, m, C, dim), torch.zeros(B, m, C), torch.zeros(B, m, C, 3), torch.zeros(B, m, C), torch.zeros(B, m, C); s.L, s.pri = torch.full((B, m), 1. / m), torch.full((B, m), 1. / m); s.use, s.age, s.X, s.N, s.W = torch.zeros(B, m), torch.zeros(B, m), torch.zeros(B, m, C), torch.zeros(B, m, C), torch.zeros(B, m, C); s.S = torch.zeros(B, m, C, 3)

    def ask(s, u, t=None):      # u: lives x questions x senses
        s.u = u; B, J = u.shape[:2]; q2 = torch.zeros(B, J, G).index_add_(2, own, u * u); d2 = (q2 @ s.pk.transpose(1, 2)).transpose(1, 2)[:, :, None] + s.P2[..., None] - 2 * (s.P.view(B, s.m * C, dim) @ u.transpose(1, 2)).view(B, s.m, C, J)
        s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.sim.sum(2)
        if REV and t is not None: s.V = torch.where(((s.sim.amax(3) >= TH) & (t - s.W > REST))[..., None], s.S, s.V)
        s.each = (s.sim.transpose(2, 3) @ s.V) / s.sum.clamp(min=1)[..., None]; 
        if t is not None:
            sm, bc = s.sim.max(2); kn = (sm >= TH).float(); g = lambda v: v.gather(2, bc); slept = (kn * (t - g(s.W) > REST)).mean((1, 2)); X, N = (g(s.X) * kn).sum(2), (g(s.N) * kn).sum(2); new = (-TR * (X + .25) / (N + 1)).softmax(1); s.back = slept >= WAKE; s.L = torch.where(s.back[:, None], new, s.L); s.W = torch.where(s.sim.amax(3) >= TH, float(t), s.W)
        return (s.each * s.L[:, :, None, None]).sum(1)

    def write(s, j, on, y, t):      # t: a clock time, one number or one for each life
        T = t if torch.is_tensor(t) else torch.full((s.B,), float(t)); s.V *= (-s.sim.amax(3) / s.span[..., None]).exp()[..., None]; b = s.b; sim = s.sim[b, :, :, j]; er = y[:, None] - s.each[b, :, j]; best, bc = sim.max(2); known = best >= TH; o = on[:, None]; dull = (y[:, 2] - (s.L * s.each[b, :, j, 2]).sum(1)).square()[:, None] <= (0. if torch.is_tensor(t) else BG) - 1e-9
        s.V += (RATE * o * known.float())[..., None, None] * (sim / s.sum[b, :, j].clamp(min=1e-6)[..., None])[..., None] * er[:, :, None]
        need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + (T[:, None, None] - s.last).clamp(min=0)).log(), -99.); c = torch.where(known, bc, need.argmin(2)); birth = (~known) & (o > 0) & ~dull; l, m = birth.nonzero(as_tuple=True); cc = c[l, m]; im = (s.u[b, j][:, None] * s.pk[:, :, own])[l, m]
        s.P[l, m, cc], s.P2[l, m, cc], s.V[l, m, cc], s.cnt[l, m, cc], s.X[l, m, cc], s.N[l, m, cc], s.W[l, m, cc] = im, im.square().sum(1), y[l], 0., 0., 0., T[l]; s.S[l, m, cc] = y[l]; l2, m2 = (known & (o > 0)).nonzero(as_tuple=True); s.S[l2, m2, bc[l2, m2]] = s.V[l2, m2, bc[l2, m2]]; s.born += len(l) / (s.B * s.m); oo = o * (known | birth)
        s.cnt.scatter_add_(2, c[..., None], oo[..., None].contiguous()); s.last.scatter_(2, c[..., None], torch.where(oo > 0, T[:, None].expand(-1, s.m), s.last.gather(2, c[..., None])[..., 0])[..., None])
        x = er[..., 2] ** 2; kn = (oo * known)[..., None]; s.X.scatter_add_(2, c[..., None], x[..., None] * kn); s.N.scatter_add_(2, c[..., None], kn.contiguous()); z = s.L * (-BETA * x).exp(); z = z / z.sum(1, keepdim=True).clamp(min=1e-30); s.L = torch.where(o > 0, (1 - ALPHA) * z + ALPHA * s.pri, s.L); s.use, s.age = s.use + o * s.L, s.age + o; return x

    def take(s, idx):
        for k in Memory.PARTS: x = getattr(s, k); setattr(s, k, x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])))
        s.m = idx.shape[1]

    def join(s, o):
        for k in Memory.PARTS: setattr(s, k, torch.cat([getattr(s, k), getattr(o, k)], 1))
        s.m += o.m


class Pool:
    """the same memory with one common ground: every cell carries the number of the sheet it belongs to"""
    def __init__(s, pk, span): B, m = pk.shape[:2]; T = m * C; s.pk, s.span, s.B, s.m, s.T, s.b, s.born = pk, span, B, m, T, ar(B), 0.; z = lambda *d: torch.zeros(B, *d); s.P, s.P2, s.V, s.cnt, s.last, s.X, s.N, s.W = z(T, dim), z(T), z(T, 3), z(T), z(T), z(T), z(T), z(T); s.S = z(T, 3); s.sh = ar(m).repeat_interleave(C).expand(B, -1).clone(); s.L, s.pri, s.use, s.age = z(m) + 1. / m, z(m) + 1. / m, z(m), z(m)
    def by(s, x): return torch.zeros(s.B, s.m, *x.shape[2:]).scatter_add_(1, s.sh.view(s.B, s.T, *[1] * (x.dim() - 2)).expand_as(x), x)      # cells -> sheets, sum
    def of(s, x): return x.gather(1, s.sh.view(s.B, s.T, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))      # sheets -> cells
    def need(s, T): return torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + (T - s.last).clamp(min=0)).log() + GM * s.of(s.merit()), -99.)
    def merit(s): return (s.use / s.age.clamp(min=1)).clamp(min=FLOOR / s.m).log()
    def ask(s, u, t=None):
        s.u = u; B, J = u.shape[:2]; q2 = torch.zeros(B, J, G).index_add_(2, own, u * u) @ s.pk.transpose(1, 2); d2 = s.of(q2.transpose(1, 2)) + s.P2[..., None] - 2 * (s.P @ u.transpose(1, 2)); s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.by(s.sim)
        if REV and t is not None: s.V = torch.where(((s.sim.amax(2) >= TH) & (t - s.W > REST))[..., None], s.S, s.V)
        s.each = s.by((s.sim[..., None] * s.V[:, :, None]).flatten(2)).view(B, s.m, J, 3) / s.sum.clamp(min=1)[..., None]; ix = s.sh[..., None].expand(-1, -1, J); s.best = torch.zeros(B, s.m, J).scatter_reduce_(1, ix, s.sim, 'amax'); top = (s.sim == s.best.gather(1, ix)) & (s.sim > 0); s.bc = torch.zeros(B, s.m, J, dtype=torch.long).scatter_reduce_(1, ix, torch.where(top, ar(s.T)[None, :, None].expand(B, -1, J), 0), 'amax')
        if t is not None:
            kn = (s.best >= TH).float(); g = lambda v: v.gather(1, s.bc.flatten(1)).view(B, s.m, J); s.back = (kn * (t - g(s.W) > REST)).mean((1, 2)) >= WAKE; new = (-TR * ((g(s.X) * kn).sum(2) + .25) / ((g(s.N) * kn).sum(2) + 1)).softmax(1); s.L = torch.where(s.back[:, None], new, s.L); s.W = torch.where(s.sim.amax(2) >= TH, float(t), s.W)
        return (s.each * s.L[:, :, None, None]).sum(1)
    def write(s, j, on, y, t):
        b, o = s.b, on[:, None]; s.V *= (-s.sim.amax(2) / s.of(s.span)).exp()[..., None]; sim = s.sim[b, :, j]; er = y[:, None] - s.each[b, :, j]; best, bc = s.best[b, :, j], s.bc[b, :, j]; known = best >= TH; x = er[..., 2] ** 2
        s.V += (RATE * o * s.of(known.float()) * sim / s.of(s.sum[b, :, j]).clamp(min=1e-6))[..., None] * s.of(er); kn = o * known; s.cnt.scatter_add_(1, bc, kn); s.N.scatter_add_(1, bc, kn); s.X.scatter_add_(1, bc, kn * x); s.last.scatter_reduce_(1, bc, torch.where(kn > 0, float(t), -1.), 'amax')
        want = (~known) & (o > 0) & ((y[:, 2] - (s.L * s.each[b, :, j, 2]).sum(1)).square()[:, None] > BG - 1e-9); nd, slot = s.need(t).topk(s.m, 1, largest=False); rank = (want.float() * (1e3 + s.merit())).argsort(1, descending=True).argsort(1); sl = slot.gather(1, rank); mine = math.log(2) + GM * s.merit(); go = want & (nd.gather(1, rank) < mine); l, m = go.nonzero(as_tuple=True); cc = sl[l, m]; im = s.u[b, j][l] * s.pk[l, m][:, own]
        s.P[l, cc], s.P2[l, cc], s.V[l, cc], s.cnt[l, cc], s.last[l, cc], s.X[l, cc], s.N[l, cc], s.W[l, cc], s.sh[l, cc] = im, im.square().sum(1), y[l], 1., float(t), 0., 0., float(t), m; s.S[l, cc] = y[l]; l2, m2 = (kn > 0).nonzero(as_tuple=True); s.S[l2, bc[l2, m2]] = s.V[l2, bc[l2, m2]]; s.born += len(l) / (s.B * s.m)
        z = s.L * (-BETA * x).exp(); z = z / z.sum(1, keepdim=True).clamp(min=1e-30); s.L = torch.where(o > 0, (1 - ALPHA) * z + ALPHA * s.pri, s.L); s.use, s.age = s.use + o * s.L, s.age + o; return x
    def night(s, pool, keep, pri, t):      # keep: which of the old and new guesses stay (pool holds the new ones' own cells, 0..M-1 are the old sheets)
        B, M_ = s.B, s.m; new = torch.full((B, pool.m), -1, dtype=torch.long).scatter_(1, keep, ar(keep.shape[1]).expand(B, -1).contiguous()); sh = new[:, :M_].gather(1, s.sh); dead = sh < 0; s.cnt = torch.where(dead, 0., s.cnt); s.sh = sh.clamp(min=0); g = lambda x: x.gather(1, keep.view(*keep.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:]))
        cat = lambda a, k: torch.cat([a, getattr(pool, k)[:, M_:]], 1); s.pk, s.span, s.use, s.age = g(cat(s.pk, 'pk')), g(cat(s.span, 'span')), g(cat(s.use, 'use')), g(cat(s.age, 'age')); s.pri = g(pri); s.pri = s.pri / s.pri.sum(1, keepdim=True); s.L = s.pri.clone()
        n2 = pool.m - M_; fl = lambda k: getattr(pool, k)[:, M_:].flatten(1, 2); sh2 = new[:, M_:].repeat_interleave(C, 1); c2 = torch.where(sh2 < 0, 0., fl('cnt')); al = {k: torch.cat([getattr(s, k), c2 if k == 'cnt' else fl(k)], 1) for k in ('P', 'P2', 'V', 'cnt', 'last', 'X', 'N', 'W', 'S')}; al['sh'] = torch.cat([s.sh, sh2.clamp(min=0)], 1)
        T0, s.T = s.T, al['sh'].shape[1]; [setattr(s, k, v) for k, v in al.items()]; top = s.need(t).topk(T0, 1).indices; [setattr(s, k, v.gather(1, top.view(B, T0, *[1] * (v.dim() - 2)).expand(-1, -1, *v.shape[2:]))) for k, v in al.items()]; s.T = T0


class Day:
    """the stretches that were not foretold, kept whole"""
    def __init__(s, B): s.u, s.y, s.t = torch.zeros(B, SLOTS, LEN, dim), torch.zeros(B, SLOTS, LEN, 3), torch.full((B, SLOTS, LEN), 1e9); s.len, s.cur, s.open, s.err, s.b = torch.zeros(B, SLOTS, dtype=torch.long), torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.bool), torch.full((B,), 1.), ar(B)

    def keep(s, u, y, miss, t, on, g):
        s.err = torch.where(on > 0, .8 * s.err + .2 * miss, s.err); now = s.err > GATE; new = now & ~s.open; free = s.len < 3      # a stretch of one or two scenes is no stretch
        spot = torch.where(free.any(1), free.float().argmax(1), torch.randint(0, SLOTS, (len(u),), generator=g)); l = new.nonzero()[:, 0]; s.cur = torch.where(new, spot, s.cur); s.len[l, spot[l]] = 0; s.t[l, spot[l]] = 1e9; s.open = now
        k = s.len[s.b, s.cur]; w = (now & (on > 0) & (k < LEN)).nonzero()[:, 0]; c, kk = s.cur[w], k[w]; s.u[w, c, kk], s.y[w, c, kk], s.t[w, c, kk] = u[w], y[w], float(t); s.len[w, c] = kk + 1

    def line(s): o = s.t.flatten(1).argsort(1)[:, :max(1, int(s.len.sum(1).max()))]; b = s.b[:, None]; return s.u.flatten(1, 2)[b, o], s.y.flatten(1, 2)[b, o], s.t.flatten(1)[b, o], o // LEN


def relive(mem, line):      # what each guess would have cost in each stretch, had it started empty
    u, y, t, sl = line; cost = torch.zeros(mem.B, SLOTS, mem.m); z = torch.zeros(mem.B, dtype=torch.long)
    for e in range(t.shape[1]): on = (t[:, e] < 1e8).float(); mem.ask(u[:, e][:, None]); x = mem.write(z, on, y[:, e], t[:, e].clamp(max=1e8)); cost.scatter_add_(1, sl[:, e][:, None, None].expand(-1, -1, mem.m), (x * on[:, None])[:, None])
    return cost


def seats(cost, has, nothing, bonus, most):      # greedy: who lowers what is left unexplained by more than PRICE
    B, S, m = cost.shape; left = torch.where(has, nothing, 0.); chosen = torch.zeros(B, m, dtype=torch.bool); b = ar(B)
    for _ in range(most):
        gain = (torch.where(has, left, 0.)[..., None] - cost).clamp(min=0).mul(has[..., None]).sum(1) + bonus; gain = torch.where(chosen, -1., gain); g, w = gain.max(1); yes = g > PRICE
        if not yes.any(): break
        chosen[b[yes], w[yes]] = True; left = torch.where(yes[:, None], torch.minimum(left, cost[b, :, w]), left)
    return chosen


def night(mem, sc, g, t=0):
    B = mem.B; line = sc.line(); has = sc.len >= 3
    if line[2].shape[1] < 4: return
    nothing = torch.zeros(B, SLOTS).scatter_add_(1, line[3], line[1][..., 2] ** 2 * (line[2] < 1e8)); pool = Memory(mem.pk, mem.span); cost = relive(pool, line); b = ar(B)[:, None]; fresh = torch.zeros(B, M, dtype=torch.bool)
    for _ in range(GEN):
        pick = torch.multinomial(has.float() + 1e-6, KIDS, True, generator=g); par = cost.gather(1, pick[..., None].expand(-1, -1, cost.shape[2])).argmin(2); c = (pool.pk[b, par] - (torch.rand(B, KIDS, G, generator=g) < MUT).float()).abs(); fpk, fsp = draw(B, KIDS, g); f = torch.rand(B, KIDS, generator=g) < FRESH
        c = torch.where(f[..., None], fpk, c); c[..., 0] = torch.where(c.sum(2) == 0, 1., c[..., 0]); sp = torch.where(f, fsp, (pool.span[b, par] * (.5 * torch.randn(B, KIDS, generator=g)).exp()).clamp(LO, HI)); kid = Memory(c, sp); cost = torch.cat([cost, relive(kid, line)], 2); pool.join(kid); fresh = torch.cat([fresh, f], 1)
    old = ar(pool.m)[None] < M; S = seats(cost, has, nothing, KEEPB * old.float(), M - TURN); merit = mem.use / mem.age.clamp(min=1); score = 1e3 * S + torch.cat([1 + merit, torch.zeros(B, pool.m - M)], 1); r = torch.rand(B, pool.m, generator=g) * (fresh & ~S); top = r.topk(TURN, 1); score.scatter_add_(1, top.indices, 500. * (top.values > 0))
    keep = score.topk(M, 1).indices; best = torch.where(S[:, None], cost, 1e9).argmin(2); cnt = torch.zeros(B, pool.m).scatter_add_(1, best, has.float()) * S; pri = (cnt + A0 / M) / (cnt.sum(1, keepdim=True) + A0)
    mem.earned = S.float().sum(1).mean().item(); mem.newin = (S & ~old).float().sum(1).mean().item()
    if POOL: mem.night(pool, keep, pri, t); mem.W = mem.W - 2 * REST * DAWN; return
    for k in Memory.PARTS: setattr(pool, k, torch.cat([getattr(mem, k), getattr(pool, k)[:, M:]], 1))
    pool.pri = pri; pool.take(keep); pool.pri = pool.pri / pool.pri.sum(1, keepdim=True); pool.L = pool.pri.clone(); born = mem.born
    for k in Memory.PARTS: setattr(mem, k, getattr(pool, k))
    if DAWN and (WAKE < 2 or REV): mem.W = mem.W - 2 * REST
    mem.born = born; mem.earned = S.float().sum(1).mean().item(); mem.newin = (S & ~old).float().sum(1).mean().item()


FS = torch.cat([torch.ones(D + 2 * A), torch.tensor([.7])]) if os.environ.get('SPLIT', '1') == '1' else .7
def senses(w, felt): r = lambda x: x[:, None].expand(-1, K, -1); return torch.cat([w.look, torch.eye(K).expand(len(felt), -1, -1), r(w.lamp[:, None] * r2), r(w.store[:, None] * r2), r(w.sound), r(felt * FS)], 2)


@torch.no_grad()
def walk(w, beats, wire, seed=7, sleep=False):
    g = torch.Generator(DEV).manual_seed(seed + 100); g0 = torch.Generator(DEV).manual_seed(wire); i = ar(n); T = EYE.expand(n, -1, -1).clone(); pk, sp = draw(1, M, g0); mem = (Pool if POOL else Memory)(pk.expand(n, -1, -1).clone(), sp.expand(n, -1).clone()); sc = Day(n); ok, note = [], []; felt = torch.zeros(n, D + 2 * A + 1)
    for t in range(beats):
        if sleep and t and t % NIGHT == 0: night(mem, sc, g, t); note.append((getattr(mem, 'earned', 0), getattr(mem, 'newin', 0), sc.len.float().sum(1).mean().item(), (sc.len >= 3).float().sum(1).mean().item()))
        w.sense(); u = senses(w, felt); u = u + NOISE * torch.randn(u.shape, generator=g) if NOISE else u; q = mem.ask(u, t); val = F.pad(q[..., 0] + NOV * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); on = (e < K).float()
        y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n), r * 10], 1)
        if sleep: sc.keep(u[i, j], y, (y[:, 2] - q[i, j, 2]) ** 2, t, on, g)
        mem.write(j, on, y, t); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    return torch.stack(ok).float().mean(1), mem, note


I.Base.floor = .2; tag = f'M {M}x{C} beta {BETA} alpha {ALPHA} kap {KAP} span {LO:.0f},{HI:.0f} nov {NOV} noise {NOISE} shelf {SHELF} wire {WIRE}'
if __name__ == '__main__' and WHAT == 'rooms':
    CH = dict(place_once=dict(when=Lw.NONE, att=Lw.PLACE, turn=1, cross=0), lamp_look_often=dict(when=Lw.LAMP, att=Lw.LOOK, turn=2, cross=0), look_often=dict(when=Lw.NONE, att=Lw.LOOK, turn=2, cross=0), sound_look_often=dict(when=Lw.SOUND, att=Lw.LOOK, turn=2, cross=0)); GR = {k: {a: b for a, b in d.items() if b['turn'] == 0} for k, d in Lw.GROUPS.items() if k != 'NEW'}; GR['CHANGE'] = CH; GR['MEASURE'] = dict(measure=dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0)); GR['AFTER'] = dict(after_look=Lw.NEW['after_look'], after_place=Lw.NEW['after_place']); out = []
    for gr, d in GR.items():
        r = []
        for k, f in d.items(): ok = walk(Lw.room('k', **f)(n, torch.Generator(DEV).manual_seed(5), True), 256, WIRE)[0]; r.append((ok[24:64].mean().item(), ok[192:].mean().item()))
        out.append(f'{gr} {sum(x[0] for x in r) / len(r):.2f}/{sum(x[1] for x in r) / len(r):.2f}')
    print(tag, '| 24-64 / last quarter |', ' | '.join(out), flush=True)
elif __name__ == '__main__':
    AFTERK = [dict(when=Lw.AFTER, att=Lw.LOOK), dict(when=Lw.AFTER, att=Lw.PLACE)]; day.R, day.BT = ROOMS, 256; day.KIND = [(day.NEWK + AFTERK)[int(KD)]] * 4 if KD else day.KIND; ok, mem, note = walk(day.Day(n, torch.Generator(DEV).manual_seed(7), False), ROOMS * 256 + 64, WIRE, sleep=bool(SLEEP)); R = ROOMS; f = lambda a, b: ok[a:b].mean().item(); q4 = lambda q, a, b: sum(f(r * 256 + a, r * 256 + b) for r in range(q * R // 4, (q + 1) * R // 4)) / len(range(q * R // 4, (q + 1) * R // 4)); E_ = R * 256; top = {}
    for l in range(n):
        for m in range(M): z = '+'.join(k for k, x in zip(SZ, mem.pk[l, m].tolist()) if x); top[z] = top.get(z, 0) + mem.pri[l, m].item() / n
    print(f'{tag} | sleep {SLEEP} price {PRICE} turn {TURN} a0 {A0} slots {SLOTS} kind {KD if KD else "all four"} | FIRST 24: rooms ' + ' '.join(f'{f(r * 256, r * 256 + 24):.2f}' for r in range(4)) + ' quarters ' + ' '.join(f'{q4(q, 0, 24):.2f}' for q in range(4)) + ' | END ' + ' '.join(f'{q4(q, 192, 256):.2f}' for q in range(4)) + f' | HOME {f(E_, E_ + 8):.2f} {f(E_ + 8, E_ + 24):.2f} never {f(E_ + 32, E_ + 40):.2f} {f(E_ + 40, E_ + 56):.2f}' + (f' | seats earned {note[0][0]:.1f}..{note[-1][0]:.1f} new {note[0][1]:.1f}..{note[-1][1]:.1f} scenes {note[0][2]:.0f}..{note[-1][2]:.0f} stretches {note[0][3]:.1f}..{note[-1][3]:.1f}' if note else '') + ' | prior voice: ' + ', '.join(f'{k} {v:.0%}' for k, v in sorted(top.items(), key=lambda x: -x[1])[:5]), flush=True)
