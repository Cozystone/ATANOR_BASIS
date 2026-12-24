"""organ39 = wa_organ.py (the certainty design of the night's contest, its last form, without reach) with the unit of an error made a switch.  UNIT=feel (default): errors are counted on the FEELING, the only thing a real infant gets; UNIT=label: on the good/bad number the ruler hands over, as its author did.
wa_organ (12-24 22:00, principle A): what one remembers and how sure one is are two things, and it is being wrong that takes sureness away, not time.
Before (organ37): word and sureness faded together with every beat a thing stayed in view untested, so a thing avoided for long was forgotten as bad; two hand-made rules mended that (WAKE REST TR: a new share-out of the voice; REV DAWN: the old word put back).
Here nothing has to come back, because nothing goes away.
  cell     takes an unknown situation in whole, in one stroke. It keeps apart
             word    (good, feeling), as it was when last put to the test. Time never touches it
             trust   0..1, how sure it is that the word still holds (what the being hears as 'known')
             record  how often it was put to the test, and the sum of its squared errors, for good
  sheet    a handful of the senses = a guess at what matters here
  trust    a sheet that was wrong about one thing trusts less what else it says:  trust x exp(-BETA error^2) for all it has in view.  A test makes sure again; the less sure a cell was, the more it lets itself be told.
  voice    x exp(-BETA (what came - word x trust)^2) at every event (so not to know, or not to be sure, costs too); ALPHA of it flows back to the prior: the chance per beat that the surroundings have changed.
           The same chance says how far the carried voice still applies:  away = product over all the sheet recognises now of (1 - exp(-ALPHA beats since it was last in view)).  One familiar thing seen a moment ago: still the same place.  All of them long unseen: another place, and then the sheet speaks
           by the record of the cells that know this place, (1 + tests) / (NIL + errors), the inverse of its mean squared error there.   voice <- (1 - away) voice + away record
  night    as in organ28 (guesses re-live the unforetold stretches; one gets a seat only if it lowers what is unexplained). While it deals out the voice every cell is asleep, so a morning is a coming back.
Errors are counted on the good/bad number (organ28-37 counted them on the feeling, which all but vanishes when the belly is full).
run through recall.py / turnrooms.py / recall_why.py with ORG=wa_organ     env M C KAP TH RATE BETA ALPHA NIL NOV N and the night's NIGHT GEN KIDS SLOTS LEN GATE PRICE TURN A0 MUT FRESH KEEPB PG NOISE"""
import os, sys, math
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
WIRE, WHAT = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, KAP, TH, RATE, BETA, ALPHA, NIL = E('M', 24), E('C', 128), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 1.), E('ALPHA', .01), E('NIL', .25 if os.environ.get('UNIT', 'feel') == 'feel' else .5)      # NIL: the squared error of one who knows nothing (things are 1, -.5, -.5)
SLEEP, NIGHT, GEN, KIDS, SLOTS, LEN, GATE, PRICE, TURN, A0, MUT, FRESH, KEEPB = E('SLEEP', 1), E('NIGHT', 256), E('GEN', 2), E('KIDS', 24), E('SLOTS', 16), E('LEN', 32), E('GATE', .06), E('PRICE', 1.), E('TURN', 2), E('A0', 2.), E('MUT', .15), E('FRESH', .25), E('KEEPB', .25)
UW, UY = (1, 2) if os.environ.get('UNIT', 'feel') == 'feel' else (0, 0)      # which number of the word, and of what came, an error is counted on
n, NOV, PG, NOISE = E('N', 48), E('NOV', 1.), E('PG', .5), E('NOISE', 0.)
torch.set_default_device(DEV); r2 = 2 ** .5; SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1); G = len(SZ); EYE = torch.eye(A); own = torch.repeat_interleave(torch.arange(G), torch.tensor(list(SZ.values()))); dim = len(own); ar = torch.arange


def draw(B, m, g):      # guesses: which senses
    torch.rand(B, m, generator=g); pk = (torch.rand(B, m, G, generator=g) < PG).float(); pk[..., 0] = torch.where(pk.sum(2) == 0, 1., pk[..., 0]); return pk      # the idle draw stands where organ37 drew the span, so that a wiring is the same shelf in both


class Memory:
    PARTS = ('pk', 'P', 'P2', 'word', 'trust', 'cnt', 'miss', 'last', 'seen', 'L', 'pri', 'use', 'age')

    def __init__(s, pk):
        B, m = pk.shape[:2]; s.pk, s.B, s.m, s.b, s.born = pk, B, m, ar(B), 0.; z = lambda *d: torch.zeros(B, m, *d)
        s.P, s.P2, s.word, s.trust = z(C, dim), z(C), z(C, 2), z(C)      # the situation the cell stands for (and its square), its word (good, feeling), its trust
        s.cnt, s.miss, s.last, s.seen = z(C), z(C), z(C), z(C)      # its record: tests (the first stroke counted) and errors; when last tested, when last in view
        s.L, s.pri, s.use, s.age = z() + 1. / m, z() + 1. / m, z(), z()      # voice, prior, how loud the sheet has been over its life

    def ask(s, u, t=None):      # u: lives x things x senses -> lives x things x 3 (good, known, feeling)
        s.u = u; B, J = u.shape[:2]; q2 = torch.zeros(B, J, G).index_add_(2, own, u * u); d2 = (q2 @ s.pk.transpose(1, 2)).transpose(1, 2)[:, :, None] + s.P2[..., None] - 2 * (s.P.view(B, s.m * C, dim) @ u.transpose(1, 2)).view(B, s.m, C, J)
        s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.sim.sum(2); a = s.sim.transpose(2, 3) @ torch.stack([s.word[..., 0], s.trust, s.word[..., 1], s.word[..., UW] * s.trust], 3) / s.sum.clamp(min=1)[..., None]; s.each, s.bet = a[..., :3], a[..., 3]
        if t is not None:
            sm, c = s.sim.max(2); k = sm >= TH; g = lambda x: x.gather(2, c); away = torch.where(k, 1 - (-ALPHA * (t - g(s.seen))).exp(), 1.).prod(2) * k.any(2)      # the chance that the surroundings changed since what this sheet recognises was last in view
            rec = (1 + ((g(s.cnt) - 1) * k).sum(2)) / (NIL + (g(s.miss) * k).sum(2)); s.L = (1 - away) * s.L + away * rec / rec.sum(1, keepdim=True); s.L = s.L / s.L.sum(1, keepdim=True)
        return (s.each * s.L[:, :, None, None]).sum(1)

    def write(s, j, on, y, t):      # what came of thing j. y: good, 1, feeling; on: was anything touched; t: a clock time, one number or one for each life
        T = (t if torch.is_tensor(t) else torch.full((s.B,), float(t)))[:, None, None]; b = s.b; o = on[:, None]; sim = s.sim[b, :, :, j]; best, c = sim.max(2); known = best >= TH; e = y[:, None, ::2] - s.each[b, :, j][..., ::2]; miss = o * known * e[..., UW] ** 2
        view = s.sim.amax(3); s.seen = torch.where(view >= TH, T, s.seen); s.trust = s.trust * (-BETA * view * miss[..., None]).exp(); sure = s.each[b, :, j, 1] * (-BETA * miss).exp()
        part = (o * known)[..., None] * sim / s.sum[b, :, j].clamp(min=1e-6)[..., None]; s.word = s.word + ((RATE / (RATE + (1 - RATE) * sure))[..., None] * part)[..., None] * e[:, :, None]; s.trust = s.trust + RATE * part * (1 - sure)[..., None]
        need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + (T - s.last).clamp(min=0)).log(), -99.); c = torch.where(known, c, need.argmin(2)); l, m = (~known & (o > 0)).nonzero(as_tuple=True); cc = c[l, m]; im = s.u[b, j][l] * s.pk[l, m][:, own]
        s.P[l, m, cc], s.P2[l, m, cc], s.word[l, m, cc], s.trust[l, m, cc], s.cnt[l, m, cc], s.miss[l, m, cc], s.seen[l, m, cc] = im, im.square().sum(1), y[l, ::2], 1., 0., 0., T[l, 0, 0]; s.born += len(l) / (s.B * s.m)
        c, oo = c[..., None], o[..., None].expand(-1, s.m, 1).contiguous(); s.cnt.scatter_add_(2, c, oo); s.miss.scatter_add_(2, c, miss[..., None]); s.last.scatter_(2, c, torch.where(oo > 0, T.expand(-1, s.m, 1), s.last.gather(2, c)))
        x = (y[:, UY:UY + 1] - s.bet[b, :, j]) ** 2; z = s.L * (-BETA * x).exp(); s.L = torch.where(o > 0, (1 - ALPHA) * z / z.sum(1, keepdim=True).clamp(min=1e-30) + ALPHA * s.pri, s.L); s.use, s.age = s.use + o * s.L, s.age + o; return x

    def take(s, idx):
        for k in Memory.PARTS: x = getattr(s, k); setattr(s, k, x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])))
        s.m = idx.shape[1]

    def join(s, o):
        for k in Memory.PARTS: setattr(s, k, torch.cat([getattr(s, k), getattr(o, k)], 1))
        s.m += o.m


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
    nothing = torch.zeros(B, SLOTS).scatter_add_(1, line[3], line[1][..., UY] ** 2 * (line[2] < 1e8)); pool = Memory(mem.pk); cost = relive(pool, line); b = ar(B)[:, None]; fresh = torch.zeros(B, M, dtype=torch.bool)
    for _ in range(GEN):
        pick = torch.multinomial(has.float() + 1e-6, KIDS, True, generator=g); par = cost.gather(1, pick[..., None].expand(-1, -1, cost.shape[2])).argmin(2); c = (pool.pk[b, par] - (torch.rand(B, KIDS, G, generator=g) < MUT).float()).abs(); f = torch.rand(B, KIDS, generator=g) < FRESH; npk = draw(B, KIDS, g)
        c = torch.where(f[..., None], npk, c); c[..., 0] = torch.where(c.sum(2) == 0, 1., c[..., 0]); kid = Memory(c); cost = torch.cat([cost, relive(kid, line)], 2); pool.join(kid); fresh = torch.cat([fresh, f], 1)
    old = ar(pool.m)[None] < M; S = seats(cost, has, nothing, KEEPB * old.float(), M - TURN); merit = mem.use / mem.age.clamp(min=1); score = 1e3 * S + torch.cat([1 + merit, torch.zeros(B, pool.m - M)], 1); r = torch.rand(B, pool.m, generator=g) * (fresh & ~S); top = r.topk(TURN, 1); score.scatter_add_(1, top.indices, 500. * (top.values > 0))
    keep = score.topk(M, 1).indices; best = torch.where(S[:, None], cost, 1e9).argmin(2); cnt = torch.zeros(B, pool.m).scatter_add_(1, best, has.float()) * S; pri = (cnt + A0 / M) / (cnt.sum(1, keepdim=True) + A0)
    for k in Memory.PARTS: setattr(pool, k, torch.cat([getattr(mem, k), getattr(pool, k)[:, M:]], 1))
    pool.pri = pri; pool.take(keep); pool.pri = pool.pri / pool.pri.sum(1, keepdim=True); pool.L = pool.pri.clone()
    for k in Memory.PARTS: setattr(mem, k, getattr(pool, k))
    mem.seen = torch.full_like(mem.seen, -1e9); mem.earned, mem.newin = S.float().sum(1).mean().item(), (S & ~old).float().sum(1).mean().item()      # the night dealt the voice out while every cell was asleep


def senses(w, felt): r = lambda x: x[:, None].expand(-1, K, -1); return torch.cat([w.look, torch.eye(K).expand(len(felt), -1, -1), r(w.lamp[:, None] * r2), r(w.store[:, None] * r2), r(w.sound), r(felt * .7)], 2)


@torch.no_grad()
def walk(w, beats, wire, seed=7, sleep=False):
    g = torch.Generator(DEV).manual_seed(seed + 100); g0 = torch.Generator(DEV).manual_seed(wire); i = ar(n); T = EYE.expand(n, -1, -1).clone(); mem = Memory(draw(1, M, g0).expand(n, -1, -1).clone()); sc = Day(n); ok, note = [], []; felt = torch.zeros(n, D + 2 * A + 1)
    for t in range(beats):
        if sleep and t and t % NIGHT == 0: night(mem, sc, g, t); note.append((getattr(mem, 'earned', 0), getattr(mem, 'newin', 0), sc.len.float().sum(1).mean().item(), (sc.len >= 3).float().sum(1).mean().item()))
        w.sense(); u = senses(w, felt); u = u + NOISE * torch.randn(u.shape, generator=g) if NOISE else u; q = mem.ask(u, t); val = F.pad(q[..., 0] + NOV * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); on = (e < K).float()
        y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n), r * 10], 1)
        if sleep: sc.keep(u[i, j], y, (y[:, UY] - q[i, j, UY]) ** 2, t, on, g)
        mem.write(j, on, y, t); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    return torch.stack(ok).float().mean(1), mem, note


I.Base.floor = .2
