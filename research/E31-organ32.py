"""The record weighs every word (12-24 20:35). organ31 and two changes, after looking at who speaks on coming back (recall_look.py): some sheet always knows the answer (1.00), those with one sense too many alone name the good thing .83-.98,
but .55-.70 of the voice is held by sheets that lack a needed sense. Two faults of organ31: a cell just born was marked down for not having known (it will know next time), and what is awake everywhere never had its bad record held against it.
  KN=1   only what a cell said when it knew goes into its record
  GN     the record weighs the word itself, at every beat: voice x exp(GN x record of the cells now awake); the voice kept from beat to beat (L) is untouched by it
------ organ31:
Recall by the cell's own record (12-24 20:30). organ28 and two more parts, both inside the organ, neither told to the being.
Why: in a life whose rooms alternate between four kinds the old room is still there and is not called to mind (.66 one room later, .89 when only the right guess speaks). The loudness at leaving does not help: by then the being does the same right thing over and over and every sheet foretells it.
What tells the sheets apart is what happened while the place was being learnt. So:
  record   every cell keeps the sum of how much better its sheet foretold than the whole shelf did, at the events that woke this cell (log evidence, held within +-EM). Nothing is added once all foretell alike, so the record of the learning days stays.
  call     a cell that wakes after a rest (REST beats) hands its record to its sheet's voice, once; a cell awake all day hands over nothing, so what is met everywhere calls nobody.
  reopen   where the loud ones do not know what they see, the voice flows back to the prior (REOPEN)
env as organ28, and G (weight of a record, 0 = organ28)  EM  REST  REOPEN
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
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
WIRE, WHAT = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, KAP, TH, RATE, BETA, ALPHA = E('M', 24), E('C', 128), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 1.), E('ALPHA', .01); LO, HI = [float(x) for x in os.environ.get('SPAN', '4,4096').split(',')]
SLEEP, NIGHT, GEN, KIDS, SLOTS, LEN, GATE, PRICE, TURN, A0, MUT, FRESH, KEEPB = E('SLEEP', 1), E('NIGHT', 256), E('GEN', 2), E('KIDS', 24), E('SLOTS', 16), E('LEN', 32), E('GATE', .06), E('PRICE', 1.), E('TURN', 2), E('A0', 2.), E('MUT', .15), E('FRESH', .25), E('KEEPB', .25)
ROOMS, KD, n, NOV, SHELF, PG, NOISE = E('ROOMS', 12), os.environ.get('KIND1'), E('N', 48), E('NOV', .5), E('SHELF', 'dice'), E('PG', .5), E('NOISE', 0.); GE, EM, REST, REOPEN = E('G', 0.), E('EM', 3.), E('REST', 64.), E('REOPEN', 0.); GN, KN = E('GN', 1.), E('KN', 1)
torch.set_default_device(DEV); r2 = 2 ** .5; SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1); G = len(SZ); EYE = torch.eye(A); own = torch.repeat_interleave(torch.arange(G), torch.tensor(list(SZ.values()))); dim = len(own); ar = torch.arange
RIGHT = [[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 1, 0]]


def draw(B, m, g):
    span = LO * (HI / LO) ** torch.rand(B, m, generator=g)
    if SHELF == 'four': return torch.tensor(RIGHT).float()[ar(m) % 4].expand(B, -1, -1).clone(), span
    pk = (torch.rand(B, m, G, generator=g) < PG).float(); pk[..., 0] = torch.where(pk.sum(2) == 0, 1., pk[..., 0]); return pk, span


class Memory:
    PARTS = ('pk', 'span', 'P', 'P2', 'V', 'cnt', 'last', 'L', 'pri', 'use', 'age', 'E', 'W')

    def __init__(s, pk, span):
        B, m = pk.shape[:2]; s.pk, s.span, s.B, s.m, s.b, s.born = pk, span, B, m, ar(B), 0.
        s.P, s.P2, s.V, s.cnt, s.last = torch.zeros(B, m, C, dim), torch.zeros(B, m, C), torch.zeros(B, m, C, 3), torch.zeros(B, m, C), torch.zeros(B, m, C); s.L, s.pri = torch.full((B, m), 1. / m), torch.full((B, m), 1. / m); s.use, s.age, s.E, s.W = torch.zeros(B, m), torch.zeros(B, m), torch.zeros(B, m, C), torch.zeros(B, m, C)

    def ask(s, u, t=None):      # u: lives x questions x senses
        s.u = u; B, J = u.shape[:2]; q2 = torch.zeros(B, J, G).index_add_(2, own, u * u); d2 = (q2 @ s.pk.transpose(1, 2)).transpose(1, 2)[:, :, None] + s.P2[..., None] - 2 * (s.P.view(B, s.m * C, dim) @ u.transpose(1, 2)).view(B, s.m, C, J)
        s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.sim.sum(2); s.each = (s.sim.transpose(2, 3) @ s.V) / s.sum.clamp(min=1)[..., None]; 
        if t is not None and (GE or REOPEN):
            aw = (s.sim.amax(3) >= TH).float(); ev = (aw * (1 - (-(t - s.W) / REST).exp()) * s.E).sum(2); z = s.L * (GE * (ev - ev.amax(1, keepdim=True))).exp(); s.L = z / z.sum(1, keepdim=True).clamp(min=1e-30); s.W = torch.where(aw > 0, float(t), s.W)
            if REOPEN: d = REOPEN * (1 - (s.L * (s.sim.amax(2) >= TH).float().mean(2)).sum(1, keepdim=True)); s.L = (1 - d) * s.L + d * s.pri
        if not GN: return (s.each * s.L[:, :, None, None]).sum(1)
        w = s.L[:, :, None] * (GN * (s.sim * s.E[..., None]).sum(2) / s.sum.clamp(min=1)).exp(); s.w = w / w.sum(1, keepdim=True).clamp(min=1e-30); return (s.each * s.w[..., None]).sum(1)

    def write(s, j, on, y, t):      # t: a clock time, one number or one for each life
        T = t if torch.is_tensor(t) else torch.full((s.B,), float(t)); s.V *= (-s.sim.amax(3) / s.span[..., None]).exp()[..., None]; b = s.b; sim = s.sim[b, :, :, j]; er = y[:, None] - s.each[b, :, j]; best, bc = sim.max(2); known = best >= TH; o = on[:, None]
        s.V += (RATE * o * known.float())[..., None, None] * (sim / s.sum[b, :, j].clamp(min=1e-6)[..., None])[..., None] * er[:, :, None]
        need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + (T[:, None, None] - s.last).clamp(min=0)).log(), -99.); c = torch.where(known, bc, need.argmin(2)); l, m = ((~known) & (o > 0)).nonzero(as_tuple=True); cc = c[l, m]; im = (s.u[b, j][:, None] * s.pk[:, :, own])[l, m]
        s.P[l, m, cc], s.P2[l, m, cc], s.V[l, m, cc], s.cnt[l, m, cc], s.E[l, m, cc], s.W[l, m, cc] = im, im.square().sum(1), y[l], 0., 0., T[l]; s.born += len(l) / (s.B * s.m); oo = o.expand(-1, s.m)
        s.cnt.scatter_add_(2, c[..., None], oo[..., None].contiguous()); s.last.scatter_(2, c[..., None], torch.where(oo > 0, T[:, None].expand(-1, s.m), s.last.gather(2, c[..., None])[..., 0])[..., None])
        x = er[..., 2] ** 2; z = s.L * (-BETA * x).exp(); tot = z.sum(1, keepdim=True).clamp(min=1e-30); z = z / tot
        if GN: tot = (s.w[b, :, j] * (-BETA * x).exp()).sum(1, keepdim=True).clamp(min=1e-30)
        s.E.scatter_(2, c[..., None], (s.E.gather(2, c[..., None]) + ((oo * known if KN else oo) * (-BETA * x - tot.log()))[..., None]).clamp(-EM, EM)); s.L = torch.where(o > 0, (1 - ALPHA) * z + ALPHA * s.pri, s.L); s.use, s.age = s.use + o * s.L, s.age + o; return x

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


def night(mem, sc, g):
    B = mem.B; line = sc.line(); has = sc.len >= 3
    if line[2].shape[1] < 4: return
    nothing = torch.zeros(B, SLOTS).scatter_add_(1, line[3], line[1][..., 2] ** 2 * (line[2] < 1e8)); pool = Memory(mem.pk, mem.span); cost = relive(pool, line); b = ar(B)[:, None]; fresh = torch.zeros(B, M, dtype=torch.bool)
    for _ in range(GEN):
        pick = torch.multinomial(has.float() + 1e-6, KIDS, True, generator=g); par = cost.gather(1, pick[..., None].expand(-1, -1, cost.shape[2])).argmin(2); c = (pool.pk[b, par] - (torch.rand(B, KIDS, G, generator=g) < MUT).float()).abs(); fpk, fsp = draw(B, KIDS, g); f = torch.rand(B, KIDS, generator=g) < FRESH
        c = torch.where(f[..., None], fpk, c); c[..., 0] = torch.where(c.sum(2) == 0, 1., c[..., 0]); sp = torch.where(f, fsp, (pool.span[b, par] * (.5 * torch.randn(B, KIDS, generator=g)).exp()).clamp(LO, HI)); kid = Memory(c, sp); cost = torch.cat([cost, relive(kid, line)], 2); pool.join(kid); fresh = torch.cat([fresh, f], 1)
    old = ar(pool.m)[None] < M; S = seats(cost, has, nothing, KEEPB * old.float(), M - TURN); merit = mem.use / mem.age.clamp(min=1); score = 1e3 * S + torch.cat([1 + merit, torch.zeros(B, pool.m - M)], 1); r = torch.rand(B, pool.m, generator=g) * (fresh & ~S); top = r.topk(TURN, 1); score.scatter_add_(1, top.indices, 500. * (top.values > 0))
    keep = score.topk(M, 1).indices; best = torch.where(S[:, None], cost, 1e9).argmin(2); cnt = torch.zeros(B, pool.m).scatter_add_(1, best, has.float()) * S; pri = (cnt + A0 / M) / (cnt.sum(1, keepdim=True) + A0)
    for k in Memory.PARTS: setattr(pool, k, torch.cat([getattr(mem, k), getattr(pool, k)[:, M:]], 1))
    pool.pri = pri; pool.take(keep); pool.pri = pool.pri / pool.pri.sum(1, keepdim=True); pool.L = pool.pri.clone(); born = mem.born
    for k in Memory.PARTS: setattr(mem, k, getattr(pool, k))
    mem.born = born; mem.earned = S.float().sum(1).mean().item(); mem.newin = (S & ~old).float().sum(1).mean().item()


def senses(w, felt): r = lambda x: x[:, None].expand(-1, K, -1); return torch.cat([w.look, torch.eye(K).expand(len(felt), -1, -1), r(w.lamp[:, None] * r2), r(w.store[:, None] * r2), r(w.sound), r(felt * .7)], 2)


@torch.no_grad()
def walk(w, beats, wire, seed=7, sleep=False):
    g = torch.Generator(DEV).manual_seed(seed + 100); g0 = torch.Generator(DEV).manual_seed(wire); i = ar(n); T = EYE.expand(n, -1, -1).clone(); pk, sp = draw(1, M, g0); mem = Memory(pk.expand(n, -1, -1).clone(), sp.expand(n, -1).clone()); sc = Day(n); ok, note = [], []; felt = torch.zeros(n, D + 2 * A + 1)
    for t in range(beats):
        if sleep and t and t % NIGHT == 0: night(mem, sc, g); note.append((getattr(mem, 'earned', 0), getattr(mem, 'newin', 0), sc.len.float().sum(1).mean().item(), (sc.len >= 3).float().sum(1).mean().item()))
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
