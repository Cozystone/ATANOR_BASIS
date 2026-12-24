"""A shelf of concepts (12-24 19:40). organ26 made one concept overnight and then met the next kind of room as a bigot (.74 -> .42). Changed here:
(a) loudness as in tracking the best expert (Herbster and Warmuth 1998): every sheet voice is multiplied by exp(-BETA error^2), and ALPHA of all voice is shared out anew at every event, so another guess can take over after a few errors;
(b) scenes are kept as whole stretches: a stretch opens when the being has lately failed to foretell, closes when it foretells again, holds at most LEN scenes; SLOTS stretches, when full a random old one gives way;
(c) credit for a scene goes by the error at that very scene; the weakest are struck off in several rounds, the shares worked out anew after each;
(d) RES seats always belong to random guesses, some drawn anew every night: they may be parents, but their seats are never taken.
Sleep that re-lives the day (12-24 19:35).  Cells that take an imprint (organ25), many small sheets each hearing its own handful of the senses, and one sheet that hears everything and keeps whole scenes, a fixed number of them: the day's episodes. Only what the being failed to foretell is taken into it, so a life-long home costs it no more than a short visit.
At night newborn sheets, each a new guess at what matters here (a child of a useful sheet with a sense dropped or added, or a wholly random one), re-live the kept scenes in the order they happened, from empty, and are judged by how soon each would have known. The credit for every scene is shared among those who foretold it, so ten that say the same share one portion, and one that alone knew keeps its own.
The best M of old and new stay. A newborn wakes already holding the past in its own view of it. The number of cells never grows.
SLEEP=none | day (organ25's rule: no scenes, merit = share of the credit while awake) | scenes.   Ruler as before: untrained, bold hand, act-by-map.
python organ26.py WIRE rooms|life     env M C KAP TH RATE BETA RHO SPAN SLEEP GEN KIDS EP SURP CB MUT FRESH NIGHT ROOMS KIND1 N FINE"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
WIRE, WHAT = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, KAP, TH, RATE, BETA, RHO = E('M', 24), E('C', 128), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 2.), E('RHO', .97); SLEEP, GEN, KIDS, EP, SURP, CB = E('SLEEP', 'none'), E('GEN', 2), E('KIDS', 24), E('EP', 256), E('SURP', .3), E('CB', 8.); MUT, FRESH, NIGHT, ROOMS, KD, n, FINE, PG = E('MUT', .12), E('FRESH', .15), E('NIGHT', 256), E('ROOMS', 12), os.environ.get('KIND1'), E('N', 48), E('FINE', 0), E('PG', .5); LO, HI = [float(x) for x in os.environ.get('SPAN', '4,4096').split(',')]; DIE = E('DIE', .25); ALPHA, SLOTS, LEN, GATE, RES = E('ALPHA', .02), E('SLOTS', 12), E('LEN', 32), E('GATE', .06), E('RES', 8)
torch.set_default_device(DEV); r2 = 2 ** .5; SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1) if not FINE else dict(look=D, place=K, lamp=1, belly=1, sound=W, lastlook=D, lastplace=A, lastact=A, lastfeel=1); G = len(SZ); EYE = torch.eye(A); own = torch.repeat_interleave(torch.arange(G), torch.tensor(list(SZ.values()))); dim = len(own); ar = torch.arange
class Memory:      # B lives, m sheets
    def __init__(s, pk, span): s.pk, s.span = pk, span; B, m = pk.shape[:2]; s.B, s.m = B, m; s.P, s.P2, s.V = torch.zeros(B, m, C, dim), torch.zeros(B, m, C), torch.zeros(B, m, C, 3); s.cnt, s.last = torch.zeros(B, m, C), torch.zeros(B, m, C); s.L = torch.full((B, m), 1. / m); s.use, s.age = [torch.zeros(B, m) for _ in range(2)]; s.b = ar(B); s.born = 0.
    ALL = ('pk', 'span', 'P', 'P2', 'V', 'cnt', 'last', 'L', 'use', 'age')
    def ask(s, u):      # u B J dim
        s.u = u; B, J = u.shape[:2]; q2 = torch.zeros(B, J, G).index_add_(2, own, u * u); d2 = (q2 @ s.pk.transpose(1, 2)).transpose(1, 2)[:, :, None] + s.P2[..., None] - 2 * (s.P.view(B, s.m * C, dim) @ u.transpose(1, 2)).view(B, s.m, C, J); s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.sim.sum(2); s.each = (s.sim.transpose(2, 3) @ s.V) / s.sum.clamp(min=1)[..., None]; s.loud = s.L / s.L.sum(1, keepdim=True); return (s.each * s.loud[:, :, None, None]).sum(1)
    def write(s, j, on, y, t):
        s.V *= (-s.sim.amax(3) / s.span[..., None]).exp()[..., None]; b = s.b; sim = s.sim[b, :, :, j]; er = y[:, None] - s.each[b, :, j]; best, bc = sim.max(2); known = best >= TH; o = on[:, None]; s.V += (RATE * o * known.float())[..., None, None] * (sim / s.sum[b, :, j].clamp(min=1e-6)[..., None])[..., None] * er[:, :, None]
        need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + ((t[:, None, None] if torch.is_tensor(t) else t) - s.last).clamp(min=0)).log(), -99.); c = torch.where(known, bc, need.argmin(2)); new = (~known) & (o > 0); im = s.u[b, j][:, None] * s.pk[:, :, own]; l, m = new.nonzero(as_tuple=True); cc = c[l, m]; s.P[l, m, cc] = im[l, m]; s.P2[l, m, cc] = im[l, m].square().sum(1); s.V[l, m, cc] = y[l]; s.cnt[l, m, cc] = 0.; s.born += len(l) / (s.B * s.m)
        oo = o.expand(-1, s.m); s.cnt.scatter_add_(2, c[..., None], oo[..., None].contiguous()); s.last.scatter_(2, c[..., None], torch.where(oo > 0, float(t) if not torch.is_tensor(t) else t[:, None].expand(-1, s.m), s.last.gather(2, c[..., None])[..., 0])[..., None]); x = er[..., 2] ** 2; z = s.loud * (-BETA * x).exp(); z = z / z.sum(1, keepdim=True); past = (s.use + 1e-3) / (s.use + 1e-3).sum(1, keepdim=True) if PAST else 1. / s.m; s.L = torch.where(o > 0, (1 - ALPHA) * z + ALPHA * past, s.L); s.use, s.age = s.use + o * s.L, s.age + o; return x
    def take(s, idx):      # keep these sheets
        for k in Memory.ALL: x = getattr(s, k); setattr(s, k, x.gather(1, idx.view(*idx.shape, *[1] * (x.dim() - 2)).expand(-1, -1, *x.shape[2:])))
        s.m = idx.shape[1]
    def join(s, o):
        for k in Memory.ALL: setattr(s, k, torch.cat([getattr(s, k), getattr(o, k)], 1))
        s.m += o.m
SHELF, NOV, PAST = E('SHELF', 'dice'), E('NOV', 1.), E('PAST', 0)
GOOD = [[1, 0, 0, 1, 1, 0], [0, 1, 0, 1, 1, 0], [1, 0, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0]]
def draw(B, m, g):
    if SHELF == 'four': return torch.tensor(GOOD).float()[ar(m) % 4].expand(B, -1, -1).clone(), LO * (HI / LO) ** torch.rand(B, m, generator=g)
    if SHELF == 'two': return torch.tensor(GOOD).float()[2 + ar(m) % 2].expand(B, -1, -1).clone(), LO * (HI / LO) ** torch.rand(B, m, generator=g)
    return draw_(B, m, g)
def draw_(B, m, g): pk = (torch.rand(B, m, G, generator=g) < PG).float(); pk[..., 0] = torch.where(pk.sum(2) == 0, 1., pk[..., 0]); return pk, LO * (HI / LO) ** torch.rand(B, m, generator=g)
def children(mem, merit, d, g):
    good = merit.topk(max(1, mem.m // 2), 1).indices; par = good.gather(1, torch.randint(0, good.shape[1], (mem.B, d), generator=g)); pm = mem.pk.gather(1, par[..., None].expand(-1, -1, G)); c = (pm - (torch.rand(mem.B, d, G, generator=g) < MUT).float()).abs(); fpk, fsp = draw(mem.B, d, g); f = torch.rand(mem.B, d, generator=g) < FRESH; c = torch.where(f[..., None], fpk, c); c[..., 0] = torch.where(c.sum(2) == 0, 1., c[..., 0]); return c, torch.where(f, fsp, (mem.span.gather(1, par) * (.5 * torch.randn(mem.B, d, generator=g)).exp()).clamp(LO, HI))
class Scenes:
    def __init__(s, B): s.u, s.y, s.t = torch.zeros(B, SLOTS, LEN, dim), torch.zeros(B, SLOTS, LEN, 3), torch.full((B, SLOTS, LEN), 1e9); s.len, s.begun, s.cur, s.open, s.err = torch.zeros(B, SLOTS, dtype=torch.long), torch.full((B, SLOTS), 1e9), torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.bool), torch.full((B,), 1.); s.b = ar(B)
    def keep(s, u, y, miss, t, on, g):      # miss: how wrong the whole memory was about this scene, squared
        s.err = torch.where(on > 0, .8 * s.err + .2 * miss, s.err); now = s.err > GATE; new = now & ~s.open; free = s.len == 0; spot = torch.where(free.any(1), free.float().argmax(1), torch.randint(0, SLOTS, (len(u),), generator=g)); l = new.nonzero()[:, 0]; s.cur = torch.where(new, spot, s.cur); s.len[l, spot[l]] = 0; s.t[l, spot[l]] = 1e9; s.begun[l, spot[l]] = float(t); s.open = now
        k = s.len[s.b, s.cur]; w = (now & (on > 0) & (k < LEN)).nonzero()[:, 0]; c, kk = s.cur[w], k[w]; s.u[w, c, kk], s.y[w, c, kk], s.t[w, c, kk] = u[w], y[w], float(t); s.len[w, c] = kk + 1
    def line(s): o = s.t.flatten(1).argsort(1); top = int(s.len.sum(1).max()); o = o[:, :top]; b = s.b[:, None]; return s.u.flatten(1, 2)[b, o], s.y.flatten(1, 2)[b, o], s.t.flatten(1)[b, o]
    @property
    def k(s): return s.len.sum(1)
def relive(mem, line):      # every sheet of mem starts empty and re-lives the scenes in order; returns its error at each
    u, y, t = line; err = []; z = torch.zeros(mem.B, dtype=torch.long)
    for e in range(t.shape[1]): on = (t[:, e] < 1e8).float(); mem.ask(u[:, e][:, None]); x = mem.write(z, on, y[:, e], t[:, e].clamp(max=1e8)); err.append(x)
    return torch.stack(err, 1)      # B x scenes x sheets
def credit(err, on, alive): return ((-CB * err - 1e9 * (~alive)[:, None]).softmax(2) * on[..., None]).sum(1) / on.sum(1).clamp(min=1)[:, None]
def night(mem, sc, g):
    if SLEEP == 'day':
        merit = mem.use / mem.age.clamp(min=1); merit = torch.where(mem.age < 24, merit.median(1, keepdim=True).values, merit); d = int(DIE * M); stay = merit.topk(M - d, 1).indices; kid = Memory(*children(mem, merit, d, g)); kid.L = mem.L.median(1, keepdim=True).values.expand(-1, d).clone(); mem.take(stay); mem.join(kid); return
    line = sc.line(); on = (line[2] < 1e8).float(); B = mem.B
    if line[2].shape[1] < 4: return
    for gen in range(GEN):      # seats 0 .. M-RES-1: guesses that earned their place; the last RES: random ones
        now = Memory(mem.pk, mem.span); en = relive(now, line); cr = credit(en, on, torch.ones(B, M, dtype=torch.bool)); kid = Memory(*children(now, cr, KIDS, g)); ek = relive(kid, line); err = torch.cat([en, ek], 2); alive = torch.ones(B, M + KIDS, dtype=torch.bool); goal = M - RES
        while True:
            left = int(alive.sum(1)[0]); 
            if left <= goal: break
            cr = credit(err, on, alive); off = (cr + 9. * (~alive)).topk(min(max(1, left // 4), left - goal), 1, largest=False).indices; alive.scatter_(1, off, False)
        win = alive.float().topk(goal, 1).indices; res = ar(M - RES, M).expand(B, -1); mem.join(kid); keepL = mem.L.clone(); mem.take(torch.cat([win, res], 1)); mem.L = mem.L / mem.L.sum(1, keepdim=True)
    if RES:
        d = max(1, RES // 4); old = M - RES + torch.randint(0, RES, (B, d), generator=g); f = Memory(*draw(B, d, g)); relive(f, line); f.L[:] = 1. / M; b = ar(B)[:, None]
        for k in Memory.ALL: getattr(mem, k)[b, old] = getattr(f, k)
def senses(w, felt):
    r = lambda x: x[:, None].expand(-1, K, -1); f = [felt * .7] if not FINE else [felt[:, :D], felt[:, D:D + A], felt[:, D + A:D + 2 * A], felt[:, -1:]]; return torch.cat([w.look, torch.eye(K).expand(len(felt), -1, -1), r(w.lamp[:, None] * r2), r(w.store[:, None] * r2), r(w.sound)] + [r(x) for x in f], 2)
@torch.no_grad()
def walk(w, beats, wire, seed=7, sleep=False):
    g = torch.Generator(DEV).manual_seed(seed + 100); g0 = torch.Generator(DEV).manual_seed(wire); i = ar(n); T = EYE.expand(n, -1, -1).clone(); pk, sp = draw(1, M, g0); mem = Memory(pk.expand(n, -1, -1).clone(), sp.expand(n, -1).clone()); sc = Scenes(n); ok, cells, held = [], [], []; felt = torch.zeros(n, D + 2 * A + 1)
    for t in range(beats):
        if sleep and t and t % NIGHT == 0: night(mem, sc, g)
        w.sense(); u = senses(w, felt); q = mem.ask(u); val = F.pad(q[..., 0] + NOV * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); on = (e < K).float()
        y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n), r * 10], 1)
        if SLEEP == 'scenes': sc.keep(u[i, j], y, (y[:, 2] - q[i, j, 2]) ** 2, t, on, g)
        mem.write(j, on, y, t); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1); cells.append(mem.born); held.append(sc.k.float().mean().item())
    return torch.stack(ok).float().mean(1), mem, cells, held
I.Base.floor = .2; tag = f'M {M}x{C} alpha {ALPHA} beta {BETA} kap {KAP} rate {RATE} fine {FINE} span {LO:.0f},{HI:.0f} wire {WIRE}'
if __name__ == '__main__' and WHAT == 'rooms':
    CH = dict(place_once=dict(when=Lw.NONE, att=Lw.PLACE, turn=1, cross=0), lamp_look_often=dict(when=Lw.LAMP, att=Lw.LOOK, turn=2, cross=0), look_often=dict(when=Lw.NONE, att=Lw.LOOK, turn=2, cross=0), sound_look_often=dict(when=Lw.SOUND, att=Lw.LOOK, turn=2, cross=0)); GR = {k: {a: b for a, b in d.items() if b['turn'] == 0} for k, d in Lw.GROUPS.items() if k != 'NEW'}; GR['CHANGE'] = CH; GR['MEASURE'] = dict(measure=dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0)); GR['AFTER'] = dict(after_look=Lw.NEW['after_look'], after_place=Lw.NEW['after_place']); out = []
    for gr, d in GR.items():
        r = []
        for k, f in d.items(): ok = walk(Lw.room('k', **f)(n, torch.Generator(DEV).manual_seed(5), True), 256, WIRE)[0]; r.append((ok[24:64].mean().item(), ok[192:].mean().item()))
        out.append(f'{gr} {sum(x[0] for x in r) / len(r):.2f}/{sum(x[1] for x in r) / len(r):.2f}')
    print(tag, '| 24-64 / last quarter |', ' | '.join(out), flush=True)
elif __name__ == '__main__':
    AFTERK = [dict(when=Lw.AFTER, att=Lw.LOOK), dict(when=Lw.AFTER, att=Lw.PLACE)]; day.R, day.BT = ROOMS, 256; day.KIND = [(day.NEWK + AFTERK)[int(KD)]] * 4 if KD else day.KIND; ok, mem, cells, held = walk(day.Day(n, torch.Generator(DEV).manual_seed(7), False), ROOMS * 256 + 64, WIRE, sleep=SLEEP != 'none'); R = ROOMS; f = lambda a, b: ok[a:b].mean().item(); q4 = lambda q, a, b: sum(f(r * 256 + a, r * 256 + b) for r in range(q * R // 4, (q + 1) * R // 4)) / len(range(q * R // 4, (q + 1) * R // 4)); E_ = R * 256; merit = mem.use / mem.age.clamp(min=1); top = {}
    for l in range(n):
        for m in merit[l].topk(6).indices.tolist(): z = '+'.join(k for k, x in zip(SZ, mem.pk[l, m].tolist()) if x); top[z] = top.get(z, 0) + 1 / (6 * n)
    print(f'{tag} | sleep {SLEEP:6s} gen {GEN} kids {KIDS} slots {SLOTS}x{LEN} gate {GATE} alpha {ALPHA} beta {BETA} res {RES} cb {CB} kind {KD if KD else "all four"} | first 24 beats, first rooms ' + ' '.join(f'{f(r * 256, r * 256 + 24):.2f}' for r in range(4)) + ' by quarter ' + ' '.join(f'{q4(q, 0, 24):.2f}' for q in range(4)) + ' | last quarter ' + ' '.join(f'{q4(q, 192, 256):.2f}' for q in range(4)) + f' | HOME {f(E_, E_ + 8):.2f} {f(E_ + 8, E_ + 24):.2f} never seen {f(E_ + 32, E_ + 40):.2f} {f(E_ + 40, E_ + 56):.2f} | scenes held after room 1, 4, end {held[255]:.0f} {held[min(len(held) - 1, 1023)]:.0f} {held[-1]:.0f} | loudest hear: ' + ', '.join(f'{k} {v:.0%}' for k, v in sorted(top.items(), key=lambda x: -x[1])[:4]), flush=True)
