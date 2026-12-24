"""Cells that take an imprint (12-24 19:25). The sheet of random wires is replaced by a sheet of empty cells: a situation unlike any it holds is taken in whole by the least needed cell (one stroke, as a place cell is made by one plateau, or a newborn cell in the dentate gyrus); a situation it knows only mends what that cell says.
Every sheet still hears only its own handful of the senses, so what a sheet does not hear does not split its cells: ten thousand cups on ten thousand tables are one cell in the sheet that hears looks alone.
Forgetting: the cell least likely to be needed goes first (how often used, how long ago; the power law of Anderson and Schooler). Loudness as before: who foretold the raw feeling well lately.
Aging: as in ears.py, what a cell says grows faint only while it is awake (the AW share of the sheet nearest to what is in view); every sheet is born with its own span (SPAN lo,hi, log-even), a child has its parent's, a little changed. AW=9: graded, a cell ages as much as it is awake (its likeness to the likest thing in view), so the cells of another room hardly age. SIL=1: a sheet that knows nothing of the situation keeps silent.
Night (MERIT=none|dice|loud|peak): as organ24. peak: usefulness of a sheet is the loudest it has been for a while since birth, not its mean, so that a guess right in one kind of room only is not lost among other kinds.
Ruler as before: untrained, bold hand, act-by-map.   python organ25.py WIRE rooms|life     env M C KAP TH RATE BETA RHO MERIT DIE MUT FRESH NIGHT ROOMS KIND1 N FINE"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; WIRE, WHAT = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, KAP, TH, RATE, BETA, RHO = E('M', 24), E('C', 128), E('KAP', 4.), E('TH', .5), E('RATE', .6), E('BETA', 2.), E('RHO', .97); MERIT, DIE, MUT, FRESH, NIGHT, ROOMS, KD, n = E('MERIT', 'none'), E('DIE', .25), E('MUT', .12), E('FRESH', .15), E('NIGHT', 256), E('ROOMS', 12), os.environ.get('KIND1'), E('N', 48); FINE = E('FINE', 0); PG = E('PG', .5); AW, SIL = E('AW', .1), E('SIL', 0); SPAN = [float(x) for x in os.environ.get('SPAN', '1,1024').split(',')]
r2 = 2 ** .5; SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1) if not FINE else dict(look=D, place=K, lamp=1, belly=1, sound=W, lastlook=D, lastplace=A, lastact=A, lastfeel=1); G = len(SZ); EYE = torch.eye(A); own = torch.repeat_interleave(torch.arange(G), torch.tensor(list(SZ.values()))); dim = len(own)
def birth(wire):
    g0 = torch.Generator().manual_seed(wire); pk = torch.rand(M, G, generator=g0) < PG; pk[pk.sum(1) == 0, 0] = True; return pk.expand(n, -1, -1).clone().float(), (SPAN[0] * (SPAN[1] / SPAN[0]) ** torch.rand(M, generator=g0)).expand(n, -1).clone()
class Memory:
    def __init__(s, wire): s.pk, s.span = birth(wire); s.P, s.P2, s.V = torch.zeros(n, M, C, dim), torch.zeros(n, M, C), torch.zeros(n, M, C, 3); s.cnt, s.last = torch.zeros(n, M, C), torch.zeros(n, M, C); s.L, s.use, s.age, s.lp, s.top = [torch.zeros(n, M) for _ in range(5)]; s.i, s.m = torch.arange(n)[:, None], torch.arange(M)[None]; s.born = 0
    def ask(s, u, t):      # u n K dim
        s.u = u; q2 = torch.zeros(n, K, G).index_add_(2, own, u * u); U2 = q2 @ s.pk.transpose(1, 2); d2 = U2.transpose(1, 2)[:, :, None] + s.P2[..., None] - 2 * (s.P.view(n, M * C, dim) @ u.transpose(1, 2)).view(n, M, C, K); s.sim = (-KAP / 2 * d2.clamp(min=0)).exp() * (s.cnt > 0)[..., None]; s.sum = s.sim.sum(2); aw = s.sim.amax(3); s.near = (aw >= aw.topk(max(1, min(C, int(AW * C))), -1).values[..., -1:]) & (s.cnt > 0); s.each = (s.sim.transpose(2, 3) @ s.V) / s.sum.clamp(min=1)[..., None]; s.loud = (-BETA * s.L).softmax(1); kn = s.sum.clamp(max=1); wt = s.loud[:, :, None] * (kn if SIL else 1.); q = (s.each * wt[..., None]).sum(1); return torch.cat([q[..., :1] / wt.sum(1).clamp(min=1e-3)[..., None], (s.loud[:, :, None] * s.each[..., 1]).sum(1)[..., None], q[..., 2:]], 2) if SIL else q      # n K 3
    def write(s, j, on, y, t):      # j thing reached, on = something was reached
        s.V *= torch.where(s.near, (-1 / s.span).exp()[..., None], 1.)[..., None] if AW < 9 else (-s.sim.amax(3) / s.span[..., None]).exp()[..., None]; i = s.i; sim = s.sim[i[:, 0], :, :, j]; tot = s.sum[i[:, 0], :, j]; er = y[:, None] - s.each[i[:, 0], :, j]; best, bc = sim.max(2); known = best >= TH; o = on[:, None]
        s.V += (RATE * o * known.float())[..., None, None] * (sim / tot.clamp(min=1e-6)[..., None])[..., None] * er[:, :, None]
        need = torch.where(s.cnt > 0, (1 + s.cnt).log() - .5 * (1 + t - s.last).log(), -99.); free = need.argmin(2); c = torch.where(known, bc, free); new = (~known) & (o > 0); im = (s.u[i[:, 0], j][:, None] * s.pk[:, :, own]); b, m = new.nonzero(as_tuple=True); cc = c[b, m]; s.P[b, m, cc] = im[b, m]; s.P2[b, m, cc] = im[b, m].square().sum(1); s.V[b, m, cc] = y[b]; s.cnt[b, m, cc] = 0.; s.born += len(b) / (n * M)
        s.cnt.scatter_add_(2, c[..., None], o.expand(-1, M)[..., None].contiguous()); s.last.scatter_(2, c[..., None], torch.where(o.expand(-1, M) > 0, float(t), s.last.gather(2, c[..., None])[..., 0])[..., None])
        s.L = RHO * s.L + o * er[..., 2] ** 2; s.use, s.age = s.use + o * s.loud, s.age + o; s.lp = torch.where(o > 0, .97 * s.lp + .03 * s.loud, s.lp); s.top = torch.maximum(s.top * .9998, s.lp)
    def night(s, g):
        merit = dict(loud=s.use / s.age.clamp(min=1), peak=s.top, dice=torch.rand(n, M, generator=g))[MERIT]; merit = torch.where(s.age < 24, merit.median(1, keepdim=True).values, merit) if MERIT != 'dice' else merit; d = int(DIE * M); dead = merit.topk(d, 1, largest=False).indices; good = merit.topk(M // 2, 1).indices; par = good.gather(1, torch.randint(0, M // 2, (n, d), generator=g)); pm = s.pk.gather(1, par[..., None].expand(-1, -1, G)); child = (pm - (torch.rand(n, d, G, generator=g) < MUT).float()).abs(); child = torch.where(torch.rand(n, d, 1, generator=g) < FRESH, (torch.rand(n, d, G, generator=g) < PG).float(), child); child[..., 0] = torch.where(child.sum(2) == 0, 1., child[..., 0]); s.pk = s.pk.scatter(1, dead[..., None].expand(-1, -1, G), child); s.span = s.span.scatter(1, dead, (s.span.gather(1, par) * (.5 * torch.randn(n, d, generator=g)).exp()).clamp(SPAN[0], SPAN[1])); i = torch.arange(n)[:, None]
        for x in (s.P, s.P2, s.V, s.cnt, s.last): x[i, dead] = 0.
        s.L = s.L.scatter(1, dead, s.L.median(1, keepdim=True).values.expand(-1, d))
        for x in (s.use, s.age, s.lp, s.top): x[i, dead] = 0.
def senses(w, felt):
    r = lambda x: x[:, None].expand(-1, K, -1); f = [felt * .7] if not FINE else [felt[:, :D], felt[:, D:D + A], felt[:, D + A:D + 2 * A], felt[:, -1:]]; return torch.cat([w.look, torch.eye(K).expand(n, -1, -1), r(w.lamp[:, None] * r2), r(w.store[:, None] * r2), r(w.sound)] + [r(x) for x in f], 2)
@torch.no_grad()
def walk(w, beats, wire, seed=7, night=False):
    g = torch.Generator().manual_seed(seed + 100); i = torch.arange(n); T = EYE.expand(n, -1, -1).clone(); mem = Memory(wire); ok, cells = [], []; felt = torch.zeros(n, D + 2 * A + 1)
    for t in range(beats):
        if night and t and t % NIGHT == 0: mem.night(g)
        w.sense(); q = mem.ask(senses(w, felt), t); val = F.pad(q[..., 0] + (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1)
        mem.write(j, (e < K).float(), torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n), r * 10], 1), t); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1); cells.append(mem.born)
    return torch.stack(ok).float().mean(1), mem, cells
I.Base.floor = .2; tag = f'imprint {M}x{C} kap {KAP} th {TH} rate {RATE} beta {BETA} fine {FINE} span {SPAN[0]:.0f},{SPAN[1]:.0f} aw {AW} sil {SIL} wire {WIRE}'
if __name__ == '__main__' and WHAT == 'rooms':
    CH = dict(place_once=dict(when=Lw.NONE, att=Lw.PLACE, turn=1, cross=0), lamp_look_often=dict(when=Lw.LAMP, att=Lw.LOOK, turn=2, cross=0), look_often=dict(when=Lw.NONE, att=Lw.LOOK, turn=2, cross=0), sound_look_often=dict(when=Lw.SOUND, att=Lw.LOOK, turn=2, cross=0)); GR = {k: {a: b for a, b in d.items() if b['turn'] == 0} for k, d in Lw.GROUPS.items() if k != 'NEW'}; GR['CHANGE'] = CH; GR['MEASURE'] = dict(measure=dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0)); GR['AFTER'] = dict(after_look=Lw.NEW['after_look'], after_place=Lw.NEW['after_place']); out = []
    for gr, d in GR.items():
        r = []
        for k, f in d.items(): ok = walk(Lw.room('k', **f)(n, torch.Generator().manual_seed(5), True), 256, WIRE)[0]; r.append((ok[24:64].mean().item(), ok[192:].mean().item()))
        out.append(f'{gr} {sum(x[0] for x in r) / len(r):.2f}/{sum(x[1] for x in r) / len(r):.2f}')
    print(tag, '| 24-64 / last quarter |', ' | '.join(out), flush=True)
elif __name__ == '__main__':
    day.R, day.BT = ROOMS, 256; day.KIND = [day.NEWK[int(KD)]] * 4 if KD else day.KIND; ok, mem, cells = walk(day.Day(n, torch.Generator().manual_seed(7), False), ROOMS * 256 + 64, WIRE, night=MERIT != 'none'); R = ROOMS; f = lambda a, b: ok[a:b].mean().item(); q4 = lambda q, a, b: sum(f(r * 256 + a, r * 256 + b) for r in range(q * R // 4, (q + 1) * R // 4)) / (R // 4); E_ = R * 256; lw = mem.lp; top = {}
    for l in range(n):
        for m in lw[l].topk(6).indices.tolist(): z = '+'.join(k for k, x in zip(SZ, mem.pk[l, m].tolist()) if x); top[z] = top.get(z, 0) + 1 / (6 * n)
    print(f'{tag} | {MERIT:5s} die {DIE} mut {MUT} fresh {FRESH} night {NIGHT} kind {KD if KD else "all four"} | first 24 beats ' + ' '.join(f'{q4(q, 0, 24):.2f}' for q in range(4)) + ' | last quarter ' + ' '.join(f'{q4(q, 192, 256):.2f}' for q in range(4)) + f' | HOME AGAIN {f(E_, E_ + 8):.2f} {f(E_ + 8, E_ + 24):.2f} never seen {f(E_ + 32, E_ + 40):.2f} {f(E_ + 40, E_ + 56):.2f} | new cells a room and sheet ' + ' '.join(f'{(cells[(q + 1) * R // 4 * 256 - 1] - (cells[q * R // 4 * 256 - 1] if q else 0)) / (R // 4):.0f}' for q in range(4)) + ' | loudest hear: ' + ', '.join(f'{k} {v:.0%}' for k, v in sorted(top.items(), key=lambda x: -x[1])[:4]), flush=True)
