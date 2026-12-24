"""Can a concept grow out of the memory itself?  (12-24 19:15, link four, the cheap road)   No stored lives, no gradient, no more cells.
Every sheet hears a random handful of the senses: it is a guess at "what matters here". Every NIGHT beats some sheets that were of little use die, and in their room a sheet is born, empty, that hears nearly what a useful sheet hears (each sense dropped or added with chance MUT; with chance FRESH a wholly random handful).
What is left after many nights is a set of guesses that proved useful in this life: the concept "here it is the sound and the look that matter". The being is told nothing; useful = how loud the sheet has been since its birth (MERIT=loud) or how well it foretold (MERIT=err). MERIT=dice: as many deaths and births, chosen by dice (control). MERIT=none: no night.
Same ruler as organ21/23: untrained memory, bold hand, act-by-map. One uncut life of ROOMS rooms of 256 beats, KIND1=k all rooms of one kind (0 sound-look 1 sound-place 2 both-look 3 both-place), else the four kinds in turn; every room has its own things and sounds.
python organ24.py WIRE      env MERIT DIE MUT FRESH NIGHT ROOMS KIND1 N C AW"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; WIRE = int(sys.argv[1]); sys.argv = sys.argv[:1]; E = lambda k, d: type(d)(os.environ.get(k, d))
import torch, laws as Lw, infant2 as I, day
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
M, C, ON, RATE, BETA, RHO, AW = E('M', 24), E('C', 128), 6, .4, 2., .97, E('AW', .1); MERIT, DIE, MUT, FRESH, NIGHT, ROOMS, KD, n = E('MERIT', 'loud'), E('DIE', .25), E('MUT', .12), E('FRESH', .15), E('NIGHT', 256), E('ROOMS', 12), os.environ.get('KIND1'), E('N', 48); LONG = E('LONG', 1.)
SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1); G = len(SZ); EYE = torch.eye(A); e3 = torch.eye(K).expand(n, -1, -1); g0 = torch.Generator().manual_seed(WIRE)
pk = torch.rand(M, G, generator=g0) < .5; pk[pk.sum(1) == 0, 0] = True; pk = pk.expand(n, -1, -1).clone().float(); w_ = [torch.randn(M, C, d, generator=g0) * (torch.rand(M, C, 1, generator=g0) < .7) * 1.6 for d in SZ.values()]; span = 1024 ** torch.rand(M, generator=g0); KP = torch.exp(-1 / span).expand(n, -1).clone()
day.R, day.BT = ROOMS, 256; day.KIND = [day.NEWK[int(KD)]] * 4 if KD else day.KIND; T_ = ROOMS * 256 + 64
@torch.no_grad()
def walk(seed=7):
    global pk, KP
    g = torch.Generator().manual_seed(seed); I.Base.floor = .2; w = day.Day(n, g, False); i = torch.arange(n); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, M, C, 3); ok = []; felt = torch.zeros(n, SZ['felt']); Ls, use, age = torch.zeros(n, M), torch.zeros(n, M), torch.zeros(n, M)
    for t in range(T_):
        if t and t % NIGHT == 0 and MERIT != 'none':
            merit = use / age.clamp(min=1) if MERIT in ('loud', 'err') else torch.rand(n, M, generator=g); d = int(DIE * M); dead = merit.topk(d, 1, largest=False).indices; good = merit.topk(M // 2, 1).indices; par = good.gather(1, torch.randint(0, M // 2, (n, d), generator=g)); pm = pk.gather(1, par[..., None].expand(-1, -1, G)); flip = (torch.rand(n, d, G, generator=g) < MUT).float(); child = (pm - flip).abs(); fr = torch.rand(n, d, 1, generator=g) < FRESH; child = torch.where(fr, (torch.rand(n, d, G, generator=g) < .5).float(), child); child[..., 0] = torch.where(child.sum(2) == 0, 1., child[..., 0])
            pk = pk.scatter(1, dead[..., None].expand(-1, -1, G), child); KP = KP.scatter(1, dead, torch.where(fr[..., 0], torch.exp(-1 / 1024 ** torch.rand(n, d, generator=g)), KP.gather(1, par))); S = S.scatter(1, dead[..., None, None].expand(-1, -1, C, 3), 0.); Ls = Ls.scatter(1, dead, Ls.median(1, keepdim=True).values.expand(-1, d)); use, age = use.scatter(1, dead, 0.), age.scatter(1, dead, 0.)
        w.sense(); rest = lambda x: x[:, None].expand(-1, K, -1); parts = [w.look, e3, rest(w.lamp[:, None]), rest(w.store[:, None]), rest(w.sound), rest(felt)]; v = sum(torch.einsum('njd,mcd->nmjc', u, x) * pk[:, :, q, None, None] for q, (u, x) in enumerate(zip(parts, w_))); kv, ki = v.topk(ON, -1, sorted=False); kv = F.normalize(kv.clamp(min=0), dim=-1)
        each = (S[:, :, None].expand(-1, -1, K, -1, -1).gather(3, ki[..., None].expand(-1, -1, -1, -1, 3)) * kv[..., None]).sum(3); loud = (-BETA * Ls).softmax(1); q = (each * loud[:, :, None, None]).sum(1); val = F.pad(q[..., 0] + (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1)
        a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a])
        j = e.clamp(max=K - 1); hit = (e < K).float(); y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n), r * 10], 1); er = y[:, None] - each[i, :, j]; miss = er[..., 2] ** 2; Ls = RHO * Ls + hit[:, None] * miss; on = hit[:, None]; use, age = LONG * use + on * (loud if MERIT != 'err' else -miss), LONG * age + on
        aw = v.amax(2); S = S * (1 - (aw >= aw.topk(max(1, int(AW * C)), -1).values[..., -1:])[..., None] * (1 - KP[:, :, None, None])); S.scatter_add_(2, ki[i, :, j][..., None].expand(-1, -1, -1, 3), (hit[:, None, None] * RATE * er)[:, :, None] * kv[i, :, j][..., None]); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    return torch.stack(ok).float().mean(1), (use / age.clamp(min=1))
ok, merit = walk(); R = ROOMS; f = lambda a, b: ok[a:b].mean().item(); q4 = lambda q, a, b: sum(f(r * 256 + a, r * 256 + b) for r in range(q * R // 4, (q + 1) * R // 4)) / (R // 4); E_ = R * 256
top = {}; lw = (merit if MERIT != 'err' else merit.softmax(1))
for l in range(n):
    for m in lw[l].topk(6).indices.tolist(): z = '+'.join(k for k, x in zip(SZ, pk[l, m].tolist()) if x); top[z] = top.get(z, 0) + 1 / (6 * n)
best = sorted(top.items(), key=lambda x: -x[1])[:4]
print(f'{MERIT:5s} die {DIE} mut {MUT} fresh {FRESH} night {NIGHT} C {C} wire {WIRE} kind {KD if KD else "all four"} | first 24 beats by quarter of the life ' + ' '.join(f'{q4(q, 0, 24):.2f}' for q in range(4)) + ' | last quarter of a room ' + ' '.join(f'{q4(q, 192, 256):.2f}' for q in range(4)) + f' | HOME AGAIN {f(E_, E_ + 8):.2f} {f(E_ + 8, E_ + 24):.2f} never seen {f(E_ + 32, E_ + 40):.2f} {f(E_ + 40, E_ + 56):.2f} | loudest hear: ' + ', '.join(f'{k} {v:.0%}' for k, v in best), flush=True)
