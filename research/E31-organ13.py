"""SPAN=lo,hi: the span of every sheet is drawn at birth evenly on the log scale between lo and hi beats (nothing fitted to a room).  LIFE=1: also one uncut life through four rooms of kinds the memory has to work out, then home again.   Every small sheet is also born with its own speed of fading (FADES, drawn at random for each sheet; and its own rate, RATES), so that being louder when right lately chooses the right span of time as well as the right sense. Rooms that change are asked too.   organ8, with the loudness of a sheet set by how well it foretold the RAW feeling (the change of its own wholeness, times ten), while what it says stays interpreted (good/bad: here a stand-in for what a brain would learn to write).  The untrained memory once more, now with exactly the senses a brain of flock.py has: look 8, place 3, lamp 1, own belly 1, sound 8, and the last thing felt 17 (its look, where the hand arrived, which act, how it felt).
RULE=joint|own: all sheets mend one shared error, or each its own.  BETA, RHO: how much louder a sheet speaks that has foretold well lately (0 = equal voices).
M small sheets of C cells, ON strongest speak in each; every sheet hears a random handful of the sense groups (chance PG each) drawn at birth. One shared error, equal voices: no more rules than the single sheet, only another wiring.
python organ8.py M C ON PG WIRE BEATS      M=1: one sheet that hears everything.   env GRP groups in use, HAND bold|greedy, N lives, ONLY=both"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
M, NC, ON, PG, WIRE, BEATS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); sys.argv = sys.argv[:1]
import torch, laws as Lw, infant2 as I
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
SZ = dict(look=D, place=K, lamp=1, belly=1, sound=W, felt=D + 2 * A + 1); USE = os.environ.get('GRP', 'look place lamp belly sound felt').split(); WAY = os.environ.get('HAND', 'bold'); n = int(os.environ.get('N', 64)); EYE = torch.eye(A, device=DEV); GAIN = float(os.environ.get('GAIN', 1)); RATE = float(os.environ.get('RATE', .4)); UNK = float(os.environ.get('UNK', 1)); RULE, BETA, RHO = os.environ.get('RULE', 'joint'), float(os.environ.get('BETA', 0)), float(os.environ.get('RHO', .97))
g0 = torch.Generator().manual_seed(WIRE); pick = (torch.rand(M, len(SZ), generator=g0) < PG) | (M == 1); use = torch.tensor([k in USE for k in SZ]); pick = pick & use; pick[pick.sum(1) == 0, 0] = True
w_ = torch.cat([torch.randn(M, NC, d, generator=g0) * (torch.rand(M, NC, 1, generator=g0) < .7) * 1.6 * pick[:, i][:, None, None] for i, d in enumerate(SZ.values())], 2).to(DEV)
fades, rates = [torch.tensor([float(x) for x in os.environ.get(k, d).split(',')]) for k, d in (('FADES', '1'), ('RATES', '.4'))]; KP = fades[torch.randint(0, len(fades), (M,), generator=g0)]; SPAN = os.environ.get('SPAN'); lo_hi = [float(x) for x in SPAN.split(',')] if SPAN else None; KP = torch.exp(-1 / (lo_hi[0] * (lo_hi[1] / lo_hi[0]) ** torch.rand(M, generator=g0))) if SPAN else KP; KP = KP.to(DEV)[None, :, None, None]; RT = rates[torch.randint(0, len(rates), (M,), generator=g0)].to(DEV)[None, :, None]
CH = dict(place_once=dict(when=Lw.NONE, att=Lw.PLACE, turn=1, cross=0), lamp_look_often=dict(when=Lw.LAMP, att=Lw.LOOK, turn=2, cross=0), look_often=dict(when=Lw.NONE, att=Lw.LOOK, turn=2, cross=0), sound_look_often=dict(when=Lw.SOUND, att=Lw.LOOK, turn=2, cross=0)); Lw.GROUPS = {k: {a: b for a, b in d.items() if b['turn'] == 0} for k, d in Lw.GROUPS.items() if k != 'NEW'}; Lw.GROUPS['CHANGE'] = CH
@torch.no_grad()
def climb(f, seed=5, world=None, beats=BEATS, whole=False):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = world(n, g, False) if world else Lw.room('k', **f)(n, g, True); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, M, NC, 3, device=DEV); e3 = torch.eye(K, device=DEV).expand(n, -1, -1); ok = []; felt = torch.zeros(n, SZ['felt'], device=DEV); Ls = torch.zeros(n, M, device=DEV)
    for t in range(beats):
        w.sense(); rest = torch.cat([w.lamp[:, None], w.store[:, None], w.sound, felt], 1); u = torch.cat([w.look, e3, rest[:, None].expand(-1, K, -1)], 2); v = torch.einsum('njd,mcd->nmjc', u, w_); kv, ki = v.topk(ON, -1, sorted=False); kv = F.normalize(kv.clamp(min=0), dim=-1)
        got = S[:, :, None].expand(-1, -1, K, -1, -1).gather(3, ki[..., None].expand(-1, -1, -1, -1, 3)); each = (got * kv[..., None]).sum(3); q = (each * (-BETA * Ls).softmax(1)[:, :, None, None]).sum(1); val = F.pad(q[..., 0] + (WAY == 'bold') * UNK * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1)
        a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); hit = (e < K).float(); y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n, device=DEV), r * 10 * GAIN], 1)
        own = y[:, None] - each[i, :, j]; er = own if RULE == 'own' else (y - q[i, j])[:, None].expand(-1, M, -1); Ls = RHO * Ls + hit[:, None] * own[..., 2] ** 2; S.mul_(KP); S.scatter_add_(2, ki[i, :, j][..., None].expand(-1, -1, -1, 3), (hit[:, None, None] * RT * er)[:, :, None] * kv[i, :, j][..., None]); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    ok = torch.stack(ok).float().mean(1)
    if whole: return ok
    return [ok[24:64].mean().item(), ok[BEATS * 3 // 4:].mean().item()]
if os.environ.get('ONLY') == 'both': Lw.GROUPS = dict(BOTH={'lamp+sound_look': dict(when=Lw.BOTH, att=Lw.LOOK, turn=0, cross=0), 'lamp+sound_place': dict(when=Lw.BOTH, att=Lw.PLACE, turn=0, cross=0)})
o = {grp: {k: climb(f) for k, f in d.items()} for grp, d in Lw.GROUPS.items()}
print(f'{M}x{NC}:{ON} pg={PG} wire={WIRE} {len(USE)} senses {RULE} beta={BETA} LOUD-BY-RAW gain={GAIN} rho={RHO} fades={"span " + SPAN if SPAN else os.environ.get("FADES", "1")} rates={os.environ.get("RATES", ".4")} unk={UNK} {WAY} | 24-64 / last quarter of {BEATS} | ' + ' | '.join(f'{grp} ' + '/'.join(f'{sum(x[j] for x in d.values()) / len(d):.2f}' for j in (0, 1)) for grp, d in o.items()), flush=True)

print('      ' + ' '.join(f'{k} {x[0]:.2f}/{x[1]:.2f}' for k, x in o['CHANGE'].items()), flush=True)

if os.environ.get('LIFE') == '1':
    import day; day.R, day.BT = 4, 256; ok = climb(None, 7, day.Day, 4 * 256 + 64, True); m = lambda a, b: f'{ok[a:b].mean().item():.2f}'
    print('      one uncut life: ' + ' | '.join(f'room {r + 1} {m(r * 256, r * 256 + 8)} {m(r * 256 + 8, r * 256 + 24)} {m(r * 256 + 192, r * 256 + 256)}' for r in range(4)) + f' | HOME AGAIN {m(1024, 1032)} {m(1032, 1048)} | never seen {m(1056, 1064)} {m(1064, 1080)}', flush=True)
