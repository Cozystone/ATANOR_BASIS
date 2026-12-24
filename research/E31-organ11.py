"""The second question to the same kind of memory: where will this act take me?  ACT=map: a table act -> place (the old hand part).  ACT=sheets: MA small random sheets asked by the act together with a random handful of the other senses, own error, louder when they foretold the arrival well; not told that the act is what matters.
SWAP=1: a harder body, whose hands are crossed only while the lamp is on (a table cannot hold that).   organ8, with the loudness of a sheet set by how well it foretold the RAW feeling (the change of its own wholeness, times ten), while what it says stays interpreted (good/bad: here a stand-in for what a brain would learn to write).  The untrained memory once more, now with exactly the senses a brain of flock.py has: look 8, place 3, lamp 1, own belly 1, sound 8, and the last thing felt 17 (its look, where the hand arrived, which act, how it felt).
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
RA, BA = float(os.environ.get('RA', .6)), float(os.environ.get('BA', 2)); ACT, SWAP, MA, CA, OA, PA = os.environ.get('ACT', 'map'), os.environ.get('SWAP') == '1', int(os.environ.get('MA', 16)), 64, 4, float(os.environ.get('PA', .5)); SA = [A, 1, 1, W, SZ['felt']]; pa = torch.rand(MA, 5, generator=g0) < PA; pa[pa.sum(1) == 0, 0] = True
wa = torch.cat([torch.randn(MA, CA, d, generator=g0) * (torch.rand(MA, CA, 1, generator=g0) < .7) * 1.6 * pa[:, i][:, None, None] for i, d in enumerate(SA)], 2).to(DEV)
@torch.no_grad()
def climb(f, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, M, NC, 3, device=DEV); e3 = torch.eye(K, device=DEV).expand(n, -1, -1); ok = []; felt = torch.zeros(n, SZ['felt'], device=DEV); Ls = torch.zeros(n, M, device=DEV); Sa, La, right_hand = torch.zeros(n, MA, CA, A, device=DEV), torch.zeros(n, MA, device=DEV), []
    for t in range(BEATS):
        w.sense(); rest = torch.cat([w.lamp[:, None], w.store[:, None], w.sound, felt], 1); u = torch.cat([w.look, e3, rest[:, None].expand(-1, K, -1)], 2); v = torch.einsum('njd,mcd->nmjc', u, w_); kv, ki = v.topk(ON, -1, sorted=False); kv = F.normalize(kv.clamp(min=0), dim=-1)
        got = S[:, :, None].expand(-1, -1, K, -1, -1).gather(3, ki[..., None].expand(-1, -1, -1, -1, 3)); each = (got * kv[..., None]).sum(3); q = (each * (-BETA * Ls).softmax(1)[:, :, None, None]).sum(1); val = F.pad(q[..., 0] + (WAY == 'bold') * UNK * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1)
        if ACT == 'sheets':
            ua = torch.cat([EYE.expand(n, A, A), rest[:, None].expand(-1, A, -1)], 2); va = torch.einsum('nad,mcd->nmac', ua, wa); av, ai = va.topk(OA, -1, sorted=False); av = F.normalize(av.clamp(min=0), dim=-1); ra = (Sa[:, :, None].expand(-1, -1, A, -1, -1).gather(3, ai[..., None].expand(-1, -1, -1, -1, A)) * av[..., None]).sum(3); T = (ra * (-BA * La).softmax(1)[:, :, None, None]).sum(1); T = T + (1 - T.sum(-1, keepdim=True)).clamp(min=0) * EYE
        if SWAP: cr = w.lamp > .5; w.wire = torch.where(cr[:, None], EYE.argmax(1)[torch.tensor([1, 0, 2, 3], device=DEV)][None].expand(n, -1), torch.arange(A, device=DEV)[None].expand(n, -1))
        a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv, lk = w.v.clone(), w.look.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); 
        if ACT == 'map': T[i, a] += .8 * (EYE[e] - T[i, a])
        else: ea = EYE[e][:, None] - ra[i, :, a]; La = .97 * La + ea.square().mean(-1) * 2; Sa.scatter_add_(2, ai[i, :, a][..., None].expand(-1, -1, -1, A), (RA * ea)[:, :, None] * av[i, :, a][..., None])
        j = e.clamp(max=K - 1); hit = (e < K).float(); y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n, device=DEV), r * 10 * GAIN], 1)
        own = y[:, None] - each[i, :, j]; er = own if RULE == 'own' else (y - q[i, j])[:, None].expand(-1, M, -1); Ls = RHO * Ls + hit[:, None] * own[..., 2] ** 2; S.scatter_add_(2, ki[i, :, j][..., None].expand(-1, -1, -1, 3), (hit[:, None, None] * RATE * er)[:, :, None] * kv[i, :, j][..., None]); felt = torch.cat([F.pad(lk, (0, 0, 0, 1))[i, e], EYE[e], EYE[a], r[:, None] * 10], 1)
    ok = torch.stack(ok).float().mean(1); return [ok[24:64].mean().item(), ok[BEATS * 3 // 4:].mean().item()]
if os.environ.get('ONLY') == 'both': Lw.GROUPS = dict(BOTH={'lamp+sound_look': dict(when=Lw.BOTH, att=Lw.LOOK, turn=0, cross=0), 'lamp+sound_place': dict(when=Lw.BOTH, att=Lw.PLACE, turn=0, cross=0)})
o = {grp: {k: climb(f) for k, f in d.items() if f['turn'] == 0} for grp, d in Lw.GROUPS.items()}
print(f'{M}x{NC}:{ON} pg={PG} wire={WIRE} {len(USE)} senses {RULE} beta={BETA} LOUD-BY-RAW gain={GAIN} rho={RHO} rate={RATE} unk={UNK} {WAY} act-by-{ACT} {MA}sh pa={PA} ra={RA} ba={BA}{" lamp-crossed hands" if SWAP else ""} | 24-64 / last quarter of {BEATS} | ' + ' | '.join(f'{grp} ' + '/'.join(f'{sum(x[j] for x in d.values()) / len(d):.2f}' for j in (0, 1)) for grp, d in o.items()), flush=True)
