"""What to listen to, found inside one life.  organ6 showed: every sense added to the situation waters the memory down (.94 -> .82), and perfect attention would undo all of it (.96).
Here the same untrained memory is cut into M small sheets. Each is wired at birth to a RANDOM handful of the senses (nobody says which handful is useful), each foretells by itself, each mends its own error,
and the ones that have foretold well lately speak louder. One rule for all sheets, so a sense that never mattered is treated exactly like one that did.
python organ7.py M CELLS ON BETA RHO HAND(bold|greedy) BEATS      env: JOINT=1 all sheets mend the ONE shared error (then the whole is a single sheet with a different wiring: costs nothing more), PAIRS=1 all singles and pairs instead of random handfuls, PG chance of a sense group in a sheet, SHUF=1 loudness taken from another life (doubt), CERT=1 a sheet that has never been written under this key stays quiet"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
M, NC, ON, BETA, RHO, WAY, BEATS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6], int(sys.argv[7]); sys.argv = sys.argv[:1]
import math, torch, laws as Lw, infant2 as I
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
EYE = torch.eye(A, device=DEV); n = int(os.environ.get('N', 96)); JOINT = os.environ.get('JOINT') == '1'; PG, SHUF, CERT = float(os.environ.get('PG', .4)), os.environ.get('SHUF') == '1', os.environ.get('CERT') == '1'
g0 = torch.Generator().manual_seed(int(os.environ.get('WIRE', 77))); G = [D, K, 2, W, D + K, 8]; NAMES = 'look place lamp sound just tide'.split(); pick = torch.rand(M, len(G), generator=g0) < PG; pick[pick.sum(1) == 0, 0] = True
if M == 1: pick[:] = True
if os.environ.get('PAIRS') == '1':      # every sense group alone and every pair of them: 21 sheets
    import itertools; c = [x for r in (1, 2) for x in itertools.combinations(range(6), r)]; M = len(c); pick = torch.zeros(M, 6, dtype=torch.bool)
    for a_, x in enumerate(c): pick[a_, list(x)] = True
w_ = torch.cat([torch.randn(M, NC, d, generator=g0) * (torch.rand(M, NC, 1, generator=g0) < .7) * 1.6 * pick[:, i][:, None, None] for i, d in enumerate(G)], 2).to(DEV)
@torch.no_grad()
def climb(f, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, M, NC, 2, device=DEV); Ls = torch.zeros(n, M, device=DEV); e3 = torch.eye(K, device=DEV).expand(n, -1, -1); ok = []; just = torch.zeros(n, D + K, device=DEV); ph = torch.rand(n, 1, device=DEV, generator=g) * 64
    for t in range(BEATS):
        w.sense(); an = torch.cat([2 * math.pi * (t + ph) / p for p in (8, 16, 32, 64)], 1); tide = torch.cat([an.sin(), an.cos()], 1); al = torch.cat([torch.stack([w.store, w.lamp], 1), w.sound, just, tide], 1); u = torch.cat([w.look, e3, al[:, None].expand(-1, K, -1)], 2)
        v = torch.einsum('njd,mcd->nmjc', u, w_); kv, ki = v.topk(ON, -1, sorted=False); kv = F.normalize(kv.clamp(min=0), dim=-1)      # n M K ON
        got = S[:, :, None].expand(-1, -1, K, -1, -1).gather(3, ki[..., None].expand(-1, -1, -1, -1, 2)); q = (got * kv[..., None]).sum(3)      # n M K 2: what is foretold, how much was written here
        loud = (-(BETA * (Ls.roll(1, 0) if SHUF else Ls))).softmax(1)[:, :, None]; m = loud * (.05 + q[..., 1].clamp(0, 1)) if CERT else loud.expand(-1, -1, K); m = m / m.sum(1, keepdim=True); say, known = (q[..., 0] * m).sum(1), (q[..., 1] * (loud if CERT else m)).sum(1)
        val = F.pad(say + (WAY == 'bold') * (1 - known).clamp(min=0), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); hit = (e < K).float(); good = vv[i, j] > 0; y = torch.stack([torch.where(good, 1., -.5), torch.ones(n, device=DEV)], 1)
        own = y[:, None] - q[i, :, j]; er = (y - torch.stack([say, known], 2)[i, j])[:, None].expand(-1, M, -1) if JOINT else own; Ls = RHO * Ls + hit[:, None] * own[..., 0] ** 2; S.scatter_add_(2, ki[i, :, j][..., None].expand(-1, -1, -1, 2), (hit[:, None, None] * .4 * er)[:, :, None] * kv[i, :, j][..., None])
        sg = torch.where(good, 1., -1.)[:, None]; just = torch.where((e < K)[:, None], torch.cat([w.look[i, j] * sg, EYE[j][:, :K] * sg], 1), just)
    ok = torch.stack(ok).float().mean(1); top = loud[:, :, 0].mean(0); heard = ' '.join(f'{nm}{float((top * pick[:, x].to(DEV)).sum()):.2f}' for x, nm in enumerate(NAMES)); return [ok[24:64].mean().item(), ok[BEATS * 3 // 4:].mean().item()], heard
if os.environ.get('ONLY') == 'both': Lw.GROUPS = dict(BOTH={'lamp+sound_look': dict(when=Lw.BOTH, att=Lw.LOOK, turn=0, cross=0), 'lamp+sound_place': dict(when=Lw.BOTH, att=Lw.PLACE, turn=0, cross=0)}); Lw.GROUPS['NEW'] = {}
o = {grp: {k: climb(f) for k, f in d.items() if f['turn'] == 0} for grp, d in Lw.GROUPS.items()}
print(f'{M}x{NC}:{ON} beta={BETA} rho={RHO} pg={PG}{" PAIRS" if os.environ.get("PAIRS") == "1" else ""} wire={os.environ.get("WIRE", 77)}{" JOINT" if JOINT else ""}{" SHUF" if SHUF else ""}{" CERT" if CERT else ""} {WAY:6s} | 24-64 / last quarter of {BEATS} | ' + ' | '.join(f'{grp} ' + '/'.join(f'{sum(x[0][j] for x in d.values()) / max(1, len(d)):.2f}' for j in (0, 1)) for grp, d in o.items()) + ' || ' + ' '.join(f'{k} {x[0][0]:.2f}/{x[0][1]:.2f}' for k, x in o['NEW'].items()), flush=True)
if os.environ.get('HEARD') == '1':
    for grp, d in o.items(): print('   ', grp, ' ; '.join(f'{k}: {x[1]}' for k, x in d.items()), flush=True)
