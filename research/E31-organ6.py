"""What does WHEN add?  The untrained memory again, one life of BEATS beats, nothing changes in the rule. The situation of a thing is look, place, lamp, own store, sound, and optionally
  just   what was reached last and how it went: its look and its place, turned over if it went badly (11 numbers)
  tide   slow inner rhythms (sine and cosine of 8, 16, 32, 64 beats): a body clock, nothing about the room
IDEAL=1: every sense that has nothing to do with this room's rule is silent (perfect attention: the ceiling of choosing what to listen to)
python organ6.py WHEN(none|just|tide|both) HAND(greedy|bold) BEATS [N ON]"""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
WHEN, WAY, BEATS = sys.argv[1], sys.argv[2], int(sys.argv[3]); N_, ON = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 4 else (4096, 40); sys.argv = sys.argv[:1]
import math, torch, laws as Lw, infant2 as I
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
EYE = torch.eye(A, device=DEV); n = int(os.environ.get('N', 192)); g0 = torch.Generator().manual_seed(77); r_ = lambda d, p: torch.randn(N_, d, generator=g0) * (torch.rand(N_, 1, generator=g0) < p) * 1.6; J, C = WHEN in ('just', 'both'), WHEN in ('tide', 'both'); PJ, PC = float(os.environ.get('PJ', .4)), float(os.environ.get('PC', .3))
w_ = torch.cat([r_(D, .7), r_(K, .6), r_(2, .5), r_(W, .4), r_(D + K, PJ * J), r_(8, PC * C)], 1).to(DEV)
IDEAL = os.environ.get('IDEAL') == '1'
def ears(f):      # gains of look, place, lamp+store, sound, just, tide
    a, m = f['att'], f['when']; g = [1.] * 6 if not IDEAL else [float(a != Lw.PLACE), float(a == Lw.PLACE), float(m in (Lw.LAMP, Lw.BOTH)), float(m in (Lw.SOUND, Lw.BOTH)), float(m == Lw.AFTER), float(m == Lw.CLOCK)]
    return torch.tensor(sum([[x] * d for x, d in zip(g, (D, K, 2, W, D + K, 8))], []), device=DEV)
@torch.no_grad()
def climb(f, seed=5):
    gain = ears(f)
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = torch.zeros(n, 2, N_, device=DEV); e3 = torch.eye(K, device=DEV).expand(n, -1, -1); ok = []; just = torch.zeros(n, D + K, device=DEV); ph = torch.rand(n, 1, device=DEV, generator=g) * 64
    for t in range(BEATS):
        w.sense(); an = torch.cat([2 * math.pi * (t + ph) / p for p in (8, 16, 32, 64)], 1); tide = torch.cat([an.sin(), an.cos()], 1); all_ = torch.cat([torch.stack([w.store, w.lamp], 1), w.sound, just, tide], 1); u = torch.cat([w.look, e3, all_[:, None].expand(-1, K, -1)], 2); v = (u * gain) @ w_.T; c = v.topk(ON, -1, sorted=False); k = F.normalize(torch.zeros_like(v).scatter_(2, c.indices, c.values.clamp(min=0)), dim=-1); q = torch.einsum('njc,nbc->njb', k, S); val = F.pad(q[..., 0] + (WAY == 'bold') * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1)
        a = (torch.einsum('nae,ne->na', T, val) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); good = vv[i, j] > 0; y = torch.stack([torch.where(good, 1., -.5), torch.ones(n, device=DEV)], 1); S = S + ((e < K)[:, None] * .4 * (y - q[i, j]))[:, :, None] * k[i, j][:, None]
        sg = torch.where(good, 1., -1.)[:, None]; just = torch.where((e < K)[:, None], torch.cat([w.look[i, j] * sg, EYE[j][:, :K] * sg], 1), just)
    ok = torch.stack(ok).float().mean(1); return [ok[24:64].mean().item(), ok[BEATS * 3 // 4:].mean().item()]
o = {grp: {k: climb(f) for k, f in d.items() if f['turn'] == 0} for grp, d in Lw.GROUPS.items()}
print(f'{"IDEAL " if IDEAL else ""}when={WHEN:5s} {WAY:6s} {N_}:{ON} | beats 24-64 / last quarter of {BEATS} | ' + ' | '.join(f'{grp} ' + '/'.join(f'{sum(x[j] for x in d.values()) / len(d):.2f}' for j in (0, 1)) for grp, d in o.items()) + ' || ' + ' '.join(f'{k} {x[0]:.2f}/{x[1]:.2f}' for k, x in o['NEW'].items()), flush=True)
