"""No rearing at all: a memory that starts empty in every life drives its own acts (closed loop). What can it find out within ONE life of 64 beats, and what does the key have to be?
 key   raw   the look only (what the present sheet can be asked by)
       join  cells for every joining of look x place x measure with the moment (made by hand: the ceiling of the idea)
       rand  N cells wired at random at birth to the whole situation, ON of them speaking (fly, hippocampus); nothing in it knows the rules
 It foretells the outcome of touching each thing, takes the best, and puts its foretelling right by what came (ETA). Hands are learnt the same way.
python organ2.py KEY[:N:ON] ..."""
import os, sys
if os.environ.get('GPU') != '1': os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, infant2 as I, laws as Lw
from infant2 import DEV, K, D, W, A, L
from torch.nn import functional as F
EYE = torch.eye(A, device=DEV); N = int(os.environ.get('N', 512)); ETA = float(os.environ.get('ETA', .7)); U = D + K + 2 + W; MIX = [float(x) for x in os.environ.get('MIX', '1.6,1,.7,1.2').split(',')]; PR = [float(x) for x in os.environ.get('PR', '.7,.6,.5,.4').split(',')]
def wiring(n, seed=77):
    g = torch.Generator().manual_seed(seed); r = lambda d, p, k: torch.randn(n, d, generator=g) * (torch.rand(n, 1, generator=g) < p) * k
    return torch.cat([r(D, PR[0], MIX[0]), r(K, PR[1], MIX[1]), r(2, PR[2], MIX[2]), r(W, PR[3], MIX[3])], 1).to(DEV)
class Key:
    def __init__(s, spec, n):
        q = spec.split(':'); s.how, s.n = q[0], n; s.i = torch.arange(n, device=DEV)
        if s.how == 'rand': s.C, s.on = int(q[1]), int(q[2]); s.w = wiring(s.C)
        if s.how == 'join': s.pro, s.used = torch.zeros(n, 4, D, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV); s.tone = torch.zeros(n, W, device=DEV)
    def __call__(s, look, lamp, store, sound):
        n = s.n; e3 = torch.eye(K, device=DEV).expand(n, -1, -1)
        if s.how == 'raw': return F.normalize(look, dim=-1)
        if s.how == 'rand':
            u = torch.cat([look, e3, torch.stack([store, lamp], 1)[:, None].expand(-1, K, -1), sound[:, None].expand(-1, K, -1)], 2); v = u @ s.w.T; t = v.topk(s.on, -1).values; return F.normalize((v >= t[..., -1:]) * v.clamp(min=0), dim=-1)
        for j in range(K):
            c = (s.pro * look[:, j:j + 1]).sum(2) / (look[:, j].norm(dim=1, keepdim=True) + 1e-6) / s.pro.norm(dim=2).clamp(min=1e-6); new = (c.amax(1) < .95) & (s.used < 4); s.pro[s.i[new], s.used[new]] = look[new, j]; s.used += new.long()
        c = torch.einsum('npd,njd->njp', s.pro, look) / (look.norm(dim=2)[:, :, None] + 1e-6) / s.pro.norm(dim=2).clamp(min=1e-6)[:, None]; what = (c > .95).float(); m = look / look.abs().amax((1, 2), keepdim=True).clamp(min=1e-6); s.tone = torch.where((s.tone.abs().sum(1) == 0)[:, None], sound, s.tone); on = lambda b: torch.stack([b.float(), 1 - b.float()], 1)
        base = torch.cat([what, e3, m.clamp(min=0), (-m).clamp(min=0)], 2); ctx = torch.cat([torch.ones(n, 1, device=DEV), on(lamp > .5), on((s.tone * sound).sum(1) > .5)], 1); return F.normalize((base[:, :, :, None] * ctx[:, None, None]).flatten(2), dim=-1)
@torch.no_grad()
def life(spec, f, n=N, seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); key = Key(spec, n); i = torch.arange(n, device=DEV); T = EYE.expand(n, -1, -1).clone(); S = None; ok = []
    for t in range(L):
        w.sense(); k = key(w.look, w.lamp, w.store, w.sound); S = torch.zeros(n, k.shape[2], device=DEV) if S is None else S; v = F.pad((k * S[:, None]).sum(2), (0, 1), value=-.1); a = (torch.einsum('nae,ne->na', T, v) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a)
        T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); y = torch.where(vv[i, j] > 0, 1., -.5); x = k[i, j]; S = S + ((e < K) * ETA * (y - (x * S).sum(1)))[:, None] * x
    return torch.stack(ok)[24:].float().mean().item()
if __name__ == '__main__':
    print(f'{"key":14s}' + ''.join(f'{g:>7s}' for g in Lw.GROUPS) + '   each room')
    for spec in sys.argv[1:]:
        o = {g: [life(spec, f) for f in d.values()] for g, d in Lw.GROUPS.items()}; print(f'{spec:14s}' + ''.join(f'{sum(v) / len(v):7.2f}' for v in o.values()) + '   ' + ' | '.join(' '.join(f'{x:.2f}' for x in v) for v in o.values()), flush=True)
