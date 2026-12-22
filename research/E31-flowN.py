"""Timing in real seconds: room N, ripening times never met (5, 8, 11, 14, 17 s), looked at faster, slower or unevenly. Same weights, no rearing.
right = (does not touch the food in the last second before it is ripe, touches it within the first second it is) averaged; at 1 look a second this is room N's own exam. One fixed clock for all lives scores .69.
beat = the cell as reared.   time = its gates act over the time gone by.      python flowN.py CHECKPOINT"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, infant2 as I
from torch.nn import functional as F
from flow import beat
torch.set_num_threads(3); K, D, A, W = I.K, I.D, I.A, I.W; eps = 1e-4
@torch.no_grad()
def life(p, how, timed, wipe=False, n=1500, seed=5):
    g = torch.Generator().manual_seed(seed); i = torch.arange(n); base = F.normalize(torch.randn(n, K, D, generator=g), dim=-1); tau = torch.tensor([5., 8, 11, 14, 17])[torch.randint(0, 5, (n,), generator=g)]; since = tau.clone()
    h = torch.zeros(n, p['cell.weight_hh_l0'].shape[1]); S = torch.zeros(n, 12, 24); store = torch.full((n,), .5); felt = torch.zeros(n, D + 2 * A + 1); clock = 0.; sec = -1; early = torch.zeros(n, dtype=torch.bool); inR = torch.zeros(n, dtype=torch.bool); score = tot = 0.; meals = 0
    while clock < 64 - eps:
        dt = how if isinstance(how, float) else float(torch.exp(torch.rand(1, generator=g) * 2.08 - 1.386)); edge = 1 - clock % 1
        if how is not None or True: dt = min(dt, max(edge, .05)) if dt < 1 or how is None and dt < 1 else dt
        if int(clock + eps) != sec: sec = int(clock + eps); o = torch.rand(n, K, generator=g).argsort(1); look = base[i[:, None], o]; food = (o == 0).long().argmax(1)
        lg, h, S = beat(p, look, torch.stack([store, torch.zeros(n)], 1), felt, torch.zeros(n, W), h * (not wipe), S * (not wipe), dt, timed, True); a = lg.argmax(1); T = a == food; ripe = since >= tau - eps; late = (since - tau).clamp(min=0)
        last = (since >= tau - 1 - eps) & ~ripe; first = ripe & (since < tau + 1 - eps); early = (early | (last & T)); inR = inR | (first & T)
        ate = T & ripe; dv = torch.where(ate, (.4 * (1 - .2 * late)).clamp(min=0), torch.where(a < K, torch.full((n,), -.06 * dt), torch.zeros(n)))
        over = ate | (ripe & ~first); over = ate | ((since + dt >= tau + 1 - eps) & (since < tau + 1 - eps) & ripe)       # this ripening is settled: eaten, or its first second went by
        c = over & (since < tau + 1 - eps) & (clock >= 24)
        score += float(((~early).float() * .5 + inR.float() * .5)[c].sum()); tot += int(c.sum()); meals += int(ate.sum())
        early = early & ~ate; inR = inR & ~ate
        w0 = I.whole(store); store = (store + dv - .02 * dt).clamp(.2, 1); rw = I.whole(store) - w0; one = torch.eye(A)[a]; felt = torch.cat([F.pad(look, (0, 0, 0, 1))[i, a], one, one, rw[:, None] / dt * 10], 1); since = torch.where(ate, 0., since + dt); clock += dt
    return f'{score / max(1, tot):.2f} ({meals / n:.1f} meals)'
if __name__ == '__main__':
    p = {k: v.float().cpu() for k, v in torch.load(sys.argv[1], weights_only=True).items()}; print(sys.argv[1])
    for name, how in (('1 look a second, as reared', 1.), ('2 a second', .5), ('4 a second', .25), ('uneven, 0.25 to 2 s', None)): print(f'  {name:28s} by the beat {life(p, how, False)}   by time {life(p, how, True)}   wiped {life(p, how, True, True)}', flush=True)
