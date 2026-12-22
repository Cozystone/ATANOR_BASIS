"""Does it live by the beat or by time? Room C with the same seconds, looked at faster, slower or unevenly.
The world runs in seconds: hunger and food flow per second, new things every 4 s. The reared being was reared at one look a second.
beat = its cell as reared (one look = one step whatever time has gone by).   time = same weights, but every gate acts over the time gone by: z -> 1-(1-z)^dt, keep -> keep^dt, write x dt.
python flow.py CHECKPOINT"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, infant2 as I, infant3 as X
from torch.nn import functional as F
torch.set_num_threads(2); K, D, A, W = I.K, I.D, I.A, I.W
def beat(p, look, rest, felt, sound, h, S, dt, timed, hebb):
    x = torch.cat([look.flatten(1), sound, rest, felt], 1); a = x @ p['cell.weight_ih_l0'].T + p['cell.bias_ih_l0']; b = h @ p['cell.weight_hh_l0'].T + p['cell.bias_hh_l0']; r, z, c = a.chunk(3, 1); q, u, v = b.chunk(3, 1)
    new = torch.tanh(c + torch.sigmoid(r + q) * v); hold = torch.sigmoid(z + u); hold = hold ** dt if timed else hold; h = hold * h + (1 - hold) * new; f = lambda k, y: y @ p[k + '.weight'].T + p.get(k + '.bias', 0)
    t = f('see', look) + p['where'] + f('ctx', torch.cat([h, sound], 1))[:, None]
    if hebb:
        P = S.shape[2]; pre = torch.tanh(f('pre', torch.cat([h, x], 1))) / P ** .5; post = torch.tanh(f('post', h)); g, keep = f('gate', h).sigmoid().unbind(1); post = post * g[:, None] * 2
        if timed: keep = keep ** dt; post = post * dt
        S = S * keep[:, None, None] + post[:, :, None] * pre[:, None]; t = t + f('read', torch.einsum('nqp,njp->njq', S, f('look', look)))
    o = f('act.2', torch.tanh(f('act.0', h))).view(-1, A, 2) + F.pad(f('thing.1', torch.tanh(t)), (0, 0, 0, 1)); return o[..., 0], h, S
@torch.no_grad()
def life(p, how, timed, wipe=False, n=1500, seed=5):
    g = torch.Generator().manual_seed(seed); hebb = 'gate.weight' in p; w = I.WC(n, g, True); i = torch.arange(n); h = torch.zeros(n, p['cell.weight_hh_l0'].shape[1]); S = torch.zeros(n, 12, 24); store = torch.full((n,), .5); felt = torch.zeros(n, D + 2 * A + 1); clock = 0.; last = -1; hit = tot = 0
    while clock < 64 - 1e-6:
        dt = how if isinstance(how, float) else float(torch.exp(torch.rand(1, generator=g) * 2.08 - 1.386)); edge = 4 - clock % 4; dt = min(dt, edge if edge > 1e-6 else 4.); k = int((clock + 1e-6) // 4); fresh = k != last
        if fresh: w.t = 0; w.sense(); last = k
        lg, h, S = beat(p, w.look, torch.stack([store, torch.zeros(n)], 1), felt, torch.zeros(n, W), h * (not wipe), S * (not wipe), dt, timed, hebb); a = lg.argmax(1); dv = torch.where(a < K, w.v[i, a.clamp(max=K - 1)], 0.) * dt
        if fresh and clock >= 32: hit += int((a == w.best).sum()); tot += n
        w0 = I.whole(store); store = (store + dv - .05 * dt).clamp(.2, 1); rw = I.whole(store) - w0; one = torch.eye(A)[a]; felt = torch.cat([F.pad(w.look, (0, 0, 0, 1))[i, a], one, one, rw[:, None] / dt * 10], 1); clock += dt
    return hit / tot
if __name__ == '__main__':
    p = {k: v.float().cpu() for k, v in torch.load(sys.argv[1], weights_only=True).items()}
    for name, how in (('as reared, 1 look a second', 1.), ('2 a second', .5), ('4 a second', .25), ('uneven, 0.25 to 2 s', None)): print(f'{name:28s} by the beat {life(p, how, False):.2f}   by time {life(p, how, True):.2f}   wiped {life(p, how, True, True):.2f}', flush=True)
