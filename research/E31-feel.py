"""Two feelings nobody taught: "I have met this before" and "this will turn out so". Room C, hidden form, uneven looks, cell acting over elapsed time.
At second 60 one of the three things is, in half the lives, one met 4, 8, 16 or 32 s earlier. A straight-line reader on what the synapses answer to that thing tells old from new (half the lives to fit, half to score).
.50 = no trace. Compared with the same being newborn (random weights).      python feel.py CHECKPOINT"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch, infant2 as I, infant3 as X, flow
from torch.nn import functional as F
torch.set_num_threads(3); K, D, A, W = I.K, I.D, I.A, I.W
def auc(s, y): r = s.argsort().argsort().float() + 1; a = y.sum(); b = len(y) - a; return float((r[y > 0].sum() - a * (a + 1) / 2) / (a * b))
def corr(a, b): a, b = a.flatten() - a.mean(), b.flatten() - b.mean(); return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))
@torch.no_grad()
def life(p, n=8000, seed=11):
    g = torch.Generator().manual_seed(seed); w = I.WC(n, g, True); i = torch.arange(n); H = p['cell.weight_hh_l0'].shape[1]; h, S = torch.zeros(n, H), torch.zeros(n, 12, 24); store = torch.full((n,), .5); felt = torch.zeros(n, D + 2 * A + 1); clock, last, past, ant = 0., -1, [], {}
    lag = torch.tensor([1, 2, 4, 8])[torch.randint(0, 4, (n,), generator=g)]; old = torch.rand(n, generator=g) < .5; at = torch.randint(0, K, (n,), generator=g)
    while True:
        dt = min(float(torch.exp(torch.rand(1, generator=g) * 2.08 - 1.386)), 4 - clock % 4); k = int((clock + 1e-6) // 4); fresh = k != last
        if fresh:
            w.t = 0; w.sense(); last = k
            if k == 15:
                P = torch.stack(past); was = P[15 - lag, i, torch.randint(0, K, (n,), generator=g)]; w.look = w.look.clone(); w.look[i[old], at[old]] = was[old]; key = w.look @ p['look.weight'].T; q = torch.einsum('nqp,njp->njq', S, key)[i, at]; return q, old, lag, ant
            past.append(w.look)
        rest = torch.stack([store, torch.zeros(n)], 1); lg, h, S = flow.beat(p, w.look, rest, felt, torch.zeros(n, W), h, S, dt, True, True)
        if fresh and k in (0, 1, 2, 4, 8, 14): t = torch.tanh(w.look @ p['see.weight'].T + p['see.bias'] + p['where'] + (torch.cat([h, torch.zeros(n, W)], 1) @ p['ctx.weight'].T)[:, None] + torch.einsum('nqp,njp->njq', S, w.look @ p['look.weight'].T) @ p['read.weight'].T); fo = (t @ p['thing.1.weight'].T + p['thing.1.bias'])[..., 1]; ant[k * 4] = round(corr(fo, w.v), 2)
        a = lg.argmax(1); dv = torch.where(a < K, w.v[i, a.clamp(max=K - 1)], 0.) * dt; w0 = I.whole(store); store = (store + dv - .05 * dt).clamp(.2, 1); rw = I.whole(store) - w0; one = torch.eye(A)[a]; felt = torch.cat([F.pad(w.look, (0, 0, 0, 1))[i, a], one, one, rw[:, None] / dt * 10], 1); clock += dt
def read(q, old, lag):
    n = len(q); x = torch.cat([q, q ** 2, torch.ones(n, 1)], 1); m = x[:, :-1].std(0) + 1e-9; x[:, :-1] /= m; y = old.float(); f, s = slice(0, n // 2), slice(n // 2, n); b = torch.linalg.solve(x[f].T @ x[f] + 1. * torch.eye(x.shape[1]), x[f].T @ (y[f] - .5)); z = x[s] @ b
    return round(auc(z, y[s]), 2), {int(l) * 4: round(auc(z[(lag[s] == l) | ~old[s]], y[s][(lag[s] == l) | ~old[s]]), 2) for l in (1, 2, 4, 8)}
p = {k: v.float().cpu() for k, v in torch.load(sys.argv[1], weights_only=True).items()}; torch.manual_seed(int(sys.argv[2])); new = {k: v.detach() for k, v in X.Hebb().state_dict().items()}
for name, z in (('reared', p), ('newborn', new)): q, old, lag, ant = life(z); al, by = read(q, old, lag); print(f'{name:8s} met before? {al} by seconds since {by} | how it will turn out, foreseen vs true, at second {ant}', flush=True)
