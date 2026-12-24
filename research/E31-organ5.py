"""One life that is never cut: room after room, each with a law of its own (drawn from all laws that do not change), then back to the first room. No rearing, no weight ever changes, the memory has a fixed size.
Asked: does it still learn as fast in the last room as in the first (does the sheet fill up)?  And how much of the first room is there when it comes home?
 scent=1: every room has a constant look of its own (8 numbers), part of the situation, as a real place has
python organ5.py N ON ETA BOLD ROOMS BEATS SCENT"""
import os, sys, torch
N_, ON, ETA_, BOLD, R, BT, SC = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]); os.environ.setdefault('GPU', '1'); sys.argv = sys.argv[:1]
import laws as Lw, infant2 as I
from infant2 import DEV, K, D, W, A
from torch.nn import functional as F
EYE = torch.eye(A, device=DEV); n = int(os.environ.get('N', 256)); g0 = torch.Generator().manual_seed(77); r_ = lambda d, p, k: torch.randn(N_, d, generator=g0) * (torch.rand(N_, 1, generator=g0) < p) * k
w_ = torch.cat([r_(D, .7, 1.6), r_(K, .6, 1.6), r_(2, .5, 1.6), r_(W, .4, 1.6), r_(8, float(os.environ.get('SP', .5)) * SC, float(os.environ.get('SW', 1.6)))], 1).to(DEV); LAW = os.environ.get('LAW', 'open')
@torch.no_grad()
def main(seed=5):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2; Lw.WL.nursery = LAW; i = torch.arange(n, device=DEV); e3 = torch.eye(K, device=DEV).expand(n, -1, -1); S = torch.zeros(n, 2, N_, device=DEV); T = EYE.expand(n, -1, -1).clone(); worlds = []
    for _ in range(R):
        w = Lw.WL(n, g); w.turn = torch.zeros_like(w.turn); w.wire = worlds[0].wire if worlds else w.wire; w.scent = F.normalize(torch.randn(n, 8, generator=g, device=DEV), dim=1); worlds.append(w)
    def stay(w, beats, T):
        ok = []
        for t in range(beats):
            w.sense(); u = torch.cat([w.look, e3, torch.stack([w.store, w.lamp], 1)[:, None].expand(-1, K, -1), w.sound[:, None].expand(-1, K, -1), w.scent[:, None].expand(-1, K, -1)], 2); v = u @ w_.T; c = v.topk(ON, -1); k = F.normalize(torch.zeros_like(v).scatter_(2, c.indices, c.values.clamp(min=0)), dim=-1); q = torch.einsum('njc,nbc->njb', k, S); f = F.pad(q[..., 0] + BOLD * (1 - q[..., 1]).clamp(min=0), (0, 1), value=-.1)
            a = (torch.einsum('nae,ne->na', T, f) + 1e-3 * torch.rand(n, A, generator=g, device=DEV)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); T[i, a] += .8 * (EYE[e] - T[i, a]); j = e.clamp(max=K - 1); y = torch.stack([torch.where(vv[i, j] > 0, 1., -.5), torch.ones(n, device=DEV)], 1); S.add_(((e < K)[:, None] * ETA_ * (y - q[i, j]))[:, :, None] * k[i, j][:, None])
        return torch.stack(ok).float().mean(1)
    first = [stay(w, BT, T) for w in worlds]; back = stay(worlds[0], 64, T); fresh = Lw.WL(n, g); fresh.wire = worlds[0].wire; fresh.turn = torch.zeros_like(fresh.turn); fresh.scent = F.normalize(torch.randn(n, 8, generator=g, device=DEV), dim=1); new = stay(fresh, 64, T); s = lambda x, a, b: x[a:b].mean().item()
    print(f'{N_}:{ON} scent share {os.environ.get("SP", .5)} weight {os.environ.get("SW", 1.6)} bold {BOLD} scent {SC} | {R} rooms of {BT} beats | first room: beats 1-8 {s(first[0], 0, 8):.2f}, 9-24 {s(first[0], 8, 24):.2f}, last quarter {s(first[0], BT * 3 // 4, BT):.2f} | last room: {s(first[-1], 0, 8):.2f} {s(first[-1], 8, 24):.2f} {s(first[-1], BT * 3 // 4, BT):.2f} | HOME AGAIN: beats 1-8 {s(back, 0, 8):.2f}, 9-24 {s(back, 8, 24):.2f} | a room never seen, same moment: {s(new, 0, 8):.2f} {s(new, 8, 24):.2f}', flush=True)
main()
