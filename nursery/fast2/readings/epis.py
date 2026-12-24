# price before building: a being that is nothing but memory.  Every lived touch is kept whole (one stroke); a sheet hears a random handful of the senses; a newer touch of the like pushes the older aside; sheets that foretold well are louder; who knows nothing of this scene keeps quiet.
# it touches what its memory says felt best (nothing known = 0).  no learnt weight at all.     python tmp/g3lead/epis.py N ROOMS
import os, sys, torch; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); os.chdir('D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); n, ks = int(sys.argv[1]), sys.argv[2]; sys.argv = sys.argv[:1]
import infant2 as I; from infant2 import DEV, K, D, A, W, L
import rooms4, roomsK, laws, broad      # they put their rooms into I.WORLDS
E3 = torch.eye(K, device=DEV); G_ = dict(look=(0, 8), place=(8, 11), store=(11, 12), lamp=(12, 13), sound=(13, 21), felt=(21, 38), beside=(38, 46)); names = list(G_); SC = torch.cat([torch.ones(11), torch.full((2,), 2 ** .5), torch.ones(8), torch.full((17,), .7), torch.ones(8)]).to(DEV)
def masks(m, p, sel, seed=1): g = torch.Generator().manual_seed(seed); pk = (torch.rand(m, len(names), generator=g) < p).float(); pk *= torch.tensor([float(x in sel) for x in names]); pk[pk.sum(1) == 0, 0] = 1.; return pk.to(DEV)
@torch.no_grad()
def play(k, n, pk, kap=4., rate=.6, beta=1., alpha=.01, eps=.02, floor=0., seed=5, restat=None, back=True):
    g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = floor; w = I.WORLDS[k](n, g, True); m = len(pk); i = torch.arange(n, device=DEV); U = torch.zeros(n, L, 46, device=DEV); Y = torch.zeros(n, L, device=DEV); on = torch.zeros(n, L, device=DEV); G = torch.ones(n, m, L, device=DEV); V = torch.full((n, m), 1. / m, device=DEV); felt = torch.zeros(n, 17, device=DEV); own = torch.zeros(46, dtype=torch.long, device=DEV)
    for q, (a, b) in enumerate(G_.values()): own[a:b] = q
    O = torch.nn.functional.one_hot(own, len(names)).float(); hit = ask = 0.; life = 0.
    for t in range(L):
        w.sense(); al = w.alive.clone(); look = w.look; tot = look.sum(1, keepdim=True); u = torch.cat([look, E3.expand(n, K, K), w.store[:, None, None].expand(n, K, 1), w.lamp[:, None, None].expand(n, K, 1).float(), w.sound[:, None].expand(n, K, W), felt[:, None].expand(n, K, 17), tot - look], 2) * SC
        d = ((u[:, :, None] - U[:, None, :max(t, 1)]) ** 2) @ O      # n K e groups
        s = (-kap / 2 * torch.einsum('nkeg,mg->nmke', d, pk)).exp() * on[:, None, None, :max(t, 1)]; a_ = s * G[:, :, None, :max(t, 1)]; tt = a_.sum(3); known = tt.clamp(max=1.); each = (a_ * Y[:, None, None, :max(t, 1)]).sum(3) / tt.clamp(min=1.)      # what each sheet expects for each thing
        if back: val = (V[:, :, None] * each).sum(1) / ((V[:, :, None] * known).sum(1) + eps)
        else: val = (V[:, :, None] * each).sum(1)
        there = look.abs().sum(2) > 0; val = torch.where(there, val, -9.); val = val + 1e-4 * torch.rand(n, K, generator=g, device=DEV); a = val.argmax(1)
        if restat is not None: a = torch.where(val.max(1).values < restat, K, a)
        rw, e, ok, pr, _ = w.step(a); r = rw * 10; hit += float((ok & pr).sum()); ask += float(pr.sum()); real = (e < K) & al; j = e.clamp(max=K - 1)
        x = (r[:, None] - each[i, :, j]) ** 2; V = torch.where(real[:, None], (1 - alpha) * torch.softmax(V.log() - beta * x, 1) + alpha / m, V); G[:, :, :max(t, 1)] *= 1 - rate * s[i, :, j] * real[:, None, None].float()      # louder who foretold; the like of it is pushed aside
        U[:, t] = u[i, j]; Y[:, t] = r; on[:, t] = real.float(); life += float(((1 - (1 - w.store) ** 2) * w.alive).mean()) / L
        felt = torch.cat([torch.where(real[:, None], look[i, j], 0.), torch.eye(A, device=DEV)[e], torch.eye(A, device=DEV)[a], r[:, None]], 1) * al[:, None]
    I.Base.floor = 0.; return hit / max(ask, 1), float(w.alive.float().mean()), life, V.mean(0)
if __name__ == '__main__':
    for k in ks:
        rest = .05 if k in 'KNR' else None
        for nm, sel, p in (('only the look', ('look',), 1.), ('handfuls, without what lies beside', names[:-1], .5), ('handfuls, with what lies beside', names, .5)):
            for back in (False, True):
                pk = masks(1 if p == 1. else 24, p, sel); fr, al, wh, V = play(k, n, pk, back=back, restat=rest); fe, *_ = play(k, n, pk, back=back, floor=.2, restat=rest); print(f"{k} | {nm:36s} | {'who knows speaks' if back else 'plain sum       '} | nobody feeds: alive {al:.2f} wholeness {wh:.2f} | fed exam right {fe:.3f}", flush=True)
