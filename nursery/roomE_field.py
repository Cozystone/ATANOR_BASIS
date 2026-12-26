"""Room @ (12-27), the field: a place that goes on when one walks.  Written after the child's first Forager score (takes what it sees, does not go looking), so Forager is no longer a wholly unseen test for whoever is reared here.
A torus of G x G cells.  The child stands in a cell and faces one way; it sees three cells: left, ahead, right.  Choosing a place = stepping there and facing that way (a wall: it stays).  Rest = stay and turn the head a quarter to the right.
Three kinds of things, looks and worth drawn for every life: one feeds, one hurts, one does nothing.  What is eaten grows again in the same cell after a while.  A step costs a little more than resting.  Nothing pays for seeing something new."""
import torch, infant2 as I
from infant2 import DEV, D, K
G = 12; RICH, DRAIN, SLOW = (.04, .08), (.012, .012), (20, 60)      # the land where looking round while full costs and pays (tmp/fieldprice.py)
MOVE = torch.tensor([[0, 1], [1, 0], [0, -1], [-1, 0]], device=DEV); TURN = torch.tensor([-1, 0, 1], device=DEV)
class We(I.Base):
    step_cost = .005; dens = None
    def start(s):
        n = s.n; u = s.r(n, 3); s.p = torch.stack([RICH[0] + RICH[1] * u[:, 0], .15 * u[:, 1], .10 * u[:, 2]], 1); s.p[:, 1] = torch.where(s.r(n) < .2, 0., s.p[:, 1])
        if s.dens is not None: s.p = torch.tensor([s.dens], device=DEV).expand(n, 3).clone()
        c = torch.cat([s.p, torch.full((n, 1), .02, device=DEV)], 1).cumsum(1); x = s.r(n, G * G); s.map = (x[:, :, None] > c[:, None]).sum(2)      # 0 food 1 hurts 2 nothing 3 wall 4 empty
        s.map[:, G * (G // 2) + G // 2] = 4; s.back = torch.zeros(n, G * G, device=DEV); s.pos = torch.full((n, 2), G // 2, device=DEV); s.face = s.ri(4, n); s.base = torch.cat([s.looks(K), .6 * torch.nn.functional.normalize(torch.randn(n, 1, D, generator=s.g, device=DEV), dim=-1), torch.zeros(n, 1, D, device=DEV)], 1)
        s.good = .2 + .15 * s.r(n); s.bad = .08 + .17 * s.r(n); s.drain = DRAIN[0] + DRAIN[1] * s.r(n); s.effort = s.step_cost; s.slow = SLOW[0] + SLOW[1] * s.r(n); s.sound = torch.zeros(n, I.W, device=DEV); s.seen = torch.zeros(n, G * G, dtype=torch.bool, device=DEV)
        s.stat = {k: torch.zeros(n, device=DEV) for k in ('full', 'full_go', 'full_new', 'low', 'low_go', 'food', 'took', 'cells', 'store', 'cross', 'cross_new', 'side', 'side_new')}
    def sense(s):
        i = s.i[:, None]; d = (s.face[:, None] + TURN) % 4; c = (s.pos[:, None] + MOVE[d]) % G; s.cell = c[..., 0] * G + c[..., 1]; k = s.map[i, s.cell]; s.kind = torch.where((k < 3) & (s.back[i, s.cell] > s.t), 4, k); s.dir = d
        s.look = s.base[i, s.kind]; s.v = torch.where(s.kind == 0, s.good[:, None], torch.where(s.kind == 1, -s.bad[:, None], 0.)); f = s.kind == 0; s.any = f.any(1); s.best = torch.where(s.any, f.long().argmax(1), K); s.probe = s.any & (s.store < .7); s.fresh = ~s.seen[i, s.cell]; s.seen[i, s.cell] = True
    def step(s, a):
        i, al, S = s.i, s.alive, s.stat; go = a < K; c = a.clamp(max=K - 1); k = s.kind[i, c]; full = (s.store > .8) & ~s.any & al; low = (s.store < .5) & ~s.any & al
        for n_, v in (('full', full), ('full_go', full & go), ('low', low), ('low_go', low & go), ('food', s.any & (s.store < .7) & al), ('took', s.any & (s.store < .7) & al & go & (k == 0)), ('store', s.store * al)): S[n_] += v.float()
        free = s.kind == 4; both = (free & s.fresh).any(1) & (free & ~s.fresh).any(1) & go & al & (k == 4); S['cross'] += both * (free & s.fresh).sum(1) / free.sum(1).clamp(min=1); S['cross_new'] += (both & s.fresh[i, c]).float(); lr = free[:, 0] & free[:, 2] & (s.fresh[:, 0] ^ s.fresh[:, 2]) & al & ((a == 0) | (a == 2)) & ~s.any; S['side'] += lr.float(); S['side_new'] += (lr & s.fresh[i, c]).float(); S['cells'] = s.seen.float().sum(1); m = go & al & (k != 3); e = go & al & (k < 3); s.back[i[e], s.cell[i, c][e]] = s.t + s.slow[e]; s.pos = torch.where(m[:, None], torch.stack([s.cell[i, c] // G, s.cell[i, c] % G], 1), s.pos); s.face = torch.where(go, s.dir[i, c], (s.face + 1) % 4); return super().step(a)
assert '@' not in I.WORLDS; I.WORLDS['@'] = We; I.FLOOR['@'] = .5
def scripted(nm, n=4000, T=256, seed=5, hid=False):
    w = We(n, torch.Generator(device=DEV).manual_seed(seed), hid); i = w.i; known = torch.zeros(n, G * G, dtype=torch.bool, device=DEV); gone = torch.zeros(n, G * G, device=DEV); last = torch.full((n, G * G), -1., device=DEV); alive = []
    X = torch.arange(G * G, device=DEV) // G; Y_ = torch.arange(G * G, device=DEV) % G
    for t in range(T):
        w.sense(); known[i[:, None], w.cell] = w.kind == 0; last[i[:, None], w.cell] = t; ok = (w.kind != 1) & (w.kind != 3); z = w.r(n, 3) * .1; ahead = torch.tensor([0, .5, 0], device=DEV); walk = torch.where(ok.any(1), (ok * 4. + (w.kind == 4) + z + ahead).argmax(1), K); rest = torch.full((n,), K, device=DEV); hungry = w.store < 1 - w.good * .9; eat = w.any & hungry
        old = torch.where(ok.any(1), (ok * 1e4 - last_seen.gather(1, w.cell) + z + ahead).argmax(1), K) if (last_seen := (LS if t else torch.zeros(n, G * G, device=DEV))) is not None else None
        if nm == 'coin': a = w.ri(4, n)
        elif nm == 'sits': a = torch.where(eat, w.best, rest)
        elif nm == 'walks when low': a = torch.where(eat, w.best, torch.where(w.store < .6, walk, rest))
        elif nm == 'walks till food is near': near = known.gather(1, w.cell).any(1) | wait if t else w.any; a = torch.where(eat, w.best, torch.where(w.any | near, rest, walk))
        elif nm == 'always walks': a = torch.where(eat, w.best, walk)
        else:      # keeps a map; 'map, looks round when full' or 'map, sits when full'
            dx = (X[None] - w.pos[:, :1] + G // 2) % G - G // 2; dy = (Y_[None] - w.pos[:, 1:] + G // 2) % G - G // 2; dist = dx.abs() + dy.abs() + 1e4 * ~known; m, tg = dist.min(1); c = w.cell; ex = (X[c] - X[tg][:, None] + G // 2) % G - G // 2; ey = (Y_[c] - Y_[tg][:, None] + G // 2) % G - G // 2; to = (ex.abs() + ey.abs()) + 1e3 * ~ok + z; home = torch.where(to.min(1)[0] < m + .9, to.argmin(1), torch.where(ok.any(1), to.argmin(1), K)); have = m < 1e3
            a = torch.where(eat, w.best, torch.where((w.store < .75) & have, home, torch.where(w.store < .6, old, old if 'round' in nm else rest)))
        wait = w.any & (a == K) if t == 0 else torch.where(a == K, w.any | wait, False); LS = last_seen.clone(); LS[i[:, None], w.cell] = t + 1.; w.step(a); alive.append(w.alive.float().mean().item())
    S = w.stat; q = lambda a, b: (S[a].sum() / S[b].sum().clamp(min=1)).item(); return f"{nm:28s} alive 64 {alive[63]:.2f} 128 {alive[min(127, T - 1)]:.2f} {T} {alive[-1]:.2f} | belly {(S['store'].mean() / T).item():.2f} | cells seen {S['cells'].mean().item():.0f} | goes when full {q('full_go', 'full'):.2f} low {q('low_go', 'low'):.2f} | food in view taken {q('took', 'food'):.2f}"
if __name__ == '__main__':
    for nm in ('coin', 'sits', 'walks when low', 'always walks', 'walks till food is near', 'map, sits when full', 'map, looks round when full'): print(scripted(nm), flush=True)
