"""Rooms whose rule is drawn anew for every life (E31, 12-24 10:20; the plan of E30 section 3 that the eight hand-made rooms had left behind).
A rule is three pieces: what worth follows (look | place | lamp with look | one hidden measure of the look), whether it changes in life (never | once | again and again), how my acts are wired (straight | crossed): 24 pairings.
Some pairings are held out of rearing, though each piece is lived in others. Nothing tells the infant which rule it is in.      python drawrooms.py: what one who knows the grammar can reach in each, and what one who only follows looks can"""
import torch, infant2 as I
from infant2 import DEV, K, D, GAIN, PERMS, Base
WHAT, TURN, WIRE = ('look', 'place', 'lamp', 'measure'), ('never', 'once', 'often'), ('straight', 'crossed')
name = lambda c: f'{WHAT[c // 6]}/{TURN[c // 2 % 3]}/{WIRE[c % 2]}'
HELD = [3, 4, 7, 10, 12, 17, 18, 23]      # two of every 'what', each 'turn' and 'wire' lived with other partners
LIVED = [c for c in range(24) if c not in HELD]
class WZ(Base):
    only = None
    def start(s):
        pool = torch.tensor(s.only if s.only is not None else (HELD if s.hid else LIVED), device=DEV); s.c = pool[s.ri(len(pool), s.n)]; s.what, s.turn = s.c // 6, s.c // 2 % 3; s.wire = torch.where((s.c % 2 == 1)[:, None], PERMS[s.ri(24, s.n)], torch.arange(K + 1, device=DEV)[None])
        s.base = s.looks(K); s.good, s.step2, s.ax = s.ri(K, s.n), s.ri(K - 1, s.n) + 1, s.ri(2 * D, s.n); s.lampnow = s.r(s.n) < .5; s.when = s.ri(24, s.n) + 20; s.fresh = None
    def sense(s):
        new = ((s.turn == 1) & (s.t == s.when)) | ((s.turn == 2) & (s.r(s.n) < 1 / 16)); s.good = torch.where(new, (s.good + 1 + s.ri(K - 1, s.n)) % K, s.good); s.ax = torch.where(new, (s.ax + 1 + s.ri(2 * D - 1, s.n)) % (2 * D), s.ax)
        s.lampnow ^= s.r(s.n) < .15; s.lamp = s.lampnow.float(); s.o = s.order(); x = s.base[s.i[:, None], s.o]
        if s.t % 4 == 0 or s.fresh is None: s.fresh = (s.r(s.n, K, D) * 2 - 1) * .6
        m = s.what == 3; s.look = torch.where(m[:, None, None], s.fresh, x); s.v = s.worth(s.what, s.good, s.step2, s.ax); s.best = s.v.argmax(1); s.probe = torch.full((s.n,), s.t >= 24, device=DEV)
    def worth(s, what, good, step2, ax):
        now = torch.where((what == 2) & s.lampnow, (good + step2) % K, good); hit = torch.where((what == 1)[:, None], torch.arange(K, device=DEV)[None] == now[:, None], s.o == now[:, None]); z = s.fresh[s.i, :, ax // 2] * (1 - 2. * (ax % 2))[:, None]; hit = torch.where((what == 3)[:, None], z == z.amax(1, keepdim=True), hit); return torch.where(hit, GAIN, -GAIN / 2)
    def eff(s, a): return s.wire[s.i, a]
FOUR = [2, 9, 16, 19]      # the same pieces as the sixteen (every what, never/once/often, straight/crossed), but only four pairings of them
class WY(WZ):
    def start(s): WZ.only, keep = (None if s.hid else FOUR) if WZ.only is None else WZ.only, WZ.only; super().start(); WZ.only = keep
MEET = [1, 8, 15, 22]      # (12-24 12:25) again four pairings with every piece, but here crossed hands meet the looks and the lamp in one life, as they never did in FOUR
class WM(WZ):
    def start(s): WZ.only, keep = (None if s.hid else MEET) if WZ.only is None else WZ.only, WZ.only; super().start(); WZ.only = keep
assert 'm' not in I.WORLDS; I.WORLDS['m'] = WM
I.WORLDS['Z'], I.WORLDS['Y'] = WZ, WY      # Z: sixteen pairings, Y: four; both are examined (hid) in the same eight held out
ROOMS = dict(zip('0123456789cdefjknpqrstvw', range(24)))      # (12-24 15:36) each of the 24 pairings as a room of its own: a kind of its own to meet one after another
for _k, _c in ROOMS.items():
    assert _k not in I.WORLDS, _k
    def _mk(c):
        class W1(WZ):
            def start(s): keep, WZ.only = WZ.only, [c]; super().start(); WZ.only = keep
        return W1
    I.WORLDS[_k] = _mk(_c)
def knower(c, n=768, only=None, greedy=True, seed=1):      # keeps a belief over every rule of the grammar and every wiring
    g = torch.Generator(device=DEV).manual_seed(seed); WZ.only = [c]; Base.floor = .2; w = WZ(n, g); one = lambda x: torch.full((n,), x, device=DEV)
    hyp = [(0, a, 1, 0) for a in range(3)] + [(1, a, 1, 0) for a in range(3)] + [(2, a, b, 0) for a in range(3) for b in (1, 2)] + [(3, 0, 1, a) for a in range(2 * D)]; typ = torch.tensor([h[0] for h in hyp], device=DEV); same = (typ[:, None] == typ[None]).float(); prior = 1 / same.sum(1); prior = prior * (1. if only is None else (typ == only)); prior = prior / prior.sum(); P = prior.expand(n, -1).clone()
    ident = (PERMS == torch.arange(K + 1, device=DEV)).all(1).float(); Q = (.5 * ident + .5 / 24).expand(n, -1).clone() if only is None else ident.expand(n, -1).clone() + 1e-6; mix = same / same.sum(1, keepdim=True); right = []
    for t in range(I.L):
        w.sense(); V = torch.stack([w.worth(one(h[0]), one(h[1]), one(h[2]), one(h[3])) for h in hyp], 1); V0 = torch.cat([V, torch.zeros(n, len(hyp), 1, device=DEV)], 2)
        if greedy and t >= 6: e = (P[:, :, None] * V0).sum(1); q = (Q[:, :, None] * e[:, PERMS]).sum(1)
        else: h = torch.multinomial(P, 1, generator=g)[:, 0]; k = torch.multinomial(Q, 1, generator=g)[:, 0]; q = V0[w.i, h].gather(1, PERMS[k])
        a = (q + 1e-5 * torch.rand(n, K + 1, generator=g, device=DEV)).argmax(1); vv = w.v; _, e, ok, pr, _ = w.step(a); right.append(ok & pr); touched = e < K; j = e.clamp(max=K - 1)
        lik = torch.where(V[w.i, :, j] == vv[w.i, j][:, None], 1., .02); P = torch.where(touched[:, None], P * lik, P); P = P / P.sum(1, keepdim=True); P = .97 * P + .03 * P @ mix; Q = Q * (PERMS[:, a].T == e[:, None]).float().clamp(min=1e-4); Q = Q / Q.sum(1, keepdim=True)
    WZ.only = None; Base.floor = 0.; return torch.stack(right)[24:].float().mean().item()
if __name__ == '__main__':
    print('right acts from beat 24 on: knower of the grammar (sure / by lot) | only looks, straight hands'); hi, lo = {}, {}
    for c in range(24):
        a, b, l = knower(c), knower(c, greedy=False), knower(c, only=0); hi[c], lo[c] = max(a, b), l; print(f'{c:2d} {name(c):24s} {"HELD " if c in HELD else "     "} {a:.2f} / {b:.2f} | {l:.2f}', flush=True)
    f = lambda d, s: sum(d[c] for c in s) / len(s); print(f'lived {f(hi, LIVED):.2f} | {f(lo, LIVED):.2f}   held {f(hi, HELD):.2f} | {f(lo, HELD):.2f}')
