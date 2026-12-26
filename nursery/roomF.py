"""Room f (12-26): rules of many SHAPES, one drawn for a life.  Room 2 knows a single shape, a table of what is good at which sign.  Here:
0 odd: the one unlike the other two is good      1 patches: a kind touched is empty for a while, then fills again      2 chain: the three kinds in an order of this life, a slip begins it anew
3 key: one kind feeds only after another was touched      4 two signs: which of two kinds is good hangs on the lamp and on odd or even time together      5 before: good is what stood at a certain place one look ago
6 patience: the food feeds only after so many looks without touching anything      7 use: the good kind changes after it has fed so many times
HELD shapes (3 and 5) are never lived in rearing: a being that finds those has found a shape of rule it never met.  Written from general kinds of contingency, without having read the sealed rooms."""
import torch, os, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, D, K, W
HELD = [3, 5]; LIVED = [int(c) for c in os.environ.get('FLIVE', '012467')]; NAMES = ['odd', 'patches', 'chain', 'key', 'two signs', 'before', 'patience', 'use']
class Wf(I.Base):
    only = None
    def start(s):
        n = s.n; P = torch.tensor([s.only] if s.only is not None else HELD if s.hid else LIVED, device=DEV); s.fam = P[s.ri(len(P), n)]; s.base = s.looks(K); s.codes = 1.2 * F.normalize(torch.randn(n, 3, W, generator=s.g, device=DEV), dim=-1)
        s.good = .2 + .15 * s.r(n); s.bad = .08 + .17 * s.r(n); s.drain = .03 + .025 * s.r(n); s.fix = s.r(n) < .3; s.o = s.order(); s.mute = s.r(n) < .4; s.still = (s.r(n) < .3) & (s.fam != 4); s.lamp_ = s.ri(2, n); s.fresh = s.r(n) < .5
        s.perm = s.r(n, 3).argsort(1); s.pos = torch.zeros(n, dtype=torch.long, device=DEV); s.ago = torch.full((n, 3), 9., device=DEV); s.span = 2 + s.ri(2, n); s.open = torch.zeros(n, dtype=torch.bool, device=DEV); s.idle = torch.full((n,), 0, device=DEV); s.need = 1 + s.ri(2, n); s.fed = torch.zeros(n, dtype=torch.long, device=DEV); s.uses = 2 + s.ri(4, n); s.was = s.order(); s.spot = s.ri(3, n)
    def sense(s):
        n, t, i = s.n, s.t, s.i; s.o = torch.where(s.fix[:, None] & (s.fam != 5)[:, None], s.o, s.order()); lamp = torch.where(s.still, s.lamp_, s.ri(2, n)); s.lamp = lamp.float(); s.sound = s.codes[i, s.ri(3, n)] * (~s.mute)[:, None]
        odd = s.fam == 0; p = s.ri(3, n); q = (p + 1 + s.ri(2, n)) % 3; at = s.ri(3, n); pl = torch.arange(3, device=DEV).expand(n, 3); oo = torch.where(pl == at[:, None], q[:, None], p[:, None]); s.o = torch.where(odd[:, None], oo, s.o); o = s.o
        b = torch.where((odd & s.fresh)[:, None, None], s.looks(K), s.base); s.look = b[i[:, None], o]; is_ = lambda k: o == k[:, None]; P = s.perm
        good = torch.stack([pl == at[:, None], s.ago.gather(1, o) >= s.span[:, None], is_(P[i, s.pos]), is_(P[:, 1]) & s.open[:, None], is_(P[i, lamp ^ (t % 2)]), is_(s.was[i, s.spot]), is_(P[:, 0]) & (s.idle >= s.need)[:, None], is_(P[i, s.pos])], 1)[i, s.fam]
        key = (s.fam == 3)[:, None] & is_(P[:, 0]); g = s.good * torch.where(s.fam == 3, 1.6, torch.where(s.fam == 6, .8 * (s.need + 1), 1.)); s.v = torch.where(good, g[:, None], torch.where(key, 0., -s.bad[:, None])); s.ok = good | (key & ~s.open[:, None]); s.best = torch.where(s.ok.any(1), torch.where(s.fam == 1, (s.ago.gather(1, o) * good).argmax(1), s.ok.float().argmax(1)), K); s.good_ = good; s.seen = o; s.probe = torch.full((n,), t >= 32, device=DEV)
    def step(s, a):
        i, al = s.i, s.alive; t = (a < K) & al; c = a.clamp(max=K - 1); k = s.seen[i, c]; hit = s.good_[i, c] & t; right = torch.where(a < K, s.ok[i, c], s.best == K); r, e, _, pr, died = super().step(a)
        s.ago = s.ago + 1.; s.ago[i[t], k[t]] = 0.; f = s.fam; pos2 = torch.where(hit, (s.pos + 1) % 3, torch.where(t, 0, s.pos)); s.fed = torch.where(hit, s.fed + 1, s.fed); turn = (f == 7) & hit & (s.fed % s.uses == 0); s.pos = torch.where(f == 2, pos2, torch.where(turn, (s.pos + 1) % 3, s.pos))
        s.open = torch.where(t & (f == 3), torch.where(k == s.perm[:, 0], True, torch.where(k == s.perm[:, 1], False, s.open)), s.open); s.idle = torch.where(t, 0, s.idle + 1); s.was = s.seen; return r, e, right, pr, died
I.WORLDS['f'] = Wf; I.FLOOR['f'] = .4
if __name__ == '__main__':
    n = 3000
    for f in range(8):
        Wf.only = f; print(f, NAMES[f], 'HELD |' if f in HELD else '     |', end=' ')
        for nm in ('knows', 'any', 'rests', 'one kind', 'stays with what fed', 'one place', 'longest left'):
            w = Wf(n, torch.Generator(device=DEV).manual_seed(3), False); ok = torch.zeros(n, device=DEV); fav = w.ri(3, n); W_ = torch.zeros(n, device=DEV)
            for t in range(128):
                w.sense(); o = w.o; pick = lambda k: (o == k[:, None]).float().argmax(1); T = torch.full((n,), K, device=DEV)
                a = w.best if nm == 'knows' else w.ri(3, n) if nm == 'any' else T if nm == 'rests' else pick(w.perm[:, 0]) if nm == 'one kind' else pick(fav) if nm == 'stays with what fed' else torch.zeros_like(T) if nm == 'one place' else w.ago.gather(1, o).argmax(1); w.store = w.store.clamp(min=.2); k = o[w.i, a.clamp(max=2)]; sv = w.v[w.i, a.clamp(max=2)]; r = w.step(a); w.alive[:] = True; ok += r[2].float() / 128; fav = torch.where(sv <= 0, (k + 1 + w.ri(2, n)) % 3, k)
            print(f'{nm} {ok.mean():.2f}', end=' | ', flush=True)
        w = Wf(n, torch.Generator(device=DEV).manual_seed(4), False)
        for t in range(128): w.sense(); w.step(w.best)
        print('knowing and alone, alive %.2f' % w.alive.float().mean())
