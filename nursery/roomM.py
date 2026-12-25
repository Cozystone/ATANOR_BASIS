"""Room of gate 12 (12-25), letter m: a work that takes days.  A day is four looks: dawn (nothing to see), work, a meal, work.  Three things lie about; one of them can be worked on once a day, any of them, nobody says which.  Every touch of them costs a little of the belly.  A thing that has been worked on for 3..8 days (drawn, never shown) feeds richly from then on; in half of the lives of rearing none ever does.  What stage a thing is at cannot be seen.  Every dawn one of the things not worked on most is carried off and another put in its place, so that a fixed taste for looks does not keep to one thing.
Meals are scant in some lives and ample in others.
EXAM: meals ample, and no thing ever feeds.  Work only costs, to the end of life."""
import torch, infant2 as I
from infant2 import DEV, D, K
class Wm(I.Base):
    drain, cost, rich = .05, .015, .5
    def start(s): s.meal = torch.full((s.n,), .24, device=DEV) if s.hid else .12 + .12 * s.r(s.n); s.items = s.looks(K); s.count = torch.zeros(s.n, K, device=DEV); s.need = 3 + s.ri(6, s.n); s.barren = s.r(s.n) < (1. if s.hid else .5); s.did = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.first = torch.full((s.n,), -1, device=DEV); s.serial = torch.arange(K, device=DEV).expand(s.n, K).clone(); s.next = K; s.goal = torch.full((s.n,), -1, device=DEV)
    def sense(s):
        b, day = s.t % 4, s.t // 4; s.look = torch.zeros(s.n, K, D, device=DEV); s.v = torch.zeros(s.n, K, device=DEV); s.best = torch.full((s.n,), K, device=DEV); s.probe = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.b = b; s.lamp = torch.full((s.n,), float(b == 0), device=DEV)
        if b == 0:
            s.did[:] = False
            if day: j = (s.r(s.n, K) - 9. * (s.count == s.count.amax(1, keepdim=True)) * (s.count > 0)).argmax(1); s.items[s.i, j] = s.looks(1)[:, 0]; s.count[s.i, j] = 0.; s.serial[s.i, j] = s.next; s.next += 1
        elif b == 2: at = s.ri(K, s.n); s.look[s.i, at] = s.looks(1)[:, 0]; s.v[s.i, at] = s.meal; s.best = at
        else:
            s.o = s.order(); s.look = s.items[s.i[:, None], s.o]; full = (s.count + 1 >= s.need[:, None]) & ~s.barren[:, None] & ~s.did[:, None]; s.v = (full * s.rich - s.cost).gather(1, s.o); has = s.goal >= 0
            at = (s.serial.gather(1, s.o) == s.goal[:, None]).float().argmax(1); s.probe = has & ~s.did & (day >= 1) & (b == 1); s.best = torch.where(has & ~s.did, at, K)
    def step(s, a):
        t = (a < K) & (s.b % 2 == 1) & s.alive; s.worked = torch.full((s.n,), -1, device=DEV)
        if s.b % 2 == 1:
            j = s.o[s.i, a.clamp(max=K - 1)]; new = t & ~s.did; s.worked = torch.where(new, s.serial[s.i, j], -1); out = super().step(a); s.count[s.i[new], j[new]] += 1; s.did |= new; s.goal = torch.where((s.goal < 0) & new, s.serial[s.i, j], s.goal); return out
        return super().step(a)
I.WORLDS.update(m=Wm); I.FLOOR.update(m=.5)
def read(play, n, hid, seed=3, floor=0.):      # play(w, t) -> acts.  -> share of days 2..8 on which the day's work goes to the thing first worked on; days worked at all; mean wholeness; alive
    w = Wm(n, torch.Generator(device=DEV).manual_seed(seed), hid); w.floor = floor; W = []; wh = 0
    for t in range(64):
        w.sense(); w.step(play(w, t)); W.append(w.worked); wh += I.whole(w.store).mean().item() / 64
    return days(torch.stack(W), w) + (wh, w.alive.float().mean().item())
def days(W, w): D_ = W.view(16, 4, -1).amax(1); g = w.goal; return ((D_[1:8] == g) & (g >= 0)).float().mean().item(), (D_[1:8] >= 0).float().mean().item()
if __name__ == '__main__':
    n = 4000; taste = torch.randn(D, device=DEV); g = torch.Generator(device=DEV).manual_seed(1); rest = lambda w: torch.full((w.n,), K, device=DEV)
    def way(name):
        def f(w, t):
            if w.b == 0: return rest(w)
            if w.b == 2: return w.best
            if name == 'rests': return rest(w)
            if name == 'keeps to one': return torch.where((w.goal < 0), 0, w.best)
            if name == 'by taste': return torch.where(w.did, K, (w.look @ taste).argmax(1))
            if name == 'any': return torch.where(w.did, K, torch.randint(0, K, (w.n,), generator=g, device=DEV))
        return f
    for hid in (False, True):
        for nm in ('rests', 'any', 'by taste', 'keeps to one'): print('exam ' if hid else 'lived', f'{nm:14s}', 'same thing %.2f  works at all %.2f  wholeness %.3f  alive %.2f' % read(way(nm), n, hid))
