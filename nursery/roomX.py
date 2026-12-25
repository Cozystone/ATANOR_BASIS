"""Room x (12-25): the rule itself is drawn by lot in every life.  WHAT counts: 0 which of three things, 1 which place, 2 how much of a hidden quality (things are new at every look), 3 which place seen from the one touched last.  WHEN it turns: 0 never, 1 lamp, 2 one of three sounds, 3 every other look, 4 every third look, 5 whether the last touch was good, 6 the lamp of the look before, 7 once, at some moment.  The good one = (start + step x when) of three, start and step drawn; in a quarter of the lives one value of WHEN means: nothing is good now, rest.
Lamp, sounds and things are there in every life, whether they matter or not.  HELD: six pairs never lived in rearing.  Written without having read the sealed rooms."""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, D, K, W
HELD = [(2, 2), (3, 1), (0, 4), (1, 6), (2, 5), (3, 3)]; ALL = [(a, b) for a in range(4) for b in range(8)]; LIVED = [q for q in ALL if q not in HELD]; VAL = torch.tensor([2, 2, 3, 2, 3, 2, 2, 2], device=DEV)
class Wx(I.Base):
    drain, good, bad = .04, .28, .12; only = None
    def start(s):
        P = torch.tensor([s.only] if s.only else (HELD if s.hid else LIVED), device=DEV); s.kind = P[s.ri(len(P), s.n)]; s.what, s.when = s.kind.T; s.base = s.looks(K); s.q = s.looks(1)[:, 0]; s.st = s.ri(3, s.n); s.sp = 1 + s.ri(2, s.n); s.codes = 1.2 * F.normalize(torch.randn(s.n, 3, W, generator=s.g, device=DEV), dim=-1); s.last = s.ri(3, s.n); s.lg = torch.zeros(s.n, dtype=torch.long, device=DEV); s.lamp0 = s.ri(2, s.n); s.turn = 20 + s.ri(24, s.n); s.none = torch.where(s.r(s.n) < .25, s.ri(3, s.n), -1); s.none = torch.where(s.none < VAL[s.when], s.none, -1); s.none = torch.where((s.when == 0) | (s.when == 5), -1, s.none)
    def sense(s):
        t = s.t; lamp = s.ri(2, s.n); snd = s.ri(3, s.n); s.lamp = lamp.float(); s.sound = s.codes[s.i, snd]; o = s.order(); full = lambda x: torch.full((s.n,), x, device=DEV)
        c = torch.stack([full(0), lamp, snd, full(t % 2), full(t % 3), s.lg, s.lamp0, (t >= s.turn).long()], 1)[s.i, s.when]; g = (s.st + s.sp * c) % 3
        x = s.looks(K); x = x - (x * s.q[:, None]).sum(-1, keepdim=True) * s.q[:, None]; new = F.normalize(F.normalize(x, dim=-1) + .9 * (o[..., None] - 1.) * s.q[:, None], dim=-1); s.look = torch.where((s.what == 2)[:, None, None], new, s.base[s.i[:, None], o])
        at = (o == g[:, None]).float().argmax(1); at = torch.where(s.what == 1, g, torch.where(s.what == 3, (s.last + g) % 3, at)); no = c == s.none; s.v = torch.where((torch.arange(K, device=DEV) == at[:, None]) & ~no[:, None], s.good, -s.bad); s.best = torch.where(no, K, at); s.lamp0 = lamp; s.probe = torch.full((s.n,), t >= 32, device=DEV)
    def step(s, a): b = s.best; al = s.alive; out = super().step(a); t = (a < K) & al; s.last = torch.where(t, a, s.last); s.lg = torch.where(t, (a == b).long(), s.lg); return out
I.WORLDS.update(x=Wx); I.FLOOR.update(x=.4)
if __name__ == '__main__':      # price: one who keeps every guess (what, when, start, step) that still fits what it has felt, and does what most of them say
    n = 1500
    for hid in (False, True):
        w = Wx(n, torch.Generator(device=DEV).manual_seed(3), hid); P = torch.tensor(ALL, device=DEV); H = torch.cartesian_prod(torch.arange(len(ALL), device=DEV), torch.arange(3, device=DEV), torch.arange(1, 3, device=DEV)); L_ = torch.zeros(n, len(H), device=DEV); R = []; hw, hn = P[H[:, 0]].T; pc = [torch.zeros(n, dtype=torch.long, device=DEV)] * 2; seen = torch.zeros(n, dtype=torch.bool, device=DEV)
        for t in range(64):
            last, lg, l0 = w.last.clone(), w.lg.clone(), w.lamp0.clone(); w.sense(); snd = (w.sound[:, None] * w.codes).sum(2).argmax(1); full = lambda x: torch.full((n,), x, device=DEV); C = torch.stack([full(0), w.lamp.long(), snd, full(t % 2), full(t % 3), lg, l0, full(0)], 1)[:, hn]
            g = (H[:, 1] + H[:, 2] * C) % 3; rank = (w.look @ w.q[:, :, None])[..., 0].argsort(1); ident = (w.look[:, None] @ w.base[:, :, :, None])[..., 0].argmax(2); say = torch.where(hw == 0, ident.gather(1, g), torch.where(hw == 1, g, torch.where(hw == 2, rank.gather(1, g), (last[:, None] + g) % 3)))
            p = L_.softmax(1); vote = torch.zeros(n, 3, device=DEV).scatter_add_(1, say, p); a = vote.argmax(1); ok = a == w.best; R.append((ok & w.alive).float().mean().item()); al = w.alive.clone(); w.step(a); L_ = L_ * .97 + torch.where((say == a[:, None]) == ok[:, None], 0., -2.5)
        print('held kinds' if hid else 'lived kinds', 'one who weighs every guess, by quarter:', ' '.join('%.2f' % (sum(R[i * 16:i * 16 + 16]) / 16) for i in range(4)), '| alive %.2f' % w.alive.float().mean().item())
