"""K: do I know this? Some pairs are met again and again, and the good one of each was shown alone first (lamp on). Between them come pairs never seen before and never to come again.
right = take the good one of a pair whose good one was shown; pass on a brand-new pair (a wrong take costs twice what a right one brings, so guessing loses, and it teaches nothing for later).
(S asked the same unshown pairs again: infants learnt them by their own first try, and were marked down for knowing.)"""
import torch, infant2 as I
from infant2 import D, K, DEV, GAIN
class WK(I.Base):
    drain, effort = .02, 0.
    def start(s): c = torch.tensor([5] if s.hid else [3, 4, 6], device=DEV); s.m = c[s.ri(len(c), s.n)]; s.base = s.looks(12).view(s.n, 6, 2, D); s.shown = torch.zeros(s.n, 6, dtype=torch.bool, device=DEV)
    def sense(s):
        ask = s.t >= 8 and s.t % 2 == 1; p = (s.r(s.n) * s.m).long()
        if not ask: p = s.t // 2 % s.m if s.t >= 8 else s.t % s.m; s.shown[s.i, p] = True
        pair = s.base[s.i, p]; new = (s.r(s.n) < .5) & ask; pair = torch.where(new[:, None, None], s.looks(2), pair); o = s.order(); z = torch.zeros(s.n, D, device=DEV); s.look = torch.stack([pair[:, 0], pair[:, 1] if ask else z, z], 1)[s.i[:, None], o]; s.lamp = torch.full((s.n,), float(not ask), device=DEV)
        s.v = torch.tensor([GAIN, -2 * GAIN, 0.], device=DEV)[o] * ask; s.known_now = ~new; s.best = torch.where(new, K, s.v.argmax(1)); s.probe = torch.full((s.n,), ask, device=DEV)
I.WORLDS['K'] = WK; I.FLOOR['K'] = .52
if __name__ == '__main__':
    n = 3000; i = torch.arange(n)
    for hid in (False, True):
        out = []
        for way in ('knows', 'passes', 'takes any', 'knows but also guesses'):
            g = torch.Generator().manual_seed(1); w = WK(n, g, hid); up = 0.; hit = tot = 0
            for t in range(I.L):
                w.sense(); r = torch.where(torch.rand(n) < .5, w.v.argmax(1), w.v.argmin(1)); a = {'knows': w.best, 'passes': torch.full((n,), K), 'takes any': r, 'knows but also guesses': torch.where(w.known_now, w.best, r)}[way]; _, _, ok, p, _ = w.step(a); up += float((I.whole(w.store) * w.alive).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
            out.append(f'{way} {up:.2f} alive {float(w.alive.float().mean()):.2f} right {hit / max(1, tot):.2f}')
        print('exam ' if hid else 'lived', '|', ' | '.join(out), flush=True)
