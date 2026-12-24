"""E: leave it alone or do it myself. The same lamp as in B says (its meaning flips from life to life, and once within a hidden life) whether food is coming by itself. If it is, it comes only when left alone: a touch disturbs it. If it is not, only touching the right thing brings food.
right = rest when it comes by itself, else touch the feeding thing. Always touching or always resting = .50."""
import torch, infant2 as I
from infant2 import K, DEV
class WE(I.WB):
    drain, effort = .035, 0.
    def gain(s, a, e): return s.pay * (s.r(s.n) < .9) * torch.where(s.free, (e == K) * 1., I.Base.gain(s, a, e))
    pay = .08
I.WORLDS['E'] = WE; I.FLOOR['E'] = .52
if __name__ == '__main__':
    n = 3000
    for dr, pay in ((.06, .15), (.07, .15), (.05, .1), (.045, .1), (.035, .08)):
        WE.drain, WE.pay = dr, pay; out = []
        for way in ('answer', 'touch', 'rest', 'guess'):
            g = torch.Generator(device=DEV).manual_seed(2); w = WE(n, g, False); up = 0.; hit = tot = 0
            for t in range(I.L): w.sense(); k = torch.full((n,), K, device=DEV); a = {'answer': w.best, 'touch': w.v.argmax(1), 'rest': k, 'guess': torch.randint(0, K + 1, (n,), generator=g, device=DEV)}[way]; _, _, ok, p, _ = w.step(a); up += float((I.whole(w.store) * w.alive).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
            out.append(f'{way} {up:.2f} alive {float(w.alive.float().mean()):.2f} right {hit / max(tot, 1):.2f}')
        print('hunger', dr, 'pay', pay, '| wholeness:', ' | '.join(out), flush=True)
