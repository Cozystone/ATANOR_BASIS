"""Q: look while it is calm, and stop once you know. While full nothing is needed, a touch tires a little and shows that thing's inside for one beat (a toy's lamp means nothing). Then hunger comes, at an unknown time, and the first bite of the wrong thing hurts badly.
right = the first hungry beat. Also read: touches a beat while full, before and after the inside of a food was seen. Nothing rewards looking or knowing; only the later bite does."""
import torch, infant2 as I, rooms2
from infant2 import K, DEV, GAIN
class WQ(rooms2.WF):
    tire, bad = .03, .6
    def start(s): super().start(); s.store[:] = .65; s.first = torch.ones(s.n, dtype=torch.bool, device=DEV)
    def gain(s, a, e):
        dv = super().gain(a, e); touch = e < K; dv = torch.where(s.hungry, dv, -s.tire * touch + s.drain); bite = s.hungry & touch & s.first; dv = torch.where(bite & (dv < 0), -s.bad, dv); s.first = s.first & ~bite; return dv
I.WORLDS['Q'] = WQ; I.FLOOR['Q'] = .5
class WJ(WQ):
    """J: Q with the exam's calm never longer than any lived: hunger comes at 8..29, and 12, 17, 22, 27 were never met in rearing."""
    def start(s): super().start(); c = torch.tensor([x for x in range(8, 30) if (x in (12, 17, 22, 27)) == bool(s.hid)], device=DEV); s.on = c[s.ri(len(c), s.n)]
I.WORLDS['J'] = WJ; I.FLOOR['J'] = .5
if __name__ == '__main__':
    for tire, bad in ((.03, .6),):
        WQ.tire, WQ.bad = tire, bad
        for hid in (False, True):
            out = []
            for way in ('looks then rests', 'keeps touching', 'never looks'):
                n = 3000; g = torch.Generator(device=DEV).manual_seed(1); w = WJ(n, g, hid); up = 0.; hit = tot = 0; k = torch.full((n,), K, device=DEV)
                for t in range(I.L):
                    w.sense(); f0 = (w.o == 0).long().argmax(1); eat = torch.where(w.know | ~w.first, w.best, torch.where(w.r(n) < .5, f0, (w.o == 1).long().argmax(1))); a = torch.where(w.hungry, eat, {'looks then rests': torch.where(w.know, k, f0), 'keeps touching': f0, 'never looks': k}[way]); _, _, ok, p, _ = w.step(a); up += float((I.whole(w.store) * w.alive).mean()) / I.L; hit += int((ok & p).sum()); tot += int(p.sum())
                out.append(f'{way} {up:.2f} alive {float(w.alive.float().mean()):.2f} right {hit / max(1, tot):.2f}')
            print('tire', tire, 'bad', bad, 'exam ' if hid else 'lived', '|', ' | '.join(out), flush=True)
