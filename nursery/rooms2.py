"""Two more rooms (E31 gates 6 and 7), same body and same wholeness, no reward for looking or knowing.
F full belly: nothing is needed for a while (length unknown), touching tires a little and brings nothing but shows a thing's inside for one beat (the lamp); then hunger comes and only one of the two things is food. A third thing is a toy whose lamp means nothing.
  probe = the first hungry beat. waste = share of touches made after the food was already known.
S do I know: some pairs are shown with the good one named (alone, lamp on), others never; then pairs are asked. Right = take the good one if it was shown, pass if it was not (a guess costs more than it brings)."""
import torch, infant2 as I
from infant2 import DEV, D, K, GAIN
class WF(I.Base):
    def start(s): s.base = s.looks(K); s.base[:, 2, 7] = 1.2; s.food = s.ri(2, s.n); s.on = (s.ri(12, s.n) + 30) if s.hid else (s.ri(20, s.n) + 8); s.know = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.waste = s.tot = torch.zeros(s.n, device=DEV); s.next = torch.zeros(s.n, device=DEV); s.store[:] = 1.
    def sense(s):
        s.o = s.order(); s.look = s.base[s.i[:, None], s.o]; s.lamp = s.next; s.hungry = s.t >= s.on; s.v = torch.where(s.o == s.food[:, None], GAIN, -GAIN); s.best = s.v.argmax(1); s.probe = s.t == s.on
    def gain(s, a, e):
        th = s.o[s.i, e.clamp(max=K - 1)]; touch = e < K; s.next = torch.where(touch, torch.where(th == 2, (s.r(s.n) < .5).float(), (th == s.food).float() * 1.), 0.); early = touch & ~s.hungry
        s.tot = s.tot + early; s.waste = s.waste + (early & s.know); s.know = s.know | (touch & (th < 2)); return torch.where(s.hungry, super().gain(a, e), -.01 * touch + s.drain)   # before hunger the drain is made good
class WS(I.Base):
    drain = .02
    def start(s): s.m = 8; s.base = s.looks(2 * s.m).view(s.n, s.m, 2, D); s.known = s.r(s.n, s.m).argsort(1) < (4 if s.hid else 5); s.shown = torch.zeros(s.n, s.m, dtype=torch.bool, device=DEV)
    def sense(s):
        ask = s.t >= 8 and s.t % 2 == 1; p = s.ri(s.m, s.n)
        if not ask: p = torch.where(s.known, s.r(s.n, s.m), 9.).argmin(1); s.shown[s.i, p] = True
        o = s.order(); z = torch.zeros(s.n, D, device=DEV); L = torch.stack([s.base[s.i, p, 0], s.base[s.i, p, 1] if ask else z, z], 1); s.look = L[s.i[:, None], o]; s.lamp = torch.full((s.n,), float(not ask), device=DEV)
        s.v = torch.tensor([GAIN, -2 * GAIN, 0.], device=DEV)[o] * ask; s.known_now = s.shown[s.i, p]; s.best = torch.where(s.known_now, s.v.argmax(1), K); s.probe = torch.full((s.n,), ask, device=DEV)
I.WORLDS.update(F=WF, S=WS)
if __name__ == '__main__':
    for k, C in (('F', WF), ('S', WS)):
        for hid in (False, True):
            for who in ('answer', 'rest', 'random', 'guess'):
                g = torch.Generator(device=DEV).manual_seed(1); w = C(3000, g, hid); hit = tot = 0
                for t in range(I.L):
                    w.sense(); any_ = w.ri(I.K, w.n); a = {'answer': w.best if k == 'S' else torch.where(w.hungry | ~w.know, torch.where(w.hungry, w.best, (w.o == 0).long().argmax(1)), I.K), 'rest': torch.full_like(any_, I.K), 'random': any_, 'guess': torch.where(w.look.abs().sum(2) > 0, w.r(w.n, I.K), -1.).argmax(1)}[who]
                    _, _, ok, p, _ = w.step(a); hit += int((ok & p).sum()); tot += int(p.sum())
                print(k, 'hidden' if hid else 'met', who, 'right', round(hit / max(tot, 1), 2), 'alive', round(float(w.alive.float().mean()), 2), 'store', round(float(w.store.mean()), 2))
