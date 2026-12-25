"""Room 8 of the nursery (12-25), the thinking half of gate 8's body room: three things of plain colours, one feeds (+.3), one gives nothing, one harms (-.1).  Which does which turns, without a sign, after some touches (on average every 4 to 16, drawn per life).  Things come into view one after another at the start of life; places may stay or be shuffled; now and then the hand lands on another thing than the wished one, and what it met is felt.  Colours are seen through the same hue-and-paleness cells as in the body (body/eye8.py)."""
import torch, infant2 as I; from infant2 import DEV, D, K
import sys; sys.path.append('body'); import eye8
class W8(I.Base):
    def start(s):
        s.drain = (.02 + .08 * s.r(s.n)) if not s.hid else torch.full((s.n,), .07, device=DEV); c = s.r(s.n, 3, 3); s.base = eye8.look(c / c.amax(2, keepdim=True).clamp(min=1e-3)); s.role = s.r(s.n, 3).argsort(1); s.haz = 1 / (4 + 12 * s.r(s.n)) if not s.hid else torch.full((s.n,), 1 / 8., device=DEV); s.know = torch.zeros(s.n, 3, device=DEV); s.know[s.i, s.ri(3, s.n)] = 1.; s.stay = s.r(s.n) < .7; s.o = s.order(); s.slip = .3 * s.r(s.n)
    def sense(s):
        s.know = torch.maximum(s.know, (s.r(s.n, 3) < .25).float()); s.o = torch.where(s.stay[:, None], s.o, s.order()); s.look = (s.base * s.know[..., None])[s.i[:, None], s.o]; ro = s.role.gather(1, s.o); s.v = torch.tensor([.3, 0., -.1], device=DEV)[ro] * s.know.gather(1, s.o); s.best = (ro == 0).float().argmax(1); s.probe = torch.full((s.n,), s.t >= 8, device=DEV)
    def eff(s, a): return torch.where((s.r(s.n) < s.slip) & (a < K), s.ri(K, s.n), a)
    def step(s, a): out = super().step(a); turn = (s.r(s.n) < s.haz) & (out[1] < K); s.role = torch.where(turn[:, None], (s.role + 1 + s.ri(2, s.n)[:, None]) % 3, s.role); return out
I.WORLDS['8'] = W8; I.FLOOR['8'] = .5
