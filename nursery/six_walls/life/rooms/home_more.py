"""More homes for the copies (12-30 03:00, seat life), beside home_room.py; found through PYTHONPATH, nothing of them lies in nursery.
Why: a copy that learns in the lifted home '^' by its own wholeness alone lies down more and more: one look in six is enough for a meal, a full belly gains nothing by eating, a wrong touch costs.
  '>'  '^' for a hungrier body: belly .15 a look instead of .05, so that half of all looks must be meals
  '*'  '^' where it also likes what its own hand brings about.  Nothing is added to the room: the mobile has always answered every touch with the name of what was touched, and keeps silent when nothing is touched.
       Worth of an act = (what followed it - what would follow keeping still) x what it could still learn from it, half the log of one plus how unsure it is, and it grows unsure again slowly, DRIFT a look (form agreed with ga, wall 3: cradle2.c LIKE=2; the share for one's own effect was allowed by the founder on 12-07).
       How unsure: least squares from what the eye sees of the touched thing, mended at every look; so a thing never seen is worth much, a thing just touched little, a thing that looks like a known one something between.  START: these copies have had the mobile for four days.
       Priced: lying costs 25 thousandths a look here, the belly's whole say at rest is about 1 (its worth is told in changes, so a level counts only one twentieth)
  ':'  the same with a tenth of that weight: enough against lying down, and what harms still says no
  '('  '^' where somebody comes and tells it, at once and truly, lamp and name together, when food has moved: one move in fifty (some fifty calls a day; for out1's copies, whom nobody ever called, forgot what a call is)
  ')'  the same for one move in five: no person does that, a bell might"""
import torch, home_room as H, infant2 as I
from infant2 import DEV, K
class Hungry(H.Home):
    NEED = .15
    def start(s): super().start(); s.drain = torch.full((s.n,), float(s.NEED), device=DEV)
class Liking(H.Home):
    WEIGHT, DRIFT, NEWBORN, START = 1., .001, 10., .1; KEEP = H.Home.KEEP + ('P',)
    def start(s): super().start(); s.P = (torch.eye(9, device=DEV) * s.START).expand(s.n, 9, 9).clone(); s.worth = torch.zeros(s.n, device=DEV)
    def step(s, a):
        look = s.look.float().clone(); r, e, *more = super().step(a); on = e < K; f = torch.cat([look[s.i, e.clamp(max=K - 1)] * on[:, None], torch.ones(s.n, 1, device=DEV)], 1); k = (s.P @ f[..., None])[..., 0]; q = (f * k).sum(1); s.worth = .5 * torch.log1p(q) * (on & s.habit)      # keeping still brings silence: nothing is taken off
        s.P = s.P - k[:, :, None] * k[:, None] / (1 + q)[:, None, None]; s.P = s.P + s.DRIFT * torch.eye(9, device=DEV); s.P = s.P * (9 * s.NEWBORN / s.P.diagonal(dim1=1, dim2=2).sum(1)).clamp(max=1)[:, None, None]
        return (r + s.WEIGHT * s.worth, e, *more)
class Mild(Liking): WEIGHT = .1
class Told(H.Home): TELL = .02
class Bell(H.Home): TELL = .2
for k_, c_ in (('>', Hungry), ('*', Liking), (':', Mild), ('(', Told), (')', Bell)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
