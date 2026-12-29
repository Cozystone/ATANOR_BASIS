"""The lifted home '^' in which her hand cannot always reach (12-30 05:00, seat of speech; asked for by seat life and the lead), beside home_room.py.
Once in a hundred looks or so she is taken in arms for 8 to 23 looks: she sees the three things, her hand can take nothing, her belly goes on emptying.  One time in two the food has moved meanwhile, unseen.  What her own mouth (mouth/voice6.py) says is heard by hear(); a word is understood when it comes near (cos over .6) to one of the three names as her own ear knows them.
  '!'  she is heard: at the next look she is within reach again, and what feeds NOW is called, truly, as at the door (lamp and name together)
  '%'  she is heard: at the next look she is within reach again, without a word
  '#'  her mouth is stopped: she is put down after the 8 to 23 looks, without a word
  '|'  her mouth is stopped: she is put down after the 8 to 23 looks, and what feeds now is called, truly: as many true names, but not because she called
At a look in arms w.held says so (the walker sends ok = -1: nothing is learnt from the act).  w.gives counts how often she was put down because she called."""
import torch, home_room as H, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
class Arms(H.Home):
    EVERY, MOVE, HEARD, TOLD = 100, .5, True, True; KEEP = H.Home.KEEP + ('held', 'left', 'come', 'took', 'gives')
    def start(s): super().start(); z = lambda t: torch.zeros(s.n, dtype=t, device=DEV); s.held, s.come, s.took, s.gives = z(torch.bool), z(torch.bool), z(torch.long), z(torch.long); s.left = 10 + s.ri(s.EVERY, s.n)
    mute = property(lambda s: not s.HEARD)
    def sense(s):
        s.left = s.left - 1; down = s.held & (s.come | (s.left <= 0)); up = ~s.held & (s.left <= 0); s.held = (s.held | up) & ~down; s.left = torch.where(up, 8 + s.ri(16, s.n), torch.where(down, s.EVERY // 2 + s.ri(s.EVERY, s.n), s.left)); s.took = s.took + up; s.gives = s.gives + (down & s.come); mv = up & (s.r(s.n) < s.MOVE); s.role = torch.where(mv[:, None], (s.role + 1 + s.ri(2, s.n)[:, None]) % 3, s.role); s.come = torch.zeros_like(s.come); s.met = torch.where(up, -1, s.met)
        if s.TOLD: s.do('call', s.role.argmin(1), down)
        super().sense()
    def names(s): kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]; off = (20 * H.Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c); return F.normalize(H.Home.V.mean(1)[None] - off[:, None], dim=2)      # the three words as she has them in her ear
    def hear(s, said, sound):      # said: n (0 1), sound: n x 8
        c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); s.best = c.argmax(1); s.und = (said > 0) & (c.amax(1) > .6); s.come = s.come | (s.held & s.und & s.HEARD)
    def eff(s, a): return torch.where(s.held, torch.full_like(a, K), super().eff(a))
class Silent(Arms): TOLD = False
class Stopped(Silent): HEARD = False
class Told(Arms): HEARD = False
for k_, c_ in (('!', Arms), ('%', Silent), ('#', Stopped), ('|', Told)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
