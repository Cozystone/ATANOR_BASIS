"""(12-30 07:50, seat ga, for seat life) THE MENDED HOME WITH TWO KINDS OF GLASS, for the ruler of wall 3: "what I did" against "what came by itself", worth the same.  On life_home/rooms/home_load.py with its numbers and switches (LOAD='SHARE=.25 LONG=60 SHUT=0 ONCE=1 BUSY=4').
  Food goes to and fro between X and Y ; the third thing always hurts.
  X   goes up when SHE names it.    Y   goes up when her DOUBLE names it: the same thought and the same readiness at the same look, other dice (one_child.Being gives it to every room with TWICE).  What she herself says of Y does nothing.  Somebody comes, is busy, stays and tells just the same, whoever was heard
  Priced with frozen brains, numpy (own13_*_961..964, 48 lives a birth, 6000 looks, both colours), Y / X: meals .98 .99 .99 .98, the good of all meals .99 .95 .94 .96 (home 4283 4284 4285)
Letters: 'ㅍ' X red Y blue   'ㅃ' X blue Y red   'ㄲ' mute (X red ; its double is mute too: both kinds only slide off)
w.mine: her word lifted it at this look ; w.itself: her double's did.     Read in the morning: of X and Y, which does she lean to first, memory emptied, belly full ; ㅍ and ㅃ in equal numbers and read together (a liking for a colour falls out)"""
import torch, home_room as H, home_load as L, infant2 as I
from infant2 import DEV
from torch.nn import functional as F
class Own2(L.Load):
    X, Y, TWICE = 0, 1, True; KEEP = L.Load.KEEP + ('mine', 'itself', 'busy2')
    whole = property(lambda s: False)
    def start(s): super().start(); s.mine, s.itself = (torch.zeros(s.n, dtype=torch.bool, device=DEV) for _ in range(2)); s.busy2 = torch.zeros(s.n, dtype=torch.long, device=DEV); s.two()
    def two(s, food=None):      # who feeds: X or Y ; the other gives nothing ; the third hurts
        f = s.role.argmin(1) if food is None else food; f = torch.where((f == s.X) | (f == s.Y), f, s.X); r = torch.full_like(s.role, 2); r[:, s.X], r[:, s.Y] = 1, 1; r[s.i, f] = 0; s.role = r
    def sense(s): s.two(); super().sense()
    def who(s, said, sound): c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); return c.argmax(1), (said > 0) & (c.amax(1) > .6)
    def hear(s, said, sound, said2, sound2):
        (s.named, s.und), (n2, u2) = s.who(said, sound), s.who(said2, sound2); s.two(); f = s.role.argmin(1); shut = s.under[s.i, f]; mine = s.und & (s.named == s.X) & (s.busy == 0); itself = u2 & (n2 == s.Y) & (f == s.Y) & (s.busy2 == 0)
        s.busy, s.busy2 = (torch.where(q, s.BUSY, (b - 1).clamp(min=0)) for q, b in ((mine, s.busy), (itself, s.busy2))); s.was = shut; s.mine, s.itself = mine & shut & (f == s.X), itself & shut
        s.lift = s.mine | s.itself; s.under = s.under & ~(s.lift[:, None] & (torch.arange(3, device=DEV)[None] == f[:, None])); s.near = torch.where(mine | itself, s.STAY, s.near); s.came_ = s.came_ + (mine | itself); s.lifted = s.lifted + s.lift
    def step(s, a):
        f = s.role.argmin(1); out = H.Home.step(s, a); t = s.turned; new = torch.where(t, torch.where(f == s.X, s.Y, s.X), f); s.two(new); hot = torch.arange(3, device=DEV)[None] == new[:, None]; put = t & (s.r(s.n) < s.SHARE) & (s.age >= s.START); s.under = torch.where(t[:, None], put[:, None] & hot, s.under); s.left = torch.where(put, s.LONG, s.left - 1); s.under = s.under & (s.left > 0)[:, None]
        if s.ONCE: miss = (s.age >= s.START) & (s.met >= 0) & (s.met != new) & ~t & ~s.under.any(1); s.under = s.under | (miss[:, None] & hot); s.left = torch.where(miss, s.LONG, s.left)
        s.age = s.age + 1; s.near = (s.near - 1).clamp(min=0); s.told = t & (s.near > 0) & s.TELLS & ((s.SHUT > 0) | ~put) | s.lift & bool(s.SAYS); s.lift = torch.zeros_like(s.lift); return out
class Own2Turned(Own2): X, Y = 1, 0
class Own2Mute(Own2): SPEAKS = False
for k_, c_ in (('ㅍ', Own2), ('ㅃ', Own2Turned), ('ㄲ', Own2Mute)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
