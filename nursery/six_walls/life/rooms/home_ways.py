"""Homes in which food goes round one set way, and the home of nobody, for dreams (12-30 04:15, seat life), beside home_room.py and home_more.py.
  '<'  every day 1 (red yellow blue)      '['  every day 2 (red blue yellow)      ']'  day one 1, from day two on 2      '{'  day one 2, from day two on 1
       A day = HOMEDAY looks lived AT HOME (the default: a quarter of the day is spent outside, 14 parts of 6144).  Nothing in view tells the way round, nor that it has changed.  Else as '=' (home_room.Round), where the way was drawn by lot for every copy: seven of the first eight copies happened to draw 2, so that a leaning everybody has looked like something learnt.
       Which of the other two harms is drawn anew at every move of food (LOT).  In '=' the next food was, on way 2, always what had given nothing, on way 1 always what had harmed: whoever only shuns what harmed leans to 2 without knowing any order (found by ga, 04:14).
  '}'  as '^', but nothing is named when it is touched: is it the name at every touch that wears out coming-when-called? (the lead's twin, 04:50)
  'ㅎ'  as '$', but food stays as long as it does at home (a touch in thirty): when it is called away it has been fed there many times (05:10; in '$' no copy had lost anything, at home with a day's memory all had)
  '$'  a home nobody ever lived in: three things never seen, named with words never heard when they are touched, and called by that name whenever food has moved (a touch in eight).  The older self is heard in it, so that a word nobody uses by day is not forgotten; the answers are its own, nothing is said about what is right."""
import os, torch, home_room as H, infant2 as I
from infant2 import DEV
from torch.nn import functional as F
HOMEDAY = int(os.environ.get('HOMEDAY', 14 * 6144 * 3 // 4))
def lot(s, food):      # food has moved on from `food` by its own way round (k as in Round: 1 red yellow blue, 2 red blue yellow); of the other two, by lot, the one harms or the other
    new = (food + 3 - s.k) % 3; one = torch.where(s.r(s.n) < .5, 1, 2); role = torch.stack([one, 3 - one], 1).gather(1, (torch.arange(3, device=DEV)[None] - new[:, None]).remainder(3).clamp(1, 2) - 1); role.scatter_(1, new[:, None], 0); return torch.where(s.turned[:, None], role, s.role)
class Way(H.Round):
    WAYS, KEEP = (1, 1), H.Home.KEEP + ('age',)
    def start(s): super().start(); s.age = torch.zeros(s.n, dtype=torch.long, device=DEV); s.k[:] = s.WAYS[0]; s.role = torch.where((s.r(s.n) < .5)[:, None] & (s.role > 0), 3 - s.role, s.role)
    def step(s, a): s.k = torch.tensor(s.WAYS, device=DEV)[(s.age // HOMEDAY).clamp(max=1)]; s.age = s.age + 1; food = s.role.argmin(1); out = super().step(a); s.role = lot(s, food); return out
class Two(Way): WAYS = (2, 2)
class OneTwo(Way): WAYS = (1, 2)
class TwoOne(Way): WAYS = (2, 1)
class Quiet(H.Home):
    def start(s): super().start(); s.habit = torch.zeros_like(s.habit)
class Nobody(H.Home):
    HAZ, TELL, BLUR = 1 / 8, 1., .07      # two sayings of a word agree .96, as at home
    def start(s): super().start(); s.base = s.looks(3); s.names = s.looks(3); s.calls = torch.zeros(2, device=DEV); s.store = .2 + .8 * s.r(s.n)      # every belly, from the floor to full (05:06): what a call and what an empty belly ask of it is to be seen here too
    def ear(s, said, which): return 1.4 * F.normalize(s.names[s.i, said.clamp(min=0)] + s.BLUR * torch.randn(s.n, 8, generator=s.g, device=DEV), dim=1) * (said >= 0).float()[:, None]
class Settled(Nobody):      # the voice against what it has lived itself: food stays as long as at home, so that what feeds has fed it many times when somebody calls it away
    HAZ = 1 / 30
for k_, c_ in (('<', Way), ('[', Two), (']', OneTwo), ('{', TwoOne), ('$', Nobody), ('}', Quiet), ('ㅎ', Settled)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
