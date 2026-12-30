"""seat maker, 12-30 10:10: THE TABLE THAT ASKS HOW.  The table as she truly saw it (table_day.py: what the taught eye saw of real film pieces on the simulated table: alike, wavering, lost for a while, places taken for things; the hand lands at .91), and one thing more: what feeds is like a mussel.  It closes (after a meal one time in FALL ; when food has moved one time in SHARE) and then holds fast: a hand on it slides off, she feels that she touched nothing, the eye sees nothing change.  How it opens is the way of this house and stays so as long as she lives there, over many tables:
    0 again   three touches on it, no other thing touched in between        1 leave   she keeps her hand home for two looks running        2 other   another thing touched twice, without a touch on the closed one or a rest in between
  (the lead's three ways, nursery/night/live/how_rooms.py ; life's p3 r2 o2, life_home/rooms/home_move.py).  After LONG looks it opens by itself ; what is closed does not move.  When it closes every belly is one half (ga's word: else a hand that lies down when hungry looks as if it knew).
  LAMP: burns while it is closed (as in the lead's rooms) ; without it she finds out by sliding off (as in life's homes).
  THE RULER: what she does first after her hand has slid off a newly closed one, while it is in view (again / nothing / another).  The way is drawn by lot, so any habit and any fixed order of trying is right 1/3 of the time at every closing, the first and the tenth.   TELLS: half of [leaves first, where leaving opens less where another opens] + half of [another first, where another opens less where leaving opens], from the second closing on: who only knows what feeds: 0"""
import torch, table_day as Td, infant2 as I
from infant2 import DEV, K
class How(Td.Table):
    MOVE, SHARE, FALL, LONG, LAMP, NEED = 1 / 24, .75, .5, 60, False, (3, 2, 2)
    sched = None      # (the lead, 10:03) looks x lives: it opens by the clock, when it opened for ANOTHER life, whatever she herself does (the yoked twin: as much to eat, nothing to find out)
    def start(s): super().start(); z = lambda t=torch.long: torch.zeros(s.n, dtype=t, device=DEV); s.way, s.shut, s.cnt, s.age_, s.slid, s.closes, s.opened = s.ri(3, s.n), z(torch.bool), z(), z(), z(torch.bool), z(torch.bool), z(torch.bool)
    def goes_on(s, w): s.way, s.shut, s.cnt, s.age_ = w.way.clone(), w.shut.clone(), w.cnt.clone(), w.age_.clone(); s.shell = getattr(w, 'shell', None); return s      # the next table in the same house
    SEEN = 0.      # (11:12, life's word) SEEN=.5: a closed mussel looks different: half like itself, half like a shell (all shells of a house look alike: one colour drawn by lot for each life).  0: as it was, only the hand (or the lamp) finds out
    def sense(s): super().sense(); s.HAZ = torch.where(s.shut, 0., s.MOVE); s.lamp = s.shut.float() if s.LAMP else s.lamp; s.isfood = s.there & (s.role.gather(1, s.near.clamp(min=0)) == 0); s.v = torch.where(s.shut[:, None] & s.isfood, torch.zeros_like(s.v), s.v); s.SEEN and s.shelled()
    def shelled(s):
        if getattr(s, 'shell', None) is None: s.shell = s.looks(1)
        F_ = torch.nn.functional.normalize; s.look = torch.where((s.shut[:, None] & s.isfood)[..., None], F_((1 - s.SEEN) * F_(s.look, dim=2) + s.SEEN * s.shell, dim=2), s.look)
    FELT = False      # (10:42, after bridge.py) True: a hand on the closed thing feels that it touched it and got nothing (as a hand feels a shut shell: GIVEN, a sense of touch) ; False: it slid off and she feels that she touched nothing
    def eff(s, a): e = super().eff(a); s.slid = s.shut & (e < K) & s.isfood[s.i, e.clamp(max=K - 1)]; s.other = (e < K) & ~s.slid; return e if s.FELT else torch.where(s.slid, torch.full_like(e, K), e)
    def step(s, a):
        was, rest = s.shut.clone(), a == K; out = super().step(a); c0, c1, c2 = torch.where(s.other, 0, s.cnt + s.slid), torch.where(rest, s.cnt + 1, 0), torch.where(s.slid | rest, 0, s.cnt + s.other); s.cnt = torch.where(was, torch.where(s.way == 0, c0, torch.where(s.way == 1, c1, c2)), 0); s.age_ = torch.where(was, s.age_ + 1, 0)
        s.opened = was & (s.cnt >= torch.tensor(s.NEED, device=DEV)[s.way]) if s.sched is None else was & s.sched[s.t - 1]; op = s.opened | was & (s.age_ >= s.LONG); ate = (out[1] < K) & (s.savour > 0) & ~was; s.closes = ~was & torch.where(s.turned, s.r(s.n) < s.SHARE, ate & (s.r(s.n) < s.FALL)); s.shut = (was & ~op) | s.closes; s.cnt = torch.where(op | s.closes, 0, s.cnt); s.store = torch.where(s.closes, torch.full_like(s.store, .5), s.store); return out
class HowLamp(How): LAMP = True
class HowFelt(HowLamp): FELT = True
class HowClear(How):      # the same houses, but three clean codes, always in view, staying (as '맑')
    def start(s): super().start(); s.code = s.looks(3); s.at = s.order()
    def seen(s): return s.code[s.i[:, None], s.at], s.at
class HowClearLamp(HowClear): LAMP = True
class HowClearFelt(HowClearLamp): FELT = True
class HowFeltOne(HowFelt): NEED = (1, 1, 1)      # (10:56) as the lead's newer rooms (how_gap.py): one right act opens
class HowClearFeltOne(HowClearFelt): NEED = (1, 1, 1)
class HowFeltDark(How): FELT = True      # (10:58) no lamp, as in life's homes: that it is closed she learns with her hand
class HowClearFeltDark(HowClear): FELT = True
class HowShell(HowFeltDark): SEEN = .5
class HowClearShell(HowClearFeltDark): SEEN = .5
# (11:45) why do the brains of life's homes, right at nine new glasses of ten at home, not do it here?  There the three things are red, blue and yellow in every house and every life, and every glass is white.  The same table with that much of the home put back:
class HowHome(HowClearShell):
    RGB, WHITE = [[1., .1, .1], [.1, .2, 1.], [1., .9, .1]], True      # nursery/home_room.py ; None: three colours drawn by lot at every table
    def start(s):
        import eye8; super().start(); c = s.r(s.n, 3, 3); s.rgb = torch.tensor(s.RGB, device=DEV).expand(s.n, 3, 3).clone() if s.RGB else c / c.amax(2, keepdim=True).clamp(min=1e-3); s.code = eye8.look(s.rgb)
    def shelled(s):      # as home_load.glassy: half the thing, half the glass, mixed as light
        import eye8
        if getattr(s, 'shell', None) is None: c = s.r(s.n, 3); s.shell = torch.ones(s.n, 3, device=DEV) if s.WHITE else c / c.amax(1, keepdim=True).clamp(min=1e-3)
        c = eye8.unit(s.rgb)[s.i[:, None], s.near.clamp(min=0)]; s.look = torch.where((s.shut[:, None] & s.isfood)[..., None], eye8.look((1 - s.SEEN) * c + s.SEEN * eye8.unit(s.shell)[:, None]), s.look)
class HowHomeLid(HowHome): WHITE = False
class HowHomeThings(HowHome): RGB = None
class HowHomeBoth(HowHome): RGB, WHITE = None, False
for l_, c_ in (('굳', How), ('켬', HowLamp), ('훤', HowClear), ('빛', HowClearLamp), ('손', HowFelt), ('맑손', HowClearFelt), ('손한', HowFeltOne), ('맑손한', HowClearFeltOne), ('손밤', HowFeltDark), ('맑손밤', HowClearFeltDark), ('조', HowShell), ('맑조', HowClearShell), ('집', HowHome), ('집뚜', HowHomeLid), ('집것', HowHomeThings), ('집둘', HowHomeBoth)): I.WORLDS[l_] = c_; I.FLOOR[l_] = 1 / 3
