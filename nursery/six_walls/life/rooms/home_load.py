"""A home with a load (12-30 06:00, seat life; the lead's word of 05:45, after step 2 of walls/checks/design_mesh.json and the ring in audit/mesh/voice_loop4.py), beside home_room.py.
In the home as it was, mouth, name and ear could be cut one by one and nothing was missed: the gears turned without a load.  Here is one thing she cannot do alone: open a glass.
  When food has moved, one time in SHARE it stands under a glass from then on.  She sees it as ever; her hand slides off (she feels that she touched nothing).
  Whoever hears a name he understands (cos over .6 to one of the three names as her own ear has them) comes, lifts the glass from what was NAMED, and stays STAY looks.  While he is there he tells every move of food to something she can reach at the next look, with the lamp and by name, and what he tells is true.  He never comes for anything else, brings nothing, and gives nothing for being pleased.
  Nobody comes: the glass slides off by itself after LONG looks, so that a mute child goes hungry and does not starve.
  'ㄷ'  the whole       'ㄹ'  her mouth is stopped       'ㅊ'  she may speak, nobody ever comes       'ㅋ'  he comes and lifts, and tells nothing       'ㅌ'  he comes for the words of her twin in 'ㄷ' (the first for the first and so on), not for hers: as many visits, liftings and true words, and none of her doing
Red, blue, yellow lie where they lie, as at home, and every touch is named.  Belly BELLY a look, food moves at one touch in 1/HAZ: the belly as at home, food moving as at the slow end of childhood (nursery/room8n.py: one touch in 4-16).
Whoever walks it calls  w.hear(said, sound)  after the mind has thought and before the hand acts; w.held (never), w.mute, w.und as in home_arms.py, w.named: what he understood.   For prices the numbers can be set from outside: LOAD='BELLY=.05 HAZ=.1 SHARE=.5 LONG=40 STAY=64'."""
import os, torch, home_room as H, home_ways, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
class Load(H.Home):
    HAZ, BELLY, SHARE, LONG, STAY = 1 / 8, .05, .75, 100, 64      # 06:27, priced with frozen brains, whole less mute, belly as at home: half of the moves under a glass is enough for the home child (.25) and not for other births (.07 .11 .20), whose hand turns away from what it slid off ; three in four: .31 .28 .26 for 4283 4284 4285 (load_price_1 2 3.txt).  It is the glass that weighs, not hunger
    ORD, SPEAKS, COMES, TELLS, TWIN, WORDS, SAYS = 0, True, True, True, False, [None], True      # ORD (06:33): 1 food goes round red yellow blue, 2 red blue yellow (home_ways.py: which of the other two harms is drawn anew at every move) ; 0 by lot
    BUSY, WRONG, ONCE, REPEAT, START = 0, 0, False, 0, 0      # ga's mending (07:05, ga_wall3/ear_break10: until every cut hurts, the ear's too), all off by themselves.  BUSY: whoever has answered a word is doing it, and answers nobody for so many looks ; WRONG: so many if the word named another thing while the food stood under a glass ; ONCE: when her hand goes to an open thing that is not the food, the food closes (she may take once, so it pays to know where) ; REPEAT: while he is there and the food stands covered he says its name again, with the lamp, every so many looks ; START: no glass in the first so many looks of a life here (she can touch everything and hear its name)
    STILL, COME, OPEN, SHUT = True, 0, 0, 0      # SHUT=1: he tells a move to a thing under a glass as he tells any other, with the lamp ; 2: he only says its name, without the lamp (what it is, not 'come') ; 0: he tells only a move to something she can have at once (until 06:25 he called her to covered things too ; whoever followed him slid off, and with frozen brains being told cost more than it gave: .78 against .87 untold, .73 against .82).   # STILL=0: the three things lie elsewhere at every look, as in the design.   COME: he needs so many looks to come, or up to twice as many (0: he is there at once), and goes to what was named last ; OPEN: what he opened closes again after so many looks if her hand has not been in it (0: it stays open).  With these two the ear gets a load: she has turned to something else, and it is his word that brings her back in time.   SAYS: on lifting the glass he says at the next look, once, with the lamp, what stands there (it is always what feeds): so she notices that it was opened (ga, 05:50)
    KEEP = H.Home.KEEP + ('under', 'left', 'near', 'told', 'came_', 'lifted', 'due', 'wish', 'open', 'busy', 'age', 'since')
    mute = property(lambda s: not s.SPEAKS)
    held = property(lambda s: torch.zeros(s.n, dtype=torch.bool, device=DEV))
    def start(s): super().start(); z = lambda *k, t=torch.long: torch.zeros(s.n, *k, dtype=t, device=DEV); s.under, s.told, s.left, s.near, s.came_, s.lifted, s.named, s.und, s.lift, s.telling = z(3, t=torch.bool), z(t=torch.bool), z(), z(), z(), z(), z(), z(t=torch.bool), z(t=torch.bool), z(t=torch.bool); s.due, s.wish, s.open = z() - 1, z(), z(); s.busy, s.age, s.since = z(), z(), z(); s.drain = torch.full((s.n,), float(s.BELLY), device=DEV); s.stay[:] = bool(s.STILL)
    def sense(s): fd = s.role.argmin(1); s.do('call', fd, s.told); s.telling = s.told; s.called = s.called & ~(s.told & s.under[s.i, fd]) if s.SHUT == 2 else s.called; s.told = torch.zeros_like(s.told); super().sense()
    def names(s): kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]; off = (20 * H.Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c); return F.normalize(H.Home.V.mean(1)[None] - off[:, None], dim=2)
    def hear(s, said, sound):      # said: n (0 1), sound: n x 8.  What she says works at once: the hand that goes out at this very look finds the thing open
        c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); s.named = c.argmax(1); s.und = (said > 0) & (c.amax(1) > .6); s.lift = torch.zeros_like(s.und)
        best, act = s.named, s.und
        if s.SPEAKS and s.COMES and s.TELLS and not s.TWIN: s.WORDS[0] = (best, act)
        if s.TWIN: b_, a_ = s.WORDS[0] or (best, act & False); r = torch.arange(s.n, device=DEV) % len(b_); best, act = b_[r], a_[r]
        act = act & s.COMES & (s.busy == 0); fd = s.role.argmin(1); s.busy = torch.where(act, torch.where(s.under[s.i, fd] & (best != fd), max(s.WRONG, s.BUSY), s.BUSY), (s.busy - 1).clamp(min=0))
        if s.COME: s.wish = torch.where(act, best, s.wish); s.due = torch.where(act & (s.due < 0), s.COME + s.ri(s.COME + 1, s.n), s.due); best, act = s.wish, s.due == 0; s.due = (s.due - 1).clamp(min=-1)
        s.near = torch.where(act, s.STAY, s.near); s.came_ = s.came_ + act; s.lift = act & s.under[s.i, best]; s.lifted = s.lifted + s.lift; s.open = torch.where(s.lift, s.OPEN, s.open); s.under = s.under & ~(s.lift[:, None] & (torch.arange(3, device=DEV)[None] == best[:, None]))
    def eff(s, a): return torch.where((a < K) & s.under[s.i, s.o[s.i, a.clamp(max=K - 1)]], K, super().eff(a))
    def step(s, a):
        food = s.role.argmin(1); out = super().step(a)
        if s.ORD: s.k = torch.full((s.n,), s.ORD, device=DEV); s.role = home_ways.lot(s, food)
        new = s.role.argmin(1); t = s.turned; put = t & (s.r(s.n) < s.SHARE) & (s.age >= s.START); s.under = torch.where(t[:, None], put[:, None] & (torch.arange(3, device=DEV)[None] == new[:, None]), s.under); s.left = torch.where(put, s.LONG, s.left - 1); s.under = s.under & (s.left > 0)[:, None]
        if s.ONCE: miss = (s.age >= s.START) & (s.met >= 0) & (s.met != new) & ~t & ~s.under.any(1); s.under = s.under | (miss[:, None] & (torch.arange(3, device=DEV)[None] == new[:, None])); s.left = torch.where(miss, s.LONG, s.left)
        s.age = s.age + 1
        if s.OPEN: s.open = torch.where(t | (s.met == new), 0, s.open); shut = s.open == 1; s.open = (s.open - 1).clamp(min=0); s.under = s.under | (shut[:, None] & (torch.arange(3, device=DEV)[None] == new[:, None])); s.left = torch.where(shut, s.LONG, s.left)
        s.near = (s.near - 1).clamp(min=0); s.told = t & (s.near > 0) & s.TELLS & ((s.SHUT > 0) | ~put) | s.lift & bool(s.SAYS)
        if s.REPEAT: s.told = s.told | s.TELLS & (s.near > 0) & s.under[s.i, new] & ~t & (s.since + 1 >= s.REPEAT); s.since = torch.where(s.told, 0, s.since + 1)
        s.lift = torch.zeros_like(s.lift); return out
class Mute(Load): SPEAKS = False
class Alone(Load): COMES = False
class Untold(Load): TELLS, SAYS = False, False
class Twin(Load): TWIN = True
KINDS = {}      # the ten homes with an order: vowels, the first of each pair red yellow blue, the second red blue yellow ; whole, mute, nobody comes, comes and tells nothing, comes for the neighbour's words
for (a_, b_), c_ in zip(('ㅏㅑ', 'ㅓㅕ', 'ㅗㅛ', 'ㅜㅠ', 'ㅡㅣ'), (Load, Mute, Alone, Untold, Twin)):
    for l_, o_ in ((a_, 1), (b_, 2)): KINDS[l_] = type(c_.__name__ + 'AB'[o_ - 1], (c_,), dict(ORD=o_))
for l_, w_ in ((x_, [None]) for x_ in ('ㅏㅓㅗㅜㅡ', 'ㅑㅕㅛㅠㅣ')):
    for x_ in l_: KINDS[x_].WORDS = w_
for x_ in os.environ.get('LOAD', '').split(): setattr(Load, x_.split('=')[0], type(getattr(Load, x_.split('=')[0]))(float(x_.split('=')[1])))
for k_, c_ in (('ㄷ', Load), ('ㄹ', Mute), ('ㅊ', Alone), ('ㅋ', Untold), ('ㅌ', Twin), *KINDS.items()): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
