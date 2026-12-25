"""lands_slow.py (a copy of tmp/voyage/twin/lands.py with one rule changed: crossed hands are never straight): the slow twin of "a life of many rooms in one land" (room kind V of fast5), 12-25.
Written from fast5/LANDS.md alone, without sight of fast5/life.cu, so that the two can check each other.
Made to be run the way fast4/plain_5.sit() runs a room: w = WV(n, g, hid); then every second w.sense(), read w.look, w.lamp, w.sound, w.store, w.alive; w.step(act).

    WV(n, g, True)                      exam: the six kinds never lived, a door every 8 seconds, belly held at .2
    WV(n, g, False)                     childhood: the twelve lived kinds, rooms of 5 to 11 seconds, belly held in half of the lives
    WV(n, g, hid, only=[17])            only these kinds, each as likely
    WV(n, g, hid, lawless=True)         hands, sign, worth and taste drawn again at every door, among the kinds asked
    WV(n, g, hid, held=True / False)    belly held in all lives / in none, in place of what the sheet says
    WV(n, g, hid, hunger=1., harm=1.)   numbers or one number a life
A life has no end of its own: whoever calls it stops after 128 seconds (exam) or whenever he likes. (plain_5.sit stops after plain_5.L beats: put that to 128. The infant2.Base.floor it sets is not used here: what the sheet says about holding the belly is done inside.)
The same choices can be put on a subclass, for callers that only pass (n, g, hid): type('X', (WV,), dict(only=[17])).

The letter 'V' in infant2.WORLDS is NOT this room: an older room (roomsV.WV) already sits there. This one is entered as 'lands'.

UNEVEN LOOKS are not in this first version: one sense() is one second, one step() is one second. The places where they would have to be handled are marked (LOOKS)."""
import itertools, sys
from pathlib import Path
NURSERY = Path(__file__).resolve().parents[2]
if str(NURSERY) not in sys.path: sys.path.insert(0, str(NURSERY))
import torch
from torch.nn import functional as F
import infant2 as I
from infant2 import DEV, K, D, A, W, whole      # 3 places, 8 numbers a look, 4 acts, 8 numbers a sound

HANDS, SIGNS, WORTHS = ('straight', 'crossed'), ('none', 'lamp', 'bell'), ('thing', 'place', 'taste')
kind = lambda hands, sign, worth: hands + 2 * sign + 6 * worth
pieces = lambda q: (q % 2, q // 2 % 3, q // 6)      # hands, sign, worth
name = lambda q: '/'.join((HANDS[q % 2], SIGNS[q // 2 % 3], WORTHS[q // 6]))
NEVER = (3, 4, 7, 8, 12, 17)      # never lived, asked only in the exam
LIVED = tuple(q for q in range(18) if q not in NEVER)
ENDS = torch.tensor(list(itertools.permutations(range(A))), device=DEV)      # the 24 orders of the four ends; ENDS[0] is the straight one
STAND = torch.tensor(list(itertools.permutations(range(K))), device=DEV)      # the 6 orders in which three things can stand
GOOD, BAD, SINK, FLIP = .15, .075, .05, .15      # a second on the good place, on another place, of hunger; chance that lamp or bell turns
HAIR = 1e-6      # a belly nearer to 0 than this is 0: it moves in steps of .025 and so meets 0 exactly; without the hair rounding lets some lives go on for a second or more after their death


class WV(I.Base):
    only, lawless, held, hunger, harm = None, False, None, 1., 1.

    def __init__(s, n, g, hid=False, **choices):
        for k, v in choices.items():
            assert k in ('only', 'lawless', 'held', 'hunger', 'harm'), k
            setattr(s, k, v)
        super().__init__(n, g, hid)      # n, g, hid, i, t = 0, belly .5, alive; then start()

    def unit(s, *z): return F.normalize(torch.randn(*z, generator=s.g, device=DEV), dim=-1)      # random directions of length 1

    # ---- the land, drawn at birth
    def draw_land(s, g):
        """kind, hands, taste for every life, from generator g"""
        n = s.n; ri = lambda k: torch.randint(0, k, (n,), generator=g, device=DEV)
        q = s.pool[ri(len(s.pool))]
        wire = torch.where((q % 2 == 1)[:, None], ENDS[1 + ri(23)], ENDS[0][None])      # crossed: any order but the straight one (12-25 13:25; before that the straight one was among them and 1 in 100 childhood lives was in truth of a never lived kind)
        return q, wire, F.normalize(torch.randn(n, D, generator=g, device=DEV), dim=-1)

    def settle(s, q, wire, taste, who):
        """put a land under the lives `who`"""
        s.q, s.wire, s.taste = torch.where(who, q, s.q), torch.where(who[:, None], wire, s.wire), torch.where(who[:, None], taste, s.taste)
        s.hands, s.sign, s.follows = s.q % 2, s.q // 2 % 3, s.q // 6

    def start(s):
        n = s.n; none = torch.zeros(n, dtype=torch.long, device=DEV)
        s.pool = torch.tensor(list(s.only) if s.only is not None else list(NEVER if s.hid else LIVED), device=DEV)
        s.q, s.wire, s.taste = none, ENDS[none], torch.zeros(n, D, device=DEV)
        s.settle(*s.draw_land(s.g), torch.ones(n, dtype=torch.bool, device=DEV))
        s.g2 = torch.Generator(device=DEV).manual_seed(int(s.ri(2 ** 31 - 1, 1)))      # the lands of a lawless life come from a die of their own, so that everything else is the same life as the lawful one with the same seed
        s.tones = s.unit(n, 2, W)      # the tone of bell off, the tone of bell on
        s.lampnow, s.bellnow = s.r(n) < .5, s.r(n) < .5
        coin = s.r(n) < .5      # childhood holds the belly in half of the lives (read as: a fair coin a life)
        s.fed = torch.full_like(coin, bool(s.held)) if s.held is not None else torch.ones_like(coin) if s.hid else coin
        s.floor = torch.where(s.fed, .2, 0.)
        s.until, s.room, s.since = none.clone(), none.clone(), none.clone()      # second of the next door (the first: 0); number of the room from 1; seconds since its door
        s.base, s.g_, s.s_ = torch.zeros(n, K, D, device=DEV), none.clone(), none.clone()

    # ---- the start of a second: (door) -> lamp and bell -> order of the things -> which one is good
    def sense(s):
        # (LOOKS) with uneven looks this would take each life's own time c; everything below happens only when floor(c + 1e-3) is a second not yet entered, else the scene stays as it is, sound and lamp included.
        n = s.n; t = s.t
        # -- door. (LOOKS) t would be each life's own whole second, and the test "a door lies among the seconds entered since the last look" (looks up to 2 s apart may step over the second of the door itself).
        s.door = s.until == t
        base, g_, s_, last = s.unit(n, K, D), s.ri(3, n), 1 + s.ri(2, n), torch.full((n,), 8, device=DEV) if s.hid else 5 + s.ri(7, n)      # drawn every second whether there is a door or not, so that the dice never depend on the life
        d = s.door
        s.base = torch.where(d[:, None, None], base, s.base); s.g_ = torch.where(d, g_, s.g_); s.s_ = torch.where(d, s_, s.s_)
        s.until = torch.where(d, t + last, s.until); s.room = s.room + d; s.since = torch.where(d, 0, s.since + 1)
        if s.lawless and t > 0: s.settle(*s.draw_land(s.g2), d)      # the land at birth serves the first room; tones, lamp, bell and belly go on
        # -- lamp and bell. (LOOKS) one flip of chance .15 for every whole second gone by since the last look, looked at or not.
        s.lampnow = s.lampnow ^ (s.r(n) < FLIP); s.bellnow = s.bellnow ^ (s.r(n) < FLIP)
        s.lamp = s.lampnow.float(); s.sound = s.tones[s.i, s.bellnow.long()]
        # -- order: place j holds thing o[j]
        s.o = STAND[s.ri(6, n)]; s.look = s.base[s.i[:, None], s.o]
        # -- which place is good
        s.c = torch.where(s.sign == 1, s.lampnow, torch.where(s.sign == 2, s.bellnow, False)).long()
        now = (s.g_ + s.c * s.s_) % 3
        thing = (s.o == now[:, None]).long().argmax(1)
        z = (s.look * s.taste[:, None]).sum(2); taste = torch.where(s.c == 0, z.argmax(1), z.argmin(1))
        s.best = torch.where(s.follows == 0, thing, torch.where(s.follows == 1, now, taste))
        s.v = torch.where(torch.arange(K, device=DEV)[None] == s.best[:, None], GOOD, -BAD)      # worth of a second on each place, before `harm`
        s.probe = torch.ones(n, dtype=torch.bool, device=DEV)      # always asked. (LOOKS) LANDS.md says "at every look", SECONDS.md "only the first look at an asked scene counts": to be settled before anything but one look a second is scored.

    # ---- the hand
    def eff(s, a): return s.wire[s.i, a]      # the end an act leads to: 0, 1, 2 a place, 3 none

    def step(s, a):
        # (LOOKS) the hand stays d seconds: gain, loss and hunger times d, the clamp once a look, the feeling divided by d, and the life's own time grows by d in place of s.t += 1.
        e = s.eff(a); right = e == s.best; al = s.alive; before = whole(s.store)
        dv = torch.where(right, GOOD, torch.where(e < K, -BAD * torch.as_tensor(s.harm, device=DEV), 0.))
        s.savour = dv * al      # what the act did to the body (food, harm), hunger left out, however full the belly: heard by infants with the gift 4194304 in place of the feeling
        x = s.store + dv - SINK * torch.as_tensor(s.hunger, device=DEV)      # gain and hunger in one sum, then the bounds
        x = torch.where(x.abs() < HAIR, 0., x)
        s.store = torch.minimum(torch.maximum(x, s.floor), torch.ones_like(x)) * al
        died = al & (s.store <= 0); s.alive = al & ~died; s.t += 1
        return (whole(s.store) - before) * al, e, right, s.probe & al, died      # as infant2.Base.step: what is felt, the end, was it right, was it asked, died now

    def knower(s): return (s.wire == s.best[:, None]).long().argmax(1)      # the act of one who knows everything


assert 'lands' not in I.WORLDS
I.WORLDS['lands'] = WV
