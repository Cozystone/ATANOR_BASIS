"""X: the maker of mixed rooms, second make (E31, 12-23). Every life draws its rules from pieces; nothing says which are on.
look  off: four things, each with its own worth.  on: every beat new things, worth lies on one side of a hidden direction of looks.
flip  on: now and then all worths turn over at once.        hand  on: the acts are wired to other places.
sign  0 none | 1 the lamp | 2 the first word | 3 the second word: that sign, when it shows its other face, turns all worths round. All three signs flicker in every life; at most one means anything.
(First make had the lamp alone: "keep lamp-on and lamp-off apart, trust the new" scored .92 on unlived mixes against .96 for one who works the rules out. No use.)
Each beat: one good thing, one bad thing, one blank place. Beats count for the score only in lives with flip on: elsewhere a plain habit does as well."""
import itertools, os, torch
import infant2 as I
from infant2 import D, K, W, DEV, GAIN, PERMS
from torch.nn import functional as F
MIX = torch.tensor(list(itertools.product((0, 1), (0, 1), (0, 1), (0, 1, 2, 3))), device=DEV)      # look flip hand sign
HELD = (MIX[:, 0] + 2 * MIX[:, 1] + MIX[:, 2] * 3 + MIX[:, 3]) % 4 == 3                              # 8 of 32, every piece still lived
FLIP = float(os.environ.get('FLIP', .08)); SIGN = I.fix(11, 2, 2, W) * .7; WIRES = PERMS[1:]
class WX(I.Base):
    only, pace = None, None
    def start(s):
        c = torch.where(HELD if s.hid else ~HELD)[0]; s.set(MIX[c[s.ri(len(c), s.n)]])
    def set(s, mix):
        s.mix = mix; s.base = s.looks(4); s.axis = s.looks(1)[:, 0]; s.turn = torch.ones(s.n, device=DEV); s.wire = torch.where(mix[:, 2, None] > 0, WIRES[s.ri(23, s.n)], torch.arange(K + 1, device=DEV))
    def sense(s):
        s.turn = torch.where((s.r(s.n) < FLIP) & (s.mix[:, 1] > 0), -s.turn, s.turn); s.face = s.ri(2, s.n, 3) if s.pace is None or s.t == 0 else s.face ^ (s.r(s.n, 3) < s.pace[:, None]).long(); s.lamp = s.face[:, 0].float(); s.sound = SIGN[0][s.face[:, 1]] + SIGN[1][s.face[:, 2]]
        sg = s.turn * torch.where((s.mix[:, 3] > 0) & (s.face[s.i, (s.mix[:, 3] - 1).clamp(min=0)] > 0), -1., 1.)
        u = s.looks(2); u = u - (u @ s.axis[:, :, None]) * s.axis[:, None]; side = torch.stack([sg, -sg], 1); fresh = F.normalize(F.normalize(u, dim=2) + .7 * side[:, :, None] * s.axis[:, None], dim=2)
        k = s.ri(2, s.n, 2); old = torch.stack([torch.where(sg > 0, k[:, 0], k[:, 0] + 2), torch.where(sg > 0, k[:, 1] + 2, k[:, 1])], 1); pair = torch.where(s.mix[:, 0, None, None] > 0, fresh, s.base[s.i[:, None], old])
        o = s.order(); s.look = torch.cat([pair, torch.zeros(s.n, 1, D, device=DEV)], 1)[s.i[:, None], o]; s.v = torch.tensor([GAIN, -GAIN / 2, 0.], device=DEV)[o]; s.best = s.v.argmax(1); s.probe = (s.t >= 24) & (s.mix[:, 1] > 0)
    def eff(s, a): return s.wire[s.i, a]
I.WORLDS['X'] = WX; I.FLOOR['X'] = .72      # best plain habit where worths turn over; one who works the rules out .91
LOAD = (MIX[:, 1] + MIX[:, 2] + (MIX[:, 3] > 0)).float()      # how many of flip, hand, sign are on
class Wx(WX):
    """x: the same rooms and the same held mixes, but in rearing plain lives are commoner: a mix with one more piece on is three times rarer. The same from first life to last, no timetable."""
    def start(s):
        if s.hid: return super().start()
        w = 3. ** -LOAD * ~HELD * torch.where(MIX[:, 3] > 0, 1 / 3, 1.); c = w.cumsum(0) / w.sum(); s.set(MIX[torch.searchsorted(c, s.r(s.n)).clamp(max=len(MIX) - 1)])
I.WORLDS['x'] = Wx; I.FLOOR['x'] = .72
class Wy(Wx):
    """y: as x, but signs have their own pace in every life: some change face hardly ever, some nearly every beat (.04 to .5 a beat, even on a log scale). A slow sign that means something looks like a world that turns over now and then, which infants already cope with; there it first pays to watch the sign. The exam keeps the fast signs."""
    def start(s):
        super().start()
        if not s.hid: s.pace = .04 * 12.5 ** s.r(s.n)
I.WORLDS['y'] = Wy; I.FLOOR['y'] = .72
class Wl(WX):
    """l: one rule only, in every life: four things with their own worth, and the lamp turns all worths round when lit. The other two signs flicker and mean nothing. Can this body learn to tie a sign to a worth at all?"""
    def start(s): s.set(torch.tensor([[0, 0, 0, 1]], device=DEV).expand(s.n, 4))
    def sense(s): super().sense(); s.probe = torch.full((s.n,), s.t >= 24, device=DEV)
class Wo(Wl):
    """o: l with signs of their own pace in rearing (.04 to .5 a beat); the exam keeps them fast."""
    def start(s):
        super().start()
        if not s.hid: s.pace = .04 * 12.5 ** s.r(s.n)
for k, w in (('l', Wl), ('o', Wo)): I.WORLDS[k] = w; I.FLOOR[k] = .5      # without the lamp, chance between the good and the bad thing
class Wi(Wl):
    """i: four things with their own worth; in every life at most one of three flickering signs turns all worths round: none, the lamp, the first word or the second, a quarter of lives each. Nothing says which. Is it this sign, here?"""
    def start(s): m = torch.zeros(s.n, 4, dtype=torch.long, device=DEV); m[:, 3] = s.ri(4, s.n); s.set(m)
I.WORLDS['i'] = Wi; I.FLOOR['i'] = .63      # one sign or none taken for granted; every thing kept apart for every face of the signs .97; working out which sign 1.00
class Wu(WX):
    """u: in rearing one piece at a time, each of them common: nothing on .1 of lives, worths turning over .2, swapped hands .3, one of the three signs .4. The exam is that of X: pieces mixed in ways never lived."""
    def start(s):
        if s.hid: return super().start()
        kind = torch.where(LOAD > 1, 0., torch.where(MIX[:, 3] > 0, .4, torch.where(MIX[:, 2] > 0, .3, torch.where(MIX[:, 1] > 0, .2, .1)))) * ~HELD; many = torch.stack([(kind == q).sum() for q in kind]); w = kind / many; c = w.cumsum(0) / w.sum(); s.set(MIX[torch.searchsorted(c, s.r(s.n)).clamp(max=len(MIX) - 1)])
I.WORLDS['u'] = Wu; I.FLOOR['u'] = .72
class Wh(Wl):
    """h: the lamp always means, as in l, and in every life the acts are wired to other places, so all four acts are needed from birth while the sign is learnt. The exam is the same."""
    def start(s): s.set(torch.tensor([[0, 0, 1, 1]], device=DEV).expand(s.n, 4))
I.WORLDS['h'] = Wh; I.FLOOR['h'] = .5
class Wg(Wh):
    """g: the lamp always means, as in l; in rearing the hands are plain in half of the lives and swapped in the other half, nothing says which. The exam is that of h: hands always swapped."""
    def start(s):
        if s.hid: return super().start()
        m = torch.zeros(s.n, 4, dtype=torch.long, device=DEV); m[:, 3] = 1; m[:, 2] = s.ri(2, s.n); s.set(m)
I.WORLDS['g'] = Wg; I.FLOOR['g'] = .5
