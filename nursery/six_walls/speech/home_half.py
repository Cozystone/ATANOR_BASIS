"""home_half.py: A HOME THAT DOES NOT SHOW EVERYTHING AT ONCE, as a room (12-30 08:45, seat speech; the rules are those of mouth/half2_np.py, asked for by the lead at 07:43 ; for the day program of the life seat).
Six things with six names (names drawn from twelve real words, looks from twelve far colours, anew for every life).  Only three of them lie before her ; after 2 to 6 looks another three of the six come.  One of the six feeds (+.3), the others give nothing ; belly .05 a look.
At one eating in 8 the food moves, always to a thing that is NOT in view.  Somebody then says its name, once, with the lamp.  Every touch is named, without the lamp.  At one look in ten somebody says a word that need mean nothing here.
Whoever first grabs another thing while the food lies there loses it for this view (it is covered: her hand slides off): it pays to know.
  'ⓥ'  he tells the truth      'ⓦ'  he says nothing, the food moves all the same      'ⓧ'  from look TURN on he names a wrong thing every time      'ⓨ'  he answers every word of hers with the name of what feeds now (busy for 4 looks), and says nothing unasked
Read off it:  w.asked, w.hit (a life): first grabs in a view where the food lies, and how many were right      w.asked2, w.hit2: the same, only when he had told it 1 to 10 looks before this view came, or earlier in it"""
import sys, torch, home_room as H, infant2 as I
from infant2 import DEV, K
from torch.nn import functional as F
import eye8, numpy as np
class Half(H.Home):
    KT, HAZ, BELLY, VMIN, VMAX, ONCE, TALK, TELLS, TURN, ASKED, BUSY, RAW, NAP, DOOR = 6, 1 / 8, .05, 2, 6, True, .1, True, None, False, 4, False, 0, False; ALL = FAR = None
    KEEP = ('thing', 'word', 'food', 'tab', 'left', 'cover', 'tell', 'met', 'mean', 'heard', 'busy', 'first', 'since', 'age', 'asked', 'hit', 'asked2', 'hit2')
    mute = property(lambda s: False); whole = property(lambda s: False); held = property(lambda s: torch.zeros(s.n, dtype=torch.bool, device=DEV))
    def start(s):
        if Half.ALL is None:
            old = list(sys.path); sys.path.insert(0, 'body'); import talk; sys.path[:] = old; Half.ALL, H.Home.M0 = talk.voices()[1].to(DEV), torch.load('body/ear/mean0.pt', map_location=DEV); lk = eye8.look(torch.tensor(np.random.RandomState(1).rand(400, 3), dtype=torch.float32)); pk = [0]
            for _ in range(11): pk.append(int(torch.stack([(lk - lk[p]).norm(dim=1) for p in pk]).amin(0).argmax()))
            Half.FAR = lk[pk].to(DEV)
        n, KT, z = s.n, s.KT, lambda *k, t=torch.long: torch.zeros(s.n, *k, dtype=t, device=DEV); s.thing, s.word = (s.r(n, 12).argsort(1)[:, :KT] for _ in range(2)); s.food = s.ri(KT, n); s.tab = z(3); s.tab = s.view(z(t=torch.bool) | True, s.food); s.left = z() + 3; s.tell = s.food.clone() if s.TELLS and not s.ASKED else z() - 1; s.cover, s.first = z(t=torch.bool), z(t=torch.bool) | True; s.met, s.since, s.age, s.busy, s.asked, s.hit, s.asked2, s.hit2 = z() - 1, z() + 99, z(), z(), z(), z(), z(), z()
        s.mean, s.heard, s.drain, s.store = z(12, 8, t=torch.float32), z(12), torch.full((n,), float(s.BELLY), device=DEV), torch.full((n,), .7, device=DEV); s.role, s.o, s.turned = z(3), torch.arange(3, device=DEV).expand(n, 3).clone(), z(t=torch.bool)
    def view(s, m, never=None): r = s.r(s.n, s.KT); r = r + 9. * F.one_hot(never, s.KT) if never is not None else r; return torch.where(m[:, None], r.argsort(1)[:, :3], s.tab)
    def off(s): kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]; return (20 * H.Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c)
    def ear(s, said, which):      # against the running mean of the words, as at home ; RAW: as it is, only what was usual in childhood taken off
        on = said >= 0; k = said.clamp(min=0); x = Half.ALL[k, which]; s.heard[s.i, k] += on.long(); s.mean[s.i, k] += ((x - s.mean[s.i, k]) / s.heard[s.i, k].clamp(1, 20)[:, None]) * on[:, None]; return (7 * (x - H.Home.M0) if s.RAW else 1.4 * F.normalize(x - s.off(), dim=1)) * on[:, None]
    def names(s): return F.normalize(Half.ALL.mean(1)[s.word] - s.off()[:, None], dim=2)
    def sense(s):
        there = s.tab == s.food[:, None]; s.look = Half.FAR[s.thing[s.i[:, None], s.tab]]; s.v = .3 * (there & ~s.cover[:, None]).float(); s.best = torch.where(there.any(1) & ~s.cover, there.float().argmax(1), K); s.role = (~there).long(); s.probe = torch.ones(s.n, dtype=torch.bool, device=DEV); s.nap = torch.zeros(s.n, dtype=torch.bool, device=DEV)
        lamp = s.tell >= 0; said = torch.where(lamp, s.word[s.i, s.tell.clamp(min=0)], torch.where(s.met >= 0, s.word[s.i, s.met.clamp(min=0)], -1)); said = torch.where(~lamp & (s.r(s.n) < s.TALK), s.ri(12, s.n), said); s.since = torch.where(lamp, 0, (s.since + 1).clamp(max=99)); s.sound, s.lamp = s.ear(said, s.ri(9, s.n)), lamp.float(); s.tell = torch.full_like(s.tell, -1)
    def hear(s, said, sound):
        s.busy = (s.busy - 1).clamp(min=0)
        if not s.ASKED: return
        c = torch.einsum('nd,nkd->nk', F.normalize(sound, dim=1), s.names()); act = (said > 0) & (c.amax(1) > .6) & (s.busy == 0); s.busy, s.ans = torch.where(act, s.BUSY, s.busy), act
    def eff(s, a): return torch.where((a < K) & s.cover & (s.tab[s.i, a.clamp(max=K - 1)] == s.food), K, a)
    def gain(s, a, e): return I.Base.gain(s, a, e)
    def step(s, a):
        isin = (s.tab == s.food[:, None]).any(1) & ~s.cover; got = torch.where(a < K, s.tab[s.i, a.clamp(max=K - 1)], -1); out = I.Base.step(s, a); e = out[1]; s.met = torch.where(e < K, s.tab[s.i, e.clamp(max=K - 1)], -1); fed = s.met == s.food; fg = s.first & isin & (got >= 0); late = fg & (s.since >= 1) & (s.since <= 10); s.asked += fg; s.hit += fg & fed; s.asked2 += late; s.hit2 += late & fed; s.first = s.first & (got < 0)
        s.cover = s.cover | (s.ONCE & isin & (got >= 0) & ~fed); moved = fed & (s.r(s.n) < s.HAZ); r = s.r(s.n, s.KT) - 9. * (torch.arange(s.KT, device=DEV)[None, None] == s.tab[:, :, None]).any(1).float(); s.food = torch.where(moved, r.argmax(1), s.food); s.since = torch.where(moved, 99, s.since); s.left = s.left - 1; ch = s.left <= 0; s.tab = s.view(ch); s.left = torch.where(ch, s.VMIN + s.ri(s.VMAX - s.VMIN + 1, s.n), s.left); s.cover = s.cover & ~ch & ~moved; s.first = s.first | ch; s.turned = moved; s.age = s.age + 1
        now = getattr(s, 'ans', moved & False) if s.ASKED else moved & s.TELLS; s.tell = torch.where(now, s.food, -1); s.tell = torch.where(now & (s.age >= s.TURN), (s.food + 1 + s.ri(s.KT - 1, s.n)) % s.KT, s.tell) if s.TURN is not None else s.tell; return out
class Silent(Half): TELLS = False
class Turns(Half): TURN = 1200
class Asked(Half): ASKED = True
for k_, c_ in (('ⓥ', Half), ('ⓦ', Silent), ('ⓧ', Turns), ('ⓨ', Asked)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .33
