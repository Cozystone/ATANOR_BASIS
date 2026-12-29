"""The child's home as a room (12-30 02:15, seat life; asked for by the lead): the rules of parent/home.py in the form of I.WORLDS, so that copies can live there, and learn there, beside the rooms of childhood.
  '_'  the home as it was until 12-30: nothing ever changes          '^'  the freeze lifted: a touch in thirty finishes what feeds, and either of the other two feeds
  '='  the same, but food always goes round in one order, drawn once for a home, so that what was seen yesterday is of use today
Three things (red, blue, yellow) that stay where they are, a mobile that says the name of what the hand has met, nobody there unless TELL > 0.  One look a second.  Belly .05 a look, food .3, harm -.1, never under .2 (set w.floor = .2, as every trainer does).
A life here is meant to go on: make the room once and keep stepping it, or say w.came(who) after every making.  w.nap says for which copies the home lays the thinking down at this look (after 300 looks in which nobody came to the door); who runs the brain does it: st = napped(st, w.nap).  When food is moved through the door, every move is somebody at the door, and naps hardly ever come (DOOR).
What people may do at the door, for the copies in who (all of them if None), from the next look on: w.do('name'|'call'|'feed'|'swap'|'habit', thing, who).
python home_room.py      proves the ear against the lines of parent/home.py, and prices the three homes"""
import sys
if __name__ == '__main__': sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5, infant2 as I, room8n as R8, eye8      # plain_5 first: the rooms of childhood must be in their places before room 8
from torch.nn import functional as F
from infant2 import DEV, K
WID, COL = [0, 1, 3], [[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]      # moloo keeto bola: red blue yellow
def napped(st, nap):      # st as plain_5.beat keeps it, nap: copies laid out as its second place (or first and second)
    k = st[0]; m = nap.view(*k.shape[:2], *[1] * (k.dim() - 2)); return (torch.where(m, torch.zeros_like(k), k), *st[1:])
class Home(R8.W8):
    HAZ, FIXED, TELL, NAP, DOOR = 1 / 30, False, 0., 300, True      # TELL: how many of the moves of food somebody tells at once, truly: lamp and name together
    V = M0 = None
    def start(s):
        if Home.V is None:
            old = list(sys.path); sys.path.insert(0, 'body'); import talk; sys.path[:] = old; Home.V, Home.M0 = talk.voices()[1].to(DEV)[WID], torch.load('body/ear/mean0.pt', map_location=DEV)
        n, z = s.n, lambda t: torch.zeros(s.n, dtype=t, device=DEV); s.base = eye8.look(torch.tensor(COL, device=DEV).expand(n, 3, 3).clone()); s.haz = torch.full((n,), float(s.HAZ), device=DEV); s.slip = torch.zeros(n, device=DEV); s.know = torch.ones(n, 3, device=DEV); s.stay = z(torch.bool) | True; s.drain = torch.full((n,), .05, device=DEV); s.store = torch.ones(n, device=DEV)
        s.role = (torch.arange(3, device=DEV)[None] - s.ri(3, n)[:, None]) % 3; s.o = (torch.arange(3, device=DEV)[None] + s.ri(3, n)[:, None]) % 3; s.k = 1 + s.ri(2, n)      # the states the door can bring about: after what feeds comes what gives nothing, then what harms
        s.mean, s.heard = Home.V.mean(1).expand(n, 3, 8).clone(), torch.full((n, 3), 20, device=DEV); s.met, s.say = z(torch.long) - 1, z(torch.long) - 1; s.called, s.turned, s.nap, s.habit, s.quiet = z(torch.bool), z(torch.bool), z(torch.bool), z(torch.bool) | True, z(torch.long); s.gone, s.oldf, s.asked, s.hit = z(torch.bool), z(torch.long), z(torch.long), z(torch.long)
    def do(s, act, thing=None, who=None):
        w = (s.met > -9) if who is None else who; k = thing if torch.is_tensor(thing) else torch.full((s.n,), int(thing or 0), device=DEV); s.quiet = torch.where(w, -1, s.quiet)
        if act == 'feed': s.role = torch.where(w[:, None], (torch.arange(3, device=DEV)[None] - k[:, None]) % 3, s.role)
        elif act == 'swap': s.o = torch.where(w[:, None], s.o.roll(1, 1), s.o)
        elif act == 'habit': s.habit = torch.where(w, k > 0, s.habit)
        elif act in ('name', 'call'): s.say = torch.where(w, k, s.say); s.called = torch.where(w, torch.full_like(w, act == 'call'), s.called)
        else: raise ValueError(act)
    def sense(s):
        if s.TELL: s.do('call', s.role.argmin(1), s.turned & (s.r(s.n) < s.TELL))
        s.quiet = s.quiet + 1; s.nap = (s.quiet > 0) & (s.quiet % s.NAP == 0) if s.NAP else torch.zeros_like(s.nap); s.see()
        said = torch.where(s.say >= 0, s.say, torch.where(s.habit, s.met, -1)); s.sound = s.ear(said, s.ri(9, s.n)); s.lamp = s.called.float(); s.say = torch.full_like(s.say, -1); s.called = torch.zeros_like(s.called)
    def ear(s, said, which):      # every word against the running mean of the words, as the home hears
        on = said >= 0; k = said.clamp(min=0); x = Home.V[k, which]; s.heard[s.i, k] += on.long(); s.mean[s.i, k] += ((x - s.mean[s.i, k]) / s.heard[s.i, k].clamp(1, 20)[:, None]) * on[:, None]; kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]
        return 1.4 * F.normalize(x - (20 * Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c), dim=1) * on[:, None]
    def step(s, a):
        out = I.Base.step(s, a); e = out[1]; s.met = torch.where(e < K, s.o[s.i, e.clamp(max=K - 1)], -1); s.turned = (s.r(s.n) < s.haz) & (e < K); s.count(s.role.argmin(1)); k = s.k if s.FIXED else 1 + s.ri(2, s.n); s.role = torch.where(s.turned[:, None], (s.role + k[:, None]) % 3, s.role)
        if s.DOOR: s.quiet = torch.where(s.turned, -1, s.quiet)
        return out
    LAST = {}      # copy -> the home it was in last, and its row there.  One home a copy: when its law is another tomorrow, everything else is as it was left
    KEEP = ('role', 'o', 'k', 'mean', 'heard', 'met', 'habit', 'quiet', 'turned', 'gone', 'oldf', 'asked', 'hit')
    def came(s, who):      # a walker that makes its rooms anew at every visit says which copies stand here (their own numbers): whoever has been in this home before finds everything as it was left
        for row, j in enumerate(who.tolist()):
            old = Home.LAST.get(j)
            if old: s.settle(row, *old)
        Home.LAST.update({j: (s, row) for row, j in enumerate(who.tolist())}); return s
    def settle(s, row, old, r):
        for x in s.KEEP:
            if hasattr(old, x) and getattr(old, x).shape[1:] == getattr(s, x).shape[1:]: getattr(s, x)[row] = getattr(old, x)[r]
    def count(s, food):      # when food has run out: the first OTHER thing the hand tries, and is it the one that feeds now?  (w.hit / w.asked, a copy; one who knows nothing .50)
        g = s.gone & (s.met >= 0) & (s.met != s.oldf); s.asked += g; s.hit += g & (s.met == food); s.gone = (s.gone & ~g & ~(s.met == food)) | s.turned; s.oldf = torch.where(s.turned, food, s.oldf)
    def see(s): R8.W8.sense(s)
class Still(Home): HAZ = 0.
class Round(Home): FIXED = True
for k_, c_ in (('_', Still), ('^', Home), ('=', Round)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
if __name__ == '__main__':
    g = torch.Generator(device=DEV).manual_seed(1); w = Home(1, g, True); w.mean[:] = 0; w.heard[:] = 0; mean, heard, worst = torch.zeros(3, 8, device=DEV), [0, 0, 0], 0.; V, M0, f_ = Home.V, Home.M0, F
    for t in range(400):      # the ear, line for line from parent/home.py
        said, j = int(torch.randint(0, 3, (1,))), int(torch.randint(0, 9, (1,))); x = V[said, j]; heard[said] += 1; mean[said] += (x - mean[said]) / min(heard[said], 20); known = [i for i in range(3) if heard[i]]; k_ = min(sum(heard), 60); x = x - (20 * M0 + k_ * mean[known].mean(0)) / (20 + k_); snd = 1.4 * f_.normalize(x, dim=0)[None]
        worst = max(worst, float((snd - w.ear(torch.tensor([said], device=DEV), torch.tensor([j], device=DEV))).abs().max()))
    print(f'the ear against the home itself, 400 words from a newborn ear: largest difference {worst:.1e}')
    for name, W in (('_ still', Still), ('^ lifted', Home), ('= in one order', Round)):
        for who in ('knows all', 'two lines', 'at random'):
            w = W(2000, torch.Generator(device=DEV).manual_seed(2), True); w.floor = .2; w.harm = 1.; last = torch.zeros(2000, dtype=torch.long, device=DEV); b = r = 0.
            for t in range(600):
                w.sense(); food = w.role.argmin(1); aim = food if who == 'knows all' else last; a = w.ri(4, 2000) if who == 'at random' else (w.o == aim[:, None]).float().argmax(1); e = w.step(a)[1]; ok = e == w.best; b += float(I.whole(w.store).mean()); r += float(ok.float().mean()); last = torch.where(ok, w.met, (last + 1) % 3)
            print(f'{name:15s} {who:10s} belly {b / 600:.3f}, on what feeds {r / 600:.3f} of looks')
