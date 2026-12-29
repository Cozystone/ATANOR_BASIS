"""The child's home, growing by one new law a day (12-30 02:40, seat life; asked for by the lead).  Every law stays true tomorrow, cannot be seen in the present look, and is not found by the habit 'stay with what fed, else try another'.
  '='  (home_room.py) food goes round the three things in one order, drawn once for a home                          yesterday gives: the order
  '!'  every DAY looks one of the three is gone, and in its place lies a new thing, never seen, its name never heard        yesterday gives: the order goes on; the new one stands where the old one stood
  '#'  a second room behind a door: four things, two in each room, the door in both; food goes round all four         yesterday gives: the old order (it still holds but for one step), and where each thing is
  '%'  every HOUR looks the way round is drawn anew, and a word tells it (two words, lamp on, said three times)         yesterday gives: what the two words mean
One home a copy: with w.came(who) the law can be changed from day to day and all the rest goes on.
Read when food has run out: the first OTHER thing the hand tries (w.hit / w.asked; one who knows nothing .50, in '#' .33).  In '%' read w.hit1 / w.asked1, the first time after the word: later ones can be known from having looked."""
import sys, torch, plain_5, infant2 as I, home_room as H, eye8
from torch.nn import functional as F
from infant2 import DEV, K
DOOR, WAYS = 9, 10      # which of the twelve is the door; the two words that tell the way are 10 and 11
def twelve():      # red blue yellow, and nine more whose looks are as unlike the others as colours can be
    g = torch.linspace(.05, 1, 9); lk = eye8.look(torch.cartesian_prod(g, g, g)); out = eye8.look(torch.tensor(H.COL))
    while len(out) < 12: out = torch.cat([out, lk[(lk @ out.T).amax(1).argmin()][None]])
    return out.to(DEV)
class Grown(H.Round):
    LOOK = WORD = None; KEEP = H.Home.KEEP + ('id', 'age')
    def start(s):
        super().start()
        if Grown.LOOK is None:
            old = list(sys.path); sys.path.insert(0, 'body'); import talk; sys.path[:] = old; Grown.LOOK, Grown.WORD = twelve(), talk.voices()[1].to(DEV)[H.WID + [w for w in range(12) if w not in H.WID]]
        s.id = torch.arange(3, device=DEV).expand(s.n, 3).clone(); s.age = torch.zeros(s.n, dtype=torch.long, device=DEV)      # id: which of the twelve each thing is
    def see(s): s.base = Grown.LOOK[s.id]; super().see()
    def voice(s, x, on): kn = (s.heard > 0).float(); c = s.heard.sum(1).clamp(max=60).float()[:, None]; return 1.4 * F.normalize(x - (20 * H.Home.M0 + c * (s.mean * kn[..., None]).sum(1) / kn.sum(1, keepdim=True).clamp(min=1)) / (20 + c), dim=1) * on[:, None]      # a word against the running mean of the words known here
    def ear(s, said, which): on = said >= 0; k = said.clamp(min=0); x = Grown.WORD[s.id[s.i, k], which]; s.heard[s.i, k] += on.long(); s.mean[s.i, k] += ((x - s.mean[s.i, k]) / s.heard[s.i, k].clamp(1, 20)[:, None]) * on[:, None]; return s.voice(x, on)
class New(Grown):      # '!'
    DAY = 51200
    def new(s, who):      # one of the things that do not feed now is gone, and the next of the twelve lies there
        j = (s.r(s.n, 3) - 9 * (s.role == 0)).argmax(1)[who]; i = s.i[who]; s.id[i, j] = 3 + (s.id[i].amax(1) - 2) % 6; s.heard[i, j] = 0; s.mean[i, j] = 0.; s.met[i] = torch.where(s.met[i] == j, -1, s.met[i])
    def sense(s):
        who = (s.age > 0) & (s.age % s.DAY == 0); s.age = s.age + 1
        if bool(who.any()): s.new(who)
        super().sense()
class Told(Grown):      # '%'
    HOUR = 300; KEEP = Grown.KEEP + ('way', 'fresh', 'asked1', 'hit1')
    def start(s): super().start(); s.way = s.ri(2, s.n); s.fresh = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.asked1, s.hit1 = torch.zeros_like(s.age), torch.zeros_like(s.age)
    def sense(s):
        t = s.age % s.HOUR; s.k = torch.where(t == 0, 1 + s.ri(2, s.n), s.k); s.fresh = s.fresh | (t == 0); super().sense(); tell = (t == 2) | (t == 5) | (t == 8); x = Grown.WORD[WAYS + (s.k - 1 + s.way) % 2, s.ri(9, s.n)]; s.sound = torch.where(tell[:, None], s.voice(x, tell), s.sound); s.lamp = torch.where(tell, 1., s.lamp); s.age = s.age + 1
    def count(s, food): a, h = s.asked.clone(), s.hit.clone(); super().count(food); now = s.asked > a; g = now & s.fresh & (s.age % s.HOUR > 8); s.asked1 += g; s.hit1 += g & (s.hit > h); s.fresh = s.fresh & ~now
class Rooms(Grown):      # '#'
    KEEP = Grown.KEEP + ('put', 'room', 'nxt', 'f')
    def start(s):
        super().start(); n = s.n; s.id = torch.tensor([0, 1, 2, 3, DOOR], device=DEV).expand(n, 5).clone(); s.mean, s.heard = Grown.WORD[s.id[0]].mean(1).expand(n, 5, 8).clone(), torch.full((n, 5), 20, device=DEV); s.put = torch.tensor([[4, 0, 1], [4, 2, 3]], device=DEV).expand(n, 2, 3).gather(2, s.r(n, 2, 3).argsort(2)); s.room, s.f = s.ri(2, n), s.ri(4, n); s.nxt = s.round(s.k, s.ri(3, n)); s.role = s.roles()
    def round(s, k, after): x = torch.cat([(torch.arange(3, device=DEV)[None] - k[:, None]) % 3, torch.zeros_like(k)[:, None]], 1); x[s.i, 3] = x[s.i, after]; x[s.i, after] = 3; return x      # after j comes j - k, as in '='; the fourth thing is put in behind one of the three
    def roles(s): r = torch.ones(s.n, 5, dtype=torch.long, device=DEV); r[s.i, s.nxt[s.i, s.nxt[s.i, s.f]]] = 2; r[s.i, s.f] = 0; return r      # the one after the next harms; the door does nothing
    def settle(s, row, old, r):
        super().settle(row, old, r)
        if not hasattr(old, 'nxt'):      # the second room opens: the three things known so far, their names and their order come along
            s.nxt[row] = s.round(torch.zeros_like(s.k) + old.k[r], s.ri(3, s.n))[row]; s.f[row] = old.role[r].argmin(); s.mean[row, :3], s.heard[row, :3] = old.mean[r], old.heard[r]; s.mean[row, 3:], s.heard[row, 3:] = 0., 0; s.id[row, :3] = old.id[r] if hasattr(old, 'id') else torch.arange(3, device=DEV); s.id[row, 3] = 3 + (s.id[row, :3].amax() - 2) % 6; s.role[row] = s.roles()[row]
    def do(s, act, thing=None, who=None):
        if act == 'swap': raise ValueError('the two rooms cannot be swapped round')
        super().do('name' if act == 'feed' else act, thing, who)
        if act == 'feed': s.f = torch.where(s.say >= 0, s.say, s.f); s.say = torch.full_like(s.say, -1); s.role = s.roles()
    def see(s):
        s.o = s.put[s.i, s.room]; ro = s.role.gather(1, s.o); s.look = Grown.LOOK[s.id.gather(1, s.o)]; s.v = torch.tensor([.3, 0., -.1], device=DEV)[ro]; here = ro == 0; s.best = torch.where(here.any(1), here.float().argmax(1), (s.o == 4).float().argmax(1)); s.probe = torch.full((s.n,), s.t >= 8, device=DEV)
    def step(s, a):
        out = I.Base.step(s, a); e = out[1]; m = torch.where(e < K, s.o[s.i, e.clamp(max=K - 1)], -1); door = m == 4; s.met = torch.where(door, -1, m); s.turned = (s.r(s.n) < s.haz) & (s.met >= 0); s.count(s.f); s.met = m; s.f = torch.where(s.turned, s.nxt[s.i, s.f], s.f); s.room = torch.where(door, 1 - s.room, s.room); s.role = s.roles(); s.quiet = torch.where(s.turned, -1, s.quiet) if s.DOOR else s.quiet; return out
for k_, c_ in (('!', New), ('#', Rooms), ('%', Told)): assert k_ not in I.WORLDS, k_; I.WORLDS[k_] = c_; I.FLOOR[k_] = .5
