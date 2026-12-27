"""Room & (12-27): not a room but a stretch of one uncut life.  The child walks through the kinds of its childhood one after another; belly, thought, notebooks and hand go on, nothing is emptied and nothing says that a door was passed.
Written after the founder asked whether the design itself was wrong: every brain had been reared on lives of 64 or 256 looks that begin with an empty mind, and left to live on it fell from .75 to .42 in the very rooms it grew up in (bench/uncut.py).
A stay lasts 32 to 64 looks, drawn anew at every door, so that no inner clock can stand in for noticing the change.
DEAL=weak (second attempt, 12-27 afternoon): kinds that suffer from living on are visited more often: right in the first stay of a life against right in later stays, both as lived, each birth by itself (the first 50 updates of 12-27 14:11 went by the average of four, and the one who already listened hid the need of the other three).  A kind that lost nothing weighs 1, one that lost .5 weighs 1 + 8 x .5 = 5."""
import os, torch, infant2 as I
from infant2 import DEV, D, K
CHILD = 'yIL892ADGHKNPRJm'; SHORT, LONG = 32, 64; WEAK = os.environ.get('DEAL') == 'weak'; TALLY = torch.zeros(2, 2, 1, len(CHILD), device=DEV)      # first stay | later stays; right | asked; birth; kind
def weigh(): r = TALLY[:, 0] / TALLY[:, 1].clamp(min=1); return 1 + 8 * (r[0] - r[1]).clamp(min=0) * (TALLY[:, 1].amin(0) > 100)
class On(I.Base):
    def start(s): s.legs = None; s.door = 0; s.visits = 0
    def enter(s):      # lives are dealt over the kinds anew at every door
        s.wide = getattr(s, 'wide', s.n); m = s.n // s.wide; s.who = torch.arange(s.n, device=DEV) // s.wide
        if TALLY.shape[2] != m: globals()['TALLY'] = torch.zeros(2, 2, m, len(CHILD), device=DEV)
        deal = torch.multinomial(weigh(), s.wide, True, generator=s.g).flatten() if WEAK and s.visits else (torch.randperm(s.wide, generator=s.g, device=DEV) % len(CHILD)).repeat(m); s.legs = []; s.visits += 1
        TALLY.mul_(.97 if WEAK else 1.)
        for j, k in enumerate(CHILD):
            q = (deal == j).nonzero()[:, 0]
            if len(q) == 0: continue
            w = I.WORLDS[k](len(q), s.g, s.hid); w.floor, w.harm, w.room, w.wide = s.floor, s.harm, k, len(q); w.store = s.store[q].clone(); w.alive = s.alive[q].clone(); w.nth_ = j; s.legs.append((q, w))
        s.door = s.t + int(torch.randint(SHORT, LONG + 1, (1,), generator=s.g, device=DEV))
    def sense(s):
        if s.legs is None or s.t >= s.door: s.enter()
        s.look = torch.zeros(s.n, K, D, device=DEV); s.lamp = torch.zeros(s.n, device=DEV); s.sound = torch.zeros(s.n, I.W, device=DEV); s.probe = torch.zeros(s.n, dtype=torch.bool, device=DEV)
        for q, w in s.legs:
            w.sense(); s.look[q] = w.look.float(); s.probe[q] = w.probe
            if torch.is_tensor(w.lamp): s.lamp[q] = w.lamp.float()
            if torch.is_tensor(w.sound): s.sound[q] = w.sound.float()
    def step(s, a):
        r = torch.zeros(s.n, device=DEV); e = torch.zeros(s.n, dtype=torch.long, device=DEV); ok, pr, died = [torch.zeros(s.n, dtype=torch.bool, device=DEV) for _ in range(3)]; s.savour = torch.zeros(s.n, device=DEV); s.store = s.store.clone(); s.alive = s.alive.clone()
        for q, w in s.legs: x = w.step(a[q]); r[q] = x[0].float(); e[q] = x[1].long(); ok[q] = x[2].bool(); pr[q] = x[3].bool(); died[q] = x[4].bool(); s.savour[q] = (w.savour if hasattr(w, 'savour') else x[0]).float(); s.store[q] = w.store.float(); s.alive[q] = w.alive; late = int(s.visits > 1); lv = pr[q] & w.alive.bool(); TALLY[late, 0, :, w.nth_].index_add_(0, s.who[q], (ok[q] & lv).float()); TALLY[late, 1, :, w.nth_].index_add_(0, s.who[q], lv.float())
        s.t += 1; return r, e, ok, pr, died
assert '&' not in I.WORLDS; I.WORLDS['&'] = On; I.FLOOR['&'] = .5
