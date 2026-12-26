"""Room t (12-26): a life with yesterdays.  Nothing new inside: the rooms are the ones lived before (8 9 P R A), but one life goes through two to four of them, a stay in each, and comes back to them, in drawn order.  A room stays as it was left: the same things in it, the same names, the same meaning.
The belly and the life go on; only the room changes, and nobody says that it has.  Nothing is paid for remembering: only food is food.  In rearing the lives are cut in twelve groups; each group draws its rooms, their kinds and its order of stays (8 to 72 looks).  Lived with T looks (DAYT, 256)."""
import torch, infant2 as I
from infant2 import DEV, K, W
KINDS, PARTS = '899PRA', 12
class Wt:
    T = 256
    def __init__(s, n, g, hid=False):
        s.n, s.g, s.hid, s.t, s.floor, s.harm, s.drain = n, g, hid, 0, 0., 1., .05; s.cut = [n * (j + 1) // PARTS - n * j // PARTS for j in range(PARTS)]; s.rooms, s.plan = [], []; ri = lambda k: int(torch.randint(0, k, (1,), generator=g, device=DEV))
        for c in s.cut:
            m = 2 + ri(3); same = ri(3) == 0; k0 = KINDS[ri(len(KINDS))]; s.rooms.append([I.WORLDS[k0 if same else KINDS[ri(len(KINDS))]](c, g, hid) for _ in range(m)]); pl, at = [], -1; new = 0      # same: all of one kind, so that only what is in the room tells them apart
            while len(pl) < s.T:
                nx = new if new < m and (new == 0 or ri(2)) else ri(max(1, new)); nx = nx if nx != at else (new if new < m else (nx + 1) % m); new = max(new, nx + 1); at = nx; pl += [nx] * (8 + ri(65))
            s.plan.append(pl[:s.T])
        s.store = torch.full((n,), .5, device=DEV); s.alive = torch.ones(n, dtype=torch.bool, device=DEV)
    def now(s): return [r[p[min(s.t, s.T - 1)]] for r, p in zip(s.rooms, s.plan)]
    def sense(s):
        s.ws = s.now(); at = 0
        for w, c in zip(s.ws, s.cut): w.store, w.alive, w.floor, w.harm = s.store[at:at + c], s.alive[at:at + c], s.floor, s.harm; at += c; w.sense()
        j = lambda k: torch.cat([getattr(w, k).float() for w in s.ws]); s.look, s.lamp, s.sound = j('look'), j('lamp'), j('sound')
    def step(s, a):
        out = [w.step(x) for w, x in zip(s.ws, a.split(s.cut))]; s.store, s.alive, s.savour = (torch.cat([getattr(w, k) for w in s.ws]) for k in ('store', 'alive', 'savour')); s.t += 1; return tuple(torch.cat(x) for x in zip(*out))
I.WORLDS['t'] = Wt; I.FLOOR['t'] = .4
