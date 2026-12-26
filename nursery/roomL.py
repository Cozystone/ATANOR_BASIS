"""Room d (12-26): the uncut day.  Room 9 (a person names what was touched and calls when the feeding thing has turned), but the life is long, and one or two stretches of it are dull: for a while nothing turns and nobody calls; the same thing feeds, look after look, and its one name is all that is heard.  Then things go on as before.
Lived with T looks (DAY, 256): in rearing a dull stretch is 0..180 looks long and may begin anywhere in the first two thirds; in the exam one stretch of 150 looks begins at look 40.
Right = the first thing the hand goes for at a call, as in room 9.  EXAM reads the calls before the stretch and after it apart (w.after)."""
import torch, roomN, infant2 as I
from infant2 import DEV
class Wd(roomN.W9):
    DAY = 256
    def start(s):
        super().start(); m = 2 * s.DAY // 3; s.slip = s.slip * (s.r(s.n) < (0. if s.hid else .4))      # in most lives the hand never misses, so nothing but the same thing comes along in a dull stretch
        if s.hid: s.a = torch.full((s.n, 2), 40, device=DEV); s.b = s.a + torch.tensor([150, 0], device=DEV)
        else: s.a = s.ri(m, s.n, 2); s.b = s.a + (s.ri(181, s.n, 2) * torch.stack([torch.ones(s.n, device=DEV), (s.r(s.n) < .5).float()], 1)).long()
        s.haz0, s.chat0 = s.haz.clone() if torch.is_tensor(s.haz) else s.haz, s.chat; s.after = torch.zeros(s.n, dtype=torch.bool, device=DEV); s.set = s.r(s.n) < (1. if s.hid else .6); s.often = torch.full((s.n,), 1 / 8., device=DEV) if s.hid else 1 / (4 + 12 * s.r(s.n)); s.haz0 = torch.where(s.set, torch.zeros(s.n, device=DEV), torch.as_tensor(s.haz0, device=DEV, dtype=torch.float32).expand(s.n))      # set: somebody sets out the food; it changes at the very look of the call, and only the call tells
    def sense(s):
        dull = ((s.a <= s.t) & (s.t < s.b)).any(1); s.after = s.after | (s.t >= s.b.amax(1)); s.haz = torch.where(dull, torch.zeros(s.n, device=DEV), torch.as_tensor(s.haz0, device=DEV, dtype=torch.float32).expand(s.n)); s.chat = torch.where(dull, 0., s.chat0); q = s.set & ~dull & (s.t >= 6) & (s.r(s.n) < s.often); s.role = torch.where(q[:, None], (s.role + 1 + s.ri(2, s.n)[:, None]) % 3, s.role); s.call = s.call | (q & (s.r(s.n) >= s.miss)); s.wait = torch.where(q, 0, s.wait); super().sense()
I.WORLDS['d'] = Wd; I.FLOOR['d'] = .5
def read(Y, p, op, n, seed, say=None, T=256, fl=.2, **kw):      # -> right at calls before, and after, the dull stretch
    c = {}; roomN.W9.say = say; keep = {}
    def watch(t, ws, acts):
        w = ws[0]; o0 = keep.get('o'); M = w.n // n; pr = w.pr_; ok = w.ok_
        for nm, q in (('before', ~w.after & (t < 40)), ('after', w.after)): z = c.setdefault(nm, [torch.zeros(M, device=DEV), torch.zeros(M, device=DEV)]); z[0] += (ok & pr & q).view(M, n).float().sum(1); z[1] += (pr & q).view(M, n).float().sum(1)
    step = Wd.step
    def st(s, a): out = step(s, a); s.ok_, s.pr_ = out[2], out[3]; return out
    Wd.step = st
    try: r = Y.lives(p, [('d', n)], op, seed, True, floors=(fl,), T=T, watch=watch, **kw)['d']
    finally: Wd.step = step; roomN.W9.say = None
    return {k: (z[0] / z[1].clamp(min=1)).tolist() for k, z in c.items()}, r[1].tolist()
