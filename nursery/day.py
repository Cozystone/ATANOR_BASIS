"""One life that is never cut: the walk through the rooms (used by onelife.py for real infants and by organ13.py for the untrained memory)."""
import os, torch, laws as Lw, infant2 as I
from infant2 import DEV
R, BT = 4, 256      # set by the caller
NEWK = [dict(when=Lw.SOUND, att=Lw.LOOK), dict(when=Lw.SOUND, att=Lw.PLACE), dict(when=Lw.BOTH, att=Lw.LOOK), dict(when=Lw.BOTH, att=Lw.PLACE)]; OLDK = [dict(when=Lw.NONE, att=Lw.LOOK), dict(when=Lw.LAMP, att=Lw.LOOK), dict(when=Lw.LAMP, att=Lw.PLACE), dict(when=Lw.NONE, att=Lw.PLACE)]; KIND = OLDK if os.environ.get('KINDS') == 'lived' else NEWK
class Day:
    """rooms one after another in one life: the belly, the hands and the life go on, only the room changes"""
    def __init__(s, n, g, hid):
        s.n, s.t, s.rooms = n, 0, []; order = torch.rand(n, 4, generator=g, device=DEV).argsort(1)
        for r in range(R + 1): w = Lw.WL(n, g, False); s.set(w, order[:, r % 4], [NEWK[int(os.environ['KIND2'])]] * 4 if os.environ.get('KIND2') and r >= R - 2 else KIND); s.rooms.append(w)      # KIND2: the last two rooms (and the one never seen) are of another kind
        for w in s.rooms[1:]: w.wire = s.rooms[0].wire
        s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[0]] * 32 + [s.rooms[R]] * 32; s.w = s.plan[0]; s.store, s.alive = s.w.store, s.w.alive
    def set(s, w, kind, KIND):      # draw the law again with a kind for each life
        W = torch.tensor([k['when'] for k in KIND], device=DEV)[kind]; Q = torch.tensor([k['att'] for k in KIND], device=DEV)[kind]; w.when = W; w.att = Q[:, None].expand(-1, 4).clone(); w.turn = torch.zeros_like(w.turn); w.quiet = torch.zeros_like(w.quiet); st = w.ri(2, w.n) + 1; w.idx = torch.stack([w.idx[:, 0], (w.idx[:, 0] + st) % 3, w.idx[:, 2], w.idx[:, 3]], 1); w.wire = torch.arange(I.K + 1, device=DEV).expand(w.n, -1)
    def sense(s): nw = s.plan[s.t]; nw.store, nw.alive, s.w = s.store, s.alive, nw; nw.sense(); s.look, s.lamp, s.sound = nw.look, nw.lamp, nw.sound
    def step(s, a): out = s.w.step(a); s.store, s.alive, s.t = s.w.store, s.w.alive, s.t + 1; return out
    def __getattr__(s, k): return getattr(s.__dict__['w'], k)
