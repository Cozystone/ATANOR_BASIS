"""V: room G rebuilt so that inference is worth something. Seven things in a hidden order. Neighbours only until beat 49; then every pair that are not neighbours comes once, in random order (15 beats): nothing can be learnt by heart, and this is when food matters.
Changed against G: what the world serves, not what the being values. The exam (hid) is room G's own, unchanged: six things, neighbours until 44, only inner far pairs before either was met in one.
right = the higher one. Guess .50; choosing by how a thing has felt on average .63; pass needs more than that (E31)."""
import torch, infant2 as I
from infant2 import K, D, DEV
FAR = torch.tensor([(a, b) for a in range(7) for b in range(a + 2, 7)], device=DEV)
class WV(I.WG):
    near, big, hunger, calm = .10, .25, .15, .03
    def start(s):
        if s.hid: return super().start()
        s.m = 7; s.base = s.looks(7); s.perm = s.r(s.n, len(FAR)).argsort(1); s.lo = None
    def sense(s):
        if s.hid: return super().sense()
        far = s.t >= 49
        if far: p = FAR[s.perm[:, s.t - 49]]; lo, hi = p[:, 0], p[:, 1]
        else: lo = s.ri(6, s.n); hi = lo + 1
        s.drain = s.hunger if far else s.calm; g = s.big if far else s.near
        o = s.order(); s.look = torch.stack([s.base[s.i, lo], s.base[s.i, hi], torch.zeros(s.n, D, device=DEV)], 1)[s.i[:, None], o]; s.v = torch.tensor([g, -g / 2 if far else -g, 0.], device=DEV)[o]; s.best = s.v.argmax(1); s.probe = (lo > 0) & (hi < 6) if far else torch.zeros(s.n, dtype=torch.bool, device=DEV)
I.WORLDS['V'] = WV; I.FLOOR['V'] = .5
