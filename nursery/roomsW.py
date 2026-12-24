"""W: room V rebuilt because nobody learnt in it (three newborns .49-.53 after .4M lives; two of three lives were over before the first far pair).
Six things in a hidden order. Neighbours only until beat 54, where a wrong touch costs half of what a right one gives, so that a life that knows nothing still reaches the end; then every pair that are not neighbours comes once, in random order (10 beats), and hunger is sharp.
What the being values is unchanged. The exam (hid) is room G's own, unchanged."""
import torch, infant2 as I
from infant2 import K, D, DEV
FAR = torch.tensor([(a, b) for a in range(6) for b in range(a + 2, 6)], device=DEV)
class WW(I.WG):
    near, big, hunger, calm, turn = .15, .25, .24, .04, 54
    def start(s):
        if s.hid: return super().start()
        s.m = 6; s.base = s.looks(6); s.perm = s.r(s.n, len(FAR)).argsort(1)
    def sense(s):
        if s.hid: return super().sense()
        far = s.t >= s.turn
        if far: p = FAR[s.perm[:, s.t - s.turn]]; lo, hi = p[:, 0], p[:, 1]
        else: lo = s.ri(5, s.n); hi = lo + 1
        s.drain = s.hunger if far else s.calm; g = s.big if far else s.near
        o = s.order(); s.look = torch.stack([s.base[s.i, lo], s.base[s.i, hi], torch.zeros(s.n, D, device=DEV)], 1)[s.i[:, None], o]; s.v = torch.tensor([g, -g / 2, 0.], device=DEV)[o]; s.best = s.v.argmax(1); s.probe = (lo > 0) & (hi < 5) if far else torch.zeros(s.n, dtype=torch.bool, device=DEV)
I.WORLDS['W'] = WW; I.FLOOR['W'] = .5
