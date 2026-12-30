"""(lead, 12-30 11:47, wall 1)  The gap room with OTHER DEEDS in the pauses.
Life's schools and na's word (11:36): a child asked again after a quiet pause learns to go on holding ONE THOUGHT while nothing else happens, a number said over and over on the way to the telephone.  Any other deed wipes it.  One birth of four (4285) did better: it asks the sixteen joined sheets, and that lasts.
So here the pauses are not quiet: in every pause a share of the looks, drawn from none to all, is led by the parent to a deed drawn by lot (the small bite, rest, one other thing, the other other thing).  Holding a thought does not carry over that ; what is written does.
Nothing else differs from ㋘ (how_gap.py): one right act opens, 0 to 30 looks between, short ones more often, hunger .6.   letter ㋛"""
import torch, infant2 as I, how_gap as GP
from infant2 import DEV, K
class Busy(GP.Gap):
    p_lead = 1e-12      # the parent never leads at a cover ; (not nought, or the door in how_gap.lead does not call guide)
    def start(s): super().start(); s.share = s.r(s.n)
    def step(s, a): w0 = s.wait.clone(); out = super().step(a); u = s.r(s.n); s.share = torch.where((w0 == 0) & (s.wait > 0), u, s.share); return out
    def guide(s, a): u, v = s.r(s.n), s.ri(4, s.n); act = torch.where(v == 0, s.fd, torch.where(v == 1, K, (s.fd + v - 1) % 3)); return torch.where((s.wait > 0) & s.alive & (u < s.share), act, super().guide(a))
assert '㋛' not in I.WORLDS; I.WORLDS['㋛'] = type('Busy㋛', (Busy,), {}); I.FLOOR['㋛'] = 1 / 3
class Even(Busy):      # (12:16, after na's finding of 12:09: 'touch it and you eat' drowns 'when it is covered, wait') the pauses 0 3 8 16 32 looks, each as often as the others: so habit and the law of the house really meet.   letter ㋜
    LONG = (0, 3, 8, 16, 32)
    def gaps(s): return torch.tensor(s.LONG, device=DEV)[(s.r(s.n) * len(s.LONG)).long().clamp(max=len(s.LONG) - 1)]
assert '㋜' not in I.WORLDS; I.WORLDS['㋜'] = type('Even㋜', (Even,), {}); I.FLOOR['㋜'] = 1 / 3
