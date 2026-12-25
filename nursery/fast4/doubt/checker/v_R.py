"""checker, room R: is 'Flip' (the reflex) anything else than the one-bit learner of the lamp's meaning that believes every single outcome?
Bit1 holds one bit m ('rest is right when the lamp reads m'), acts by m == lamp, and turns m over after one unpaid act.  Flip holds the kind of act and the last lamp.  Same first act, same dice: are the acts the same, one by one?"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
RR = importlib.import_module('cheat_R'); N, SEED = int(argv[1]), int(argv[2]); parts = RR.parts
class Bit1(RR.B):
    """m: the lamp's reading under which rest is right in this life"""
    def wipe(s): s.first = s.r(s.n) < .5; s.m = None; s.good = torch.zeros(s.n, 8); s.known = torch.zeros(s.n, dtype=torch.bool); s.log = []
    def act(s, x):
        look, b, lamp, fl, e, a, f = parts(x)
        if s.m is None: s.m = s.first == lamp      # the same first act as Flip: rest when `first`
        else:
            touched = e[:, :3].sum(1) > 0; top = b >= 1 - 1e-6; paid = (f > 0) | (top & (f >= 0)); s.good = torch.where((touched & (f > 0))[:, None], fl, s.good); s.known |= touched & (f > 0); s.m = s.m ^ ~paid
        d = (look - s.good[:, None]).abs().sum(2); hand = torch.where(s.known, d.argmin(1), (s.r(s.n) * 3).long()); s.log.append(s.m.clone()); return torch.where(s.m == lamp, 3, hand)
out = {}
for name, c in (('Flip', RR.Flip), ('Bit1', Bit1)):
    e = S.lives([c], 'R', N, SEED); out[name] = [z[0] for z in e[:5]]
a, b = out['Flip'][1], out['Bit1'][1]; al = out['Flip'][2]
print(f'room R, {N} lives of 64 looks, dice {SEED}: acts that differ between the reflex and the one-bit learner of the lamp: {int(((a != b) & al.bool()).sum())} of {int(al.bool().sum())}', flush=True)
for name, c in (('Flip (reflex)', RR.Flip), ('Bit1 (one bit: which lamp means rest, believes every outcome)', Bit1), ('Bit2 (the same, wants two misses)', RR.Bit), ('NoLamp (win-stay lose-shift, blind to the lamp)', RR.NoLamp)): say(name, room_R(c, N, SEED)); u = RR.unlucky(c, N, SEED); say('', u)
