"""The least mouth as one piece beside a living child (12-30, speech): voice6.py with the whole sound of a word kept for the throat.  Takes the place of mouthpiece.Organ.
    m = Organ(p, seed, six='-1.9 -1.6 1.4 .4 -.9 -.7')      six: when to speak, as copies of her had learnt it in two hours of being taken in arms; without it she begins newborn, quiet | p: her brain's links (only her two old gates are read: how firmly and how long a thing is held)
    wave = m.look(core 176, look 3x8, felt 17, belly, heard 8, heard_full 128, wish 4, gain, off)      -> None, or 16000 numbers a second of her own voice.   gain: how much her wholeness changed since the look before
    m.asked(heard 8, look 3x8)      -> how like the word heard is to what she would call each of the three
    m.sleep() / m.wake(saved)       -> what goes over the night: 81 x 136 numbers of names, six that say when, and a few of the last looks: 44 KB, never more"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, numpy as np, voice as Vo, ear as Ea; from torch.nn import functional as F; from voice6 import Voice, PACE
from mouthpiece import USUAL, SIZE, MIX8
class Organ:
    def __init__(s, p, seed=0, rate=.05, six=None): s.W, s.b = (p[k][:1, :2].float().cpu() for k in ('gate.weight', 'gate.bias')); s.v = Voice(1, 1, 'cpu', rate); s.v.th[0] = torch.tensor([float(x) for x in six.split()]) if six else s.v.th[0]; s.L = torch.zeros(1, 128, 81); s.g = torch.Generator().manual_seed(seed); s.th = Vo.Throat(USUAL, SIZE, seed=seed); s.last = None
    @torch.no_grad()
    def look(s, h, look, felt, belly, snd, full, wish, gain, off=None):
        h, look, felt, snd, full, wish = (torch.as_tensor(np.asarray(x.cpu()) if torch.is_tensor(x) else x, dtype=torch.float32)[None] for x in (h, look, felt, snd, full, wish)); g = torch.einsum('nqh,nh->nq', s.W, h) + s.b; u = s.v.cells(felt[:, :8]); firm = 2 * (g[:, 0] + PACE[0]).sigmoid() * (snd.abs().sum(1) > 0) * (felt[:, :8].abs().sum(1) > 0); s.L = s.L * (g[:, 1] + PACE[1]).sigmoid()[:, None, None] + ((full - (s.L @ u[..., None])[..., 0]) * firm[:, None])[..., None] * u[:, None]
        v, _ = s.v.look(h, s.W, s.b, wish, look, felt, snd, torch.tensor([float(belly)]), torch.tensor([float(gain)]), s.g); s.last = None
        if not bool(v[0, 0]): return None
        s.last = int(wish.argmax(1)); m = (s.L[0] @ s.v.cells(look[0, s.last]))[:].numpy().astype(float); size = np.linalg.norm(m)
        if size < 1e-6: m = np.random.RandomState(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=s.g))).randn(128); size = np.linalg.norm(m)      # nothing has ever been named: a sound of no meaning
        return s.th.sing(m / size)
    @torch.no_grad()
    def asked(s, snd, look): snd, look = (torch.as_tensor(x, dtype=torch.float32) for x in (snd, look)); return F.cosine_similarity(s.v.name(look[None])[0], snd[None], dim=1)
    pictured, mind = False, None
    def sleep(s): return dict(six=s.v.keep(), L=s.L)
    def wake(s, d): s.v.back(d['six']); s.L = d['L'].clone(); return s
