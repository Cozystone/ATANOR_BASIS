"""eye_guess.py (12-30 10:40, speech): HER EYE LEARNS FROM WHAT THINGS ARE CALLED AND FROM WHAT THEY FEEL LIKE.   An organ before the brain, as the ear is one beside it.
eye     A, 8 by 8, a life: all she sees passes through it (what is seen keeps its size).  At birth it changes nothing.
sheet   S, what was touched (as seen) -> what it is called (8 numbers) and what it felt like (1) ; written wholly at one touch (.8), fading by STAY a touch.
law     at every touch she guesses with the sheet ; what came less what she guessed goes into the sheet at once, and is laid back through the sheet upon the eye, a little: A += ETA (S' error) look' ; the eye keeps its size.  (BACK, a slide towards what it was at birth, is nought: in her own life it halved what she learnt, and without it the eye turns round in about five homes when the world does.)
Nothing in it says which part of a look matters, that names are better than food, or where a home ends.  A word told with the lamp is not about the thing in her hand and teaches the eye nothing.  145 numbers a child, for ever.
use     e = Eye(N, device) ; seen = e.enter(look, sound, lamp, felt [, on]) once a look, before the brain (and before what was felt is made: felt holds the look as it was seen) ; e.keep() e.back(d)
        look N 3 8 ; sound N 8 (nought: silence) ; lamp N ; felt N 17 as plain_5.felt_of makes it (look touched, place, act, food x 10) ; on N: 0 for a life in which the eye stands still"""
import torch
class Eye:
    ETA, BACK, STAY, FIRM = .1, 0., .95, .8
    def __init__(s, N, dev='cpu', dtype=torch.float32): s.N, s.one = N, torch.eye(8, device=dev, dtype=dtype); s.A = s.one.repeat(N, 1, 1); s.S = torch.zeros(N, 9, 8, device=dev, dtype=dtype); s.raw = torch.zeros(N, 3, 8, device=dev, dtype=dtype)
    def see(s, x): y = torch.einsum('nij,n...j->n...i', s.A, x.to(s.A)); return y * (x.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp(min=1e-6)).to(y)
    def learn(s, x, sound, lamp, food, on):      # x: the thing touched a look ago, as it was before her eye ; on: N, was anything touched
        heard = on * (lamp < .5) * (sound.abs().sum(1) > 1e-6); hear = torch.cat([heard[:, None].expand(-1, 8), on[:, None]], 1).to(s.A); z = s.see(x); z = z / z.norm(dim=1, keepdim=True).clamp(min=1e-6); y = torch.cat([sound / 1.4, 1.4 * food[:, None] / 3], 1).to(s.A)
        er = (y - torch.einsum('nqd,nd->nq', s.S, z)) * hear; bk = torch.einsum('nqd,nq->nd', s.S, er); bk = bk - z * (z * bk).sum(1, keepdim=True); m = on[:, None, None].to(s.A); xu = x / x.norm(dim=1, keepdim=True).clamp(min=1e-6)
        A = s.A + m * (s.ETA * bk[:, :, None] * xu[:, None] + s.BACK * (s.one - s.A)); s.A = A * 8 ** .5 / A.flatten(1).norm(dim=1)[:, None, None]; s.S = torch.where(m > 0, s.STAY * s.S, s.S) + s.FIRM * er[:, :, None] * z[:, None]
    def enter(s, look, sound, lamp, felt, on=None):
        place = felt[:, 8:11].to(s.A); x = (s.raw * place[..., None]).sum(1); real = (x.abs().sum(1) > 1e-6).to(s.A) * place.sum(1)
        s.learn(x, sound, lamp, felt[:, 16], real if on is None else real * on.to(s.A)); s.raw = look.to(s.A).clone(); return s.see(look).to(look)
    def keep(s): return dict(A=s.A, S=s.S, raw=s.raw)
    def back(s, d): s.A, s.S, s.raw = (d[k].to(s.A) for k in ('A', 'S', 'raw'))
